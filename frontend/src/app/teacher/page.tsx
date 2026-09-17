'use client';

import { useState, useEffect, useRef, useCallback } from 'react';
import Image from 'next/image';
import { useEngagementSocket }  from '@/hooks/useEngagementSocket';
import { useSessionControls }   from '@/hooks/useSessionControls';
import { useEngagementStore }   from '@/store/engagementStore';
import { useGazeOverlay }       from '@/hooks/useGazeOverlay';
import { AlertBanner }          from '@/components/ui/AlertBanner';
import { AttentionTooltip }     from '@/components/ui/AttentionTooltip';
import { FaceOverlay, AttentionState } from '@/lib/types';
import { CameraClient }         from '@/lib/cameraClient';
import { api }                  from '@/lib/api';
import {
  LayoutDashboard,
  School,
  HelpCircle,
  Settings,
  Download,
  StopCircle,
  Camera,
  Pencil,
} from 'lucide-react';

const WS_BASE = process.env.NEXT_PUBLIC_WS_URL ?? 'ws://localhost:8000';

const DEFAULT_CLASS   = '12A - Khmer Literatures';
const DEFAULT_TOPIC   = 'Preah Vesandor Jatak — epic poem analysis';
const DEFAULT_TEACHER = 'Dr. Sophea';

const ATTENTION_STATES: {
  key: AttentionState;
  label: string;
  color: string;
  tip: string;
}[] = [
  {
    key: 'on_task',
    label: 'On Task',
    color: '#22C55E',
    tip: "The student's head is facing toward the board or instructor. They appear to be actively paying attention to the lesson.",
  },
  {
    key: 'desk_work',
    label: 'Desk Work',
    color: '#F59E0B',
    tip: "The student's head is tilted downward. They are likely writing notes, reading, or working on something at their desk.",
  },
  {
    key: 'off_task',
    label: 'Off Task',
    color: '#EF4444',
    tip: "The student's head is turned away from the board — they appear to be looking elsewhere in the room.",
  },
  {
    key: 'unknown',
    label: 'Not Detected',
    color: '#9CA3AF',
    tip: "No face was detected in this student's position, or the face is too small or unclear to read reliably. This student is excluded from the current count.",
  },
];

// ── Donut chart ────────────────────────────────────────────────────────────
function DonutChart({
  counts,
  total,
}: {
  counts: Record<AttentionState, number> | undefined;
  total: number;
}) {
  const r = 52;
  const cx = 68;
  const cy = 68;
  const circ = 2 * Math.PI * r;

  const slices = counts && total > 0
    ? [
        { pct: counts.on_task   / total, color: '#22C55E' },
        { pct: counts.desk_work / total, color: '#F59E0B' },
        { pct: counts.off_task  / total, color: '#EF4444' },
        { pct: counts.unknown   / total, color: '#E5E7EB' },
      ]
    : [{ pct: 1, color: '#E5E7EB' }];

  let offset = 0;
  const segments = slices.map((s) => {
    const dash = s.pct * circ;
    const gap  = circ - dash;
    const rot  = offset * 360 - 90;
    offset += s.pct;
    return { dash, gap, rot, color: s.color };
  });

  const engPct = counts && total > 0
    ? Math.round(((counts.on_task + counts.desk_work) / total) * 100)
    : 0;

  return (
    <svg width={136} height={136} viewBox="0 0 136 136">
      <circle cx={cx} cy={cy} r={r} fill="none" stroke="#EBF0F5" strokeWidth={16} />
      {segments.map((seg, i) => (
        <circle
          key={i}
          cx={cx} cy={cy} r={r}
          fill="none"
          stroke={seg.color}
          strokeWidth={16}
          strokeDasharray={`${seg.dash} ${seg.gap}`}
          strokeDashoffset={0}
          style={{ transform: `rotate(${seg.rot}deg)`, transformOrigin: `${cx}px ${cy}px`, transition: 'all 0.6s ease' }}
        />
      ))}
      <text x={cx} y={cy - 6} textAnchor="middle" fill="#1B2D6B" fontSize={24} fontWeight={800} fontFamily="Outfit,sans-serif">
        {engPct}%
      </text>
      <text x={cx} y={cy + 12} textAnchor="middle" fill="#9CA3AF" fontSize={10} fontFamily="Geist,sans-serif">
        On Task
      </text>
    </svg>
  );
}

// ── Main page ──────────────────────────────────────────────────────────────
export default function LiveMonitoringPage() {
  const { metrics, alerts, isConnected, sessionId } = useEngagementStore();
  const { startSession, endSession, loading }        = useSessionControls();

  const [sessionActive, setSessionActive] = useState(false);
  const [cameraActive, setCameraActive]   = useState(false);
  const [cameraError, setCameraError]     = useState<string | null>(null);
  const [sessionError, setSessionError]   = useState<string | null>(null);
  const [videoEl, setVideoEl]             = useState<HTMLVideoElement | null>(null);
  const [elapsed, setElapsed]             = useState(0);
  const [studentCount, setStudentCount]   = useState(0);

  const cameraRef     = useRef<CameraClient | null>(null);
  const canvasRef     = useRef<HTMLCanvasElement>(null);
  const videoContRef  = useRef<HTMLDivElement>(null);
  const elapsedRef    = useRef<ReturnType<typeof setInterval> | null>(null);
  const startedRef    = useRef(false);

  const currentFaces  = (metrics?.faces ?? []) as FaceOverlay[];
  const stateCounts   = metrics?.state_counts;
  const detectedCount = metrics?.detected_count ?? 0;
  // Use live backend detected count if available; fall back to teacher-entered count
  const displayTotal  = detectedCount > 0 ? detectedCount : (studentCount || 1);

  function barPct(key: AttentionState) {
    if (!stateCounts) return 0;
    return Math.min(100, Math.round((stateCounts[key] / displayTotal) * 100));
  }

  useEngagementSocket(sessionId);
  useGazeOverlay(canvasRef, videoEl, currentFaces);

  // Camera start — defined before the auto-start effect
  const startCamera = useCallback(async (sid: string) => {
    setCameraError(null);
    try {
      const client = new CameraClient(sid, WS_BASE);
      cameraRef.current = client;
      await client.start();
      const vid = client.getVideoElement();
      vid.style.cssText = 'width:100%;height:100%;object-fit:cover;border-radius:12px;';
      setVideoEl(vid);
      if (videoContRef.current) {
        videoContRef.current.innerHTML = '';
        videoContRef.current.appendChild(vid);
      }
      setCameraActive(true);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setCameraError(
        msg.includes('Permission') ? 'Camera permission denied — please allow camera access.' : `Camera error: ${msg}`
      );
    }
  }, []);

  const stopCamera = useCallback(() => {
    cameraRef.current?.stop();
    cameraRef.current = null;
    setCameraActive(false);
    setVideoEl(null);
    if (videoContRef.current) videoContRef.current.innerHTML = '';
  }, []);

  // Auto-start: ensure classroom exists, then create session + start camera
  useEffect(() => {
    if (startedRef.current) return;
    startedRef.current = true;

    (async () => {
      setSessionError(null);
      try {
        // 1. Ensure classroom exists — list and create if needed
        let classroomId: string;
        const classrooms = await api.listClassrooms();
        if (classrooms.length > 0) {
          classroomId = classrooms[0].id;
        } else {
          const created = await api.createClassroom({
            name: DEFAULT_CLASS,
            school_name: 'ReLi School',
            capacity: 30,
          }) as { id: string };
          classroomId = created.id;
        }

        // 2. Start session
        const sid = await startSession(classroomId, DEFAULT_TEACHER, DEFAULT_CLASS);
        if (!sid) { setSessionError('Could not start session — is the backend running?'); return; }

        setSessionActive(true);

        // 3. Start camera
        await startCamera(sid);
      } catch (e: unknown) {
        setSessionError(
          e instanceof Error ? e.message : 'Failed to connect — is the backend running at localhost:8000?'
        );
      }
    })();
  }, [startSession, startCamera]);

  // Elapsed timer
  useEffect(() => {
    if (sessionActive) {
      elapsedRef.current = setInterval(() => setElapsed(e => e + 1), 1000);
    } else {
      if (elapsedRef.current) clearInterval(elapsedRef.current);
      setElapsed(0);
    }
    return () => { if (elapsedRef.current) clearInterval(elapsedRef.current); };
  }, [sessionActive]);

  function formatElapsed(s: number) {
    const h   = Math.floor(s / 3600).toString().padStart(2, '0');
    const m   = Math.floor((s % 3600) / 60).toString().padStart(2, '0');
    const sec = (s % 60).toString().padStart(2, '0');
    return `${h}:${m}:${sec}`;
  }

  const handleEndTracking = async () => {
    stopCamera();
    if (sessionId) await endSession(sessionId);
    setSessionActive(false);
    startedRef.current = false;
  };

  const handleStudentInput = (val: string) => {
    const n = parseInt(val, 10);
    if (!isNaN(n) && n > 0) setStudentCount(n);
    else if (val === '' || val === '0') setStudentCount(0);
  };

  // ── Render ─────────────────────────────────────────────────────────────────
  return (
    <div
      className="flex"
      style={{ minHeight: '100vh', background: '#F4F6FB', fontFamily: 'Geist, sans-serif' }}
    >
      {/* ── Sidebar ── */}
      <aside
        className="flex flex-col shrink-0 sticky top-0 h-screen overflow-hidden"
        style={{ width: 260, background: '#FFFFFF', borderRight: '1px solid #F0F2F8' }}
      >
        {/* Logo */}
        <div className="flex items-center gap-3 px-6 pt-8 pb-6">
          <Image
            src="/reli-logo.png"
            alt="ReLi Logo"
            width={36}
            height={36}
            className="object-contain"
          />
          <span
            className="text-xl font-extrabold tracking-tight"
            style={{ color: '#1B2D6B', fontFamily: 'Outfit, sans-serif' }}
          >
            ReLi
          </span>
        </div>

        {/* Nav */}
        <nav className="flex flex-col gap-1 px-4">
          <button
            className="flex items-center gap-3 px-4 py-2.5 rounded-xl text-sm font-medium transition-colors hover:bg-gray-50"
            style={{ color: 'rgba(27,45,107,0.6)' }}
          >
            <School className="w-5 h-5" />
            Classrooms
          </button>
          <button
            className="flex items-center gap-3 px-4 py-2.5 rounded-xl text-sm font-semibold"
            style={{ background: '#1B2D6B', color: '#FFFFFF' }}
          >
            <LayoutDashboard className="w-5 h-5" />
            Live Monitoring
          </button>
        </nav>

        <div className="flex-1" />

        {/* Bottom */}
        <div className="flex flex-col gap-1 px-4 pb-8">
          <div
            className="flex items-center gap-2.5 px-4 py-2.5 rounded-xl text-sm font-semibold mb-2"
            style={{ background: sessionActive ? '#F59E0B' : '#EBF0F5', color: sessionActive ? '#fff' : '#9CA3AF' }}
          >
            <span className={`w-2 h-2 rounded-full shrink-0 ${sessionActive ? 'bg-white animate-pulse' : 'bg-gray-400'}`} />
            {loading ? 'Starting...' : sessionActive ? 'Session in progress...' : 'No active session'}
          </div>
          <button className="flex items-center gap-3 px-4 py-2.5 rounded-xl text-sm font-medium hover:bg-gray-50 transition-colors" style={{ color: '#6B7280' }}>
            <HelpCircle className="w-5 h-5" /> Support
          </button>
          <button className="flex items-center gap-3 px-4 py-2.5 rounded-xl text-sm font-medium hover:bg-gray-50 transition-colors" style={{ color: '#6B7280' }}>
            <Settings className="w-5 h-5" /> Settings
          </button>
        </div>
      </aside>

      {/* ── Main scrollable area ── */}
      <main className="flex-1 overflow-y-auto">
        <div className="flex flex-col gap-5 p-8">

          {/* ── Header ── */}
          <div className="flex items-start justify-between">
            <div>
              <h1
                className="text-3xl font-extrabold"
                style={{ color: '#1B2D6B', fontFamily: 'Outfit, sans-serif' }}
              >
                Live Monitoring
              </h1>
              <div className="flex flex-wrap items-center gap-4 mt-1.5 text-sm" style={{ color: '#637381' }}>
                <span className="flex items-center gap-1.5">
                  <span>👤</span> Instructor: {DEFAULT_TEACHER}
                </span>
                <span className="flex items-center gap-1.5">
                  <span>👥</span> Students:&nbsp;
                  <input
                    type="number"
                    min={1}
                    value={studentCount === 0 ? '' : studentCount}
                    placeholder="—"
                    onChange={e => handleStudentInput(e.target.value)}
                    className="w-12 text-center border-b font-semibold bg-transparent outline-none text-sm"
                    style={{ borderColor: '#1B2D6B', color: '#1B2D6B' }}
                  />
                  <Pencil className="w-3 h-3 opacity-40" style={{ color: '#1B2D6B' }} />
                  <span className="opacity-60 text-xs">Present</span>
                </span>
              </div>
            </div>
            <button
              className="flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-semibold border transition-colors hover:bg-gray-50 shrink-0"
              style={{ borderColor: '#1B2D6B', color: '#1B2D6B' }}
            >
              <Download className="w-4 h-4" />
              Export Report
            </button>
          </div>

          {/* ── Error banners ── */}
          {alerts[0] && <AlertBanner alert={alerts[0]} />}

          {sessionError && (
            <div className="flex items-center gap-3 rounded-xl px-4 py-3 text-sm"
              style={{ background: 'rgba(239,68,68,0.08)', color: '#EF4444', border: '1px solid rgba(239,68,68,0.2)' }}>
              <Camera className="w-4 h-4 shrink-0" />
              {sessionError}
            </div>
          )}

          {cameraError && (
            <div className="flex items-center gap-3 rounded-xl px-4 py-3 text-sm"
              style={{ background: 'rgba(239,68,68,0.08)', color: '#EF4444', border: '1px solid rgba(239,68,68,0.2)' }}>
              <Camera className="w-4 h-4 shrink-0" />
              {cameraError}
            </div>
          )}

          {/* ── Hero card ── */}
          <div
            className="flex items-center gap-5 rounded-2xl px-6 py-5"
            style={{ background: '#fff', boxShadow: '0 2px 12px rgba(27,45,107,0.07)' }}
          >
            <div
              className="w-28 h-20 rounded-xl shrink-0 flex items-center justify-center"
              style={{ background: '#EBF0F5' }}
            >
              <Image src="/reli-logo.png" alt="Class" width={40} height={40} className="object-contain opacity-30" />
            </div>
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2 mb-1 flex-wrap">
                <span
                  className="text-lg font-bold truncate"
                  style={{ color: '#1B2D6B', fontFamily: 'Outfit, sans-serif' }}
                >
                  Class: {DEFAULT_CLASS}
                </span>
                {sessionActive && (
                  <span
                    className="flex items-center gap-1.5 px-2.5 py-0.5 rounded-lg text-xs font-bold shrink-0"
                    style={{ background: 'rgba(34,197,94,0.11)', color: '#22C55E' }}
                  >
                    <span className="w-1.5 h-1.5 rounded-full bg-green-400 animate-pulse" />
                    LIVE
                  </span>
                )}
              </div>
              <p className="text-sm truncate" style={{ color: '#637381' }}>{DEFAULT_TOPIC}</p>
            </div>
            <div className="flex items-center gap-3 shrink-0">
              {sessionActive && (
                <span className="text-sm tabular-nums" style={{ color: '#637381' }}>
                  {formatElapsed(elapsed)}
                </span>
              )}
              {loading ? (
                <span className="flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-bold text-white opacity-75"
                  style={{ background: '#F59E0B' }}>
                  <Camera className="w-4 h-4 animate-pulse" /> Starting...
                </span>
              ) : sessionActive ? (
                <span className="flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-bold text-white"
                  style={{ background: '#F59E0B' }}>
                  <span className="w-2 h-2 rounded-full bg-white animate-pulse" />
                  Tracking...
                </span>
              ) : (
                <span className="flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-bold"
                  style={{ background: '#EBF0F5', color: '#9CA3AF' }}>
                  <Camera className="w-4 h-4" /> Waiting...
                </span>
              )}
            </div>
          </div>

          {/* ── Video panel ── */}
          <div
            className="relative rounded-2xl overflow-hidden w-full"
            style={{
              background: '#1B2230',
              boxShadow: '0 2px 12px rgba(27,45,107,0.10)',
              height: 500,
            }}
          >
            {/* Students present tag */}
            <div className="absolute top-4 left-4 z-20">
              <span
                className="flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold backdrop-blur-sm"
                style={{ background: 'rgba(27,45,107,0.5)', color: '#fff' }}
              >
                <span className={`w-2 h-2 rounded-full shrink-0 ${cameraActive ? 'bg-green-400 animate-pulse' : 'bg-gray-400'}`} />
                {studentCount > 0 ? `${studentCount} Students Present` : 'Waiting for camera...'}
              </span>
            </div>

            {/* Real camera video injected here */}
            <div ref={videoContRef} className="absolute inset-0" />

            {/* Gaze overlay canvas */}
            <canvas
              ref={canvasRef}
              className="absolute inset-0 w-full h-full pointer-events-none z-10"
              style={{ borderRadius: 16 }}
            />

            {/* Placeholder */}
            {!cameraActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-4" style={{ minHeight: 400 }}>
                <div
                  className="w-20 h-20 rounded-full flex items-center justify-center"
                  style={{ background: 'rgba(255,255,255,0.08)' }}
                >
                  <Camera className="w-9 h-9 opacity-30 text-white" />
                </div>
                <p className="text-sm font-medium text-white opacity-40">
                  {loading ? 'Connecting to camera...' : sessionError ? 'Camera unavailable' : 'Starting camera...'}
                </p>
              </div>
            )}

            {/* End Live Tracking button */}
            {sessionActive && (
              <div className="absolute bottom-4 right-4 z-20">
                <button
                  onClick={handleEndTracking}
                  className="flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-bold text-white transition-opacity hover:opacity-90"
                  style={{ background: '#EF4444', boxShadow: '0 4px 12px rgba(239,68,68,0.3)' }}
                >
                  <StopCircle className="w-4 h-4" />
                  End Live Tracking
                </button>
              </div>
            )}
          </div>

          {/* ── Class Attention Overview ── */}
          <div
            className="rounded-2xl overflow-hidden"
            style={{ background: '#fff', boxShadow: '0 2px 12px rgba(27,45,107,0.06)' }}
          >
            {/* Card header */}
            <div
              className="flex items-center justify-between px-6 py-4"
              style={{ borderBottom: '1px solid #F0F2F8' }}
            >
              <span
                className="text-lg font-bold"
                style={{ color: '#1B2D6B', fontFamily: 'Outfit, sans-serif' }}
              >
                Class Attention Overview
              </span>
              <span className="text-sm" style={{ color: '#637381' }}>
                Metric: Engagement Cohort
              </span>
            </div>

            {/* Body */}
            <div className="flex flex-col md:flex-row items-center gap-6 px-6 py-6">

              {/* Donut + detected count */}
              <div className="flex flex-col items-center gap-2 shrink-0">
                <DonutChart counts={stateCounts} total={displayTotal} />
                <div className="flex items-center justify-between w-full px-2 text-xs" style={{ color: '#637381' }}>
                  <span>Face Detected</span>
                  <span className="font-semibold ml-4" style={{ color: '#1B2D6B' }}>
                    {detectedCount}/{studentCount || '—'}
                  </span>
                </div>
              </div>

              {/* Divider */}
              <div className="hidden md:block w-px self-stretch" style={{ background: '#F0F2F8' }} />
              <hr className="block md:hidden w-full" style={{ borderColor: '#F0F2F8' }} />

              {/* Progress bars */}
              <div className="flex-1 w-full flex flex-col gap-5">
                {ATTENTION_STATES.map(({ key, label, color, tip }) => {
                  const pct   = barPct(key);
                  const count = stateCounts?.[key] ?? 0;
                  return (
                    <AttentionTooltip key={key} label={label} color={color} tip={tip}>
                      <div className="cursor-default select-none">
                        <div className="flex items-center justify-between mb-2">
                          <div className="flex items-center gap-2">
                            <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ background: color }} />
                            <span className="text-sm font-semibold" style={{ color: '#1B2D6B' }}>
                              {label}
                            </span>
                          </div>
                          <div className="flex items-center gap-2">
                            <span className="text-sm font-bold" style={{ color }}>
                              {pct}%
                            </span>
                            <span className="text-xs" style={{ color: '#9CA3AF' }}>
                              · {count} students
                            </span>
                          </div>
                        </div>
                        <div className="h-2 rounded-full overflow-hidden" style={{ background: '#EBF0F5' }}>
                          <div
                            className="h-full rounded-full"
                            style={{
                              width: `${pct}%`,
                              background: color,
                              transition: 'width 0.7s ease',
                            }}
                          />
                        </div>
                      </div>
                    </AttentionTooltip>
                  );
                })}
              </div>
            </div>
          </div>

          {/* bottom padding */}
          <div className="h-4" />
        </div>
      </main>
    </div>
  );
}
