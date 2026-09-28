'use client';
import { useState, useEffect, useRef, useCallback } from 'react';
import { useEngagementSocket } from '@/hooks/useEngagementSocket';
import { useSessionControls }  from '@/hooks/useSessionControls';
import { useEngagementStore }  from '@/store/engagementStore';
import { useGazeOverlay }      from '@/hooks/useGazeOverlay';
import { useDemoReel }         from '@/hooks/useDemoReel';
import { EngagementGauge }     from '@/components/charts/EngagementGauge';
import { AttentionBreakdown }  from '@/components/charts/AttentionBreakdown';
import { TimelineLine }        from '@/components/charts/TimelineLine';
import { AlertBanner }         from '@/components/ui/AlertBanner';
import { KPICard }             from '@/components/ui/KPICard';
import { SessionSetup }        from '@/components/ui/SessionSetup';
import { LiveMetrics, FaceOverlay, AttentionState } from '@/lib/types';
import { CameraClient }        from '@/lib/cameraClient';
import Link from 'next/link';
import { ArrowLeft, Zap, Camera, CameraOff, Crosshair } from 'lucide-react';

const WS_BASE = process.env.NEXT_PUBLIC_WS_URL ?? 'ws://localhost:8000';

// ── Demo data simulator ──────────────────────────────────────────────────────
function makeDemoMetrics(tick: number): LiveMetrics {
  const base  = 68 + Math.sin(tick / 8) * 15 + (Math.random() - 0.5) * 8;
  const eng   = Math.max(20, Math.min(98, base));
  const total = 6;
  const engCt = Math.round(total * eng / 100);

  // Fake face overlays for demo
  const faces: FaceOverlay[] = Array.from({ length: total }, (_, i) => {
    const col   = i % 3;
    const row   = Math.floor(i / 3);
    const isEn  = i < engCt;
    const state: AttentionState = isEn
      ? (i % 4 === 3 ? 'desk_work' : 'on_task')
      : (i === total - 1 ? 'unknown' : 'off_task');
    return {
      bbox:          [0.08 + col * 0.3, 0.15 + row * 0.45, 0.22, 0.32],
      yaw:           isEn ? (Math.random() - 0.5) * 12 : (Math.random() - 0.5) * 70,
      pitch:         isEn ? (Math.random() - 0.5) * 8  : (Math.random() - 0.5) * 40,
      state,
      on_task_ratio: state === 'unknown' ? null : (isEn ? 0.6 + Math.random() * 0.35 : 0.1 + Math.random() * 0.35),
      measured:      state !== 'unknown',
      has_gaze:      row === 0,
    };
  });

  const stateCounts = faces.reduce<Record<AttentionState, number>>(
    (acc, f) => ({ ...acc, [f.state]: acc[f.state] + 1 }),
    { on_task: 0, desk_work: 0, off_task: 0, unknown: 0 },
  );
  const tracked = faces.filter((f) => f.measured).length;

  return {
    session_id: 'demo',
    on_task_ratio: parseFloat((eng / 100).toFixed(4)),
    class_engagement: parseFloat(eng.toFixed(1)),
    student_count: total,
    tracked_count: tracked,
    detected_count: total,
    expected_count: null,
    engaged_count: engCt,
    below_floor_count: tracked - engCt,
    state_counts: stateCounts,
    is_calibrating: false,
    gaze_model_loaded: true,
    faces,
    timestamp: Date.now(),
  };
}

export default function TeacherDashboard() {
  const { metrics, history, alerts, isConnected, sessionId } = useEngagementStore();
  const { startSession, endSession, loading }                 = useSessionControls();

  const [showSetup, setShowSetup]       = useState(!sessionId);
  const [demoMode, setDemoMode]         = useState(false);
  const [demoMetrics, setDemoMetrics]   = useState<LiveMetrics | null>(null);
  const [demoHistory, setDemoHistory]   = useState<LiveMetrics[]>([]);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError]   = useState<string | null>(null);
  const [videoEl, setVideoEl]           = useState<HTMLVideoElement | null>(null);

  const tickRef      = useRef(0);
  const cameraRef    = useRef<CameraClient | null>(null);
  const canvasRef    = useRef<HTMLCanvasElement>(null);
  const videoContRef = useRef<HTMLDivElement>(null);

  // Demo Mode replays recorded footage with the pipeline output it actually
  // produced; the simulator below is only the fallback for when the reel in
  // public/demo is missing.
  const reel = useDemoReel(demoMode ? videoEl : null);
  const usingReel = demoMode && !reel.unavailable;

  const liveMetrics = demoMode ? (usingReel ? reel.metrics : demoMetrics) : metrics;
  const liveHistory = demoMode ? (usingReel ? reel.history : demoHistory) : history;
  const connected   = demoMode ? true : isConnected;
  const currentFaces = (liveMetrics?.faces ?? []) as FaceOverlay[];

  const attachDemoVideo = useCallback((el: HTMLVideoElement | null) => {
    setVideoEl(el);
  }, []);

  useEngagementSocket(sessionId);

  // Wire the gaze overlay canvas
  useGazeOverlay(canvasRef, videoEl, currentFaces);

  // ── Demo simulator (fallback only — see useDemoReel) ────────────────────
  useEffect(() => {
    if (!demoMode || !reel.unavailable) return;
    const id = setInterval(() => {
      tickRef.current += 1;
      const m = makeDemoMetrics(tickRef.current);
      setDemoMetrics(m);
      setDemoHistory(prev => [...prev, m].slice(-40));
    }, 1500);
    return () => clearInterval(id);
  }, [demoMode, reel.unavailable]);

  // ── Camera start ────────────────────────────────────────────────────────
  const startCamera = useCallback(async (sid: string) => {
    setCameraError(null);
    try {
      const client = new CameraClient(sid, WS_BASE);
      cameraRef.current = client;
      await client.start();
      const videoEl        = client.getVideoElement();
      videoEl.style.cssText = 'width:100%;height:100%;object-fit:cover;border-radius:12px;';
      setVideoEl(videoEl);
      if (videoContRef.current) {
        videoContRef.current.innerHTML = '';
        videoContRef.current.appendChild(videoEl);
      }
      setCameraActive(true);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setCameraError(msg.includes('Permission') ? 'Camera permission denied.' : `Camera error: ${msg}`);
    }
  }, []);

  const stopCamera = useCallback(() => {
    cameraRef.current?.stop();
    cameraRef.current = null;
    setCameraActive(false);
    setVideoEl(null);
    if (videoContRef.current) videoContRef.current.innerHTML = '';
  }, []);

  const calibrate = useCallback(() => cameraRef.current?.calibrate(), []);

  // ── Session handlers ────────────────────────────────────────────────────
  const handleStart = async (classroomId: string, teacher: string, subject: string) => {
    if (classroomId.startsWith('demo-')) { setDemoMode(true); setShowSetup(false); return; }
    const id = await startSession(classroomId, teacher, subject);
    if (id) { setShowSetup(false); await startCamera(id as string); }
  };

  const handleEnd = async () => {
    stopCamera();
    if (demoMode) {
      setDemoMode(false); setDemoMetrics(null); setDemoHistory([]);
      tickRef.current = 0; setShowSetup(true); return;
    }
    if (sessionId) { await endSession(sessionId); setShowSetup(true); }
  };

  if (showSetup) {
    return <SessionSetup onStart={handleStart} onDemo={() => { setDemoMode(true); setShowSetup(false); }} loading={loading} />;
  }

  return (
    <main className="min-h-screen bg-gray-950 text-white">
      {/* ── Header ── */}
      <header className="border-b border-gray-800 px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-4">
          <Link href="/" className="text-gray-400 hover:text-white transition-colors">
            <ArrowLeft className="w-5 h-5" />
          </Link>
          <h1 className="text-lg font-bold">ReLi — Teacher Dashboard</h1>
          <div className="flex items-center gap-1.5">
            <span className={`w-2 h-2 rounded-full ${connected ? 'bg-green-400 animate-pulse' : 'bg-red-500'}`} />
            <span className="text-xs text-gray-400">
              {demoMode
                ? (usingReel ? 'Demo · recorded lesson' : 'Demo (simulated)')
                : connected ? 'Live' : 'Reconnecting…'}
            </span>
          </div>
        </div>
        <div className="flex items-center gap-3">
          {demoMode && (
            <span className="flex items-center gap-1.5 text-indigo-400 text-xs bg-indigo-500/10 border border-indigo-500/20 px-3 py-1 rounded-full">
              <Zap className="w-3 h-3" /> Demo Mode
            </span>
          )}
          {!demoMode && (
            <span className={`flex items-center gap-1.5 text-xs px-3 py-1 rounded-full border ${cameraActive ? 'text-green-400 bg-green-500/10 border-green-500/20' : 'text-gray-500 bg-gray-800 border-gray-700'}`}>
              {cameraActive ? <Camera className="w-3 h-3" /> : <CameraOff className="w-3 h-3" />}
              {cameraActive ? 'Camera + AI active' : 'No camera'}
            </span>
          )}
          {!demoMode && (
            <button
              onClick={calibrate}
              disabled={!cameraActive}
              className="flex items-center gap-1.5 px-4 py-1.5 bg-indigo-500/10 hover:bg-indigo-500/20 disabled:opacity-40 disabled:hover:bg-indigo-500/10 text-indigo-300 border border-indigo-500/20 rounded-lg text-sm font-medium transition-colors"
            >
              <Crosshair className="w-3.5 h-3.5" />
              Calibrate
            </button>
          )}
          <button onClick={handleEnd} className="px-4 py-1.5 bg-red-500/10 hover:bg-red-500/20 text-red-400 border border-red-500/20 rounded-lg text-sm font-medium transition-colors">
            End Session
          </button>
        </div>
      </header>

      <div className="p-6 space-y-5">
        {alerts[0] && <AlertBanner alert={alerts[0]} />}

        {cameraError && (
          <div className="flex items-center gap-3 bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-3 text-red-400 text-sm">
            <CameraOff className="w-4 h-4 shrink-0" />
            {cameraError}
          </div>
        )}

        {liveMetrics?.is_calibrating && (
          <div className="flex items-center gap-3 bg-indigo-500/10 border border-indigo-500/20 rounded-xl px-4 py-3 text-indigo-300 text-sm">
            <Crosshair className="w-4 h-4 shrink-0 animate-pulse" />
            Calibrating — ask everyone to look at the board until this clears.
          </div>
        )}

        {liveMetrics && !liveMetrics.gaze_model_loaded && (
          <div className="flex items-center gap-3 bg-yellow-500/10 border border-yellow-500/20 rounded-xl px-4 py-3 text-yellow-300 text-sm">
            Eye-gaze model not loaded — running on head pose alone.
          </div>
        )}

        {/* ── Main grid: camera (with overlay) + KPIs ── */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">

          {/* Camera Preview with canvas overlay */}
          {/* 16:9 is load-bearing: the overlay canvas is stretched to this box,
              so the box must match the source frame's aspect or the boxes drift
              off the faces. */}
          <div className="bg-gray-900 border border-gray-800 rounded-2xl overflow-hidden relative aspect-video" style={{ minHeight: 240 }}>
            <div className="absolute top-3 left-3 z-20 flex items-center gap-1.5 bg-gray-950/70 backdrop-blur px-2.5 py-1 rounded-lg">
              <span className={`w-1.5 h-1.5 rounded-full ${cameraActive || demoMode ? 'bg-green-400 animate-pulse' : 'bg-gray-600'}`} />
              <span className="text-xs text-gray-300">
                {usingReel
                  ? `${reel.segment ?? 'Recorded lesson'}${reel.segmentNote ? ` · ${reel.segmentNote}` : ''}`
                  : demoMode ? 'Demo · AI Overlay'
                  : cameraActive ? 'Live · Gaze Tracking' : 'No Camera'}
              </span>
            </div>

            {/* Real camera video injected here */}
            <div ref={videoContRef} className="absolute inset-0" />

            {/* Canvas overlay for gaze arrows, face boxes, emotion labels */}
            <canvas
              ref={canvasRef}
              className="absolute inset-0 w-full h-full pointer-events-none z-10"
              style={{ borderRadius: 12 }}
            />

            {/* Demo reel: real classroom footage, overlay drawn by the canvas above */}
            {usingReel && (
              <video
                ref={attachDemoVideo}
                src="/demo/reel.mp4"
                autoPlay
                loop
                muted
                playsInline
                /* No object-fit class: the default `fill` maps the frame onto
                   the box exactly as the canvas above is mapped, which is what
                   keeps the two in register. */
                className="absolute inset-0 w-full h-full"
                style={{ borderRadius: 12 }}
              />
            )}

            {/* Fallback when public/demo is missing — canvas draws over this */}
            {demoMode && reel.unavailable && (
              <div className="absolute inset-0 bg-gray-900 flex items-center justify-center">
                <div className="grid grid-cols-3 gap-4 p-4">
                  {Array.from({ length: 6 }, (_, i) => (
                    <div key={i} className="w-16 h-20 rounded-lg bg-gray-800 border border-gray-700 flex flex-col items-center justify-center gap-1">
                      <div className="w-8 h-8 rounded-full bg-indigo-500/30 border border-indigo-500/40" />
                      <div className="w-10 h-3 rounded bg-gray-700" />
                    </div>
                  ))}
                </div>
              </div>
            )}

            {!demoMode && !cameraActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2">
                <Camera className="w-8 h-8 text-gray-700" />
                <p className="text-xs text-gray-600">Starting camera…</p>
              </div>
            )}

            {/* Gaze legend */}
            {(cameraActive || demoMode) && currentFaces.length > 0 && (
              <div className="absolute bottom-3 right-3 z-20 flex flex-col gap-1">
                {([
                  ['bg-green-400', 'On task'],
                  ['bg-blue-400',  'Desk work'],
                  ['bg-red-400',   'Off task'],
                  ['bg-gray-400',  'Unknown (not scored)'],
                ] as const).map(([dot, label]) => (
                  <div key={label} className="flex items-center gap-1.5 bg-gray-950/70 backdrop-blur px-2 py-1 rounded-md">
                    <span className={`w-2 h-2 rounded-full ${dot}`} />
                    <span className="text-[10px] text-gray-300">{label}</span>
                  </div>
                ))}
                <div className="flex items-center gap-1.5 bg-gray-950/70 backdrop-blur px-2 py-1 rounded-md">
                  <span className="text-[10px] text-gray-300">→ Arrow = deviation from reference</span>
                </div>
              </div>
            )}
          </div>

          {/* KPI Cards */}
          <div className="lg:col-span-2 grid grid-cols-2 gap-4 content-start">
            <KPICard label="Students Detected"  value={liveMetrics?.detected_count ?? '—'} />
            <KPICard label="Engaged Students"   value={liveMetrics ? `${liveMetrics.engaged_count}/${liveMetrics.tracked_count}` : '—'} accent="green" />
            {/* detected_count, not student_count: the latter counts tracks the
                tracker is still holding through a detector miss, so it can read
                above the number of people actually on screen. */}
            <KPICard label="Tracked / Detected" value={liveMetrics ? `${liveMetrics.tracked_count}/${liveMetrics.detected_count}` : '—'} accent="yellow" />
            <KPICard label="Class Engagement"   value={liveMetrics ? `${liveMetrics.class_engagement.toFixed(0)}%` : '—'} accent="indigo" />
          </div>
        </div>

        {/* ── Charts ── */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          <div className="bg-gray-900 rounded-2xl border border-gray-800 p-6">
            <h2 className="text-sm font-semibold text-gray-400 uppercase tracking-wider mb-4">Class Engagement</h2>
            <EngagementGauge value={liveMetrics?.class_engagement ?? 0} />
          </div>
          <div className="bg-gray-900 rounded-2xl border border-gray-800 p-6">
            <h2 className="text-sm font-semibold text-gray-400 uppercase tracking-wider mb-4">Attention Breakdown</h2>
            <AttentionBreakdown counts={liveMetrics?.state_counts} />
          </div>
          <div className="bg-gray-900 rounded-2xl border border-gray-800 p-6">
            <h2 className="text-sm font-semibold text-gray-400 uppercase tracking-wider mb-4">Engagement Timeline</h2>
            <TimelineLine data={liveHistory} />
          </div>
        </div>

        <p className="text-xs text-gray-600 text-center">
          {demoMode
            ? usingReel
              ? `Demo · recorded footage (${reel.sourceClip ?? '—'}) replayed with the pipeline output it produced — head pose only at this face size`
              : 'Session: demo (simulated · gaze overlay active)'
            : `Session ID: ${sessionId}`}
        </p>
      </div>
    </main>
  );
}
