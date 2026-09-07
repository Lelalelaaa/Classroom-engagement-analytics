'use client';
import { useState, useEffect, useRef, useCallback } from 'react';
import Link from 'next/link';
import { ArrowLeft, Camera } from 'lucide-react';
import { useEngagementSocket } from '@/hooks/useEngagementSocket';
import { useSessionControls }  from '@/hooks/useSessionControls';
import { useEngagementStore }  from '@/store/engagementStore';
import { useGazeOverlay }      from '@/hooks/useGazeOverlay';
import { AttentionBreakdown }  from '@/components/charts/AttentionBreakdown';
import { TimelineLine }        from '@/components/charts/TimelineLine';
import { KPICard }             from '@/components/ui/KPICard';
import { SessionSetup }        from '@/components/ui/SessionSetup';
import { CalibrationStep }     from '@/components/ui/CalibrationStep';
import { StatusLine }          from '@/components/ui/StatusLine';
import { Headline }            from '@/components/ui/Headline';
import { Sparkline }           from '@/components/ui/Sparkline';
import { StateCount }          from '@/components/ui/StateCount';
import { DetailsPanel }        from '@/components/ui/DetailsPanel';
import { OverflowMenu }        from '@/components/ui/OverflowMenu';
import { refreshThemeTokens }  from '@/lib/theme';
import { LiveMetrics, FaceOverlay, AttentionState } from '@/lib/types';
import { CameraClient }        from '@/lib/cameraClient';

const WS_BASE = process.env.NEXT_PUBLIC_WS_URL ?? 'ws://localhost:8000';

// ── Demo data simulator ──────────────────────────────────────────────────────
function makeDemoMetrics(tick: number): LiveMetrics {
  const base  = 68 + Math.sin(tick / 8) * 15 + (Math.random() - 0.5) * 8;
  const eng   = Math.max(20, Math.min(98, base));
  const total = 6;
  const engCt = Math.round(total * eng / 100);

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

const STATE_TILE: Record<AttentionState, string> = {
  on_task:   'bg-focused-wash border-focused',
  desk_work: 'bg-working-wash border-working',
  off_task:  'bg-away-wash border-away',
  unknown:   'bg-panel border-rule',
};

type Phase = 'setup' | 'calibrate' | 'live';

export default function TeacherDashboard() {
  const { metrics, history, alerts, isConnected, sessionId } = useEngagementStore();
  const { startSession, endSession, loading }                 = useSessionControls();

  const [phase, setPhase]               = useState<Phase>(sessionId ? 'live' : 'setup');
  const [sessionLabel, setSessionLabel] = useState('Class');
  const [demoMode, setDemoMode]         = useState(false);
  const [demoMetrics, setDemoMetrics]   = useState<LiveMetrics | null>(null);
  const [demoHistory, setDemoHistory]   = useState<LiveMetrics[]>([]);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError]   = useState<string | null>(null);
  const [videoEl, setVideoEl]           = useState<HTMLVideoElement | null>(null);
  const [projector, setProjector]       = useState(false);
  const [showInfo, setShowInfo]         = useState(false);

  const tickRef      = useRef(0);
  const cameraRef    = useRef<CameraClient | null>(null);
  const canvasRef    = useRef<HTMLCanvasElement>(null);
  const videoContRef = useRef<HTMLDivElement>(null);

  const liveMetrics  = demoMode ? demoMetrics : metrics;
  const liveHistory  = demoMode ? demoHistory : history;
  const connected    = demoMode ? true : isConnected;
  const currentFaces = (liveMetrics?.faces ?? []) as FaceOverlay[];
  const counts       = liveMetrics?.state_counts;
  const reconnecting = !demoMode && sessionId != null && !connected;

  useEngagementSocket(sessionId);
  useGazeOverlay(canvasRef, videoEl, currentFaces);

  // The <video> is appended imperatively; re-attach it whenever the live view
  // (re)mounts — e.g. after the full-screen calibration step.
  useEffect(() => {
    const container = videoContRef.current;
    if (container && videoEl && !container.contains(videoEl)) {
      container.innerHTML = '';
      container.appendChild(videoEl);
    }
  }, [videoEl, phase]);

  useEffect(() => {
    if (!demoMode) return;
    const id = setInterval(() => {
      tickRef.current += 1;
      const m = makeDemoMetrics(tickRef.current);
      setDemoMetrics(m);
      setDemoHistory((prev) => [...prev, m].slice(-40));
    }, 1500);
    return () => clearInterval(id);
  }, [demoMode]);

  const startCamera = useCallback(async (sid: string) => {
    setCameraError(null);
    try {
      const client = new CameraClient(sid, WS_BASE);
      cameraRef.current = client;
      await client.start();
      const el = client.getVideoElement();
      el.style.cssText = 'width:100%;height:100%;object-fit:cover;';
      setVideoEl(el);
      setCameraActive(true);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setCameraError(msg.includes('Permission') ? 'Camera permission was denied.' : `Camera error: ${msg}`);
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

  const toggleProjector = useCallback(() => {
    setProjector((on) => {
      const next = !on;
      document.documentElement.dataset.theme = next ? 'dark' : 'light';
      refreshThemeTokens();
      return next;
    });
  }, []);

  const toggleDemo = useCallback(() => {
    if (demoMode) {
      setDemoMode(false);
      setDemoMetrics(null);
      setDemoHistory([]);
      tickRef.current = 0;
    } else {
      stopCamera();
      setDemoMode(true);
    }
  }, [demoMode, stopCamera]);

  const handleStart = async (classroomId: string, teacher: string, subject: string, classroomName: string) => {
    setSessionLabel(subject ? `${classroomName} · ${subject}` : classroomName);
    if (classroomId.startsWith('demo-')) {
      setDemoMode(true);
      setPhase('calibrate');
      return;
    }
    const id = await startSession(classroomId, teacher, subject);
    if (id) {
      await startCamera(id as string);
      setPhase('calibrate');
    }
  };

  const handleEnd = async () => {
    stopCamera();
    if (demoMode) {
      setDemoMode(false);
      setDemoMetrics(null);
      setDemoHistory([]);
      tickRef.current = 0;
      setPhase('setup');
      return;
    }
    if (sessionId) await endSession(sessionId);
    setPhase('setup');
  };

  if (phase === 'setup') {
    return (
      <SessionSetup
        onStart={handleStart}
        onDemo={() => { setSessionLabel('Demo class'); setDemoMode(true); setPhase('calibrate'); }}
        loading={loading}
      />
    );
  }

  if (phase === 'calibrate') {
    return (
      <CalibrationStep
        onCalibrate={calibrate}
        onDone={() => setPhase('live')}
        onSkip={() => setPhase('live')}
        isCalibrating={!!liveMetrics?.is_calibrating}
        studentCount={liveMetrics?.detected_count ?? 0}
      />
    );
  }

  return (
    <main className="min-h-screen bg-ground text-ink">
      <header className="border-b border-rule bg-surface px-4 sm:px-6 py-3 flex items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <Link href="/" className="text-ink-faint hover:text-ink transition-colors shrink-0">
            <ArrowLeft className="w-5 h-5" />
          </Link>
          <h1 className="font-medium truncate">{sessionLabel}</h1>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <span className="flex items-center gap-1.5 text-xs text-ink-soft">
            <span className={`w-2 h-2 rounded-full ${connected ? 'bg-accent animate-pulse-dot' : 'bg-ink-faint'}`} />
            {demoMode ? 'Demo' : connected ? 'Live' : 'Reconnecting…'}
          </span>
          <button
            onClick={handleEnd}
            className="px-3 py-1.5 rounded text-sm font-medium text-away hover:bg-away-wash transition-colors"
          >
            End class
          </button>
          <OverflowMenu
            items={[
              { label: 'Recalibrate', onClick: () => setPhase('calibrate') },
              { label: projector ? 'Day mode' : 'Projector mode', onClick: toggleProjector },
              { label: 'Session info', onClick: () => setShowInfo(true) },
              { label: demoMode ? 'Use live data' : 'Use demo data', onClick: toggleDemo },
            ]}
          />
        </div>
      </header>

      <div className="mx-auto max-w-5xl px-4 sm:px-6 py-6 space-y-6">
        <StatusLine
          cameraError={cameraError}
          reconnecting={reconnecting}
          calibrating={!!liveMetrics?.is_calibrating}
          gazeModelLoaded={liveMetrics?.gaze_model_loaded ?? true}
          alert={alerts[0] ? { message: alerts[0].message } : null}
        />

        <div className="grid gap-6 lg:grid-cols-[minmax(0,1.4fr)_minmax(17rem,1fr)]">
          <div className="relative rounded bg-surface border border-rule overflow-hidden" style={{ minHeight: 260 }}>
            <div ref={videoContRef} className="absolute inset-0" />
            <canvas ref={canvasRef} aria-hidden="true" className="absolute inset-0 w-full h-full pointer-events-none" />

            {demoMode && (
              <div className="absolute inset-0 flex items-center justify-center">
                <div className="grid grid-cols-3 gap-4 p-4">
                  {currentFaces.map((f, i) => (
                    <div key={i} className={`w-16 h-20 rounded border flex items-center justify-center ${STATE_TILE[f.state]}`}>
                      <div className="w-7 h-7 rounded-full bg-surface" />
                    </div>
                  ))}
                </div>
              </div>
            )}

            {!demoMode && !cameraActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2">
                <Camera className="w-8 h-8 text-ink-faint" />
                <p className="text-xs text-ink-faint">Starting camera…</p>
              </div>
            )}
          </div>

          <div className="flex flex-col gap-5">
            <div>
              <Headline
                engagement={liveMetrics?.class_engagement ?? null}
                isCalibrating={!!liveMetrics?.is_calibrating}
                hasData={!!liveMetrics?.tracked_count}
                cameraOff={!demoMode && !cameraActive}
                reconnecting={reconnecting}
              />
              <div className="mt-3">
                <Sparkline values={liveHistory.map((h) => h.class_engagement)} />
              </div>
              <p className="mt-1 font-mono text-xs text-ink-faint">past 20 min</p>
            </div>

            <div className="space-y-2">
              <StateCount state="on_task"   count={counts?.on_task   ?? 0} />
              <StateCount state="desk_work" count={counts?.desk_work ?? 0} />
              <StateCount state="off_task"  count={counts?.off_task  ?? 0} />
              <div className="border-t border-rule pt-2">
                <StateCount state="unknown" count={counts?.unknown ?? 0} muted />
                {liveMetrics?.expected_count != null && liveMetrics.detected_count < liveMetrics.expected_count && (
                  <p className="mt-1 font-mono text-xs text-ink-faint">
                    seeing {liveMetrics.detected_count} of {liveMetrics.expected_count} seats
                  </p>
                )}
              </div>
            </div>
          </div>
        </div>

        <DetailsPanel>
          <div className="grid gap-6 lg:grid-cols-3">
            <div className="bg-surface rounded border border-rule p-6">
              <h2 className="font-mono text-xs text-ink-faint uppercase tracking-wider mb-4">Where the class is looking</h2>
              <AttentionBreakdown counts={counts} />
            </div>
            <div className="bg-surface rounded border border-rule p-6">
              <h2 className="font-mono text-xs text-ink-faint uppercase tracking-wider mb-4">Focus over time</h2>
              <TimelineLine data={liveHistory} />
            </div>
            <div className="grid grid-cols-2 gap-3 content-start">
              <KPICard label="Students seen"     value={liveMetrics?.detected_count ?? '—'} />
              <KPICard label="Focused"           value={liveMetrics ? `${liveMetrics.engaged_count}/${liveMetrics.tracked_count}` : '—'} accent="focused" />
              <KPICard label="Students measured" value={liveMetrics ? `${liveMetrics.tracked_count}/${liveMetrics.student_count}` : '—'} accent="working" />
              <KPICard label="Class engagement"  value={liveMetrics ? `${liveMetrics.class_engagement.toFixed(0)}%` : '—'} accent="focused" />
            </div>
          </div>
        </DetailsPanel>
      </div>

      {showInfo && (
        <div
          className="fixed inset-0 z-40 flex items-center justify-center bg-black/40 px-6"
          onClick={() => setShowInfo(false)}
        >
          <div className="bg-surface border border-rule rounded p-6 max-w-sm w-full shadow-card" onClick={(e) => e.stopPropagation()}>
            <h2 className="font-display font-semibold text-lg text-ink mb-4">Session info</h2>
            <dl className="space-y-2 text-sm">
              <div className="flex justify-between gap-4">
                <dt className="text-ink-faint">Room</dt>
                <dd className="text-ink text-right">{sessionLabel}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-ink-faint">Session ID</dt>
                <dd className="font-mono text-xs text-ink-soft text-right break-all">{demoMode ? 'demo' : sessionId}</dd>
              </div>
            </dl>
            <button
              onClick={() => setShowInfo(false)}
              className="mt-5 w-full py-2 rounded bg-panel hover:bg-rule text-ink-soft text-sm transition-colors"
            >
              Close
            </button>
          </div>
        </div>
      )}
    </main>
  );
}
