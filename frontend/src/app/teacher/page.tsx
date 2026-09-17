'use client';
import { useState, useEffect, useRef, useCallback } from 'react';
import { clsx } from 'clsx';
import { AlertCircle, Crosshair, RotateCw, Check } from 'lucide-react';
import { useEngagementSocket } from '@/hooks/useEngagementSocket';
import { useSessionControls }  from '@/hooks/useSessionControls';
import { useEngagementStore }  from '@/store/engagementStore';
import { EngagementGauge }     from '@/components/charts/EngagementGauge';
import { TimelineLine }        from '@/components/charts/TimelineLine';
import { AlertBanner }         from '@/components/ui/AlertBanner';
import { KPICard }             from '@/components/ui/KPICard';
import { AppShell, CameraStatus } from '@/components/ui/AppShell';
import { SessionSetup, Stepper, splitRoom } from '@/components/ui/SessionSetup';
import { LiveView, LiveLegend } from '@/components/live/LiveView';
import { RoomZones }           from '@/components/live/RoomZones';
import { LiveMetrics, FaceOverlay, AttentionState, Alert, Classroom } from '@/lib/types';
import { ANALYSIS_FPS, FLOOR } from '@/lib/theme';
import { CameraClient }        from '@/lib/cameraClient';

const WS_BASE = process.env.NEXT_PUBLIC_WS_URL ?? 'ws://localhost:8000';
const CALIBRATION_SECONDS = 5;   // backend CALIBRATION_SECONDS

// ── Demo data simulator ──────────────────────────────────────────────────────
// Three rows in perspective: back row small and high in frame, front row large and low.
const DEMO_SEATS: [number, number, number, number][] = [
  ...[0, 1, 2, 3, 4, 5].map((i) => [0.2 + i * 0.11, 0.26, 0.05, 0.08] as [number, number, number, number]),
  ...[0, 1, 2, 3, 4].map((i) => [0.17 + i * 0.14, 0.42, 0.065, 0.1] as [number, number, number, number]),
  ...[0, 1, 2, 3].map((i) => [0.14 + i * 0.2, 0.6, 0.08, 0.15] as [number, number, number, number]),
];

function makeDemoMetrics(tick: number): LiveMetrics {
  const eng   = Math.max(20, Math.min(96, 62 + Math.sin(tick / 10) * 22 + (Math.random() - 0.5) * 6));
  const total = DEMO_SEATS.length;
  const engCt = Math.round(total * eng / 100);

  const faces: FaceOverlay[] = DEMO_SEATS.map((bbox, i) => {
    // 7 is coprime with 15 seats, so the engaged set spreads across the room
    // and shuffles as the tick advances instead of landing on the same seats.
    const isEn = (i * 7 + Math.floor(tick / 6)) % total < engCt;
    const state: AttentionState = i === 1 ? 'unknown' : isEn ? (i % 5 === 2 ? 'desk_work' : 'on_task') : 'off_task';
    return {
      bbox,
      yaw:           isEn ? (Math.random() - 0.5) * 12 : (Math.random() > 0.5 ? 1 : -1) * (35 + Math.random() * 30),
      pitch:         isEn ? (Math.random() - 0.5) * 8  : (Math.random() - 0.5) * 30,
      state,
      on_task_ratio: state === 'unknown' ? null : isEn ? 0.6 + Math.random() * 0.35 : 0.15 + Math.random() * 0.3,
      measured:      state !== 'unknown',
      has_gaze:      bbox[2] > 0.05,
    };
  });

  const stateCounts = faces.reduce<Record<AttentionState, number>>(
    (acc, f) => ({ ...acc, [f.state]: acc[f.state] + 1 }),
    { on_task: 0, desk_work: 0, off_task: 0, unknown: 0 },
  );
  const tracked = faces.filter((f) => f.measured).length;
  const engaged = stateCounts.on_task + stateCounts.desk_work;

  return {
    session_id: 'demo',
    on_task_ratio: eng / 100,
    class_engagement: eng,
    student_count: total,
    tracked_count: tracked,
    detected_count: total,
    expected_count: null,
    engaged_count: engaged,
    below_floor_count: tracked - engaged,
    state_counts: stateCounts,
    is_calibrating: false,
    gaze_model_loaded: true,
    faces,
    timestamp: Date.now(),
  };
}

type Stage = 'setup' | 'calibrate' | 'live';
interface SessionInfo { room: string; subject: string; teacher: string; startedAt: number }

export default function TeacherDashboard() {
  const { metrics, history, alerts, isConnected, sessionId } = useEngagementStore();
  const { startSession, endSession, loading, error }          = useSessionControls();

  const [stage, setStage]               = useState<Stage>(sessionId ? 'live' : 'setup');
  const [info, setInfo]                 = useState<SessionInfo | null>(null);
  const [demoMode, setDemoMode]         = useState(false);
  const [demoMetrics, setDemoMetrics]   = useState<LiveMetrics | null>(null);
  const [demoHistory, setDemoHistory]   = useState<LiveMetrics[]>([]);
  const [demoAlert, setDemoAlert]       = useState<Alert | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError]   = useState<string | null>(null);
  const [videoEl, setVideoEl]           = useState<HTMLVideoElement | null>(null);
  const [snoozeUntil, setSnoozeUntil]   = useState(0);
  const [dismissed, setDismissed]       = useState<Alert | null>(null);

  const tickRef   = useRef(0);
  const cameraRef = useRef<CameraClient | null>(null);

  const liveMetrics = demoMode ? demoMetrics : metrics;
  const liveHistory = demoMode ? demoHistory : history;
  const paused      = !demoMode && !!cameraError;
  const faces       = paused ? [] : (liveMetrics?.faces ?? []);

  useEngagementSocket(demoMode ? null : sessionId);

  const startDemo = useCallback((room = 'Room 202 — Mathematics', subject = '', teacher = '') => {
    const [r, s] = splitRoom(room);
    setInfo({ room: s ? `${r} · ${s}` : r, subject: subject || 'Demo lesson', teacher, startedAt: Date.now() });
    setDemoMode(true);
    setStage('live');
  }, []);

  // /teacher?demo=1 (the landing page's "Try the demo")
  useEffect(() => {
    if (new URLSearchParams(window.location.search).has('demo')) startDemo();
  }, [startDemo]);

  // ── Demo simulator ──────────────────────────────────────────────────────
  useEffect(() => {
    if (!demoMode) return;
    const id = setInterval(() => {
      tickRef.current += 1;
      const m = makeDemoMetrics(tickRef.current);
      setDemoMetrics((prev) => {
        if (prev && prev.class_engagement >= FLOOR && m.class_engagement < FLOOR) {
          setDemoAlert({
            type: 'low_engagement', session_id: 'demo', score: m.class_engagement,
            message: 'The back row has been below the floor. Try a question to the back, or switch to pair work.',
          });
        }
        return m;
      });
      setDemoHistory((prev) => [...prev, m].slice(-80));
    }, 1500);
    return () => clearInterval(id);
  }, [demoMode]);

  // ── Camera ──────────────────────────────────────────────────────────────
  const stopCamera = useCallback(() => {
    cameraRef.current?.stop();
    cameraRef.current = null;
    setCameraActive(false);
    setVideoEl(null);
  }, []);

  const startCamera = useCallback(async (sid: string) => {
    stopCamera();
    setCameraError(null);
    try {
      // Pipeline failures (missing weights, unauthorized, a dropped socket)
      // surface here instead of leaving a live-looking preview.
      const client = new CameraClient(sid, WS_BASE, (message) => {
        setCameraError(message);
        setCameraActive(false);
      });
      cameraRef.current = client;
      await client.start();
      setVideoEl(client.getVideoElement());
      setCameraActive(true);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setCameraError(msg.includes('Permission') ? 'Camera permission denied.' : `Camera error: ${msg}`);
    }
  }, [stopCamera]);

  useEffect(() => stopCamera, [stopCamera]);

  // ── Session ─────────────────────────────────────────────────────────────
  const handleStart = async (classroom: Classroom, teacher: string, subject: string) => {
    if (classroom.id.startsWith('demo-')) { startDemo(classroom.name, subject, teacher); return; }
    const id = await startSession(classroom.id, teacher, subject);
    if (!id) return;
    const [r, s] = splitRoom(classroom.name);
    setInfo({ room: s ? `${r} · ${s}` : r, subject, teacher, startedAt: Date.now() });
    setStage('calibrate');
    await startCamera(id);
  };

  const handleEnd = async () => {
    stopCamera();
    setCameraError(null);
    setDismissed(null);
    if (demoMode) {
      setDemoMode(false); setDemoMetrics(null); setDemoHistory([]); setDemoAlert(null);
      tickRef.current = 0;
    } else if (sessionId) {
      await endSession(sessionId);
    }
    setStage('setup');
  };

  if (stage === 'setup') {
    return <SessionSetup onStart={handleStart} onDemo={() => startDemo()} loading={loading} error={error} />;
  }

  const camera: CameraStatus = demoMode || cameraActive ? 'connected' : cameraError ? 'no-signal' : 'off';
  const shell = {
    camera,
    gaze:    liveMetrics ? liveMetrics.gaze_model_loaded : null,
    live:    demoMode || cameraActive,
    teacher: info?.teacher || undefined,
  };

  if (stage === 'calibrate') {
    return (
      <Calibration
        shell={shell}
        info={info}
        video={videoEl}
        metrics={liveMetrics}
        cameraError={cameraError}
        onCalibrate={() => cameraRef.current?.calibrate()}
        onDone={() => setStage('live')}
      />
    );
  }

  // ── Live ────────────────────────────────────────────────────────────────
  const alert = demoMode ? demoAlert : alerts[0];
  const showAlert = !paused && alert && alert !== dismissed && Date.now() > snoozeUntil;
  const m = paused ? null : liveMetrics;
  // With nobody tracked there is no score to show — 0% would read as "everyone off task".
  const scored = m && m.tracked_count > 0 ? m : null;
  const low = scored ? scored.class_engagement < FLOOR : false;
  const minutes = info ? Math.floor((Date.now() - info.startedAt) / 60000) : 0;
  const span = liveHistory.length > 1
    ? ((liveHistory[liveHistory.length - 1].timestamp ?? 0) - (liveHistory[0].timestamp ?? 0)) / 60000
    : 0;

  return (
    <AppShell
      {...shell}
      title={info?.room ?? 'Live session'}
      subtitle={info && [info.subject, `started ${new Date(info.startedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`, `${minutes} min`].filter(Boolean).join(' · ')}
      actions={
        <>
          <StatusPill demo={demoMode} paused={paused} connected={isConnected || cameraActive} />
          {!demoMode && (
            <button onClick={() => setStage('calibrate')} disabled={!cameraActive} className="btn-ghost">
              <Crosshair className="h-4 w-4" /> Recalibrate
            </button>
          )}
          <button onClick={handleEnd} className="btn-danger">End session</button>
        </>
      }
    >
      <div className="space-y-4">
        {showAlert && (
          <AlertBanner
            alert={alert}
            onSnooze={() => setSnoozeUntil(Date.now() + 5 * 60_000)}
            onDismiss={() => setDismissed(alert)}
          />
        )}

        {liveMetrics && !liveMetrics.gaze_model_loaded && (
          <p className="rounded-[14px] border border-offtask/25 bg-offtask/[0.07] px-4 py-3 text-[13.5px] text-offtask">
            Eye-gaze model not loaded — running on head pose alone.
          </p>
        )}

        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
          <section className="card p-[18px]">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="card-title">Live view</h2>
              <span className="card-meta">{demoMode ? 'Simulated camera' : videoEl ? `Camera · ${videoEl.videoWidth} × ${videoEl.videoHeight}` : 'Camera'}</span>
            </div>
            <LiveView
              video={demoMode ? null : videoEl}
              faces={faces}
              chips={
                <>
                  <span className="chip">
                    <span className={clsx('h-1.5 w-1.5 rounded-full', paused ? 'bg-offtask' : 'bg-ontask')} />
                    {paused ? 'No signal' : `${ANALYSIS_FPS} fps · ${liveMetrics?.detected_count ?? 0} faces`}
                  </span>
                  <span className="chip">In memory only</span>
                </>
              }
            >
              {paused && <CameraLost message={cameraError} onReconnect={() => sessionId && startCamera(sessionId)} />}
              {!demoMode && !videoEl && !cameraError && (
                <p className="absolute inset-0 grid place-items-center text-[13px] text-stone">Starting camera…</p>
              )}
            </LiveView>
            <div className="mt-3"><LiveLegend /></div>
          </section>

          <div className="flex flex-col gap-3.5">
            <section className="card px-5 pb-3.5 pt-[18px]">
              <div className="flex items-center justify-between">
                <h2 className="card-title">Class engagement</h2>
                <span className="card-meta">20 s rolling</span>
              </div>
              <EngagementGauge
                value={scored ? scored.class_engagement : null}
                size={240}
                caption={
                  paused ? 'Paused — waiting for camera'
                    : !m ? 'Waiting for data'
                    : !scored ? 'No students tracked yet'
                    : low ? 'Below the floor' : 'Engaged, steady'
                }
              />
            </section>
            <div className="grid grid-cols-2 gap-3.5">
              <KPICard label="Engaged"    value={m ? `${m.engaged_count} of ${m.tracked_count}` : '—'} ratio={m && m.tracked_count ? m.engaged_count / m.tracked_count : null} color={low ? '#e4876b' : '#8fc29f'} />
              <KPICard label="Below floor" value={m ? m.below_floor_count : '—'} ratio={m && m.tracked_count ? m.below_floor_count / m.tracked_count : null} color="#e3b26b" />
              {/* student_count is everyone the tracker knows; detected_count is only this frame's faces. */}
              <KPICard label="Tracked"    value={m ? `${m.tracked_count} of ${m.student_count}` : '—'} ratio={m && m.student_count ? m.tracked_count / m.student_count : null} />
              <KPICard label="Desk work"  value={m ? m.state_counts.desk_work : '—'} ratio={m && m.tracked_count ? m.state_counts.desk_work / m.tracked_count : null} color="#8db4de" />
            </div>
          </div>

          <section className="card p-[18px]">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="card-title">Engagement timeline</h2>
              {paused
                ? <span className="rounded-full border border-offtask/40 bg-offtask/10 px-2.5 py-0.5 text-[12px] text-offtask">No data since the camera dropped — gap shown, not filled</span>
                : <span className="card-meta">{span >= 1 ? `Last ${Math.round(span)} min` : 'Last minute'}</span>}
            </div>
            <TimelineLine data={liveHistory} />
          </section>

          <section className="card p-[18px]">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="card-title">Room zones</h2>
              <span className="card-meta">{paused ? 'Last known' : 'No individual tracking'}</span>
            </div>
            <RoomZones faces={liveMetrics?.faces ?? []} dimmed={paused} />
          </section>
        </div>

        {!demoMode && sessionId && <p className="text-center text-[12px] text-clay">Session {sessionId}</p>}
      </div>
    </AppShell>
  );
}

function StatusPill({ demo, paused, connected }: { demo: boolean; paused: boolean; connected: boolean }) {
  const [label, tone] = demo ? ['Demo', 'desk'] : paused ? ['Paused', 'offtask'] : connected ? ['Live', 'ontask'] : ['Connecting…', 'stone'];
  const cls = {
    desk:    'border-desk/35 bg-desk/10 text-desk',
    offtask: 'border-offtask/35 bg-offtask/10 text-offtask',
    ontask:  'border-ontask/35 bg-ontask/10 text-ontask',
    stone:   'border-cream/15 bg-cream/5 text-stone',
  }[tone];
  return (
    <span className={clsx('pill', cls)}>
      <span className={clsx('h-[7px] w-[7px] rounded-full bg-current opacity-85', !paused && 'animate-pulse-dot')} />
      {label}
    </span>
  );
}

function CameraLost({ message, onReconnect }: { message: string | null; onReconnect: () => void }) {
  return (
    <div className="absolute inset-0 grid place-items-center bg-ink-950/60 p-4 backdrop-blur-[2px]">
      <div role="alertdialog" aria-labelledby="camera-lost" className="w-full max-w-[440px] rounded-2xl border border-cream/[0.16] bg-ink-900/95 p-6 text-center">
        <span className="mx-auto grid h-10 w-10 place-items-center rounded-full bg-cream/[0.08]">
          <AlertCircle className="h-5 w-5 text-sand" strokeWidth={1.75} />
        </span>
        <h3 id="camera-lost" className="mt-3 font-serif text-[26px] text-cream">Camera disconnected</h3>
        <p className="mt-2 text-[13.5px] leading-relaxed text-sand">
          {message} Metrics are paused — nothing is scored as engaged or disengaged while the camera is off.
        </p>
        <button onClick={onReconnect} className="btn-primary mt-5">
          <RotateCw className="h-4 w-4" /> Reconnect camera
        </button>
      </div>
    </div>
  );
}

// ── Calibration ──────────────────────────────────────────────────────────────
interface CalibrationProps {
  shell:       { camera: CameraStatus; gaze: boolean | null; live: boolean; teacher?: string };
  info:        SessionInfo | null;
  video:       HTMLVideoElement | null;
  metrics:     LiveMetrics | null;
  cameraError: string | null;
  onCalibrate: () => void;
  onDone:      () => void;
}

function Calibration({ shell, info, video, metrics, cameraError, onCalibrate, onDone }: CalibrationProps) {
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [now, setNow] = useState(Date.now());

  const remaining = startedAt === null ? CALIBRATION_SECONDS : Math.max(0, CALIBRATION_SECONDS - (now - startedAt) / 1000);
  const capturing = startedAt !== null && (remaining > 0 || !!metrics?.is_calibrating);
  const captured  = startedAt !== null && !capturing;

  useEffect(() => {
    if (!capturing) return;
    const id = setInterval(() => setNow(Date.now()), 200);
    return () => clearInterval(id);
  }, [capturing]);

  const capture = () => { onCalibrate(); setStartedAt(Date.now()); setNow(Date.now()); };

  const detected = metrics?.detected_count ?? 0;
  const tracked  = metrics?.tracked_count ?? 0;
  const missing  = (metrics?.faces ?? []).filter((f) => !f.measured).length;

  return (
    <AppShell
      {...shell}
      title="Calibrate the room"
      subtitle={`${info?.room ?? ''} · step 3 of 3`}
      actions={<button onClick={onDone} className="btn-ghost">Skip for now</button>}
    >
      <Stepper current={2} />
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
        <div className="space-y-4">
          <section className="card p-[18px]">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="card-title">Reference capture</h2>
              <span className="card-meta">{detected} faces in view</span>
            </div>
            <LiveView
              video={video}
              faces={metrics?.faces ?? []}
              chips={capturing && (
                <span className="chip"><span className="h-1.5 w-1.5 rounded-full bg-coral animate-pulse-dot" /> Calibrating — keep looking at the board</span>
              )}
            >
              {!video && (
                <p className="absolute inset-0 grid place-items-center px-6 text-center text-[13px] text-stone">
                  {cameraError ?? 'Starting camera…'}
                </p>
              )}
            </LiveView>
          </section>

          <section className="card flex flex-wrap items-center gap-8 p-6">
            <div className="relative grid h-28 w-28 shrink-0 place-items-center">
              <svg viewBox="0 0 100 100" className="absolute inset-0 -rotate-90">
                <circle cx="50" cy="50" r="44" fill="none" stroke="rgba(250,249,245,0.12)" strokeWidth="2" strokeDasharray="2 4" />
                <circle
                  cx="50" cy="50" r="44" fill="none" stroke="#faf9f5" strokeWidth="4" strokeLinecap="round"
                  pathLength={100} strokeDasharray={`${(1 - remaining / CALIBRATION_SECONDS) * 100} 100`}
                  className="transition-[stroke-dasharray] duration-200"
                />
              </svg>
              {captured
                ? <Check className="h-9 w-9 text-ontask" />
                : <span className="font-serif text-[44px] text-cream tabular-nums">{Math.ceil(remaining)}</span>}
            </div>
            <div className="min-w-0 flex-1 basis-64">
              <h3 className="font-serif text-[24px] leading-tight text-cream">
                {captured ? 'Reference captured' : 'Everyone, look at the board'}
              </h3>
              <p className="mt-2 text-[14px] leading-relaxed text-sand">
                {capturing
                  ? `Hold still for ${Math.ceil(remaining)} more seconds. ReLi is learning where “facing the board” is for each seat.`
                  : captured
                    ? 'Each seat now has its own reference. Go live, or restart if the class moved.'
                    : `When the class is ready, start the ${CALIBRATION_SECONDS}-second capture.`}
              </p>
              <div className="mt-4 flex items-center justify-between text-[13px]">
                <span className="text-sand">Seats tracked</span>
                <span className="text-cream tabular-nums">{tracked} of {detected}</span>
              </div>
              <div className="mt-2 flex gap-1">
                {Array.from({ length: Math.max(detected, 1) }, (_, i) => (
                  <span key={i} className={clsx('h-[3px] flex-1 rounded-sm', i < tracked ? 'bg-cream' : 'bg-cream/15')} />
                ))}
              </div>
            </div>
          </section>
        </div>

        <div className="flex flex-col gap-4">
          <section className="card p-5">
            <h2 className="card-title mb-4">What happens now</h2>
            <ol className="space-y-4 text-[14px] leading-snug text-sand">
              {[
                `Each student’s head pose is sampled for ${CALIBRATION_SECONDS} seconds.`,
                'The median becomes that seat’s personal “board” reference.',
                'Attention is then measured as deviation from it, not from the camera.',
              ].map((t, i) => (
                <li key={i} className="flex gap-3">
                  <span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-cream/[0.08] text-[12px] text-cream">{i + 1}</span>
                  {t}
                </li>
              ))}
            </ol>
          </section>

          <section className="card p-5">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="card-title">Not yet scored</h2>
              <span className={clsx('text-[12.5px]', missing ? 'text-offtask' : 'text-stone')}>{missing} {missing === 1 ? 'seat' : 'seats'}</span>
            </div>
            <p className="text-[13px] leading-relaxed text-stone">
              Faces too small or turned away are left out of the score, never counted as engaged.
              Late arrivals are compared with the class median until you recalibrate.
            </p>
          </section>

          <div className="mt-auto grid grid-cols-[auto_1fr] gap-3">
            <button onClick={capture} disabled={!video || capturing} className="btn-ghost">
              {startedAt === null ? 'Start capture' : 'Restart'}
            </button>
            <button onClick={onDone} disabled={capturing} className="btn-primary">Done — go live</button>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
