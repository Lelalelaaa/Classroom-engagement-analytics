'use client';
import { useState, useEffect, useRef } from 'react';
import { clsx } from 'clsx';
import { Check, ArrowRight, Loader2, Camera, AlertCircle } from 'lucide-react';
import { api } from '@/lib/api';
import { Classroom } from '@/lib/types';
import { ANALYSIS_FPS } from '@/lib/theme';
import { AppShell } from './AppShell';

// Shown when the backend is offline; picking one runs the demo simulator.
const DEMO_CLASSROOMS: Classroom[] = [
  { id: 'demo-2', name: 'Room 202 — Mathematics',      school_name: 'Demo School', capacity: 26 },
  { id: 'demo-1', name: 'Room 101 — Computer Science', school_name: 'Demo School', capacity: 30 },
  { id: 'demo-3', name: 'Room 305 — Physics',          school_name: 'Demo School', capacity: 28 },
];

const CHECKLIST = [
  'Mount the camera above the board, facing the class',
  'Light the room from the front — backlight hides faces',
  'Tell students the session is running',
];

interface Props {
  onStart: (classroom: Classroom, teacher: string, subject: string) => void;
  onDemo:  () => void;
  loading: boolean;
  error?:  string | null;
}

export function splitRoom(name: string): [string, string] {
  const [room, ...rest] = name.split(/\s+[—–-]\s+/);
  return [room, rest.join(' — ')];
}

export function SessionSetup({ onStart, onDemo, loading, error }: Props) {
  const [classrooms, setClassrooms] = useState<Classroom[]>(DEMO_CLASSROOMS);
  const [classroomId, setClassroomId] = useState(DEMO_CLASSROOMS[0].id);
  const [teacher, setTeacher] = useState('');
  const [subject, setSubject] = useState('');
  const [offline, setOffline] = useState(false);
  const [checked, setChecked] = useState<boolean[]>(CHECKLIST.map(() => false));

  useEffect(() => {
    api.listClassrooms()
      .then((list) => {
        if (list.length === 0) { setOffline(true); return; }
        setClassrooms(list);
        setClassroomId(list[0].id);
      })
      .catch(() => setOffline(true));
  }, []);

  const classroom = classrooms.find((c) => c.id === classroomId);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (classroom) onStart(classroom, teacher.trim(), subject.trim());
  };

  return (
    <AppShell
      title="Start a session"
      subtitle="Three quick checks before the camera goes live."
      actions={<button type="button" onClick={onDemo} className="btn-ghost">Try demo mode</button>}
      teacher={teacher || undefined}
    >
      <Stepper current={0} />

      <form onSubmit={handleSubmit} className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_400px]">
        <div className="space-y-5">
          <section className="card p-5">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="card-title">Classroom</h2>
              <span className="card-meta">{classrooms.length} rooms available</span>
            </div>

            {offline && (
              <p className="mb-4 flex items-center gap-2 rounded-[10px] border border-offtask/25 bg-offtask/[0.07] px-3.5 py-2.5 text-[13px] text-offtask">
                <AlertCircle className="h-4 w-4 shrink-0" /> Backend offline — these demo rooms run the simulator.
              </p>
            )}

            <div role="radiogroup" className="grid gap-3 sm:grid-cols-3">
              {classrooms.map((c) => {
                const [room, subjectName] = splitRoom(c.name);
                const active = c.id === classroomId;
                return (
                  <button
                    key={c.id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    onClick={() => setClassroomId(c.id)}
                    className={clsx(
                      'rounded-[14px] border p-3.5 text-left transition-colors',
                      active ? 'border-cream/30 bg-cream/[0.09]' : 'border-cream/[0.09] bg-[rgba(6,11,24,0.3)] hover:border-cream/20',
                    )}
                  >
                    <span className="flex items-start justify-between gap-2">
                      <span className="font-serif text-[20px] leading-tight text-cream">{room}</span>
                      <span className={clsx('mt-1 grid h-4 w-4 shrink-0 place-items-center rounded-full border-2', active ? 'border-coral' : 'border-cream/70')}>
                        {active && <span className="h-1.5 w-1.5 rounded-full bg-coral" />}
                      </span>
                    </span>
                    <span className="mt-1 block text-[13px] text-sand">
                      {subjectName || c.school_name} · {c.capacity} seats
                    </span>
                    <span className="mt-3 grid w-max grid-cols-6 gap-1" aria-hidden>
                      {Array.from({ length: Math.min(c.capacity, 24) }, (_, i) => (
                        <span key={i} className={clsx('h-1.5 w-1.5 rounded-[1px]', active ? 'bg-cream/60' : 'bg-cream/25')} />
                      ))}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              <label>
                <span className="field-label">Teacher</span>
                <input className="field" value={teacher} onChange={(e) => setTeacher(e.target.value)} placeholder="e.g. Ms. Sokha Nhem" />
              </label>
              <label>
                <span className="field-label">Subject</span>
                <input className="field" value={subject} onChange={(e) => setSubject(e.target.value)} placeholder="e.g. Algebra — quadratic equations" />
              </label>
            </div>
          </section>

          <div className="grid gap-5 md:grid-cols-2">
            <section className="card p-5">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="card-title">Before you start</h2>
                <span className="card-meta">{checked.filter(Boolean).length} of {CHECKLIST.length}</span>
              </div>
              <ul className="space-y-3.5">
                {CHECKLIST.map((item, i) => (
                  <li key={item}>
                    <label className="flex cursor-pointer gap-3 text-[14px] leading-snug text-sand">
                      <input
                        type="checkbox"
                        checked={checked[i]}
                        onChange={() => setChecked((prev) => prev.map((v, j) => (j === i ? !v : v)))}
                        className="mt-0.5 h-4 w-4 shrink-0 accent-coral"
                      />
                      {item}
                    </label>
                  </li>
                ))}
              </ul>
            </section>

            <section className="card flex flex-col p-5">
              <h2 className="card-title mb-4">What students see</h2>
              <div className="flex-1 rounded-xl border border-cream/[0.09] bg-[rgba(6,11,24,0.45)] p-5">
                <p className="flex items-center gap-2 text-[12.5px] text-sand">
                  <span className="h-1.5 w-1.5 rounded-full bg-coral" /> Session in progress
                </p>
                <p className="mt-3 font-serif text-[21px] leading-snug text-cream">ReLi is measuring class-level attention.</p>
                <p className="mt-3 text-[13px] leading-relaxed text-sand">
                  No video is saved. No one is identified. Ask your teacher to pause at any time.
                </p>
              </div>
              <p className="mt-3 text-[12.5px] text-stone">Shown on the board for the whole session.</p>
            </section>
          </div>
        </div>

        <CameraCheck loading={loading} error={error} disabled={!classroom} />
      </form>
    </AppShell>
  );
}

export function Stepper({ current }: { current: number }) {
  const steps = ['Classroom', 'Camera check', 'Calibrate'];
  return (
    <ol className="mb-6 flex items-center gap-3 text-[14px]">
      {steps.map((s, i) => (
        <li key={s} className={clsx('flex items-center gap-3', i < steps.length - 1 && 'flex-1')}>
          <span
            className={clsx(
              'grid h-7 w-7 shrink-0 place-items-center rounded-full border text-[12.5px]',
              i < current ? 'border-cream bg-cream text-coal' : i === current ? 'border-cream text-cream' : 'border-cream/25 text-stone',
            )}
          >
            {i < current ? <Check className="h-3.5 w-3.5" /> : i + 1}
          </span>
          <span className={i <= current ? 'text-cream' : 'text-stone'}>{s}</span>
          {i < steps.length - 1 && <span className="hidden h-px flex-1 bg-cream/15 sm:block" />}
        </li>
      ))}
    </ol>
  );
}

/** Local preview so the teacher can check framing before anything is sent. */
function CameraCheck({ loading, error, disabled }: { loading: boolean; error?: string | null; disabled: boolean }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);

  useEffect(() => () => stream?.getTracks().forEach((t) => t.stop()), [stream]);

  const preview = async () => {
    setPreviewError(null);
    try {
      const s = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false });
      setStream(s);
      if (videoRef.current) videoRef.current.srcObject = s;
    } catch (err) {
      setPreviewError(err instanceof Error && err.name === 'NotAllowedError' ? 'Camera permission denied.' : 'No camera found.');
    }
  };

  const settings = stream?.getVideoTracks()[0]?.getSettings();

  return (
    <section className="card flex flex-col p-5">
      <div className="mb-4 flex items-center justify-between">
        <h2 className="card-title">Camera check</h2>
        <span className="card-meta">{stream ? stream.getVideoTracks()[0]?.label.split('(')[0] : 'Not started'}</span>
      </div>

      <div className="relative aspect-video overflow-hidden rounded-xl bg-[radial-gradient(ellipse_at_top,#1a2f57,#0b1530_70%)]">
        <video ref={videoRef} autoPlay muted playsInline className={clsx('h-full w-full object-contain', !stream && 'hidden')} />
        {!stream && (
          <div className="absolute inset-0 grid place-items-center">
            <button type="button" onClick={preview} className="btn-ghost"><Camera className="h-4 w-4" /> Preview camera</button>
          </div>
        )}
      </div>

      <ul className="mt-5 space-y-4 text-[14px]">
        <CheckItem
          ok={stream ? true : previewError ? false : null}
          title={stream ? 'Camera connected' : previewError ?? 'Camera not checked yet'}
          detail={settings ? `${settings.width}×${settings.height} · analysed at ${ANALYSIS_FPS} fps` : 'Preview to confirm every row is in frame'}
        />
        <CheckItem
          ok={settings ? (settings.height ?? 0) >= 1080 : null}
          title={settings && (settings.height ?? 0) < 1080 ? 'Low resolution' : 'Resolution'}
          detail="1080p keeps back-row faces above the detector’s floor"
        />
        <CheckItem ok={null} title="Frames stay in memory" detail="Nothing is written to disk; only class totals leave the room" />
      </ul>

      {error && <p className="mt-4 text-[13px] text-coral">{error}</p>}

      <div className="min-h-6 flex-1" />
      <button type="submit" disabled={loading || disabled} className="btn-primary w-full">
        {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
        {loading ? 'Starting…' : 'Continue to calibration'}
        {!loading && <ArrowRight className="h-4 w-4" />}
      </button>
    </section>
  );
}

function CheckItem({ ok, title, detail }: { ok: boolean | null; title: string; detail: string }) {
  return (
    <li className="flex gap-3">
      <span
        className={clsx(
          'grid h-7 w-7 shrink-0 place-items-center rounded-full',
          ok === true ? 'bg-ontask/15 text-ontask' : ok === false ? 'bg-offtask/15 text-offtask' : 'bg-cream/[0.08] text-sand',
        )}
      >
        {ok === false ? <AlertCircle className="h-3.5 w-3.5" /> : <Check className="h-3.5 w-3.5" />}
      </span>
      <span>
        <span className="block text-cream">{title}</span>
        <span className="block text-[12.5px] text-stone">{detail}</span>
      </span>
    </li>
  );
}
