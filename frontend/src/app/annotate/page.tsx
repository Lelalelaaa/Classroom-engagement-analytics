'use client';
import { useEffect, useMemo, useRef, useState } from 'react';
import Link from 'next/link';
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  ChevronLeft,
  ChevronRight,
  Download,
  Loader2,
} from 'lucide-react';
import FrameStage from '@/components/annotate/FrameStage';
import LabelPanel, { type FrameEntry } from '@/components/annotate/LabelPanel';
import SeatRail from '@/components/annotate/SeatRail';
import { annotationCsvUrl, annotationFrameUrl, api } from '@/lib/api';
import type {
  AnnotationJob,
  AnnotationJobSummary,
  AnnotationLabel,
  AnnotationRow,
} from '@/lib/types';

type SaveState = 'idle' | 'saving' | 'saved' | 'error';
type LoadState = 'loading' | 'ready' | 'error';

function withDefaultStudentIds(input: AnnotationRow[]): AnnotationRow[] {
  const rows = input.map((row) => ({ ...row }));
  const byFrame = new Map<number, number[]>();
  rows.forEach((row, index) => {
    const list = byFrame.get(row.frame_idx) ?? [];
    list.push(index);
    byFrame.set(row.frame_idx, list);
  });
  byFrame.forEach((indices) => {
    const used = new Set(indices.map((index) => rows[index].student_id).filter(Boolean));
    let next = 1;
    for (const index of [...indices].sort((a, b) => rows[a].x - rows[b].x)) {
      if (rows[index].student_id) continue;
      while (used.has(`s${next}`)) next += 1;
      rows[index].student_id = `s${next}`;
      used.add(`s${next}`);
    }
  });
  return rows;
}

function nextStudentId(rows: AnnotationRow[]): string {
  let max = 0;
  for (const row of rows) {
    const match = /^s(\d+)$/.exec(row.student_id.trim());
    if (match) max = Math.max(max, Number(match[1]));
  }
  return `s${max + 1}`;
}

function clock(date: Date): string {
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

export default function AnnotatePage() {
  const [jobs, setJobs] = useState<AnnotationJobSummary[]>([]);
  const [jobId, setJobId] = useState('');
  const [job, setJob] = useState<AnnotationJob | null>(null);
  const [rows, setRows] = useState<AnnotationRow[]>([]);
  const [pointer, setPointer] = useState(0);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [autoAdvance, setAutoAdvance] = useState(true);
  const [drawing, setDrawing] = useState(false);
  const [loadState, setLoadState] = useState<LoadState>('loading');
  const [saveState, setSaveState] = useState<SaveState>('idle');
  const [savedAt, setSavedAt] = useState<Date | null>(null);
  const [error, setError] = useState('');
  const [revision, setRevision] = useState(0);
  const [savedRevision, setSavedRevision] = useState(0);

  const unsaved = revision !== savedRevision;
  const frames = job?.frames ?? [];

  useEffect(() => {
    api
      .listAnnotationJobs()
      .then((list) => {
        setJobs(list);
        if (list.length) setJobId(list[0].id);
        else setLoadState('ready');
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : 'Could not reach the backend');
        setLoadState('error');
      });
  }, []);

  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;
    setLoadState('loading');
    setError('');
    setSaveState('idle');
    setRevision(0);
    setSavedRevision(0);
    setPointer(0);
    setSelectedIndex(null);
    setDrawing(false);

    api
      .getAnnotationJob(jobId)
      .then((loaded) => {
        if (cancelled) return;
        setJob(loaded);
        setRows(withDefaultStudentIds(loaded.rows));
        setLoadState('ready');
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : 'Could not load the annotation job');
        setLoadState('error');
      });

    return () => {
      cancelled = true;
    };
  }, [jobId]);

  useEffect(() => {
    if (!job) {
      setSelectedIndex(null);
      return;
    }
    const frame = job.frames[pointer];
    if (!frame) return;
    const indices: number[] = [];
    rows.forEach((row, index) => {
      if (row.frame_idx === frame.frame_idx) indices.push(index);
    });
    if (!indices.length) {
      setSelectedIndex(null);
      return;
    }
    const leftmost = indices.reduce((best, index) => (rows[index].x < rows[best].x ? index : best), indices[0]);
    setSelectedIndex(leftmost);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pointer, job?.id]);

  useEffect(() => {
    if (!job || revision === savedRevision) return;
    const targetRevision = revision;
    const timer = window.setTimeout(() => {
      setSaveState('saving');
      api
        .saveAnnotationLabels(job.id, rows)
        .then(() => {
          setSavedRevision(targetRevision);
          setSaveState('saved');
          setSavedAt(new Date());
          setJobs((prev) =>
            prev.map((item) =>
              item.id === job.id
                ? { ...item, labeled: rows.filter((row) => row.label && row.student_id).length }
                : item,
            ),
          );
        })
        .catch((err: unknown) => {
          setSaveState('error');
          setError(err instanceof Error ? err.message : 'Could not save');
        });
    }, 700);
    return () => window.clearTimeout(timer);
  }, [revision, savedRevision, rows, job]);

  useEffect(() => {
    function warn(event: BeforeUnloadEvent) {
      if (!unsaved) return;
      event.preventDefault();
      event.returnValue = '';
    }
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [unsaved]);

  const currentFrame = frames[pointer];
  const selected = selectedIndex !== null ? rows[selectedIndex] ?? null : null;

  const frameEntries = useMemo<FrameEntry[]>(() => {
    if (!currentFrame) return [];
    return rows
      .map((row, index) => ({ row, index }))
      .filter((entry) => entry.row.frame_idx === currentFrame.frame_idx)
      .sort((a, b) => a.row.x - b.row.x);
  }, [rows, currentFrame]);

  const frameProgress = useMemo(() => {
    const counts = new Map<number, { total: number; done: number }>();
    for (const row of rows) {
      const entry = counts.get(row.frame_idx) ?? { total: 0, done: 0 };
      entry.total += 1;
      if (row.label && row.student_id) entry.done += 1;
      counts.set(row.frame_idx, entry);
    }
    return frames.map((frame) => {
      const entry = counts.get(frame.frame_idx) ?? { total: 0, done: 0 };
      return { frame_idx: frame.frame_idx, total: entry.total, done: entry.done };
    });
  }, [rows, frames]);

  const nextIncomplete = useMemo(() => {
    if (!frameProgress.length) return null;
    for (let offset = 1; offset <= frameProgress.length; offset += 1) {
      const index = (pointer + offset) % frameProgress.length;
      const entry = frameProgress[index];
      if (entry.done < entry.total) return index;
    }
    return null;
  }, [frameProgress, pointer]);

  function goToFrame(next: number) {
    if (!frames.length) return;
    setPointer(Math.max(0, Math.min(frames.length - 1, next)));
    setDrawing(false);
  }

  function edit() {
    setRevision((value) => value + 1);
    setSaveState('idle');
  }

  function applyRow(index: number, patch: Partial<AnnotationRow>) {
    setRows((prev) => prev.map((row, i) => (i === index ? { ...row, ...patch } : row)));
    edit();
  }

  function selectRow(row: AnnotationRow) {
    const index = rows.indexOf(row);
    if (index >= 0) {
      setSelectedIndex(index);
      setDrawing(false);
    }
  }

  function assignLabel(label: AnnotationLabel) {
    if (selectedIndex === null || !job || !currentFrame) return;
    const row = rows[selectedIndex];
    const patch: Partial<AnnotationRow> = { label };
    if (!row.student_id) {
      const peers = rows.filter((candidate) => candidate.frame_idx === row.frame_idx);
      patch.student_id = nextStudentId(peers);
    }
    applyRow(selectedIndex, patch);

    const remaining = frameEntries.filter(
      (entry) => entry.index !== selectedIndex && !(entry.row.label && entry.row.student_id),
    );
    if (remaining.length) {
      setSelectedIndex(remaining[0].index);
    } else if (autoAdvance && pointer < frames.length - 1) {
      setPointer(pointer + 1);
    }
  }

  function clearLabel(index: number) {
    applyRow(index, { label: '' });
  }

  function removeRow(index: number) {
    setRows((prev) => prev.filter((_, i) => i !== index));
    edit();
    if (selectedIndex !== null) {
      if (selectedIndex === index) {
        const nextIndex = frameEntries.find((entry) => entry.index !== index)?.index ?? null;
        setSelectedIndex(nextIndex !== null && nextIndex > index ? nextIndex - 1 : nextIndex);
      } else if (selectedIndex > index) {
        setSelectedIndex(selectedIndex - 1);
      }
    }
  }

  function addMissedBox(box: { x: number; y: number; w: number; h: number }) {
    if (!job || !currentFrame) return;
    const peers = rows.filter((row) => row.frame_idx === currentFrame.frame_idx);
    const newRow: AnnotationRow = {
      frame_idx: currentFrame.frame_idx,
      student_id: nextStudentId(peers),
      x: Math.round(box.x),
      y: Math.round(box.y),
      w: Math.round(box.w),
      h: Math.round(box.h),
      label: '',
      row: null,
      box_idx: null,
    };
    setSelectedIndex(rows.length);
    setRows((prev) => [...prev, newRow]);
    setDrawing(false);
    edit();
  }

  async function saveNow() {
    if (!job) return;
    const targetRevision = revision;
    setSaveState('saving');
    try {
      await api.saveAnnotationLabels(job.id, rows);
      setSavedRevision(targetRevision);
      setSaveState('saved');
      setSavedAt(new Date());
    } catch (err) {
      setSaveState('error');
      setError(err instanceof Error ? err.message : 'Could not save');
    }
  }

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;

      if (event.key >= '1' && event.key <= '4') {
        event.preventDefault();
        assignLabel((['on_board', 'desk_work', 'off_board', 'not_visible'] as AnnotationLabel[])[Number(event.key) - 1]);
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        goToFrame(pointer + 1);
      } else if (event.key === 'ArrowLeft') {
        event.preventDefault();
        goToFrame(pointer - 1);
      } else if (event.key === 'a' || event.key === 'A') {
        event.preventDefault();
        setDrawing(true);
      } else if ((event.key === 'Backspace' || event.key === 'Delete') && selectedIndex !== null) {
        event.preventDefault();
        clearLabel(selectedIndex);
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pointer, selectedIndex, frameEntries, autoAdvance, frames.length, rows, job]);

  const totalRows = rows.length;
  const totalLabeled = rows.filter((row) => row.label && row.student_id).length;

  if (loadState === 'error') {
    return (
      <main className="grid min-h-screen place-items-center bg-[#080B10] px-6 text-slate-200">
        <div className="max-w-md space-y-3 text-center">
          <AlertTriangle className="mx-auto h-8 w-8 text-amber-400" />
          <h1 className="text-xl font-semibold text-white">Could not load annotation jobs</h1>
          <p className="text-sm text-slate-400">
            {error || 'The backend did not answer.'} Start it from <code className="text-slate-200">backend/</code>:
          </p>
          <code className="block rounded-md border border-white/10 bg-black/40 px-3 py-2 font-mono text-xs text-amber-200">
            uvicorn app.main:app --reload
          </code>
        </div>
      </main>
    );
  }

  return (
    <main className="relative min-h-screen bg-[#080B10] text-slate-200">
      <div
        aria-hidden
        className="pointer-events-none fixed inset-0 opacity-40"
        style={{
          backgroundImage:
            'radial-gradient(circle at 1px 1px, rgba(148, 163, 184, 0.16) 1px, transparent 0)',
          backgroundSize: '26px 26px',
        }}
      />

      <div className="relative mx-auto max-w-7xl px-4 py-5 sm:px-6">
        <header className="flex flex-wrap items-center gap-x-4 gap-y-3">
          <Link
            href="/"
            className="rounded-md p-1.5 text-slate-500 transition-colors hover:bg-white/5 hover:text-slate-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400"
            aria-label="Back to home"
          >
            <ArrowLeft className="h-5 w-5" />
          </Link>
          <div>
            <p className="font-mono text-[10px] uppercase tracking-[0.24em] text-amber-300/80">
              Offline · consented footage
            </p>
            <h1 className="text-xl font-semibold tracking-tight text-white">Annotation desk</h1>
          </div>

          <div className="ml-auto flex flex-wrap items-center gap-3">
            <span className="font-mono text-[11px] text-slate-500">
              {totalLabeled}/{totalRows} labels
            </span>
            {saveState === 'saving' && (
              <span className="flex items-center gap-1.5 font-mono text-[11px] text-slate-400">
                <Loader2 className="h-3.5 w-3.5 animate-spin" /> Saving…
              </span>
            )}
            {saveState === 'saved' && (
              <span className="flex items-center gap-1.5 font-mono text-[11px] text-emerald-400">
                <Check className="h-3.5 w-3.5" /> Saved {savedAt ? clock(savedAt) : ''}
              </span>
            )}
            {saveState === 'error' && (
              <button
                type="button"
                onClick={saveNow}
                className="flex items-center gap-1.5 font-mono text-[11px] text-rose-400 hover:text-rose-300"
              >
                <AlertTriangle className="h-3.5 w-3.5" /> Save failed · retry
              </button>
            )}
            {saveState === 'idle' && unsaved && (
              <span className="font-mono text-[11px] text-amber-300/80">Unsaved</span>
            )}
            {job && (
              <a
                href={annotationCsvUrl(job.id)}
                download
                className="flex items-center gap-1.5 rounded-md border border-white/10 bg-white/[0.03] px-2.5 py-1.5 text-xs text-slate-300 transition-colors hover:border-white/20 hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400"
              >
                <Download className="h-3.5 w-3.5" /> CSV
              </a>
            )}
          </div>
        </header>

        <div className="mt-4 flex flex-wrap items-center gap-2">
          <span className="mr-1 font-mono text-[10px] uppercase tracking-[0.22em] text-slate-600">Jobs</span>
          {jobs.map((item) => {
            const active = item.id === jobId;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setJobId(item.id)}
                className={`flex items-center gap-2 rounded-md border px-2.5 py-1.5 font-mono text-xs transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400 ${
                  active
                    ? 'border-amber-400/60 bg-amber-400/10 text-amber-200'
                    : 'border-white/10 bg-white/[0.02] text-slate-400 hover:border-white/20 hover:text-slate-200'
                }`}
              >
                {item.id}
                <span className="text-[10px] tabular-nums opacity-70">
                  {item.labeled}/{item.rows}
                </span>
              </button>
            );
          })}
          {!jobs.length && loadState === 'ready' && (
            <span className="text-xs text-slate-500">
              No jobs found. Run <code className="text-slate-300">python eval/prepare_annotations.py …</code> from{' '}
              <code className="text-slate-300">backend/</code>.
            </span>
          )}
        </div>

        {job && (
          <div className="mt-4 flex items-center gap-3">
            <span className="font-mono text-[10px] uppercase tracking-[0.22em] text-slate-600">Frames</span>
            <div className="flex flex-1 gap-[2px]">
              {frameProgress.map((frame, index) => {
                const complete = frame.total > 0 && frame.done === frame.total;
                const partial = frame.done > 0 && !complete;
                return (
                  <button
                    key={frame.frame_idx}
                    type="button"
                    onClick={() => goToFrame(index)}
                    title={`Frame ${frame.frame_idx} — ${frame.done}/${frame.total} labelled`}
                    aria-label={`Go to frame ${frame.frame_idx}`}
                    className={`h-1.5 flex-1 rounded-sm transition-colors ${
                      complete ? 'bg-emerald-400' : partial ? 'bg-amber-400' : 'bg-slate-700 hover:bg-slate-500'
                    } ${index === pointer ? 'ring-1 ring-white/70' : ''}`}
                  />
                );
              })}
            </div>
          </div>
        )}

        {loadState === 'loading' && (
          <div className="mt-16 flex items-center justify-center gap-2 text-sm text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin" /> Loading frames…
          </div>
        )}

        {job && currentFrame && loadState === 'ready' && (
          <div className="mt-5 grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
            <section>
              <div className="mb-2 flex items-baseline justify-between">
                <p className="font-mono text-[11px] tracking-[0.18em] text-slate-400">
                  FRAME {String(currentFrame.frame_idx).padStart(6, '0')}
                </p>
                <p className="font-mono text-[11px] tabular-nums text-slate-600">
                  {pointer + 1} / {frames.length} · {frameEntries.length} faces
                </p>
              </div>

              <FrameStage
                src={annotationFrameUrl(job.id, currentFrame.filename)}
                width={job.frame_width}
                height={job.frame_height}
                frameIdx={currentFrame.frame_idx}
                rows={frameEntries.map((entry) => entry.row)}
                selected={selected}
                drawing={drawing}
                onSelect={selectRow}
                onDraw={addMissedBox}
              />

              <SeatRail
                rows={frameEntries.map((entry) => entry.row)}
                width={job.frame_width}
                selected={selected}
                onSelect={selectRow}
              />

              {drawing && (
                <button
                  type="button"
                  onClick={() => setDrawing(false)}
                  className="mt-2 text-xs text-slate-500 underline-offset-2 hover:text-slate-300 hover:underline"
                >
                  Cancel drawing
                </button>
              )}

              <div className="mt-4 flex items-center justify-between gap-3">
                <button
                  type="button"
                  onClick={() => goToFrame(pointer - 1)}
                  disabled={pointer === 0}
                  className="flex items-center gap-1 rounded-md border border-white/10 px-3 py-1.5 text-xs text-slate-300 transition-colors hover:bg-white/5 disabled:opacity-30 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400"
                >
                  <ChevronLeft className="h-4 w-4" /> Previous
                </button>
                <button
                  type="button"
                  onClick={() => nextIncomplete !== null && goToFrame(nextIncomplete)}
                  disabled={nextIncomplete === null}
                  className="rounded-md px-3 py-1.5 text-xs text-slate-500 transition-colors hover:text-amber-200 disabled:opacity-30 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400"
                >
                  Next unlabelled
                </button>
                <button
                  type="button"
                  onClick={() => goToFrame(pointer + 1)}
                  disabled={pointer === frames.length - 1}
                  className="flex items-center gap-1 rounded-md border border-white/10 px-3 py-1.5 text-xs text-slate-300 transition-colors hover:bg-white/5 disabled:opacity-30 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400"
                >
                  Next <ChevronRight className="h-4 w-4" />
                </button>
              </div>
            </section>

            <aside className="rounded-xl border border-white/10 bg-[#0D1117]/90 p-4 xl:sticky xl:top-4">
              <LabelPanel
                entries={frameEntries}
                selectedIndex={selectedIndex}
                selected={selected}
                autoAdvance={autoAdvance}
                drawing={drawing}
                onSelect={setSelectedIndex}
                onLabel={assignLabel}
                onPatch={applyRow}
                onClear={clearLabel}
                onRemove={removeRow}
                onAddMissed={() => setDrawing(true)}
                onToggleAutoAdvance={setAutoAdvance}
              />
            </aside>
          </div>
        )}

        {job && !currentFrame && loadState === 'ready' && (
          <p className="mt-16 text-center text-sm text-slate-500">This job has no sampled frames.</p>
        )}
      </div>
    </main>
  );
}
