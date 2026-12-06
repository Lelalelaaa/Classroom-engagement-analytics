'use client';
import { Keyboard, Plus, Trash2, X } from 'lucide-react';
import type { AnnotationLabel, AnnotationRow } from '@/lib/types';
import { LABEL_META, LABEL_ORDER, labelMeta } from './labels';

export interface FrameEntry {
  row: AnnotationRow;
  index: number;
}

interface Props {
  entries: FrameEntry[];
  selectedIndex: number | null;
  selected: AnnotationRow | null;
  autoAdvance: boolean;
  drawing: boolean;
  onSelect: (index: number) => void;
  onLabel: (label: AnnotationLabel) => void;
  onPatch: (index: number, patch: Partial<AnnotationRow>) => void;
  onClear: (index: number) => void;
  onRemove: (index: number) => void;
  onAddMissed: () => void;
  onToggleAutoAdvance: (value: boolean) => void;
}

export default function LabelPanel({
  entries, selectedIndex, selected, autoAdvance, drawing,
  onSelect, onLabel, onPatch, onClear, onRemove, onAddMissed, onToggleAutoAdvance,
}: Props) {
  const done = entries.filter(({ row }) => row.label && row.student_id).length;
  const complete = entries.length > 0 && done === entries.length;

  return (
    <div className="flex h-full flex-col gap-5">
      <div>
        <div className="flex items-baseline justify-between">
          <h2 className="font-mono text-[10px] uppercase tracking-[0.22em] text-slate-500">This frame</h2>
          <span className={`font-mono text-[11px] tabular-nums ${complete ? 'text-emerald-400' : 'text-slate-400'}`}>
            {done}/{entries.length} labelled
          </span>
        </div>

        <ul className="mt-2 space-y-1">
          {entries.map((entry) => {
            const meta = labelMeta(entry.row.label);
            const isSelected = entry.index === selectedIndex;
            return (
              <li key={`${entry.row.frame_idx}:${entry.row.box_idx ?? entry.index}`}>
                <button
                  type="button"
                  onClick={() => onSelect(entry.index)}
                  className={`flex w-full items-center gap-2 rounded-md border px-2.5 py-2 text-left transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400 ${
                    isSelected
                      ? 'border-amber-400/60 bg-amber-400/10'
                      : 'border-transparent hover:border-white/10 hover:bg-white/5'
                  }`}
                >
                  <span className={`h-2 w-2 shrink-0 rounded-full ${meta.dot}`} />
                  <span className={`w-12 shrink-0 font-mono text-sm ${entry.row.student_id ? 'text-slate-100' : 'text-slate-500'}`}>
                    {entry.row.student_id || '—'}
                  </span>
                  <span className={`flex-1 truncate text-xs ${meta.text}`}>{meta.label}</span>
                  {entry.row.row !== null && (
                    <span className="rounded bg-white/5 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                      R{entry.row.row}
                    </span>
                  )}
                </button>
              </li>
            );
          })}
        </ul>
      </div>

      <div className="h-px bg-white/10" />

      {selected ? (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3">
            <label className="block">
              <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-slate-500">Student</span>
              <input
                value={selected.student_id}
                onChange={(event) => selectedIndex !== null && onPatch(selectedIndex, { student_id: event.target.value })}
                placeholder="s1"
                spellCheck={false}
                className="mt-1 w-full rounded-md border border-white/10 bg-black/30 px-2.5 py-1.5 font-mono text-sm text-slate-100 placeholder:text-slate-600 focus:border-amber-400/60 focus:outline-none"
              />
            </label>
            <label className="block">
              <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-slate-500">Seat row</span>
              <input
                type="number"
                min={0}
                max={20}
                value={selected.row ?? ''}
                onChange={(event) =>
                  selectedIndex !== null &&
                  onPatch(selectedIndex, {
                    row: event.target.value === '' ? null : Number(event.target.value),
                  })
                }
                placeholder="1 = front"
                className="mt-1 w-full rounded-md border border-white/10 bg-black/30 px-2.5 py-1.5 font-mono text-sm text-slate-100 placeholder:text-slate-600 focus:border-amber-400/60 focus:outline-none"
              />
            </label>
          </div>

          <div>
            <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-slate-500">Looking at</span>
            <div className="mt-1.5 grid grid-cols-2 gap-2">
              {LABEL_ORDER.map((label) => {
                const meta = LABEL_META[label];
                const active = selected.label === label;
                return (
                  <button
                    key={label}
                    type="button"
                    onClick={() => onLabel(label)}
                    title={meta.description}
                    className={`flex items-center justify-between rounded-md border px-2.5 py-2 text-left text-sm transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400 ${
                      active ? meta.active : 'border-white/10 bg-white/[0.03] text-slate-300 hover:border-white/20 hover:bg-white/[0.06]'
                    }`}
                  >
                    <span className="truncate">{meta.label}</span>
                    <kbd className="ml-2 shrink-0 rounded border border-white/15 bg-black/30 px-1.5 font-mono text-[10px] text-slate-400">
                      {meta.key}
                    </kbd>
                  </button>
                );
              })}
            </div>
            <p className="mt-2 min-h-[2rem] text-xs text-slate-500">
              {selected.label ? labelMeta(selected.label).description : 'Choose one of the four labels.'}
            </p>
          </div>

          <div className="flex items-center justify-between">
            <button
              type="button"
              onClick={() => selectedIndex !== null && onClear(selectedIndex)}
              className="flex items-center gap-1.5 text-xs text-slate-500 transition-colors hover:text-slate-300"
            >
              <X className="h-3.5 w-3.5" /> Clear label
            </button>
            {selected.box_idx === null && (
              <button
                type="button"
                onClick={() => selectedIndex !== null && onRemove(selectedIndex)}
                className="flex items-center gap-1.5 text-xs text-rose-400/80 transition-colors hover:text-rose-300"
              >
                <Trash2 className="h-3.5 w-3.5" /> Remove added box
              </button>
            )}
          </div>
        </div>
      ) : (
        <p className="text-sm text-slate-500">Select a box in the frame to label it.</p>
      )}

      <div className="mt-auto space-y-3 border-t border-white/10 pt-4">
        <button
          type="button"
          onClick={onAddMissed}
          disabled={drawing}
          className="flex w-full items-center justify-center gap-2 rounded-md border border-dashed border-white/20 px-3 py-2 text-sm text-slate-300 transition-colors hover:border-amber-400/60 hover:text-amber-200 disabled:opacity-50"
        >
          <Plus className="h-4 w-4" />
          {drawing ? 'Drag on the frame…' : 'Add missed student'}
          <kbd className="ml-1 rounded border border-white/15 bg-black/30 px-1.5 font-mono text-[10px] text-slate-500">A</kbd>
        </button>

        <label className="flex cursor-pointer items-center justify-between text-xs text-slate-400">
          <span>Jump to next frame when this one is done</span>
          <input
            type="checkbox"
            checked={autoAdvance}
            onChange={(event) => onToggleAutoAdvance(event.target.checked)}
            className="h-3.5 w-3.5 accent-amber-400"
          />
        </label>

        <p className="flex items-start gap-2 text-[11px] leading-relaxed text-slate-600">
          <Keyboard className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>
            <kbd className="font-mono">1–4</kbd> label · <kbd className="font-mono">A</kbd> add miss ·{' '}
            <kbd className="font-mono">←/→</kbd> frame · <kbd className="font-mono">⌫</kbd> clear
          </span>
        </p>
      </div>
    </div>
  );
}
