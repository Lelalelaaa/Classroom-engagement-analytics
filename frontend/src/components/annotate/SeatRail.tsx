'use client';
import type { AnnotationRow } from '@/lib/types';
import { labelMeta } from './labels';

interface Props {
  rows: AnnotationRow[];
  width: number;
  selected: AnnotationRow | null;
  onSelect: (row: AnnotationRow) => void;
}

function rowKey(row: AnnotationRow): string {
  return `${row.frame_idx}:${row.box_idx ?? `added-${row.x}-${row.y}`}`;
}

export default function SeatRail({ rows, width, selected, onSelect }: Props) {
  const ordered = [...rows].sort((a, b) => a.x - b.x);

  return (
    <div className="mt-4 select-none" aria-label="Seat map for this frame">
      <div className="relative h-16">
        <div className="absolute inset-x-0 top-6 h-px bg-white/10" />
        {ordered.map((row) => {
          const meta = labelMeta(row.label);
          const isSelected = selected === row;
          const left = width > 0 ? ((row.x + row.w / 2) / width) * 100 : 0;
          return (
            <button
              key={rowKey(row)}
              type="button"
              onClick={() => onSelect(row)}
              style={{ left: `${left}%` }}
              className="absolute top-0 flex w-16 -translate-x-1/2 flex-col items-center gap-1 rounded-md px-1 pb-1 pt-0.5 transition-colors hover:bg-white/5 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400"
              title={`${row.student_id || 'Unassigned'} — ${meta.label}`}
            >
              <span
                className={`h-2.5 w-2.5 rounded-full ${meta.dot} ${isSelected ? 'ring-2 ring-amber-300 ring-offset-2 ring-offset-gray-950' : ''}`}
              />
              <span className={`font-mono text-[11px] leading-none ${isSelected ? 'text-white' : 'text-slate-400'}`}>
                {row.student_id || '?'}
              </span>
              <span className={`font-mono text-[9px] uppercase leading-none tracking-wider ${meta.text}`}>
                {meta.short}
              </span>
            </button>
          );
        })}
      </div>
      <p className="mt-0.5 text-center font-mono text-[10px] uppercase tracking-[0.22em] text-slate-600">
        Seat map · left to right
      </p>
    </div>
  );
}
