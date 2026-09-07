'use client';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import type { SegmentRating, SegmentReview } from '@/lib/types';

interface Props {
  index: number;
  count: number;
  startS: number;
  endS: number;
  value: SegmentReview;
  onChange: (review: SegmentReview) => void;
  onPrev: () => void;
  onNext: () => void;
}

const OPTIONS: { value: SegmentRating; label: string; hint: string; active: string }[] = [
  { value: 'focused', label: 'Focused',     hint: 'Most of the class was with me',     active: 'bg-focused-wash border-focused text-focused' },
  { value: 'mixed',   label: 'Mixed',       hint: 'Some were, some were not',          active: 'bg-working-wash border-working text-working' },
  { value: 'off',     label: 'Not focused', hint: 'Most of the class was elsewhere',   active: 'bg-away-wash border-away text-away' },
];

function clock(totalSeconds: number): string {
  const m = Math.floor(totalSeconds / 60);
  const s = Math.floor(totalSeconds % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

export default function SegmentRater({ index, count, startS, endS, value, onChange, onPrev, onNext }: Props) {
  return (
    <div className="space-y-5">
      <div>
        <p className="font-mono text-xs text-ink-faint uppercase tracking-widest">
          Segment {index + 1} of {count}
        </p>
        <p className="text-lg font-semibold mt-1">
          Minutes {clock(startS)}–{clock(endS)}
        </p>
      </div>

      <div>
        <p className="text-sm text-ink-soft mb-3">How engaged was the class during this stretch?</p>
        <div className="grid gap-2">
          {OPTIONS.map((opt) => {
            const selected = value.rating === opt.value;
            return (
              <button
                key={opt.value}
                onClick={() => onChange({ ...value, rating: opt.value })}
                className={`text-left px-4 py-3 rounded border transition-colors ${
                  selected ? opt.active : 'bg-surface border-rule hover:border-ink-faint'
                }`}
              >
                <span className="font-medium">{opt.label}</span>
                <span className="block text-xs text-ink-faint mt-0.5">{opt.hint}</span>
              </button>
            );
          })}
        </div>
      </div>

      <label className="flex items-center gap-2 text-sm text-ink-soft">
        <input
          type="checkbox"
          checked={value.confidence === 'unsure'}
          onChange={(e) => onChange({ ...value, confidence: e.target.checked ? 'unsure' : 'sure' })}
          className="accent-accent w-4 h-4"
        />
        I&apos;m not sure about this one
      </label>

      <div>
        <label className="font-mono text-xs text-ink-faint uppercase tracking-widest">Note (optional)</label>
        <textarea
          value={value.note}
          onChange={(e) => onChange({ ...value, note: e.target.value })}
          rows={2}
          placeholder="e.g. group activity started here"
          className="mt-1 w-full bg-surface border border-rule rounded px-3 py-2 text-sm resize-none focus:outline-none focus:border-accent"
        />
      </div>

      <div className="flex items-center justify-between pt-1">
        <button
          onClick={onPrev}
          disabled={index === 0}
          className="flex items-center gap-1 px-3 py-2 text-sm text-ink-soft hover:text-ink disabled:opacity-30 transition-colors"
        >
          <ChevronLeft className="w-4 h-4" /> Previous
        </button>
        <button
          onClick={onNext}
          disabled={index === count - 1}
          className="flex items-center gap-1 px-4 py-2 text-sm font-medium bg-panel hover:bg-rule rounded disabled:opacity-30 transition-colors"
        >
          Next segment <ChevronRight className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
}
