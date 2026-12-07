import type { AnnotationLabel } from '@/lib/types';

export interface LabelMeta {
  label: string;
  short: string;
  key: string;
  description: string;
  dot: string;
  text: string;
  active: string;
  stroke: string;
  fill: string;
}

export const LABEL_ORDER: AnnotationLabel[] = ['on_board', 'desk_work', 'off_board', 'not_visible'];

export const LABEL_META: Record<AnnotationLabel, LabelMeta> = {
  on_board: {
    label: 'On board',
    short: 'ON',
    key: '1',
    description: 'Board, teacher or projected slides',
    dot: 'bg-emerald-400',
    text: 'text-emerald-300',
    active: 'border-emerald-400 bg-emerald-400/15 text-emerald-200',
    stroke: '#34d399',
    fill: 'rgba(52, 211, 153, 0.13)',
  },
  desk_work: {
    label: 'Desk work',
    short: 'DESK',
    key: '2',
    description: 'Notes, book or laptop — still on task',
    dot: 'bg-sky-400',
    text: 'text-sky-300',
    active: 'border-sky-400 bg-sky-400/15 text-sky-200',
    stroke: '#38bdf8',
    fill: 'rgba(56, 189, 248, 0.13)',
  },
  off_board: {
    label: 'Off board',
    short: 'OFF',
    key: '3',
    description: 'Away: neighbour, window, phone',
    dot: 'bg-rose-400',
    text: 'text-rose-300',
    active: 'border-rose-400 bg-rose-400/15 text-rose-200',
    stroke: '#fb7185',
    fill: 'rgba(251, 113, 133, 0.13)',
  },
  not_visible: {
    label: 'Not visible',
    short: '—',
    key: '4',
    description: 'Occluded, blurred or turned away',
    dot: 'bg-slate-500',
    text: 'text-slate-400',
    active: 'border-slate-500 bg-slate-500/15 text-slate-200',
    stroke: '#94a3b8',
    fill: 'rgba(148, 163, 184, 0.10)',
  },
};

const EMPTY: LabelMeta = {
  label: 'Unlabelled',
  short: '—',
  key: '',
  description: 'No label yet',
  dot: 'bg-slate-600',
  text: 'text-slate-500',
  active: 'border-slate-700 bg-slate-800 text-slate-300',
  stroke: '#475569',
  fill: 'rgba(71, 85, 105, 0.10)',
};

export function labelMeta(label: AnnotationLabel | ''): LabelMeta {
  return label ? LABEL_META[label] : EMPTY;
}
