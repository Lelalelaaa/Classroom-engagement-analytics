import { AttentionState } from '@/lib/types';

const TEXT_CLASS: Record<AttentionState, string> = {
  on_task:   'text-focused',
  desk_work: 'text-working',
  off_task:  'text-away',
  unknown:   'text-ink-faint',
};

export function stateTextClass(state: AttentionState): string {
  return TEXT_CLASS[state] ?? TEXT_CLASS.unknown;
}

/** ●/◆/▲/· state marker. Inherits colour from the parent (`currentColor`). */
export function StateGlyph({ state, size = 12 }: { state: AttentionState; size?: number }) {
  const props = { width: size, height: size, viewBox: '0 0 12 12', fill: 'currentColor', 'aria-hidden': true } as const;
  switch (state) {
    case 'on_task':
      return <svg {...props}><circle cx="6" cy="6" r="5" /></svg>;
    case 'desk_work':
      return <svg {...props}><path d="M6 0.5 11.5 6 6 11.5 0.5 6Z" /></svg>;
    case 'off_task':
      return <svg {...props}><path d="M6 1 11.5 11 0.5 11Z" /></svg>;
    default:
      return <svg {...props}><circle cx="6" cy="6" r="3" /></svg>;
  }
}
