import { AttentionState } from '@/lib/types';

const STATE_VAR: Record<AttentionState, string> = {
  on_task:   '--accent',
  desk_work: '--hold',
  off_task:  '--bad',
  unknown:   '--ink-faint',
};

const FALLBACK: Record<AttentionState, string> = {
  on_task:   '#1E6B72',
  desk_work: '#8A6512',
  off_task:  '#9E3F26',
  unknown:   '#7C8688',
};

let cache: Record<string, string> = {};

/**
 * Resolve a design token to its current hex, for use on a <canvas> where CSS
 * custom properties do not apply. Cached; call `refreshThemeTokens()` when the
 * theme changes (system preference flip or the projector-mode toggle).
 */
export function themeToken(name: string, fallback = '#000000'): string {
  if (cache[name]) return cache[name];
  if (typeof window === 'undefined') return fallback;
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  cache[name] = value || fallback;
  return cache[name];
}

export function stateColor(state: AttentionState): string {
  return themeToken(STATE_VAR[state] ?? STATE_VAR.unknown, FALLBACK[state] ?? FALLBACK.unknown);
}

export function refreshThemeTokens(): void {
  cache = {};
}
