import type { AttentionState } from './types';

/** Matches backend ALERT_THRESHOLD / ONTASK_FLOOR (config.py). */
export const FLOOR = 50;

/**
 * Frames per second sent for scoring — must match the backend's ANALYSIS_FPS,
 * which derives its per-frame smoothing and track-timeout constants from it.
 * This is not the preview rate: the <video> element renders the camera stream
 * directly, so the picture is smooth whatever this is set to.
 */
export const ANALYSIS_FPS = 5;

export const STATE_COLORS: Record<AttentionState, string> = {
  on_task:   '#8fc29f',
  desk_work: '#8db4de',
  off_task:  '#e3b26b',
  unknown:   '#87867f',
};

export const STATE_LABELS: Record<AttentionState, string> = {
  on_task:   'On task',
  desk_work: 'Desk work',
  off_task:  'Off task',
  unknown:   'Unknown',
};

/** Three-band colour used for room scores: 70+, 45–69, under 45. */
export function scoreColor(value: number): string {
  return value >= 70 ? '#8fc29f' : value >= 45 ? '#e3b26b' : '#e4876b';
}
