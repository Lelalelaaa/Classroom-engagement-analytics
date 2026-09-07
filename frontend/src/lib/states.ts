import { AttentionState } from '@/lib/types';

export const STATE_WORD: Record<AttentionState, string> = {
  on_task:   'Focused',
  desk_work: 'Working',
  off_task:  'Away',
  unknown:   'Not visible',
};

export const STATE_ORDER: AttentionState[] = ['on_task', 'desk_work', 'off_task', 'unknown'];
