import { AttentionState } from '@/lib/types';
import { STATE_WORD } from '@/lib/states';
import { StateGlyph, stateTextClass } from './StateGlyph';

interface Props {
  state: AttentionState;
  count: number;
  /** Coverage rather than a score — rendered muted, under a hairline. */
  muted?: boolean;
}

export function StateCount({ state, count, muted = false }: Props) {
  return (
    <div className="flex items-baseline gap-3">
      <span className={`self-center ${muted ? 'text-ink-faint' : stateTextClass(state)}`}>
        <StateGlyph state={state} />
      </span>
      <span className={`font-mono tabular-nums text-lg leading-none ${muted ? 'text-ink-faint' : 'text-ink'}`}>
        {count}
      </span>
      <span className={`text-sm ${muted ? 'text-ink-faint' : 'text-ink-soft'}`}>
        {STATE_WORD[state]}
      </span>
    </div>
  );
}
