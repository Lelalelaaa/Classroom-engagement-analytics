interface Props {
  cameraError?: string | null;
  reconnecting?: boolean;
  calibrating?: boolean;
  gazeModelLoaded?: boolean;
  alert?: { message: string } | null;
}

type Tone = 'away' | 'working' | 'muted';

const TONE_CLASS: Record<Tone, string> = {
  away:    'bg-away-wash text-away',
  working: 'bg-working-wash text-working',
  muted:   'bg-panel text-ink-soft',
};

/** One line, one condition — the highest-priority issue only, or nothing. */
export function StatusLine({ cameraError, reconnecting, calibrating, gazeModelLoaded, alert }: Props) {
  const item: { tone: Tone; text: string } | null =
    cameraError ? { tone: 'away', text: cameraError } :
    reconnecting ? { tone: 'muted', text: 'Reconnecting to the class feed…' } :
    calibrating ? { tone: 'working', text: 'Setting the focus point — ask the class to look at the board.' } :
    gazeModelLoaded === false ? { tone: 'working', text: 'Running in basic mode — accuracy is a little lower.' } :
    alert ? { tone: 'away', text: alert.message } :
    null;

  if (!item) return null;

  return (
    <div role="status" className={`rounded px-4 py-2 text-sm ${TONE_CLASS[item.tone]}`}>
      {item.text}
    </div>
  );
}
