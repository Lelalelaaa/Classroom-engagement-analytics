interface Props {
  engagement: number | null;
  isCalibrating: boolean;
  hasData: boolean;
  cameraOff: boolean;
  reconnecting: boolean;
}

// Bands mirror the engine's class_engagement (0–100); see engagement_engine.class_metrics.
const BANDS: { min: number; text: string }[] = [
  { min: 70, text: 'Class is focused' },
  { min: 45, text: 'Attention is mixed' },
  { min: 0,  text: 'Attention is low' },
];

export function Headline({ engagement, isCalibrating, hasData, cameraOff, reconnecting }: Props) {
  const text =
    cameraOff ? 'Camera is off' :
    reconnecting ? 'Reconnecting…' :
    isCalibrating ? 'Setting the focus point…' :
    !hasData || engagement === null ? 'Waiting for the class…' :
    (BANDS.find((b) => engagement >= b.min)?.text ?? 'Attention is low');

  return (
    <p
      aria-live="polite"
      className="font-display font-semibold text-ink tracking-tight leading-tight text-[clamp(1.75rem,4vw,2.25rem)]"
    >
      {text}
    </p>
  );
}
