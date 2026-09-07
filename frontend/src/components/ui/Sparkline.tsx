interface Props {
  /** Engagement readings 0–100, oldest first. */
  values: number[];
  height?: number;
}

export function Sparkline({ values, height = 40 }: Props) {
  if (values.length < 2) {
    return <div style={{ height }} className="flex items-end font-mono text-xs text-ink-faint">—</div>;
  }

  const n = values.length;
  const points = values
    .map((v, i) => {
      const x = (i / (n - 1)) * 100;
      const y = 100 - Math.max(0, Math.min(100, v));
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(' ');

  return (
    <svg
      width="100%"
      height={height}
      viewBox="0 0 100 100"
      preserveAspectRatio="none"
      aria-hidden="true"
      className="overflow-visible"
    >
      <line x1="0" y1="50" x2="100" y2="50" className="stroke-rule" strokeWidth="1" vectorEffect="non-scaling-stroke" />
      <polyline
        points={points}
        fill="none"
        className="stroke-accent"
        strokeWidth="2"
        strokeLinejoin="round"
        strokeLinecap="round"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}
