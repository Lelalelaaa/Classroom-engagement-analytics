import { FLOOR } from '@/lib/theme';

interface Props {
  value:    number | null;   // 0–100; null = paused / no data
  caption?: string;
  size?:    number;
}

const SEGMENTS = 8;
const SWEEP    = 220;         // degrees, centred on 12 o'clock
const GAP      = 7;           // degrees between segments
const R = 90, CX = 110, CY = 108;

function point(deg: number) {
  const a = (deg * Math.PI) / 180;
  return `${(CX + R * Math.cos(a)).toFixed(2)} ${(CY - R * Math.sin(a)).toFixed(2)}`;
}

function arc(from: number, to: number) {
  return `M ${point(from)} A ${R} ${R} 0 0 1 ${point(to)}`;
}

/** Segmented arc gauge with the engagement floor marked at its position. */
export function EngagementGauge({ value, caption, size = 260 }: Props) {
  const start = 90 + SWEEP / 2;
  const step  = SWEEP / SEGMENTS;
  const clamped = value === null ? null : Math.min(100, Math.max(0, value));
  const color = clamped !== null && clamped < FLOOR ? '#e4876b' : '#8fc29f';
  const floorDeg = start - (FLOOR / 100) * SWEEP;
  const [fx1, fy1] = point(floorDeg).split(' ');

  return (
    <div className="relative mx-auto" style={{ width: size, maxWidth: '100%' }}>
      <svg viewBox="0 0 220 150" className="w-full" role="img" aria-label={clamped === null ? 'Engagement paused' : `Class engagement ${clamped.toFixed(0)} percent`}>
        {Array.from({ length: SEGMENTS }, (_, i) => {
          const from = start - i * step - GAP / 2;
          const to   = start - (i + 1) * step + GAP / 2;
          const lit  = clamped !== null && ((i + 0.5) / SEGMENTS) * 100 <= clamped;
          return (
            <path
              key={i}
              d={arc(i === 0 ? start : from, i === SEGMENTS - 1 ? start - SWEEP : to)}
              stroke={lit ? color : 'rgba(250,249,245,0.09)'}
              strokeWidth={10}
              strokeLinecap="round"
              fill="none"
            />
          );
        })}
        {/* floor tick */}
        <line
          x1={fx1} y1={Number(fy1) - 12} x2={fx1} y2={Number(fy1) + 12}
          stroke="#e4876b" strokeWidth={2} strokeLinecap="round"
        />
      </svg>
      <div className="absolute inset-x-0 top-[38%] text-center">
        {clamped === null ? (
          <span className="mx-auto mt-6 block h-0.5 w-8 bg-stone" />
        ) : (
          <p className="font-serif text-[56px] leading-none tracking-[-0.02em] text-cream tabular-nums">
            {clamped.toFixed(0)}<span className="text-[26px]">%</span>
          </p>
        )}
        {caption && <p className="mt-3 text-[12.5px] text-sand">{caption}</p>}
      </div>
    </div>
  );
}
