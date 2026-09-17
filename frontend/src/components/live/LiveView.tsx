'use client';
import { useEffect, useRef } from 'react';
import { FaceOverlay } from '@/lib/types';
import { STATE_COLORS, STATE_LABELS } from '@/lib/theme';

interface Props {
  video:     HTMLVideoElement | null;
  faces:     FaceOverlay[];
  chips?:    React.ReactNode;
  children?: React.ReactNode;   // overlays such as the camera-lost dialog
}

const DEG = Math.PI / 180;

/**
 * Camera preview with each face's state box and head-pose deviation line.
 *
 * The video is `object-contain` inside a 16:9 box, so the normalised bbox maps
 * straight onto percentages — no canvas resize loop to keep in sync.
 */
export function LiveView({ video, faces, chips, children }: Props) {
  const slot = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!slot.current) return;
    if (video) {
      video.className = 'h-full w-full object-contain';
      slot.current.replaceChildren(video);
    } else {
      slot.current.replaceChildren();
    }
  }, [video]);

  return (
    <div className="relative aspect-video overflow-hidden rounded-xl bg-[radial-gradient(ellipse_at_top,#1a2f57,#0b1530_70%)]">
      <div ref={slot} className="absolute inset-0" />

      {faces.map((f, i) => <FaceBox key={i} face={f} />)}

      {chips && <div className="absolute left-3 top-3 flex flex-wrap gap-2">{chips}</div>}
      {children}
    </div>
  );
}

function FaceBox({ face }: { face: FaceOverlay }) {
  const [x, y, w, h] = face.bbox;
  const color = STATE_COLORS[face.state] ?? STATE_COLORS.unknown;
  const pct   = face.on_task_ratio === null ? null : Math.round(face.on_task_ratio * 100);
  const dx = 50 + Math.sin(face.yaw * DEG) * 45;
  const dy = 50 + Math.sin(face.pitch * DEG) * 45;

  return (
    <div
      className="absolute transition-all duration-500"
      style={{ left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${h * 100}%` }}
    >
      <div
        className="absolute inset-0 rounded-[4px] border-[1.5px]"
        style={{ borderColor: color, borderStyle: face.measured ? 'solid' : 'dashed', background: `${color}14` }}
      />
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 h-full w-full overflow-visible">
        <line x1="50" y1="50" x2={dx} y2={dy} stroke={color} strokeWidth={2} vectorEffect="non-scaling-stroke" strokeLinecap="round" />
      </svg>
      {/* Back-row boxes are only a few percent wide — a full label would collide with its neighbours. */}
      <span
        className="absolute bottom-full left-1/2 mb-1 -translate-x-1/2 whitespace-nowrap rounded-full px-1.5 py-px text-[10px] font-semibold text-coal"
        style={{ background: color }}
      >
        {w < 0.055
          ? (pct === null ? '?' : `${pct}%`)
          : `${STATE_LABELS[face.state]}${pct === null ? '' : ` · ${pct}%`}`}
      </span>
    </div>
  );
}

export function LiveLegend() {
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-[12.5px] text-sand">
      {(Object.keys(STATE_COLORS) as (keyof typeof STATE_COLORS)[]).map((s) => (
        <span key={s} className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full" style={{ background: STATE_COLORS[s] }} />
          {s === 'unknown' ? 'Unknown, not scored' : STATE_LABELS[s]}
        </span>
      ))}
      <span className="text-stone sm:ml-auto">Line shows deviation from each seat’s reference</span>
    </div>
  );
}
