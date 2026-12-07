'use client';
import { useRef, useState } from 'react';
import type { AnnotationRow } from '@/lib/types';
import { labelMeta } from './labels';

interface Props {
  src: string;
  width: number;
  height: number;
  frameIdx: number;
  rows: AnnotationRow[];
  selected: AnnotationRow | null;
  drawing: boolean;
  onSelect: (row: AnnotationRow) => void;
  onDraw: (box: { x: number; y: number; w: number; h: number }) => void;
}

type Drag = { x0: number; y0: number; x1: number; y1: number };

function rowKey(row: AnnotationRow): string {
  return `${row.frame_idx}:${row.box_idx ?? `added-${row.x}-${row.y}`}`;
}

export default function FrameStage({
  src, width, height, frameIdx, rows, selected, drawing, onSelect, onDraw,
}: Props) {
  const imageRef = useRef<HTMLImageElement>(null);
  const [drag, setDrag] = useState<Drag | null>(null);

  function point(event: React.PointerEvent) {
    const image = imageRef.current;
    if (!image) return { x: 0, y: 0 };
    const rect = image.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * width;
    const y = ((event.clientY - rect.top) / rect.height) * height;
    return {
      x: Math.max(0, Math.min(width, x)),
      y: Math.max(0, Math.min(height, y)),
    };
  }

  function handlePointerDown(event: React.PointerEvent) {
    if (!drawing) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const { x, y } = point(event);
    setDrag({ x0: x, y0: y, x1: x, y1: y });
  }

  function handlePointerMove(event: React.PointerEvent) {
    if (!drag) return;
    const { x, y } = point(event);
    setDrag((current) => (current ? { ...current, x1: x, y1: y } : current));
  }

  function handlePointerUp() {
    if (!drag) return;
    const x = Math.min(drag.x0, drag.x1);
    const y = Math.min(drag.y0, drag.y1);
    const w = Math.abs(drag.x1 - drag.x0);
    const h = Math.abs(drag.y1 - drag.y0);
    setDrag(null);
    if (w < 12 || h < 12) return;
    onDraw({ x, y, w, h });
  }

  const preview = drag
    ? {
        x: Math.min(drag.x0, drag.x1),
        y: Math.min(drag.y0, drag.y1),
        w: Math.abs(drag.x1 - drag.x0),
        h: Math.abs(drag.y1 - drag.y0),
      }
    : null;

  return (
    <div
      className={`relative overflow-hidden rounded-xl border border-white/10 bg-black ${drawing ? 'cursor-crosshair' : ''}`}
      style={{ touchAction: 'none' }}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={() => setDrag(null)}
    >
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        ref={imageRef}
        src={src}
        alt={`Sampled frame ${frameIdx}`}
        draggable={false}
        className="block h-auto w-full select-none"
      />

      <svg
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        className="pointer-events-none absolute inset-0 h-full w-full"
      >
        {rows.map((row) => {
          const meta = labelMeta(row.label);
          const isSelected = selected === row;
          const badgeWidth = Math.min(Math.max(row.w * 0.55, 150), 260);
          const badgeHeight = 34;
          const below = row.y + row.h + 6;
          const badgeY = below + badgeHeight <= height ? below : Math.max(0, row.y - badgeHeight - 6);
          return (
            <g
              key={rowKey(row)}
              className="pointer-events-auto cursor-pointer"
              onPointerDown={(event) => {
                if (drawing) return;
                event.stopPropagation();
                onSelect(row);
              }}
            >
              <rect
                x={row.x}
                y={row.y}
                width={row.w}
                height={row.h}
                rx={6}
                fill={isSelected ? 'rgba(251, 191, 36, 0.18)' : meta.fill}
                stroke={isSelected ? '#fbbf24' : meta.stroke}
                strokeWidth={isSelected ? 7 : 3}
                vectorEffect="non-scaling-stroke"
              />
              <g>
                <rect
                  x={row.x}
                  y={badgeY}
                  width={badgeWidth}
                  height={badgeHeight}
                  rx={5}
                  fill="rgba(3, 7, 18, 0.78)"
                />
                <text
                  x={row.x + 10}
                  y={badgeY + 24}
                  fill={isSelected ? '#fcd34d' : meta.stroke}
                  fontSize={22}
                  fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                >
                  {row.student_id || '—'} · {meta.short}
                </text>
              </g>
            </g>
          );
        })}

        {preview && (
          <rect
            x={preview.x}
            y={preview.y}
            width={preview.w}
            height={preview.h}
            fill="rgba(251, 191, 36, 0.16)"
            stroke="#fbbf24"
            strokeWidth={4}
            strokeDasharray="12 8"
            vectorEffect="non-scaling-stroke"
          />
        )}
      </svg>

      {drawing && (
        <div className="pointer-events-none absolute inset-x-0 top-0 flex justify-center p-3">
          <span className="rounded-full bg-amber-400 px-3 py-1 text-xs font-semibold text-gray-950 shadow-lg">
            Drag a box around the missed student
          </span>
        </div>
      )}
    </div>
  );
}
