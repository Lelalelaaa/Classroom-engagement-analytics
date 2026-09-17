import { FaceOverlay } from '@/lib/types';
import { scoreColor } from '@/lib/theme';

const ROWS = ['Front', 'Middle', 'Back'];
const COLS = ['left', '', 'right'];

/**
 * Mean on-task ratio per 3×3 zone of the room, from face positions.
 *
 * The camera sits at the board, so lower in frame = nearer the front, and
 * image left = the teacher's left.
 */
// ponytail: rows split by frame height across the detected faces, not true seat geometry — use calibrated seat positions if zones look skewed
export function zoneScores(faces: FaceOverlay[]): (number | null)[] {
  const scored = faces.filter((f) => f.measured && f.on_task_ratio !== null);
  const ys = scored.map((f) => f.bbox[1] + f.bbox[3] / 2);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const sums = Array(9).fill(0), counts = Array(9).fill(0);

  scored.forEach((f, i) => {
    const col = Math.min(2, Math.floor((f.bbox[0] + f.bbox[2] / 2) * 3));
    const t   = maxY > minY ? (ys[i] - minY) / (maxY - minY) : 0.5;   // 0 = back, 1 = front
    const row = 2 - Math.min(2, Math.floor(t * 3));
    sums[row * 3 + col] += f.on_task_ratio as number;
    counts[row * 3 + col] += 1;
  });
  return sums.map((s, i) => (counts[i] ? (s / counts[i]) * 100 : null));
}

export function RoomZones({ faces, dimmed }: { faces: FaceOverlay[]; dimmed?: boolean }) {
  const scores = zoneScores(faces);
  return (
    <div className={`grid grid-cols-3 gap-2 ${dimmed ? 'opacity-40' : ''}`}>
      {scores.map((v, i) => {
        const name = `${ROWS[Math.floor(i / 3)]} ${COLS[i % 3]}`.trim();
        return (
          <div key={i} className="rounded-[10px] border border-cream/[0.09] bg-cream/[0.04] px-2.5 py-2">
            <p className="text-[12px] text-sand">{name}</p>
            <p className="font-serif text-[22px] leading-tight tabular-nums" style={{ color: v === null ? '#87867f' : scoreColor(v) }}>
              {v === null ? '—' : `${v.toFixed(0)}%`}
            </p>
          </div>
        );
      })}
    </div>
  );
}
