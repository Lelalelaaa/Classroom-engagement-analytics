interface Props {
  label:  string;
  value:  string | number;
  ratio?: number | null;   // 0–1 fill of the bar under the value
  color?: string;
}

export function KPICard({ label, value, ratio, color = '#faf9f5' }: Props) {
  const fill = ratio === null || ratio === undefined ? 0 : Math.min(1, Math.max(0, ratio));
  return (
    <div className="card-quiet px-3.5 pb-3.5 pt-3">
      <p className="text-[13px] text-sand">{label}</p>
      <p className="mt-1 font-serif text-[32px] leading-tight tracking-[-0.01em] text-cream tabular-nums">{value}</p>
      <div className="mt-2 h-[3px] rounded-sm bg-cream/[0.08]">
        <div className="h-full rounded-sm transition-[width] duration-500" style={{ width: `${fill * 100}%`, background: color }} />
      </div>
    </div>
  );
}
