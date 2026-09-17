'use client';

interface AttentionTooltipProps {
  label: string;
  color: string;
  tip: string;
  children: React.ReactNode;
}

export function AttentionTooltip({ label, color, tip, children }: AttentionTooltipProps) {
  return (
    <div className="group relative">
      {children}
      {/* Tooltip card */}
      <div
        className="
          pointer-events-none absolute bottom-full left-0 mb-2 z-50
          w-64 rounded-xl bg-white border border-gray-100
          shadow-lg px-4 py-3
          opacity-0 group-hover:opacity-100
          translate-y-1 group-hover:translate-y-0
          transition-all duration-200
        "
      >
        {/* Coloured label */}
        <div className="flex items-center gap-2 mb-1.5">
          <span
            className="w-2.5 h-2.5 rounded-full shrink-0"
            style={{ backgroundColor: color }}
          />
          <span className="text-xs font-semibold" style={{ color: '#1B2D6B' }}>
            {label}
          </span>
        </div>
        <p className="text-xs text-gray-500 leading-relaxed">{tip}</p>
        {/* Arrow */}
        <div
          className="absolute left-4 top-full w-0 h-0"
          style={{
            borderLeft: '6px solid transparent',
            borderRight: '6px solid transparent',
            borderTop: '6px solid white',
          }}
        />
      </div>
    </div>
  );
}
