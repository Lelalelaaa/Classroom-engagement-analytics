'use client';
import { PieChart, Pie, Cell, Legend, Tooltip, ResponsiveContainer } from 'recharts';
import { LiveMetrics } from '@/lib/types';
import { STATE_WORD } from '@/lib/states';

const STATE_COLORS: Record<string, string> = {
  on_task:   'var(--accent)',
  desk_work: 'var(--hold)',
  off_task:  'var(--bad)',
  unknown:   'var(--ink-faint)',
};

interface Props {
  counts?: LiveMetrics['state_counts'];
}

export function AttentionBreakdown({ counts }: Props) {
  if (!counts) {
    return (
      <div className="h-44 flex items-center justify-center text-ink-faint text-sm">
        Waiting for the class…
      </div>
    );
  }

  const data = Object.entries(counts)
    .filter(([, v]) => v > 0)
    .map(([name, value]) => ({ name, value }));

  if (data.length === 0) {
    return (
      <div className="h-44 flex items-center justify-center text-ink-faint text-sm">
        No one detected yet.
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={180}>
      <PieChart>
        <Pie
          data={data}
          dataKey="value"
          nameKey="name"
          cx="50%" cy="50%"
          outerRadius={65}
          innerRadius={40}
          paddingAngle={3}
          stroke="none"
        >
          {data.map((entry) => (
            <Cell key={entry.name} fill={STATE_COLORS[entry.name] ?? 'var(--ink-faint)'} />
          ))}
        </Pie>
        <Tooltip
          contentStyle={{ backgroundColor: 'var(--surface)', border: '1px solid var(--rule)', borderRadius: 4, color: 'var(--ink)' }}
          formatter={(v: number, name: string) => [v, STATE_WORD[name as keyof typeof STATE_WORD] ?? name]}
        />
        <Legend
          formatter={(value) => (
            <span className="text-xs text-ink-soft">{STATE_WORD[value as keyof typeof STATE_WORD] ?? value}</span>
          )}
        />
      </PieChart>
    </ResponsiveContainer>
  );
}
