'use client';
import {
  LineChart, Line, XAxis, YAxis, Tooltip,
  ReferenceLine, ResponsiveContainer, CartesianGrid,
} from 'recharts';
import { LiveMetrics } from '@/lib/types';

type TimelineDataPoint = LiveMetrics | { time: number; engagement: number };

interface Props { data: TimelineDataPoint[] }

export function TimelineLine({ data }: Props) {
  if (data.length === 0) {
    return (
      <div className="h-44 flex items-center justify-center text-ink-faint text-sm">
        No readings yet.
      </div>
    );
  }

  const isLiveMetrics = (d: TimelineDataPoint): d is LiveMetrics => 'class_engagement' in d;

  const chartData = data.map((m, i) => ({
    index:      i,
    engagement: isLiveMetrics(m) ? m.class_engagement : m.engagement,
  }));

  return (
    <ResponsiveContainer width="100%" height={180}>
      <LineChart data={chartData}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--rule)" />
        <XAxis dataKey="index" hide />
        <YAxis domain={[0, 100]} stroke="var(--rule)" tick={{ fill: 'var(--ink-faint)', fontSize: 11 }} unit="%" />
        <Tooltip
          contentStyle={{ backgroundColor: 'var(--surface)', border: '1px solid var(--rule)', borderRadius: 4, color: 'var(--ink)' }}
          formatter={(v: number) => [`${v.toFixed(1)}%`, 'Engagement']}
        />
        <ReferenceLine y={50} stroke="var(--ink-faint)" strokeDasharray="4 4" strokeOpacity={0.5} />
        <Line
          type="monotone" dataKey="engagement"
          stroke="var(--accent)" strokeWidth={2} dot={false}
          activeDot={{ r: 4, fill: 'var(--accent)' }}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
