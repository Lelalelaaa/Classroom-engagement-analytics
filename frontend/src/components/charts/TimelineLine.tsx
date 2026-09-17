'use client';
import {
  AreaChart, Area, XAxis, YAxis, Tooltip,
  ReferenceLine, ResponsiveContainer, CartesianGrid,
} from 'recharts';
import { LiveMetrics } from '@/lib/types';
import { FLOOR } from '@/lib/theme';

interface Props {
  data:    LiveMetrics[];
  height?: number;
}

const clock = (t: number) => new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
const clockSeconds = (t: number) => new Date(t).toLocaleTimeString([], { minute: '2-digit', second: '2-digit' });

export function TimelineLine({ data, height = 210 }: Props) {
  if (data.length === 0) {
    return (
      <div className="grid place-items-center text-[13px] text-stone" style={{ height }}>
        The timeline fills in as frames are scored…
      </div>
    );
  }

  const chartData = data.map((m, i) => ({ t: m.timestamp ?? i, engagement: m.class_engagement }));
  const latest = chartData[chartData.length - 1].engagement;
  const color  = latest < FLOOR ? '#e4876b' : '#8fc29f';
  // Under five minutes of history, HH:MM repeats on every tick — show mm:ss instead.
  const span = chartData[chartData.length - 1].t - chartData[0].t;
  const tick = span < 5 * 60_000 ? clockSeconds : clock;

  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={chartData} margin={{ top: 8, right: 4, left: -28, bottom: 0 }}>
        <defs>
          <linearGradient id="timeline-fill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%"   stopColor={color} stopOpacity={0.22} />
            <stop offset="100%" stopColor={color} stopOpacity={0.02} />
          </linearGradient>
        </defs>
        <CartesianGrid stroke="rgba(250,249,245,0.06)" vertical={false} />
        <XAxis
          dataKey="t" tickFormatter={tick} minTickGap={80}
          stroke="rgba(250,249,245,0.1)" tick={{ fill: '#9c9a92', fontSize: 11.5 }} tickLine={false}
        />
        <YAxis domain={[0, 100]} ticks={[0, 50, 100]} tick={false} axisLine={false} />
        <Tooltip
          contentStyle={{ background: '#0e1b38', border: '1px solid rgba(250,249,245,0.12)', borderRadius: 10, fontSize: 12 }}
          labelFormatter={(t: number) => clock(t)}
          formatter={(v: number) => [`${v.toFixed(0)}%`, 'Engagement']}
        />
        <ReferenceLine
          y={FLOOR} stroke="#e6a088" strokeDasharray="4 4" strokeOpacity={0.7}
          label={{ value: `Floor ${FLOOR}%`, position: 'insideTopLeft', fill: '#e6a088', fontSize: 11.5 }}
        />
        <Area
          type="monotone" dataKey="engagement" stroke={color} strokeWidth={2}
          fill="url(#timeline-fill)" isAnimationActive={false}
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}
