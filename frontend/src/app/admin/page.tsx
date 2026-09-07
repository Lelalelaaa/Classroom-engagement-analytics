'use client';
import { useEffect, useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { api } from '@/lib/api';
import { ClassroomSummary } from '@/lib/types';
import Link from 'next/link';
import { ArrowLeft } from 'lucide-react';

export default function AdminOverview() {
  const [classrooms, setClassrooms] = useState<ClassroomSummary[]>([]);
  const [loading, setLoading]       = useState(true);

  useEffect(() => {
    api.getClassroomsSummary()
      .then((data) => setClassrooms(data as ClassroomSummary[]))
      .catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  const barColor = (val: number) =>
    val >= 70 ? 'var(--accent)' : val >= 45 ? 'var(--hold)' : 'var(--bad)';

  return (
    <main className="min-h-screen bg-ground text-ink">
      <header className="border-b border-rule bg-surface px-6 py-4 flex items-center gap-4">
        <Link href="/" className="text-ink-faint hover:text-ink transition-colors">
          <ArrowLeft className="w-5 h-5" />
        </Link>
        <h1 className="font-display font-semibold text-lg">Admin overview</h1>
      </header>

      <div className="p-6 space-y-6">
        {loading ? (
          <div className="flex items-center justify-center h-64">
            <div className="w-8 h-8 border-2 border-accent border-t-transparent rounded-full animate-spin" />
          </div>
        ) : (
          <>
            <section className="bg-surface rounded border border-rule p-6">
              <h2 className="font-mono text-xs text-ink-faint uppercase tracking-wider mb-6">
                Average engagement by room
              </h2>
              {classrooms.length === 0 ? (
                <p className="text-ink-faint text-center py-12">No data yet. Start a class to see analytics.</p>
              ) : (
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={classrooms} barSize={32}>
                    <XAxis dataKey="classroom_name" stroke="var(--rule)" tick={{ fill: 'var(--ink-faint)', fontSize: 12 }} />
                    <YAxis domain={[0, 100]} stroke="var(--rule)" tick={{ fill: 'var(--ink-faint)' }} unit="%" />
                    <Tooltip
                      contentStyle={{ backgroundColor: 'var(--surface)', border: '1px solid var(--rule)', borderRadius: 4, color: 'var(--ink)' }}
                      formatter={(v: number) => [`${v.toFixed(1)}%`, 'Avg engagement']}
                    />
                    <Bar dataKey="avg_engagement" radius={[6, 6, 0, 0]}>
                      {classrooms.map((c, i) => (
                        <Cell key={i} fill={barColor(c.avg_engagement)} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              )}
            </section>

            <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
              {classrooms.map((c) => (
                <div key={c.classroom_name} className="bg-surface border border-rule rounded p-5 transition-card">
                  <p className="text-sm text-ink-soft font-medium">{c.classroom_name}</p>
                  <p className="text-4xl font-semibold mt-2" style={{ color: barColor(c.avg_engagement) }}>
                    {c.avg_engagement.toFixed(0)}%
                  </p>
                  <p className="text-xs text-ink-faint mt-1">{c.sessions_today} sessions today</p>
                </div>
              ))}
            </section>
          </>
        )}
      </div>
    </main>
  );
}
