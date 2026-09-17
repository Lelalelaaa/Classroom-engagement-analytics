'use client';
import { useEffect, useState } from 'react';
import { Download, Loader2 } from 'lucide-react';
import { api } from '@/lib/api';
import { ClassroomSummary } from '@/lib/types';
import { AppShell } from '@/components/ui/AppShell';
import { KPICard } from '@/components/ui/KPICard';
import { FLOOR, scoreColor } from '@/lib/theme';
import { splitRoom } from '@/components/ui/SessionSetup';

function csv(rooms: ClassroomSummary[]) {
  return ['classroom,avg_engagement,sessions_today']
    .concat(rooms.map((r) => `"${r.classroom_name.replace(/"/g, '""')}",${r.avg_engagement.toFixed(1)},${r.sessions_today}`))
    .join('\n');
}

export default function ClassroomsOverview() {
  const [rooms, setRooms]     = useState<ClassroomSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError]     = useState<string | null>(null);

  useEffect(() => {
    api.getClassroomsSummary()
      .then((data) => setRooms(data as ClassroomSummary[]))
      .catch((e: unknown) => setError(e instanceof Error ? e.message : 'Could not reach the server'))
      .finally(() => setLoading(false));
  }, []);

  const reporting = rooms.filter((r) => r.sessions_today > 0);
  const average   = reporting.length ? reporting.reduce((a, r) => a + r.avg_engagement, 0) / reporting.length : null;
  const sessions  = rooms.reduce((a, r) => a + r.sessions_today, 0);
  const sorted    = [...rooms].sort((a, b) => b.avg_engagement - a.avg_engagement);

  const download = () => {
    const url = URL.createObjectURL(new Blob([csv(rooms)], { type: 'text/csv' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = 'classroom_engagement.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <AppShell
      title="Classrooms"
      subtitle={`${rooms.length} rooms · ${new Date().toLocaleDateString([], { weekday: 'long', day: 'numeric', month: 'long' })}`}
      actions={
        <button onClick={download} disabled={rooms.length === 0} className="btn-ghost">
          <Download className="h-4 w-4" /> Export CSV
        </button>
      }
    >
      {loading ? (
        <div className="grid h-64 place-items-center"><Loader2 className="h-5 w-5 animate-spin text-sand" /></div>
      ) : error ? (
        <p className="card p-6 text-[13.5px] text-coral">{error}. Start a session, or check that the backend is running.</p>
      ) : (
        <div className="space-y-4">
          <div className="grid gap-3.5 sm:grid-cols-2 xl:grid-cols-4">
            <KPICard label="Average engagement" value={average === null ? '—' : `${average.toFixed(0)}%`} ratio={average === null ? null : average / 100} color={average === null ? undefined : scoreColor(average)} />
            <KPICard label="Sessions today" value={sessions} ratio={sessions ? 1 : 0} />
            <KPICard label="Rooms reporting" value={`${reporting.length} of ${rooms.length}`} ratio={rooms.length ? reporting.length / rooms.length : 0} />
            <KPICard label="Frames stored" value="0" ratio={0} />
          </div>

          <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_420px]">
            <section className="card p-[18px]">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                <h2 className="card-title">Rooms today</h2>
                <div className="flex gap-4 text-[12px] text-sand">
                  {[['#8fc29f', '70+'], ['#e3b26b', '45–69'], ['#e4876b', 'Under 45']].map(([c, l]) => (
                    <span key={l} className="flex items-center gap-1.5">
                      <span className="h-2 w-2 rounded-full" style={{ background: c }} /> {l}
                    </span>
                  ))}
                </div>
              </div>

              {rooms.length === 0 ? (
                <p className="py-12 text-center text-[13.5px] text-stone">No classroom data yet. Start a session to see analytics.</p>
              ) : (
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  {rooms.map((r) => {
                    const [room, subject] = splitRoom(r.classroom_name);
                    const idle = r.sessions_today === 0;
                    return (
                      <div
                        key={r.classroom_name}
                        className={`rounded-[14px] border p-3.5 ${idle ? 'border-dashed border-cream/[0.12] bg-transparent' : 'border-cream/[0.09] bg-cream/[0.04]'}`}
                      >
                        <p className="text-[12.5px] text-stone">{room}</p>
                        <p className="text-[13.5px] text-cream">{subject || '—'}</p>
                        {idle ? (
                          <p className="mt-3 text-[12.5px] text-stone">No session today</p>
                        ) : (
                          <>
                            <p className="mt-2 font-serif text-[30px] leading-none tabular-nums" style={{ color: scoreColor(r.avg_engagement) }}>
                              {r.avg_engagement.toFixed(0)}%
                            </p>
                            <p className="mt-2 text-[12px] text-stone">
                              {r.sessions_today} {r.sessions_today === 1 ? 'session' : 'sessions'}
                            </p>
                          </>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            <section className="card p-[18px]">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="card-title">Average engagement</h2>
                <span className="card-meta">Line marks the {FLOOR}% floor</span>
              </div>
              <ul className="space-y-3.5">
                {sorted.map((r) => {
                  const [room, subject] = splitRoom(r.classroom_name);
                  return (
                    <li key={r.classroom_name} className="flex items-center gap-3 text-[13px]">
                      <span className="w-32 shrink-0 truncate text-sand" title={r.classroom_name}>{subject || room}</span>
                      <span className="relative h-2 flex-1 rounded-full bg-cream/[0.08]">
                        <span
                          className="absolute inset-y-0 left-0 rounded-full"
                          style={{ width: `${Math.min(100, r.avg_engagement)}%`, background: scoreColor(r.avg_engagement) }}
                        />
                        <span className="absolute inset-y-[-3px] w-px bg-cream/30" style={{ left: `${FLOOR}%` }} />
                      </span>
                      <span className="w-10 shrink-0 text-right text-cream tabular-nums">{r.avg_engagement.toFixed(0)}%</span>
                    </li>
                  );
                })}
              </ul>
            </section>
          </div>
        </div>
      )}
    </AppShell>
  );
}
