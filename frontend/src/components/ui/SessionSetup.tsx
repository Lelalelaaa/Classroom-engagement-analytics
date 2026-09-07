'use client';
import { useState, useEffect } from 'react';
import { api } from '@/lib/api';
import { Classroom } from '@/lib/types';
import { Loader2 } from 'lucide-react';
import Link from 'next/link';

const DEMO_CLASSROOMS: Classroom[] = [
  { id: 'demo-1', name: 'Room 101 — Computer Science', school_name: 'Demo School', capacity: 30 },
  { id: 'demo-2', name: 'Room 202 — Mathematics',      school_name: 'Demo School', capacity: 25 },
  { id: 'demo-3', name: 'Room 305 — Physics',          school_name: 'Demo School', capacity: 28 },
];

interface Props {
  onStart:  (classroomId: string, teacher: string, subject: string, classroomName: string) => void;
  onDemo?:  () => void;
  loading:  boolean;
}

const FIELD = 'w-full bg-panel border border-rule rounded px-3 py-2 text-ink text-sm focus:outline-none focus:border-accent';
const LABEL = 'block font-mono text-xs text-ink-faint mb-1.5 uppercase tracking-wider';

export function SessionSetup({ onStart, onDemo, loading }: Props) {
  const [classrooms, setClassrooms]   = useState<Classroom[]>(DEMO_CLASSROOMS);
  const [classroomId, setClassroomId] = useState(DEMO_CLASSROOMS[0].id);
  const [teacher, setTeacher]         = useState('');
  const [subject, setSubject]         = useState('');
  const [offline, setOffline]         = useState(false);

  useEffect(() => {
    api.listClassrooms().then((data) => {
      const list = data as Classroom[];
      if (list.length > 0) {
        setClassrooms(list);
        setClassroomId(list[0].id);
        setOffline(false);
      } else {
        setOffline(true);
      }
    }).catch(() => {
      setOffline(true);
      setClassrooms(DEMO_CLASSROOMS);
      setClassroomId(DEMO_CLASSROOMS[0].id);
    });
  }, []);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!classroomId) return;
    const name = classrooms.find((c) => c.id === classroomId)?.name ?? 'Class';
    onStart(classroomId, teacher, subject, name);
  };

  return (
    <main className="min-h-screen bg-ground flex items-center justify-center px-6">
      <div className="w-full max-w-md">
        <div className="text-center mb-8">
          <h1 className="font-display font-semibold text-2xl text-ink">Start a class</h1>
          <p className="text-ink-soft text-sm mt-1">Pick the room you&apos;re teaching in.</p>
        </div>

        {offline && (
          <div className="mb-4 flex items-center gap-2 bg-working-wash border border-rule rounded px-4 py-3 text-working text-xs">
            <span className="w-2 h-2 rounded-full bg-working shrink-0" />
            Can&apos;t reach the server — showing example rooms. Live tracking needs the server running.
          </div>
        )}

        <form onSubmit={handleSubmit} className="bg-surface border border-rule rounded p-6 space-y-4 shadow-card">
          <div>
            <label className={LABEL}>Room</label>
            <select value={classroomId} onChange={(e) => setClassroomId(e.target.value)} className={FIELD} required>
              {classrooms.map((c) => (
                <option key={c.id} value={c.id}>{c.name}</option>
              ))}
            </select>
          </div>

          <div>
            <label className={LABEL}>Your name (optional)</label>
            <input type="text" value={teacher} onChange={(e) => setTeacher(e.target.value)} placeholder="e.g. Ms. Nguyen" className={FIELD} />
          </div>

          <div>
            <label className={LABEL}>Subject (optional)</label>
            <input type="text" value={subject} onChange={(e) => setSubject(e.target.value)} placeholder="e.g. Mathematics" className={FIELD} />
          </div>

          <div className="flex gap-3 pt-1">
            {onDemo && (
              <button
                type="button"
                onClick={onDemo}
                className="flex-1 py-2.5 bg-panel hover:bg-rule border border-rule text-ink-soft font-semibold rounded transition-colors text-sm"
              >
                Try demo data
              </button>
            )}
            <button
              type="submit"
              disabled={loading || !classroomId}
              className="flex-1 py-2.5 bg-accent hover:opacity-90 disabled:opacity-50 disabled:cursor-not-allowed text-white font-semibold rounded transition-opacity flex items-center justify-center gap-2 text-sm"
            >
              {loading && <Loader2 className="w-4 h-4 animate-spin" />}
              {loading ? 'Starting…' : 'Start class'}
            </button>
          </div>
        </form>

        <p className="text-center text-xs text-ink-faint mt-4">
          <Link href="/admin" className="hover:text-ink-soft transition-colors">Admin overview</Link>
        </p>
      </div>
    </main>
  );
}
