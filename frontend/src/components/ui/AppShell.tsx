'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { clsx } from 'clsx';
import { Radio, LayoutGrid, PlaySquare, ShieldCheck } from 'lucide-react';
import { Logo } from './Logo';

export type CameraStatus = 'connected' | 'no-signal' | 'off';

interface Props {
  title:     React.ReactNode;
  subtitle?: React.ReactNode;
  actions?:  React.ReactNode;
  camera?:   CameraStatus;
  gaze?:     boolean | null;   // eye-gaze model loaded; null = unknown yet
  live?:     boolean;
  teacher?:  string;
  children:  React.ReactNode;
}

const NAV = [
  { href: '/teacher', label: 'Live session',   icon: Radio },
  { href: '/admin',   label: 'Classrooms',     icon: LayoutGrid },
  { href: '/review',  label: 'Review lessons', icon: PlaySquare },
];

const CAMERA = {
  'connected': { dot: 'bg-ontask',  text: 'text-ontask',  label: 'Connected' },
  'no-signal': { dot: 'bg-offtask', text: 'text-offtask', label: 'No signal' },
  'off':       { dot: 'bg-clay',    text: 'text-stone',   label: 'Off' },
};

function initials(name: string) {
  return name.replace(/^(Mr|Ms|Mrs|Dr)\.?\s+/i, '').split(/\s+/).map((w) => w[0]).join('').slice(0, 2).toUpperCase();
}

export function AppShell({ title, subtitle, actions, camera = 'off', gaze = null, live, teacher, children }: Props) {
  const pathname = usePathname();
  const cam = CAMERA[camera];

  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-[248px] shrink-0 flex-col gap-7 border-r border-cream/[0.06] bg-[rgba(6,11,24,0.4)] px-3.5 pb-5 pt-[26px] lg:flex">
        <div className="px-2.5"><Logo /></div>

        <nav className="flex flex-col gap-0.5">
          {NAV.map(({ href, label, icon: Icon }) => {
            const active = pathname.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                className={clsx(
                  'flex h-[42px] items-center gap-3 rounded-[10px] px-3 text-[14.5px] transition-colors',
                  active ? 'bg-cream/[0.09] text-cream' : 'text-sand hover:bg-cream/[0.05] hover:text-cream',
                )}
              >
                <Icon className="h-4 w-4" strokeWidth={1.75} />
                {label}
                {href === '/teacher' && live && <span className="ml-auto h-1.5 w-1.5 rounded-full bg-ontask animate-pulse-dot" />}
              </Link>
            );
          })}
        </nav>

        <div className="card-quiet space-y-2.5 p-3.5 text-[12.5px]">
          <p className="text-stone">System</p>
          <Row dot={cam.dot} label="Camera" value={<span className={cam.text}>{cam.label}</span>} />
          <Row
            dot={gaze === false ? 'bg-offtask' : 'bg-cream'}
            label="Eye gaze"
            value={gaze === null ? '—' : gaze ? 'Loaded' : 'Head pose'}
          />
          <Row dot="bg-cream" label="Frames on disk" value="0" />
        </div>

        <div className="mt-auto space-y-4">
          <div className="rounded-[14px] border border-ontask/20 bg-ontask/[0.07] p-3.5">
            <p className="flex items-center gap-2 text-[13.5px] font-medium text-cream">
              <ShieldCheck className="h-4 w-4 text-ontask" strokeWidth={1.75} /> Privacy mode on
            </p>
            <p className="mt-1.5 text-[12.5px] leading-relaxed text-stone">
              Frames stay in memory. Only class totals are stored.
            </p>
          </div>
          {teacher && (
            <div className="flex items-center gap-3 px-1.5">
              <span className="grid h-9 w-9 place-items-center rounded-full bg-coral/20 font-serif text-[15px] text-blush">
                {initials(teacher)}
              </span>
              <div className="min-w-0">
                <p className="truncate text-[14px] font-medium text-cream">{teacher}</p>
                <p className="text-[12.5px] text-stone">Teacher</p>
              </div>
            </div>
          )}
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex flex-wrap items-center gap-3 border-b border-cream/[0.06] px-4 py-4 sm:px-8 lg:min-h-[88px]">
          <div className="lg:hidden"><Logo size={20} /></div>
          <div className="min-w-0 flex-1 basis-60">
            <h1 className="font-serif text-[28px] leading-tight tracking-[-0.01em] text-cream">{title}</h1>
            {subtitle && <p className="mt-1 text-[13.5px] text-stone">{subtitle}</p>}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-3">{actions}</div>}
        </header>
        <main className="mx-auto w-full max-w-[1200px] flex-1 px-4 py-6 sm:px-8">{children}</main>
      </div>
    </div>
  );
}

function Row({ dot, label, value }: { dot: string; label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-center gap-2">
      <span className={clsx('h-1.5 w-1.5 rounded-full', dot)} />
      <span className="text-sand">{label}</span>
      <span className="ml-auto text-sand">{value}</span>
    </div>
  );
}
