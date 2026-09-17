import Link from 'next/link';
import { ArrowRight, Crosshair, ShieldCheck, Square, PenLine, Camera, ScanFace, Compass, Gauge, Send } from 'lucide-react';
import { Logo } from '@/components/ui/Logo';
import { EngagementGauge } from '@/components/charts/EngagementGauge';
import { ANALYSIS_FPS, STATE_COLORS } from '@/lib/theme';

const PRINCIPLES = [
  { icon: Crosshair,   title: 'Calibrated to each seat', desc: 'Engagement is measured relative to where each student looks when facing the board — not the camera.' },
  { icon: ShieldCheck, title: 'Private by design',       desc: 'Frames live only in memory. Only class-level numbers ever cross the network.' },
  { icon: Square,      title: 'Honest coverage',         desc: 'Students the camera can’t measure appear as a gap, never silently counted as engaged.' },
  { icon: PenLine,     title: 'Shaped by teachers',      desc: 'Teachers rate recorded lessons, and ReLi tunes its thresholds to match their judgment.' },
];

const STEPS = [
  { icon: Camera,    title: 'Capture', desc: 'The browser camera streams frames to the pipeline. They live in memory only.', tags: ['WebSocket', `${ANALYSIS_FPS} fps`] },
  { icon: ScanFace,  title: 'Detect',  desc: 'Faces are found and followed seat to seat, with no identity attached.',        tags: ['YuNet', 'Tracker'] },
  { icon: Compass,   title: 'Orient',  desc: 'Head pose and eye gaze, compared with each seat’s calibrated reference.',      tags: ['6DRepNet', 'ONNX gaze'] },
  { icon: Gauge,     title: 'Score',   desc: 'Each seat reads on task, desk work or off task — or unknown, never guessed.',  tags: ['Engagement engine'] },
  { icon: Send,      title: 'Publish', desc: 'Only class-level totals reach the live dashboard.',                            tags: ['Redis', 'Live push'] },
];

// Sample seat map for the hero — illustrative, not live data.
const HERO_ROWS = [
  { y: 0, seats: [92, 88, 74, 90, 41, 86] },
  { y: 1, seats: [83, 66, 71, 24, 58, 79] },
  { y: 2, seats: [91, 28, 88, 84] },
];

function seatState(v: number) {
  return v >= 70 ? STATE_COLORS.on_task : v >= 45 ? STATE_COLORS.desk_work : STATE_COLORS.off_task;
}

export default function LandingPage() {
  return (
    <div className="mx-auto max-w-[1200px] px-5">
      <header className="flex h-20 items-center gap-8">
        <Logo />
        <nav className="hidden gap-7 text-[14px] text-sand md:flex">
          <a href="#principles" className="hover:text-cream">Product</a>
          <a href="#how" className="hover:text-cream">How it works</a>
          <a href="#privacy" className="hover:text-cream">Privacy</a>
          <Link href="/review" className="hover:text-cream">Research</Link>
        </nav>
        <div className="ml-auto flex items-center gap-3">
          <Link href="/signin" className="btn-ghost">Sign in</Link>
          <Link href="/teacher" className="btn-primary">Open dashboard</Link>
        </div>
      </header>

      {/* ── Hero ── */}
      <section className="pt-16 text-center">
        <span className="pill border-cream/[0.12] bg-cream/[0.05] text-sand">
          <span className="h-1.5 w-1.5 rounded-full bg-coral" /> Private · Real-time · On-device
        </span>
        <h1 className="mx-auto mt-7 max-w-[820px] font-serif text-[44px] leading-[1.08] tracking-[-0.02em] text-cream sm:text-[60px]">
          See how engaged your class is, without recording <em className="text-coral">a single face.</em>
        </h1>
        <p className="mx-auto mt-6 max-w-[520px] text-[15px] leading-relaxed text-sand">
          ReLi reads where students are looking, calibrated to each seat, and turns it into one calm number a
          teacher can act on. Video never leaves the room.
        </p>
        <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
          <Link href="/teacher" className="btn-primary">Start a live session <ArrowRight className="h-4 w-4" /></Link>
          <Link href="/teacher?demo=1" className="btn-ghost">Try the demo</Link>
        </div>
      </section>

      {/* ── Hero preview ── */}
      <section className="card mt-14 p-4 sm:p-5">
        <div className="mb-4 flex flex-wrap items-center gap-3">
          <span className="pill border-ontask/35 bg-ontask/10 text-ontask">
            <span className="h-[7px] w-[7px] rounded-full bg-current animate-pulse-dot" /> Live
          </span>
          <span className="chip">Room 202 · Mathematics</span>
          <span className="card-meta ml-auto">Top view · 24 seats</span>
        </div>

        <div className="grid gap-4 lg:grid-cols-[240px_minmax(0,1fr)_240px]">
          <div className="space-y-3">
            <div className="card-quiet px-4 pb-3 pt-3.5">
              <p className="card-meta">Class engagement</p>
              <EngagementGauge value={77} size={190} caption="20 s rolling" />
            </div>
            {[
              ['Engaged', 'On task or desk work', '17 of 22'],
              ['Below floor', 'Turned away right now', '5'],
              ['Coverage', 'Unmeasurable seats stay gaps', '22 of 24'],
            ].map(([label, hint, value]) => (
              <div key={label} className="card-quiet flex items-center gap-3 px-4 py-3">
                <span className="min-w-0">
                  <span className="block text-[13.5px] text-cream">{label}</span>
                  <span className="block text-[12px] text-stone">{hint}</span>
                </span>
                <span className="ml-auto whitespace-nowrap font-serif text-[20px] text-cream tabular-nums">{value}</span>
              </div>
            ))}
          </div>

          {/* Seat map */}
          <div className="card-quiet flex flex-col items-center justify-center gap-8 bg-[rgba(6,11,24,0.35)] p-6">
            <div className="w-full max-w-[280px]">
              <div className="h-1.5 rounded-full bg-cream/25" />
              <p className="mt-2 flex items-center justify-center gap-2 text-[11.5px] text-stone">
                <span className="h-1 w-1 rounded-full bg-coral" /> Board · camera
              </p>
            </div>
            <div className="flex w-full flex-col gap-5">
              {HERO_ROWS.map((row, r) => (
                <div key={r} className="flex items-center gap-3">
                  <span className="w-12 shrink-0 text-[11px] text-stone">Row {r + 1}</span>
                  <div className="flex flex-1 justify-center" style={{ gap: 14 + r * 12 }}>
                    {row.seats.map((v, i) => (
                      <span key={i} className="relative grid shrink-0 place-items-center" style={{ height: 28 + r * 5, width: 28 + r * 5 }}>
                        <span className="absolute inset-0 rounded-full border" style={{ borderColor: seatState(v), opacity: 0.8 }} />
                        <span
                          className="absolute h-4 w-px origin-bottom"
                          style={{
                            background: seatState(v),
                            transform: `rotate(${v >= 70 ? (i - 2) * 4 : v >= 45 ? 28 : -52}deg) translateY(-12px)`,
                          }}
                        />
                      </span>
                    ))}
                  </div>
                  <span className="w-9 shrink-0 text-right text-[11px] text-sand tabular-nums">
                    {Math.round(row.seats.reduce((a, b) => a + b, 0) / row.seats.length)}%
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-3">
            <div className="card-quiet p-4">
              <p className="card-meta mb-3">Reading the map</p>
              <ul className="space-y-2.5 text-[12.5px]">
                {[
                  ['on_task', 'On task', 'Gaze points at the board'],
                  ['desk_work', 'Desk work', 'Short and wide, eyes down'],
                  ['off_task', 'Off task', 'Turned away from the board'],
                  ['unknown', 'Unknown', 'Not measurable, not scored'],
                ].map(([key, label, hint]) => (
                  <li key={key} className="flex gap-2.5">
                    <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full" style={{ background: STATE_COLORS[key as keyof typeof STATE_COLORS] }} />
                    <span>
                      <span className="block text-cream">{label}</span>
                      <span className="block text-stone">{hint}</span>
                    </span>
                  </li>
                ))}
              </ul>
            </div>
            <div className="card-quiet p-4">
              <div className="flex items-baseline justify-between">
                <p className="card-meta">Last 20 minutes</p>
                <p className="font-serif text-[18px] text-cream">77%</p>
              </div>
              <svg viewBox="0 0 120 34" className="mt-2 w-full" aria-hidden>
                <path d="M0 24 L15 20 L30 22 L45 14 L60 17 L75 9 L90 12 L105 7 L120 10" fill="none" stroke={STATE_COLORS.on_task} strokeWidth="1.5" />
              </svg>
            </div>
            <p id="privacy" className="card-quiet flex gap-2.5 p-4 text-[12.5px] leading-relaxed text-sand">
              <ShieldCheck className="h-4 w-4 shrink-0 text-ontask" strokeWidth={1.75} />
              Only these class-level numbers leave the room.
            </p>
          </div>
        </div>
        <p className="mt-4 text-[11.5px] text-clay">Sample data</p>
      </section>

      {/* ── Principles ── */}
      <section id="principles" className="pt-28">
        <p className="text-[12.5px] uppercase tracking-[0.1em] text-stone">Principles</p>
        <div className="mt-3 flex flex-wrap items-end justify-between gap-6">
          <h2 className="max-w-[420px] font-serif text-[36px] leading-tight tracking-[-0.01em] text-cream">
            Built to measure attention, not people.
          </h2>
          <p className="max-w-[340px] text-[13.5px] leading-relaxed text-sand">
            Every choice keeps the teacher informed and the students anonymous.
          </p>
        </div>
        <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {PRINCIPLES.map(({ icon: Icon, title, desc }) => (
            <div key={title} className="card p-5">
              <span className="grid h-9 w-9 place-items-center rounded-full bg-cream/[0.08]">
                <Icon className="h-4 w-4 text-sand" strokeWidth={1.75} />
              </span>
              <h3 className="mt-4 font-serif text-[19px] text-cream">{title}</h3>
              <p className="mt-2 text-[12.5px] leading-relaxed text-stone">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ── How it works ── */}
      <section id="how" className="pt-28">
        <p className="text-[12.5px] uppercase tracking-[0.1em] text-stone">How it works</p>
        <div className="mt-3 flex flex-wrap items-end justify-between gap-6">
          <h2 className="max-w-[460px] font-serif text-[36px] leading-tight tracking-[-0.01em] text-cream">
            From pixels to one calm number.
          </h2>
          <p className="max-w-[340px] text-[13.5px] leading-relaxed text-sand">
            Every frame is scored in memory and dropped. Only class-level numbers cross the privacy boundary.
          </p>
        </div>
        <div className="card mt-8 grid gap-6 p-6 lg:grid-cols-5">
          {STEPS.map(({ icon: Icon, title, desc, tags }, i) => (
            <div key={title} className={i === 4 ? 'relative lg:border-l lg:border-dashed lg:border-coral/40 lg:pl-5' : ''}>
              {i === 4 && (
                <span className="absolute -top-4 left-0 hidden -translate-x-1/2 -rotate-90 whitespace-nowrap rounded-full border border-coral/35 bg-coral/[0.08] px-2 py-0.5 text-[10px] text-blush lg:block">
                  Privacy boundary
                </span>
              )}
              <span className="grid h-9 w-9 place-items-center rounded-full bg-cream/[0.08]">
                <Icon className="h-4 w-4 text-sand" strokeWidth={1.75} />
              </span>
              <p className="mt-4 text-[11.5px] text-stone">Step {i + 1}</p>
              <h3 className="font-serif text-[19px] text-cream">{title}</h3>
              <p className="mt-2 text-[12.5px] leading-relaxed text-stone">{desc}</p>
              <div className="mt-3 flex flex-wrap gap-1.5">
                {tags.map((t) => (
                  <span key={t} className="rounded-full border border-cream/[0.12] px-2 py-0.5 text-[10.5px] text-sand">{t}</span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* ── CTA ── */}
      <section className="card mt-28 px-6 py-14 text-center">
        <h2 className="mx-auto max-w-[520px] font-serif text-[36px] leading-tight tracking-[-0.01em] text-cream">
          Bring calm, honest insight to your classroom.
        </h2>
        <p className="mx-auto mt-4 max-w-[440px] text-[13.5px] leading-relaxed text-sand">
          Set up in minutes with the camera you already have. No video stored, no student identified.
        </p>
        <div className="mt-7 flex flex-wrap justify-center gap-3">
          <Link href="/teacher" className="btn-primary">Start a live session <ArrowRight className="h-4 w-4" /></Link>
          <Link href="/admin" className="btn-ghost">See classroom trends</Link>
        </div>
      </section>

      <footer className="flex flex-wrap items-center gap-4 border-t border-cream/[0.06] py-8 text-[12.5px] text-stone">
        <Logo size={18} />
        <p>Classroom engagement, measured privately.</p>
        <p className="ml-auto">© 2026 ReLi</p>
      </footer>
    </div>
  );
}
