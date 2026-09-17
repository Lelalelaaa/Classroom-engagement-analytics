'use client';
import { useState } from 'react';
import { useRouter } from 'next/navigation';
import { Logo } from '@/components/ui/Logo';
import { ANALYSIS_FPS } from '@/lib/theme';

const STATS = [
  ['0', 'frames stored'],
  [`${ANALYSIS_FPS} fps`, 'analysis rate'],
  ['<1 s', 'dashboard latency'],
];

export default function SignInPage() {
  const router = useRouter();
  const [email, setEmail] = useState('');
  const [show, setShow] = useState(false);

  return (
    <div className="grid min-h-screen lg:grid-cols-2">
      {/* ── Story side ── */}
      <div className="flex flex-col gap-10 border-cream/[0.06] p-8 lg:border-r lg:p-12">
        <Logo />

        <div className="mx-auto w-full max-w-[420px]">
          <HeadPoseFigure />
        </div>

        <div className="mt-auto space-y-8">
          <blockquote className="max-w-[420px]">
            <p className="font-serif text-[24px] leading-snug text-cream">
              “I stopped guessing who lost the thread. Now I pause at the right moment — and nobody is on camera.”
            </p>
            <footer className="mt-5 flex items-center gap-3">
              <span className="grid h-9 w-9 place-items-center rounded-full bg-coral/20 font-serif text-[14px] text-blush">VK</span>
              <span className="text-[13px]">
                <span className="block font-medium text-cream">Vannak Keo</span>
                <span className="block text-stone">Grade 10 Physics teacher</span>
              </span>
            </footer>
          </blockquote>

          <div className="flex gap-8 border-t border-cream/[0.06] pt-6">
            {STATS.map(([value, label]) => (
              <div key={label}>
                <p className="font-serif text-[26px] leading-none text-cream">{value}</p>
                <p className="mt-1.5 text-[12px] text-stone">{label}</p>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* ── Form side ── */}
      <div className="flex items-center justify-center p-8">
        <div className="card w-full max-w-[400px] p-7">
          <h1 className="font-serif text-[32px] leading-tight text-cream">Welcome back</h1>
          <p className="mt-1.5 text-[13.5px] text-sand">Sign in to open your classroom dashboard.</p>

          <form
            className="mt-6 space-y-4"
            onSubmit={(e) => { e.preventDefault(); router.push('/teacher'); }}
          >
            <label className="block">
              <span className="field-label">School email</span>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                autoComplete="username"
                placeholder="you@school.edu.kh"
                className="field"
              />
            </label>

            <label className="block">
              <span className="field-label">Password</span>
              <span className="relative block">
                <input type={show ? 'text' : 'password'} required autoComplete="current-password" className="field pr-16" />
                <button
                  type="button"
                  onClick={() => setShow((v) => !v)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-[13px] text-sand hover:text-cream"
                >
                  {show ? 'Hide' : 'Show'}
                </button>
              </span>
            </label>

            <label className="flex items-center gap-2.5 text-[13px] text-sand">
              <input type="checkbox" defaultChecked className="h-4 w-4 accent-coral" />
              Keep me signed in
            </label>

            <button type="submit" className="btn-primary w-full">Sign in</button>
          </form>

          <p className="mt-5 text-center text-[12px] leading-relaxed text-stone">
            By signing in you agree to your school’s classroom-analytics consent policy.
          </p>
          <p className="mt-4 rounded-[10px] border border-offtask/25 bg-offtask/[0.07] px-3 py-2 text-[12px] leading-relaxed text-offtask">
            Prototype: the backend uses a single shared API token, so these credentials are not checked yet.
          </p>
        </div>
      </div>
    </div>
  );
}

/** Head-pose illustration: a seat's reference direction versus a live pose. */
function HeadPoseFigure() {
  return (
    <svg viewBox="0 0 360 300" className="w-full" role="img" aria-label="Head pose measured against a seat reference">
      <g fill="none" stroke="rgba(250,249,245,0.12)">
        <circle cx="180" cy="160" r="110" />
        <ellipse cx="180" cy="160" rx="110" ry="38" />
        <ellipse cx="180" cy="160" rx="38" ry="110" />
        <ellipse cx="180" cy="160" rx="78" ry="110" />
      </g>
      <path d="M160 60 L205 60 L196 118 L172 118 Z" fill="rgba(250,249,245,0.06)" />
      <line x1="180" y1="160" x2="168" y2="54" stroke="rgba(250,249,245,0.35)" strokeDasharray="3 4" />
      <line x1="180" y1="160" x2="176" y2="104" stroke="#8fc29f" strokeWidth="2.5" />
      <circle cx="180" cy="160" r="6" fill="#d97757" />
      <circle cx="176" cy="104" r="4" fill="#8fc29f" />
      <circle cx="168" cy="54" r="4" fill="#faf9f5" />
      <line x1="168" y1="54" x2="300" y2="54" stroke="rgba(250,249,245,0.2)" />
      <text x="304" y="50" fill="#9c9a92" fontSize="11" textAnchor="end" dy="-2">Seat reference</text>
      <text x="8" y="112" fill="#faf9f5" fontSize="11">Live pose, 4.2° off</text>
      <text x="8" y="128" fill="#8fc29f" fontSize="11">Within ±15° — on task</text>
    </svg>
  );
}
