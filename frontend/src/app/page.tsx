import Link from 'next/link';
import { Eye, Shield, Zap, BarChart3 } from 'lucide-react';

export default function HomePage() {
  return (
    <main className="min-h-screen flex flex-col items-center justify-center bg-ground px-6">
      <div className="text-center mb-16">
        <div className="inline-flex items-center gap-2 bg-accent-wash rounded-full px-4 py-1.5 text-accent text-sm font-medium mb-6">
          <span className="w-1.5 h-1.5 rounded-full bg-accent animate-pulse-dot" />
          Privacy-preserving · Real-time
        </div>
        <h1 className="font-display font-extrabold tracking-tight text-ink text-6xl mb-4">ReLi</h1>
        <p className="text-2xl text-ink-soft mb-2">Classroom engagement, at a glance</p>
        <p className="text-ink-faint max-w-lg mx-auto">
          See where a class is looking, in real time. No video stored. No faces tracked. Only the class picture.
        </p>
      </div>

      <div className="flex flex-col sm:flex-row gap-4 mb-20">
        <Link
          href="/teacher"
          className="px-8 py-3 bg-accent hover:opacity-90 text-white font-semibold rounded transition-opacity text-center"
        >
          Teacher dashboard
        </Link>
        <Link
          href="/admin"
          className="px-8 py-3 bg-surface hover:bg-panel text-ink font-semibold rounded border border-rule transition-colors text-center"
        >
          Admin overview
        </Link>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 max-w-4xl w-full">
        {[
          { icon: Eye,       title: 'How it works',  desc: 'Head pose and gaze, computed in memory' },
          { icon: Shield,    title: 'Privacy-first',  desc: 'Raw video never touches disk or cloud' },
          { icon: Zap,       title: 'Real-time',      desc: 'Sub-second updates to the dashboard' },
          { icon: BarChart3, title: 'Insights',       desc: 'Class trends, session history, alerts' },
        ].map(({ icon: Icon, title, desc }) => (
          <div key={title} className="bg-surface border border-rule rounded p-5 transition-card">
            <Icon className="w-6 h-6 text-accent mb-3" />
            <p className="font-semibold text-ink mb-1">{title}</p>
            <p className="text-sm text-ink-soft">{desc}</p>
          </div>
        ))}
      </div>
    </main>
  );
}
