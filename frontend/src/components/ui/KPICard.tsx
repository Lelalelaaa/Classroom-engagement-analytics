import { clsx } from 'clsx';

interface Props {
  label:   string;
  value:   string | number;
  accent?: 'focused' | 'working' | 'away';
}

const ACCENT_CLASSES = {
  focused: 'text-focused',
  working: 'text-working',
  away:    'text-away',
};

export function KPICard({ label, value, accent }: Props) {
  return (
    <div className="bg-surface border border-rule rounded-xl p-4 transition-card">
      <p className="font-mono text-xs text-ink-faint uppercase tracking-widest mb-2">{label}</p>
      <p className={clsx('text-3xl font-semibold', accent ? ACCENT_CLASSES[accent] : 'text-ink')}>
        {value}
      </p>
    </div>
  );
}
