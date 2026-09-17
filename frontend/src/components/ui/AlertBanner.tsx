import { Alert } from '@/lib/types';
import { AlertCircle } from 'lucide-react';

interface Props {
  alert:      Alert;
  onSnooze:   () => void;
  onDismiss:  () => void;
}

export function AlertBanner({ alert, onSnooze, onDismiss }: Props) {
  return (
    <div role="alert" className="animate-fade-in flex flex-wrap items-center gap-4 rounded-2xl border border-coral/35 bg-coral/[0.08] px-5 py-4">
      <span className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-coral/[0.18]">
        <AlertCircle className="h-[18px] w-[18px] text-coral" strokeWidth={1.75} />
      </span>
      <div className="min-w-0 flex-1 basis-64">
        <p className="font-serif text-[20px] leading-tight text-cream">
          Class engagement dropped to {alert.score.toFixed(0)}%
        </p>
        <p className="mt-0.5 text-[13.5px] text-sand">{alert.message}</p>
      </div>
      <button onClick={onSnooze} className="btn-ghost">Snooze 5 min</button>
      <button onClick={onDismiss} className="btn-danger">Mark as intentional</button>
    </div>
  );
}
