'use client';
import { useEffect, useRef, useState } from 'react';

const CALIBRATION_SECONDS = 5; // mirrors backend config.CALIBRATION_SECONDS

interface Props {
  onCalibrate: () => void;
  onDone: () => void;
  onSkip: () => void;
  isCalibrating: boolean;
  studentCount: number;
}

export function CalibrationStep({ onCalibrate, onDone, onSkip, isCalibrating, studentCount }: Props) {
  const [phase, setPhase] = useState<'prompt' | 'counting' | 'done'>('prompt');
  const [left, setLeft] = useState(CALIBRATION_SECONDS);
  const sawCalibrating = useRef(false);
  const advanced = useRef(false);

  // Parent re-renders on every metrics tick; keep the callback current without
  // making the timers below depend on its identity.
  const onDoneRef = useRef(onDone);
  onDoneRef.current = onDone;

  useEffect(() => {
    if (phase !== 'counting') return;
    const id = setInterval(() => setLeft((n) => Math.max(0, n - 1)), 1000);
    return () => clearInterval(id);
  }, [phase]);

  useEffect(() => {
    if (phase === 'counting' && left <= 0) setPhase('done');
  }, [phase, left]);

  useEffect(() => {
    if (isCalibrating) sawCalibrating.current = true;
    if (sawCalibrating.current && !isCalibrating && phase === 'counting') setPhase('done');
  }, [isCalibrating, phase]);

  useEffect(() => {
    if (phase !== 'done' || advanced.current) return;
    advanced.current = true;
    const id = setTimeout(() => onDoneRef.current(), 1500);
    return () => clearTimeout(id);
  }, [phase]);

  const start = () => {
    onCalibrate();
    setLeft(CALIBRATION_SECONDS);
    setPhase('counting');
  };

  return (
    <main className="min-h-screen bg-ground flex items-center justify-center px-6">
      <div className="w-full max-w-sm text-center">
        {phase === 'prompt' && (
          <>
            <h1 className="font-display font-semibold text-2xl text-ink mb-3">Set the focus point</h1>
            <p className="text-ink-soft mb-8">Ask the class to look at the board, then press Ready.</p>
            <button
              onClick={start}
              className="w-full py-3 rounded bg-accent text-white font-semibold hover:opacity-90 transition-opacity"
            >
              Ready
            </button>
            <button onClick={onSkip} className="mt-4 block mx-auto text-sm text-ink-faint hover:text-ink-soft transition-colors">
              Skip for now
            </button>
          </>
        )}

        {phase === 'counting' && (
          <>
            <div className="mx-auto mb-6 w-20 h-20 rounded-full border-4 border-rule border-t-accent animate-spin" />
            <h1 className="font-display font-semibold text-2xl text-ink mb-2">Hold still…</h1>
            <p className="font-mono text-ink-soft">{Math.max(0, left)}</p>
          </>
        )}

        {phase === 'done' && (
          <>
            <h1 className="font-display font-semibold text-2xl text-ink mb-6">
              Focus point set{studentCount > 0 ? ` for ${studentCount} students` : ''}.
            </h1>
            <button
              onClick={() => onDoneRef.current()}
              className="w-full py-3 rounded bg-accent text-white font-semibold hover:opacity-90 transition-opacity"
            >
              Start teaching
            </button>
          </>
        )}
      </div>
    </main>
  );
}
