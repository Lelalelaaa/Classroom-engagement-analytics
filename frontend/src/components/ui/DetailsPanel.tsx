'use client';
import { useState } from 'react';
import { ChevronDown } from 'lucide-react';

export function DetailsPanel({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <section className="border-t border-rule pt-4">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-2 text-sm font-medium text-ink-soft hover:text-ink transition-colors"
      >
        <ChevronDown className={`w-4 h-4 transition-transform ${open ? 'rotate-180' : ''}`} />
        Details
      </button>
      {open && <div className="mt-5">{children}</div>}
    </section>
  );
}
