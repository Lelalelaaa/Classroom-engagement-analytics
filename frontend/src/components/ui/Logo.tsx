import Link from 'next/link';

export function Logo({ size = 24 }: { size?: number }) {
  return (
    <Link href="/" className="flex items-center gap-2.5" aria-label="ReLi home">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src="/reli-logo.svg" alt="" width={size + 4} height={size + 4} />
      <span className="font-serif font-medium tracking-[-0.01em] text-cream" style={{ fontSize: size }}>
        ReLi
      </span>
    </Link>
  );
}
