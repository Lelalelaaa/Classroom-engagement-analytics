import type { Metadata } from 'next';
import { Instrument_Sans, Newsreader } from 'next/font/google';
import './globals.css';

const sans  = Instrument_Sans({ subsets: ['latin'], variable: '--font-sans' });
const serif = Newsreader({ subsets: ['latin'], variable: '--font-serif', style: ['normal', 'italic'] });

export const metadata: Metadata = {
  title: 'ReLi — Classroom Engagement Analytics',
  description: 'Real-time, privacy-preserving classroom engagement monitoring powered by computer vision.',
  keywords: ['classroom', 'engagement', 'analytics', 'education', 'AI'],
  icons: { icon: '/reli-logo.svg' },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`dark ${sans.variable} ${serif.variable}`}>
      <body className="font-sans antialiased">
        {children}
      </body>
    </html>
  );
}
