import type { Config } from 'tailwindcss'

const config: Config = {
  content: [
    './src/pages/**/*.{js,ts,jsx,tsx,mdx}',
    './src/components/**/*.{js,ts,jsx,tsx,mdx}',
    './src/app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        ground:  'var(--ground)',
        surface: 'var(--surface)',
        panel:   'var(--panel)',
        rule:    'var(--rule)',
        ink: {
          DEFAULT: 'var(--ink)',
          soft:    'var(--ink-soft)',
          faint:   'var(--ink-faint)',
        },
        accent: 'var(--accent)',
        focused: {
          DEFAULT: 'var(--accent)',
          wash:    'var(--accent-wash)',
        },
        working: {
          DEFAULT: 'var(--hold)',
          wash:    'var(--hold-wash)',
        },
        away: {
          DEFAULT: 'var(--bad)',
          wash:    'var(--bad-wash)',
        },
      },
      fontFamily: {
        display: ['var(--font-display)', 'system-ui', 'sans-serif'],
        sans:    ['var(--font-sans)', 'system-ui', 'sans-serif'],
        mono:    ['var(--font-mono)', 'ui-monospace', 'monospace'],
      },
      boxShadow: {
        card: 'var(--shadow)',
      },
    },
  },
  plugins: [],
}

export default config
