import type { Config } from 'tailwindcss'

// Tokens from the "ReLi — Classroom Engagement" Figma file.
const config: Config = {
  content: [
    './src/pages/**/*.{js,ts,jsx,tsx,mdx}',
    './src/components/**/*.{js,ts,jsx,tsx,mdx}',
    './src/app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        ink: {
          950: '#0a1226',
          900: '#0e1b38',
          800: '#152b52',
        },
        cream:   '#faf9f5',
        sand:    '#c2c0b6',
        stone:   '#9c9a92',
        clay:    '#87867f',
        coal:    '#141413',
        ontask:  '#8fc29f',
        desk:    '#8db4de',
        offtask: '#e3b26b',
        coral:   '#e4876b',
        blush:   '#f2b39f',
      },
      fontFamily: {
        sans:  ['var(--font-sans)', 'system-ui', 'sans-serif'],
        serif: ['var(--font-serif)', 'Georgia', 'serif'],
      },
    },
  },
  plugins: [],
}

export default config
