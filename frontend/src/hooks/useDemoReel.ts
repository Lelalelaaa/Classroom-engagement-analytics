'use client';
import { useEffect, useRef, useState } from 'react';
import { DemoTick, DemoTimeline } from '@/lib/types';

const TIMELINE_URL = '/demo/timeline.json';

/**
 * Replay recorded pipeline output against the demo reel.
 *
 * The reel in public/demo is the raw classroom footage with no overlay burned
 * in; timeline.json is what the real pipeline produced for it, one tick per
 * frame it processed. Driving the dashboard from the video's own clock means
 * Demo Mode shows measurements that actually came out of AttentionEngine — and
 * useGazeOverlay draws the boxes live in the browser, over real students,
 * rather than over a placeholder.
 *
 * Both files are generated together by backend/eval/render_demo.py, so their
 * clocks agree by construction.
 */
export function useDemoReel(video: HTMLVideoElement | null) {
  const [timeline, setTimeline] = useState<DemoTimeline | null>(null);
  const [failed, setFailed]     = useState(false);
  const [tick, setTick]         = useState<DemoTick | null>(null);
  const [history, setHistory]   = useState<DemoTick[]>([]);

  const indexRef = useRef(-1);
  const rafRef   = useRef<number | null>(null);

  // ── Load the recorded run ────────────────────────────────────────────────
  useEffect(() => {
    let cancelled = false;
    fetch(TIMELINE_URL)
      .then((r) => {
        if (!r.ok) throw new Error(`${r.status}`);
        return r.json();
      })
      .then((data: DemoTimeline) => {
        if (cancelled) return;
        if (!data?.frames?.length) throw new Error('empty timeline');
        setTimeline(data);
      })
      .catch(() => { if (!cancelled) setFailed(true); });
    return () => { cancelled = true; };
  }, []);

  // ── Follow the video clock ───────────────────────────────────────────────
  useEffect(() => {
    if (!timeline || !video) return;
    const frames = timeline.frames;

    const follow = () => {
      const t = video.currentTime;

      // Last tick at or before the playhead. Linear from the current position
      // because playback almost always advances by one tick; the scan resets
      // only when the reel loops or someone scrubs.
      let i = indexRef.current;
      if (i >= frames.length || i < 0 || frames[i].t > t) i = 0;
      while (i + 1 < frames.length && frames[i + 1].t <= t) i += 1;

      if (i !== indexRef.current) {
        const looped = i < indexRef.current;
        indexRef.current = i;
        setTick(frames[i]);
        setHistory((prev) => (looped ? [frames[i]] : [...prev, frames[i]].slice(-40)));
      }
      rafRef.current = requestAnimationFrame(follow);
    };

    rafRef.current = requestAnimationFrame(follow);
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    };
  }, [timeline, video]);

  return {
    /** null until the reel starts playing */
    metrics: tick,
    history,
    /** rolling window for the timeline chart */
    segment:     tick?.segment ?? null,
    segmentNote: tick?.segment_note ?? null,
    sourceClip:  tick?.source_clip ?? null,
    /** the reel is unavailable — caller should fall back to the simulator */
    unavailable: failed,
    ready: timeline !== null,
  };
}
