'use client';
import { useEffect, useRef } from 'react';
import { FaceOverlay } from '@/lib/types';
import { STATE_WORD } from '@/lib/states';
import { stateColor, themeToken } from '@/lib/theme';

/**
 * Draw one box + one state word per face over the camera preview.
 *
 * `video` is passed by value rather than as a ref so the draw loop starts when
 * the element is actually attached — a ref's identity never changes, so an
 * effect keyed on one would run only on mount, before the camera exists.
 */
export function useGazeOverlay(
  canvasRef: React.RefObject<HTMLCanvasElement>,
  video:     HTMLVideoElement | null,
  faces:     FaceOverlay[],
) {
  const animRef  = useRef<number | null>(null);
  const facesRef = useRef<FaceOverlay[]>(faces);
  facesRef.current = faces;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !video) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const draw = () => {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width  = video.videoWidth  || canvas.offsetWidth;
        canvas.height = video.videoHeight || canvas.offsetHeight;
      }

      const W = canvas.width;
      const H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      ctx.font = '600 13px "IBM Plex Sans", system-ui, sans-serif';
      ctx.textBaseline = 'alphabetic';

      const chipBg = themeToken('--surface', '#ffffff');
      const fh = 16;
      const padX = 5;
      const padY = 3;
      const chipH = fh + padY * 2;

      for (const face of facesRef.current) {
        if (face.state === 'unknown') continue;

        const [nx, ny, nw, nh] = face.bbox;
        const x  = nx * W;
        const y  = ny * H;
        const bw = nw * W;
        const bh = nh * H;
        const color = stateColor(face.state);

        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.roundRect(x, y, bw, bh, 6);
        ctx.stroke();

        const word = STATE_WORD[face.state];
        const chipW = ctx.measureText(word).width + padX * 2;
        const chipY = y - chipH - 2 < 0 ? y + 2 : y - chipH - 2;

        ctx.fillStyle = chipBg;
        ctx.beginPath();
        ctx.roundRect(x, chipY, chipW, chipH, 3);
        ctx.fill();

        ctx.fillStyle = color;
        ctx.fillText(word, x + padX, chipY + fh);
      }

      animRef.current = requestAnimationFrame(draw);
    };

    animRef.current = requestAnimationFrame(draw);
    return () => {
      if (animRef.current) cancelAnimationFrame(animRef.current);
    };
  }, [canvasRef, video]);
}
