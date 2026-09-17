import { wsToken } from './api';
import { ANALYSIS_FPS } from './theme';

export interface CameraClientOptions {
  /** Capture resolution requested from the camera and sent to the backend. */
  width?:  number;
  height?: number;
  /** Frames per second sent over the socket. */
  fps?:    number;
  /** JPEG quality, 0-1. */
  quality?: number;
}

const DEFAULTS = {
  width:   1920,
  height:  1080,
  // Analysis rate, not preview rate: the <video> element renders the camera
  // stream directly, so the picture is smooth regardless of this value, which
  // only governs how often a frame is snapshotted and sent for scoring.
  //
  // The backend derives its per-frame constants (EMA_ALPHA from
  // EMA_SMOOTHING_SECONDS, TRACK_MAX_LOST_FRAMES from TRACK_LOST_SECONDS)
  // from its own ANALYSIS_FPS, so raising this needs the two numbers kept in
  // step — see lib/theme.ts. Each analysed frame costs a full-frame detection
  // plus per-face landmarking, so this is the main CPU dial.
  fps:     ANALYSIS_FPS,
  quality: 0.8,
} as const;

export class CameraClient {
  private ws:         WebSocket;
  private stream:     MediaStream | null = null;
  private canvas:     HTMLCanvasElement;
  private ctx:        CanvasRenderingContext2D;
  private intervalId: ReturnType<typeof setInterval> | null = null;
  private video:      HTMLVideoElement;
  private stopping = false;
  private onPipelineError?: (message: string) => void;

  constructor(private sessionId: string, private wsUrl: string, onPipelineError?: (message: string) => void) {
    this.canvas = document.createElement('canvas');
    this.ctx    = this.canvas.getContext('2d')!;
    this.video  = document.createElement('video');
    this.video.muted = true;
    this.onPipelineError = onPipelineError;

    const token = wsToken();
    const url = token
      ? `${wsUrl}/ws/video/${sessionId}?token=${encodeURIComponent(token)}`
      : `${wsUrl}/ws/video/${sessionId}`;
    this.ws = new WebSocket(url);

    // The backend sends a JSON error (e.g. AI pipeline / weights missing,
    // or an unauthorized close) and then closes the socket. Previously
    // nothing read this: the dashboard kept showing "Camera + AI active"
    // with a live-looking preview even though no frame was ever processed.
    this.ws.onmessage = (event: MessageEvent<string>) => {
      try {
        const data = JSON.parse(event.data);
        if (data.error) this.onPipelineError?.(String(data.error));
      } catch {
        // not JSON — ignore
      }
    };
    // Any close we did not ask for means frames are no longer being scored —
    // say so, rather than leaving a live-looking preview with stale metrics.
    this.ws.onclose = (event: CloseEvent) => {
      if (this.stopping) return;
      this.onPipelineError?.(
        event.code === 4401
          ? 'Unauthorized — check the API token.'
          : 'The video connection to the server dropped.',
      );
    };
    this.ws.onerror = () => this.onPipelineError?.('Video connection error.');
  }

  /**
   * Begin streaming frames.
   *
   * The canvas is sized from the track's real resolution rather than a fixed
   * 640x360. A back-row face at 1080p is ~40-60px across; downscaling to 360p
   * puts it under the detector's floor entirely, and an undetected student is
   * dropped from the metric rather than counted as disengaged. Resolution is
   * kept high for detector coverage; fps governs the analysis send rate, not
   * the preview — see DEFAULTS.fps.
   */
  async start(options: CameraClientOptions = {}): Promise<void> {
    const { width, height, fps, quality } = { ...DEFAULTS, ...options };

    this.stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width:  { ideal: width },
        height: { ideal: height },
        facingMode: 'environment',
      },
      audio: false,
    });

    this.video.srcObject = this.stream;
    await this.video.play();

    const settings = this.stream.getVideoTracks()[0]?.getSettings();
    this.canvas.width  = settings?.width  ?? this.video.videoWidth  ?? width;
    this.canvas.height = settings?.height ?? this.video.videoHeight ?? height;

    this.intervalId = setInterval(() => {
      if (this.ws.readyState !== WebSocket.OPEN) return;
      this.ctx.drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
      this.canvas.toBlob(
        (blob) => {
          if (blob) this.ws.send(blob);
        },
        'image/jpeg',
        quality,
      );
    }, 1000 / fps);
  }

  /** Ask the backend to capture each student's "looking at the board" reference. */
  calibrate(): void {
    if (this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ action: 'calibrate' }));
    }
  }

  getCaptureSize(): { width: number; height: number } {
    return { width: this.canvas.width, height: this.canvas.height };
  }

  getVideoElement(): HTMLVideoElement {
    return this.video;
  }

  stop(): void {
    this.stopping = true;
    if (this.intervalId) clearInterval(this.intervalId);
    this.stream?.getTracks().forEach((t) => t.stop());
    this.ws.close();
  }
}
