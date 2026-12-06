export type AttentionState = 'on_task' | 'desk_work' | 'off_task' | 'unknown';

export interface FaceOverlay {
  bbox:          [number, number, number, number]; // normalised [x, y, w, h]
  yaw:           number;   // degrees of deviation from this student's calibrated reference
  pitch:         number;   // degrees of deviation from this student's calibrated reference
  state:         AttentionState;
  on_task_ratio: number | null;   // 0–1, null until the rolling window has data
  measured:      boolean;         // false for `unknown` — excluded from the score
  has_gaze:      boolean;         // eye-gaze model contributed to this face
}

export interface LiveMetrics {
  session_id:        string;
  on_task_ratio:     number;   // 0–1, mean over tracked students
  class_engagement:  number;   // 0–100
  student_count:     number;
  tracked_count:     number;   // students with enough history to score
  detected_count:    number;   // faces in this frame
  expected_count:    number | null;
  engaged_count:     number;
  below_floor_count: number;
  state_counts:      Record<AttentionState, number>;
  is_calibrating:    boolean;
  gaze_model_loaded: boolean;
  faces?:            FaceOverlay[];
  timestamp?:        number;
}

// ── Demo reel (recorded footage + the pipeline output it produced) ──────────
// Written by backend/eval/render_demo.py into frontend/public/demo.
export interface DemoTick extends LiveMetrics {
  t:            number;   // seconds into the reel
  segment:      string;   // e.g. 'DESK WORK'
  segment_note: string;
  source_clip:  string;
}

export interface DemoTimeline {
  duration:            number;
  process_fps:         number;
  calibration_seconds: number;
  segments: { title: string; note: string; clip: string; duration: number }[];
  frames:   DemoTick[];
}

export interface Session {
  id:             string;
  classroom_id:   string;
  teacher_name:   string | null;
  subject:        string | null;
  started_at:     string;
  ended_at:       string | null;
  is_active:      boolean;
  avg_engagement?: number;
}

export interface Classroom {
  id:          string;
  name:        string;
  school_name: string;
  capacity:    number;
}

export interface Alert {
  type:       string;
  session_id: string;
  score:      number;
  message:    string;
}

export interface ClassroomSummary {
  classroom_name: string;
  avg_engagement: number;
  sessions_today: number;
}

// ── Per-frame annotation (offline: research annotator labels sampled frames) ──
export type AnnotationLabel = 'on_board' | 'desk_work' | 'off_board' | 'not_visible';

export interface AnnotationRow {
  frame_idx: number;
  student_id: string;
  x: number;
  y: number;
  w: number;
  h: number;
  label: AnnotationLabel | '';
  row: number | null;
  box_idx: number | null;
}

export interface AnnotationFrameRef {
  frame_idx: number;
  filename: string;
}

export interface AnnotationJobSummary {
  id: string;
  frames: number;
  rows: number;
  labeled: number;
}

export interface AnnotationJob {
  id: string;
  rows: AnnotationRow[];
  frames: AnnotationFrameRef[];
  frame_width: number;
  frame_height: number;
}

// ── Model feedback (offline: teacher rates a recorded lesson) ────────────────
export type SegmentRating = 'focused' | 'mixed' | 'off';
export type RatingConfidence = 'sure' | 'unsure';

export interface SegmentReview {
  rating: SegmentRating | null;
  confidence: RatingConfidence;
  note: string;
}
