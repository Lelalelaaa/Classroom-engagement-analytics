import math

from pydantic_settings import BaseSettings
from typing import List, Optional


class Settings(BaseSettings):
    """
    Application settings.

    Every threshold in the "Attention model" block below is currently an
    assumption. `eval/sweep.py` fits them against annotated ground truth and
    `eval/tune_from_feedback.py` refits them against teacher segment ratings;
    until one of those has been run, treat the values here as placeholders.

    A fitted run writes a small YAML of just the tuned fields. Point
    `ATTENTION_CONFIG_PATH` at it (e.g. `eval/configs/tuned.yaml`) to load it
    over these defaults at startup, so a refit ships as data with no code edit.
    """

    DATABASE_URL:          str   = "postgresql://reli:secret@localhost:5432/reli_db"
    REDIS_URL:             str   = "redis://localhost:6379"
    SECRET_KEY:            str   = "dev-secret-key-replace-in-production"
    MAX_FACES_PER_CAMERA:  int   = 40
    METRIC_WRITE_INTERVAL: int   = 30
    ALERT_THRESHOLD:       float = 50.0
    ALERT_COOLDOWN:        int   = 120
    CORS_ORIGINS:          List[str] = ["http://localhost:3000"]

    # ── Detection ────────────────────────────────────────────────────────────
    FACE_DETECTOR_BACKEND: str   = "scrfd"  # "scrfd" | "yunet"
    SCRFD_MODEL_PATH:      str   = "models/face-detection/scrfd_10g.onnx"
    SCRFD_INPUT_SIZE:      int   = 640
    SCRFD_SCORE_THRESHOLD: float = 0.40     # verified back-row 31px recall 94.2% -> 98.8% at 0 extra false positives
    SCRFD_NMS_THRESHOLD:   float = 0.4
    YUNET_MODEL_PATH:      str   = "models/face-detection/face_detection_yunet_2023mar.onnx"
    YUNET_SCORE_THRESHOLD: float = 0.6      # TODO: assumed — sweep on the annotated set
    YUNET_NMS_THRESHOLD:   float = 0.3      # TODO: assumed — sweep on the annotated set
    DETECT_TILING:         bool  = False    # enable only if back-row recall measures poorly
    DETECT_TILE_OVERLAP:   float = 0.2      # TODO: assumed — only used when tiling is on

    # ── Head pose ────────────────────────────────────────────────────────────
    # "mediapipe" (default) repurposes FaceLandmarker's transformation matrix
    # (a model trained for landmarks, not pose). "sixdrepnet" is a model
    # trained specifically for full-range head pose (thohemp/6DRepNet360) —
    # plausibly more robust at classroom-back-row crop sizes, but unverified
    # against this project's actual camera/distance. Switch and re-run
    # eval/run_eval.py before trusting it over the default; see
    # ENGAGEMENT-MODEL-DECISIONS.md §4.
    HEAD_POSE_BACKEND:      str   = "rtmpose_cascade"  # "mediapipe" | "sixdrepnet" | "cascade" | "rtmpose_cascade"
    MIN_FACE_PX_FOR_MEDIAPIPE: int = 40       # <40px back-row faces route directly to RTMPose-M head pose
    RTMPOSE_MODEL_PATH:     str   = "models/rtmpose/rtmpose_m_body7_256x192.onnx"
    ENABLE_BODY_EVENTS:     bool  = False        # opt-in RTMPose hand_raising & head_on_desk event flags
    SIXDREPNET_CROP_MARGIN: float = 0.1          # matches the reference ONNX demo's crop convention
    SIXDREPNET_YAW_SIGN:    float = -1.0         # verified on reel.mp4: raw yaw correlated r=-0.75 with MediaPipe
    SIXDREPNET_PITCH_SIGN:  float = -1.0         # verified on reel.mp4: raw desk_work pitch was -12.87 deg

    # ── Gaze & desk-context models ───────────────────────────────────────────
    GAZE_BACKBONE:               str   = "auto"   # "auto" (resnet50 on CUDA, mobileone_s0 on CPU) | "mobileone_s0" | "resnet34" | "resnet50"
    MIN_FACE_PX:                 int   = 24       # TODO: assumed — below this a face is `unknown`
    MIN_FACE_PX_FOR_GAZE:        int   = 40       # verified with MobileOne-S0 on s1 49-53px faces (0.529 -> 0.791 MacF1)
    ENABLE_DESK_CONTEXT:                   bool  = True     # Bi-Directional Carbon Cascade: SigLIP-B/16-224 (11ms) -> SigLIP-SO400M-384 FP16 top2_mean multi-axis phone/other (68ms on ambiguous frontal crops)
    DESK_CONTEXT_MODEL_PATH:               str   = "models/desk-context/siglip_so400m_384_visual.onnx"
    DESK_CONTEXT_PROMPTS_PATH:             str   = "eval/configs/siglip_so400m_384_desk_prompts.json"
    SECONDARY_DESK_CONTEXT_MODEL_PATH:     str   = "models/desk-context/siglip_b16_visual.onnx"
    SECONDARY_DESK_CONTEXT_PROMPTS_PATH:   str   = "eval/configs/siglip_b16_desk_prompts.json"
    DESK_CONTEXT_REFRESH_BUDGET:           int   = 4
    MIN_DESK_CROP_VISIBILITY:              float = 0.70     # skip VLM & route to pose_only when front-row desk extends off-frame
    ENABLE_ROOM_VLM_CALIBRATION:           bool  = True     # causal seat-balanced baseline centering across classrooms
    GAZE_CROP_MARGIN:      float = 0.28     # TODO: assumed — model trained on margined crops
    GAZE_BLEND_WEIGHT:     float = 0.3      # TODO: assumed — fit blend on the annotated set
    GAZE_YAW_SIGN:         float = -1.0     # verified on reel.mp4: raw yaw correlated r=-0.74 with MediaPipe
    GAZE_PITCH_SIGN:       float = -1.0     # verified on reel.mp4: raw pitch correlated r=-0.77 (desk_work -18.40 deg)

    # ── Throughput ───────────────────────────────────────────────────────────
    # Frames per second sent for scoring. This is the analysis rate, not the
    # preview rate — the teacher's <video> element renders the camera stream
    # directly and is unaffected. Every frame costs a full-frame detection
    # plus per-face landmarking, so this is the main CPU dial; if the machine
    # cannot keep up, video_receiver drops frames rather than queueing them.
    # The browser has its own copy of this number (frontend/src/lib/theme.ts,
    # baked in at build time) — keep the two in step.
    ANALYSIS_FPS:          float = 5.0
    # Head pose runs for every face every frame; eye gaze is a refinement, so
    # only this many faces per frame get it, round-robin by track. That keeps
    # frame cost flat as the class grows instead of scaling with student count.
    # Per frame, so the per-second gaze cost scales with ANALYSIS_FPS: at 5 fps
    # this refreshes 30 faces/s. Drop it to 2-3 if the machine is tight.
    GAZE_REFRESH_BUDGET:   int   = 6        # TODO: assumed — raise if the demo machine has headroom
    PIPELINE_WORKERS:      int   = 4
    ONNX_INTRA_OP_THREADS: int   = 4

    # ── Attention model ──────────────────────────────────────────────────────
    ATTENTION_YAW_ENTER_DEG: float = 12.0   # 767-label LOSO median Tier 1 fallback
    ATTENTION_YAW_EXIT_DEG:  float = 19.0   # 767-label LOSO median hysteresis
    DESK_WORK_PITCH_DEG:     float = 8.0    # 767-label LOSO median Tier 1 fallback
    DESK_WORK_MAX_YAW_DEG:   Optional[float] = None  # optional yaw cap for desk_work
    UP_PITCH_OFF_TASK_DEG:   Optional[float] = None  # optional upward pitch threshold -> off_task
    DESK_WORK_WEIGHT:        float = 1.0    # TODO: assumed — teacher feedback decides this
    # Pose smoothing, as a time constant rather than a per-frame weight: the
    # per-frame EMA_ALPHA below is derived from it and ANALYSIS_FPS, so
    # changing the frame rate does not silently change how much smoothing a
    # student's pose gets.
    EMA_SMOOTHING_SECONDS:   float = 0.26   # verified 2-room Benchmax v4 sweep: 0.854 at 2 fps, 0.537 at 5 fps
    FEATURE_WINDOW_SECONDS:  float = 1.5    # rolling pose/gaze summary window for Benchmax v4 features
    ONTASK_WINDOW_SECONDS:   float = 20.0   # TODO: assumed — sweep
    ONTASK_FLOOR:            float = 0.5    # TODO: assumed — "below floor" = struggling
    CALIBRATION_SECONDS:     float = 5.0    # TODO: assumed — 5s of "look at the board"
    ATTENTION_CONFIG_PATH:   str   = ""     # YAML from eval/sweep.py or tune_from_feedback.py; empty = defaults above
    ATTENTION_CLASSIFIER_PATH: str = "eval/configs/tier2_benchmax_v5_roomcal_gazeyaw_geom_cascade_hmm.json"  # JSON from eval; empty = rule-based Tier 1

    # ── Tracking ─────────────────────────────────────────────────────────────
    TRACK_IOU_THRESHOLD:     float = 0.3    # TODO: assumed — seated students move little
    # How long an unmatched track survives, in seconds; the tracker's frame
    # count is derived from it and ANALYSIS_FPS.
    TRACK_LOST_SECONDS:      float = 7.5    # TODO: assumed — a student looking away, not leaving

    class Config:
        env_file = ".env"

    # ── Derived from ANALYSIS_FPS ────────────────────────────────────────────
    # Both of these are consumed per frame, so they must be rescaled whenever
    # the analysis rate changes. Deriving them means one knob, not three.

    @property
    def EMA_ALPHA(self) -> float:
        """Per-frame EMA weight giving EMA_SMOOTHING_SECONDS of smoothing."""
        frames = max(1e-6, self.EMA_SMOOTHING_SECONDS * self.ANALYSIS_FPS)
        return 1.0 - math.exp(-1.0 / frames)

    @property
    def TRACK_MAX_LOST_FRAMES(self) -> int:
        """TRACK_LOST_SECONDS expressed in analysed frames."""
        return max(1, round(self.TRACK_LOST_SECONDS * self.ANALYSIS_FPS))


settings = Settings()
