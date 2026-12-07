"""
Gaze-only pipeline orchestrator.

    YuNet (full frame)  →  per-face crop  →  MediaPipe FaceLandmarker
                                          →  head pose (transformation matrix)
                                          →  eye gaze ONNX  [above pixel gate,
                                                             round-robin budget]
                                          →  tracker  →  AttentionEngine

One detector, one face list. The previous version ran Haar and MediaPipe
independently and then indexed one list with the other's index, which
attributed measurements to the wrong students whenever the two disagreed.

Heavy models are process-wide singletons; per-session state (tracker,
attention engine, gaze scheduling) lives on the instance, so one
FrameDistributor is created per session rather than shared across them.

PRIVACY: frames exist only as numpy arrays in RAM and are released when this
returns. Nothing per-student that could follow a person across the session —
no track ids — crosses into the payload; the overlay carries this frame's
geometry and nothing else.
"""
import asyncio
import logging
import math
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..config import settings
from .attention_classifier import compute_yunet_geometry
from .desk_context_onnx import desk_crop_visibility
from .engagement_engine import AttentionConfig, AttentionEngine, AttentionState, StudentAttention
from .head_pose import HeadPose, angular_deviation, pose_from_matrix
from .mediapipe_init import FacePipelineConfig
from .scrfd_detector import create_face_detector
from .tracker import FaceTracker
from .yunet_detector import FaceDetection

_PRIMARY_VLM_FEATURES = ("vlm_desk_minus_off", "vlm_desk_minus_phone", "vlm_desk_minus_other")

logger = logging.getLogger(__name__)
executor = ThreadPoolExecutor(max_workers=settings.PIPELINE_WORKERS)

_detector = None
_gaze_model = None
_gaze_load_failed = False
_mp_pipeline: Optional[FacePipelineConfig] = None
_sixdrepnet_model = None
_sixdrepnet_load_failed = False
_rtmpose_model = None
_rtmpose_load_failed = False
_desk_context_model = None
_desk_context_load_failed = False
_secondary_desk_context_model = None
_secondary_desk_context_load_failed = False

# The worker pool hits these loaders concurrently on the first frame. Without
# the lock every worker sees `None` and builds its own copy — four MediaPipe
# pipelines, each with its own GL context, three of them then discarded.
_model_lock = threading.Lock()


def _get_detector():
    global _detector
    if _detector is not None:
        return _detector
    with _model_lock:
        if _detector is not None:
            return _detector
        _detector = create_face_detector(settings)
        return _detector


def _get_mp_pipeline() -> FacePipelineConfig:
    global _mp_pipeline
    if _mp_pipeline is not None:
        return _mp_pipeline
    with _model_lock:
        if _mp_pipeline is None:
            _mp_pipeline = FacePipelineConfig(
                max_faces=settings.MAX_FACES_PER_CAMERA,
                crop_pool_size=settings.PIPELINE_WORKERS,
            )
        return _mp_pipeline


def _get_gaze_model():
    """
    Load the eye-gaze model once. A failure is cached rather than retried:
    the previous version re-attempted the load for every face of every frame.
    """
    global _gaze_model, _gaze_load_failed
    if _gaze_model is not None or _gaze_load_failed:
        return _gaze_model
    with _model_lock:
        if _gaze_model is not None or _gaze_load_failed:
            return _gaze_model
        try:
            from .gaze_onnx import GazeEstimatorONNX
            _gaze_model = GazeEstimatorONNX(
                backbone=settings.GAZE_BACKBONE,
                margin=settings.GAZE_CROP_MARGIN,
                intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
            )
        except Exception as exc:
            _gaze_load_failed = True
            logger.warning(
                "[pipeline] eye-gaze model unavailable (%s). Running on head pose only — "
                "students are NOT silently scored as engaged.", exc
            )
        return _gaze_model


def _get_sixdrepnet_model():
    """Only loaded when settings.HEAD_POSE_BACKEND == "sixdrepnet" — see config.py."""
    global _sixdrepnet_model, _sixdrepnet_load_failed
    if _sixdrepnet_model is not None or _sixdrepnet_load_failed:
        return _sixdrepnet_model
    with _model_lock:
        if _sixdrepnet_model is not None or _sixdrepnet_load_failed:
            return _sixdrepnet_model
        try:
            from .head_pose_sixdrepnet import SixDRepNetONNX
            _sixdrepnet_model = SixDRepNetONNX(
                margin=settings.SIXDREPNET_CROP_MARGIN,
                intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
            )
        except Exception as exc:
            _sixdrepnet_load_failed = True
            logger.warning(
                "[pipeline] 6DRepNet360 unavailable (%s). "
                "Set HEAD_POSE_BACKEND=mediapipe or run scripts/fetch_models.py.", exc
            )
        return _sixdrepnet_model


def _get_rtmpose_model():
    """Only loaded when settings.HEAD_POSE_BACKEND == "rtmpose_cascade" and MediaPipe fails."""
    global _rtmpose_model, _rtmpose_load_failed
    if _rtmpose_model is not None or _rtmpose_load_failed:
        return _rtmpose_model
    with _model_lock:
        if _rtmpose_model is not None or _rtmpose_load_failed:
            return _rtmpose_model
        try:
            from .rtmpose_onnx import RTMPoseONNX
            _rtmpose_model = RTMPoseONNX(
                settings.RTMPOSE_MODEL_PATH,
                intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
            )
        except Exception as exc:
            _rtmpose_load_failed = True
            logger.warning(
                "[pipeline] RTMPose-M unavailable (%s). Falling back to MediaPipe only.", exc
            )
        return _rtmpose_model


def _get_desk_context_model():
    """Load primary CLIP visual desk-context ONNX scorer once when enabled."""
    global _desk_context_model, _desk_context_load_failed
    if not getattr(settings, "ENABLE_DESK_CONTEXT", False):
        return None
    if _desk_context_model is not None or _desk_context_load_failed:
        return _desk_context_model
    with _model_lock:
        if _desk_context_model is not None or _desk_context_load_failed:
            return _desk_context_model
        try:
            from .desk_context_onnx import DeskContextONNX
            _desk_context_model = DeskContextONNX(
                settings.DESK_CONTEXT_MODEL_PATH,
                settings.DESK_CONTEXT_PROMPTS_PATH,
                intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
            )
        except Exception as exc:
            _desk_context_load_failed = True
            logger.warning(
                "[pipeline] desk-context model unavailable (%s). Using pose+gaze features only.",
                exc,
            )
        return _desk_context_model


def _get_secondary_desk_context_model():
    """Load fast SigLIP visual desk-context ONNX scorer once when enabled."""
    global _secondary_desk_context_model, _secondary_desk_context_load_failed
    if not getattr(settings, "ENABLE_DESK_CONTEXT", False):
        return None
    m_path = getattr(settings, "SECONDARY_DESK_CONTEXT_MODEL_PATH", "")
    p_path = getattr(settings, "SECONDARY_DESK_CONTEXT_PROMPTS_PATH", "")
    if not m_path or not p_path:
        return None
    if _secondary_desk_context_model is not None or _secondary_desk_context_load_failed:
        return _secondary_desk_context_model
    with _model_lock:
        if _secondary_desk_context_model is not None or _secondary_desk_context_load_failed:
            return _secondary_desk_context_model
        try:
            from .desk_context_onnx import DeskContextONNX
            _secondary_desk_context_model = DeskContextONNX(
                m_path,
                p_path,
                intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
            )
        except Exception as exc:
            _secondary_desk_context_load_failed = True
            logger.warning(
                "[pipeline] secondary desk-context model unavailable (%s).",
                exc,
            )
        return _secondary_desk_context_model


@dataclass
class FaceObservation:
    """One student's measurement for one frame, in normalised overlay terms."""
    bbox_norm: list[float]
    face_px: int
    state: AttentionState
    yaw_dev: float = 0.0
    pitch_dev: float = 0.0
    on_task_ratio: Optional[float] = None
    has_gaze: bool = False
    hand_raising: bool = False
    head_on_desk: bool = False


class FrameDistributor:
    """Runs the pipeline for one session. Not shared between sessions."""

    def __init__(self, max_faces: int = 40, config: Optional[AttentionConfig] = None):
        self.max_faces = max_faces
        self.config = config or AttentionConfig.from_settings(settings)
        self.engine = AttentionEngine(self.config)
        self.tracker = FaceTracker(
            iou_threshold=settings.TRACK_IOU_THRESHOLD,
            max_lost_frames=settings.TRACK_MAX_LOST_FRAMES,
        )
        self._gaze_cache: dict[int, tuple[float, float]] = {}
        self._gaze_seen_at: dict[int, int] = {}
        self._desk_context_seen_at: dict[int, int] = {}
        self._ema_boxes: dict[int, tuple[float, float, float, float]] = {}
        self._cal_track_xy: dict[int, list[tuple[float, float]]] = {}
        self._seat_refs: list[tuple[float, float, HeadPose, Optional[float], Optional[float], Optional[float], Optional[float]]] = []
        self._cpu_guard_logged = False
        self._frame_index = 0

    def _stabilize_box(self, track_id: int, det: FaceDetection, alpha: float = 0.35) -> tuple[int, int, int, int]:
        """EMA-smooth tracked face coordinates to suppress +-20px desk-crop jitter at 0 ms cost."""
        prev = self._ema_boxes.get(track_id)
        if prev is None:
            sb = (float(det.x), float(det.y), float(det.w), float(det.h))
        else:
            sb = (
                alpha * det.x + (1.0 - alpha) * prev[0],
                alpha * det.y + (1.0 - alpha) * prev[1],
                alpha * det.w + (1.0 - alpha) * prev[2],
                alpha * det.h + (1.0 - alpha) * prev[3],
            )
        self._ema_boxes[track_id] = sb
        return int(round(sb[0])), int(round(sb[1])), int(round(sb[2])), int(round(sb[3]))

    def start_calibration(self, now: float) -> None:
        self._cal_track_xy.clear()
        self._seat_refs.clear()
        self.engine.start_calibration(now)

    def finish_calibration(self) -> int:
        count = self.engine.finish_calibration()
        self._seat_refs.clear()
        for tid, st in self.engine.students.items():
            pts = self._cal_track_xy.get(tid)
            if st.is_calibrated and st.reference is not None and pts:
                self._seat_refs.append((
                    statistics.median(p[0] for p in pts),
                    statistics.median(p[1] for p in pts),
                    st.reference,
                    st.ref_nose_x,
                    st.ref_nose_y,
                    st.ref_gaze_pitch,
                    st.ref_gaze_yaw,
                ))
        self._cal_track_xy.clear()
        return count

    async def process_frame(self, frame_bgr: np.ndarray, now: float) -> list[FaceObservation]:
        loop = asyncio.get_running_loop()
        h, w = frame_bgr.shape[:2]
        self._frame_index += 1

        detections = await loop.run_in_executor(executor, _get_detector().detect, frame_bgr)
        if not detections:
            # Still age lost tracks on a blank frame — otherwise a student who
            # steps out of view (or a camera drop) never ages out of the
            # tracker or the attention engine, and state_counts keeps
            # reporting their last-seen state as if it were still current.
            self.tracker.update([])
            self._forget_dropped_tracks()
            return []
        detections = sorted(detections, key=lambda d: d.score, reverse=True)[: self.max_faces]

        tracked = self.tracker.update(detections)
        gaze_targets = self._select_gaze_targets(tracked)

        results = await asyncio.gather(*[
            loop.run_in_executor(
                executor, self._analyse_face, frame_bgr, det, track_id in gaze_targets
            )
            for track_id, det in tracked
        ])

        stab_boxes: list[tuple[int, int, int, int]] = []
        seat_ids: list[Optional[int]] = []
        for (track_id, det), res in zip(tracked, results):
            stab_boxes.append(self._stabilize_box(track_id, det))
            x_norm = (det.x + det.w / 2.0) / max(1, w)
            y_norm = (det.y + det.h / 2.0) / max(1, h)
            seat_idx: Optional[int] = None
            if self.engine.is_calibrating:
                self._cal_track_xy.setdefault(track_id, []).append((x_norm, y_norm))
            elif self._seat_refs:
                near_idx = min(
                    range(len(self._seat_refs)),
                    key=lambda si: math.hypot(x_norm - self._seat_refs[si][0], y_norm - self._seat_refs[si][1]),
                )
                sx, sy, rp, rnx, rny, rgp, rgy = self._seat_refs[near_idx]
                if math.hypot(x_norm - sx, y_norm - sy) <= 0.12:
                    seat_idx = near_idx
                    existing = self.engine.students.get(track_id)
                    if existing is None or not existing.is_calibrated:
                        st = self.engine.students.setdefault(
                            track_id, StudentAttention(track_id=track_id)
                        )
                        st.reference = rp
                        st.ref_nose_x = rnx
                        st.ref_nose_y = rny
                        st.ref_gaze_pitch = rgp
                        st.ref_gaze_yaw = rgy
            seat_ids.append(seat_idx)

        min_vis = float(getattr(settings, "MIN_DESK_CROP_VISIBILITY", 0.70))
        desk_clipped_flags = [
            desk_crop_visibility((h, w), sbox) < min_vis for sbox in stab_boxes
        ]
        skip_vlm_tids = {
            tid for (tid, _), clip in zip(tracked, desk_clipped_flags) if clip
        }
        desk_targets = self._select_desk_context_targets(
            tracked, results, skip_track_ids=skip_vlm_tids
        )
        desk_scores: list[Optional[float]] = [None] * len(tracked)
        desk_axes: list[Optional[dict[str, float]]] = [None] * len(tracked)
        sec_desk_scores: list[Optional[float]] = [None] * len(tracked)
        force_fast_flags: list[bool] = [False] * len(tracked)
        if desk_targets:
            clf = self.engine.classifier
            fnames = clf.feature_names if clf is not None else []
            uses_siglip = "siglip_desk_minus_off" in fnames
            uses_primary = any(f in fnames for f in _PRIMARY_VLM_FEATURES)
            uses_primary_axes = ("vlm_desk_minus_phone" in fnames) or ("vlm_desk_minus_other" in fnames)
            target_indices = [i for i, (tid, _) in enumerate(tracked) if tid in desk_targets]
            target_boxes = [stab_boxes[i] for i in target_indices]

            if uses_siglip:
                sig_model = _get_secondary_desk_context_model()
                if sig_model is not None and target_boxes:
                    raw_sig = await loop.run_in_executor(
                        executor, sig_model.score_face_desks_batch, frame_bgr, target_boxes
                    )
                    for i, val in zip(target_indices, raw_sig):
                        sec_desk_scores[i] = val

                if uses_primary:
                    desk_model = _get_desk_context_model()
                    cascade_tau = getattr(clf, "cascade_tau", None)
                    cascade_max_yaw = getattr(clf, "cascade_max_yaw", None)
                    if desk_model is not None and sig_model is not None:
                        if cascade_tau is not None:
                            esc_indices = []
                            for i in target_indices:
                                sig_sc = sec_desk_scores[i]
                                sig_eval = self.engine.center_secondary_vlm_logit(sig_sc)
                                if sig_eval is None or not (0.0 < abs(sig_eval) < cascade_tau):
                                    continue
                                if cascade_max_yaw is not None:
                                    yaw_i = self.engine.preview_abs_dev_yaw(
                                        tracked[i][0], results[i][0], results[i][1], tracked[i][1].size_px
                                    )
                                    if yaw_i is not None and yaw_i >= cascade_max_yaw:
                                        continue
                                esc_indices.append(i)
                        else:
                            esc_indices = list(target_indices)
                        if (
                            esc_indices
                            and not getattr(desk_model, "is_gpu", True)
                            and getattr(desk_model, "model_size_mb", 0.0) > 500.0
                        ):
                            for skipped_i in esc_indices:
                                force_fast_flags[skipped_i] = True
                            esc_indices = []
                            if not self._cpu_guard_logged:
                                self._cpu_guard_logged = True
                                logger.info(
                                    "[pipeline] CPU host routing ambiguous desk crops to fast secondary VLM "
                                    "(primary model %.0f MB > 500 MB).",
                                    desk_model.model_size_mb,
                                )
                        if esc_indices:
                            esc_boxes = [stab_boxes[i] for i in esc_indices]
                            await self._run_primary_desk(
                                loop, desk_model, frame_bgr, esc_indices, esc_boxes,
                                uses_primary_axes, desk_scores, desk_axes,
                            )
                    elif desk_model is None and sig_model is not None:
                        for i in target_indices:
                            force_fast_flags[i] = True
                    elif desk_model is not None:
                        await self._run_primary_desk(
                            loop, desk_model, frame_bgr, target_indices, target_boxes,
                            uses_primary_axes, desk_scores, desk_axes,
                        )
            elif uses_primary:
                desk_model = _get_desk_context_model()
                if desk_model is not None and target_boxes:
                    await self._run_primary_desk(
                        loop, desk_model, frame_bgr, target_indices, target_boxes,
                        uses_primary_axes, desk_scores, desk_axes,
                    )

        observations: list[FaceObservation] = []
        for (track_id, det), res, desk_logit, d_axes, sec_desk_logit, f_fast, d_clipped, s_id in zip(
            tracked, results, desk_scores, desk_axes, sec_desk_scores, force_fast_flags, desk_clipped_flags, seat_ids
        ):
            pose, gaze = res[0], res[1]
            events = res[2] if len(res) > 2 else None

            if gaze is not None:
                self._gaze_cache[track_id] = gaze
                self._gaze_seen_at[track_id] = self._frame_index
            if desk_logit is not None or d_axes is not None or sec_desk_logit is not None:
                self._desk_context_seen_at[track_id] = self._frame_index

            gaze_input = gaze if self.engine._uses_separate_gaze_feature() else self._gaze_cache.get(track_id)
            extra: dict[str, float] = {}
            if f_fast:
                extra["_force_fast"] = 1.0
            if d_clipped:
                extra["_desk_clipped"] = 1.0
            student = self.engine.observe(
                track_id=track_id,
                now=now,
                head_pose=pose,
                gaze=gaze_input,
                face_px=det.size_px,
                yunet_geom=compute_yunet_geometry(det.landmarks),
                extra_features=extra or None,
                desk_context_logit=desk_logit,
                secondary_desk_context_logit=sec_desk_logit,
                desk_context_axes=d_axes,
                seat_id=s_id,
            )

            yaw_dev, pitch_dev = self._deviation(student, pose)
            observations.append(FaceObservation(
                bbox_norm=det.bbox_norm(w, h),
                face_px=det.size_px,
                state=student.state,
                yaw_dev=round(yaw_dev, 1),
                pitch_dev=round(pitch_dev, 1),
                on_task_ratio=student.on_task_ratio(
                    now, self.config.window_seconds, self.config.desk_work_weight
                ),
                has_gaze=(student.ema_gaze_pitch is not None or self._gaze_cache.get(track_id) is not None),
                hand_raising=events.hand_raising if events is not None else False,
                head_on_desk=events.head_on_desk if events is not None else False,
            ))

        self._forget_dropped_tracks()
        return observations

    async def _run_primary_desk(
        self,
        loop,
        desk_model,
        frame_bgr: np.ndarray,
        indices: list[int],
        boxes: list[tuple[int, int, int, int]],
        uses_axes: bool,
        desk_scores: list[Optional[float]],
        desk_axes: list[Optional[dict[str, float]]],
    ) -> None:
        if uses_axes and hasattr(desk_model, "score_face_desks_axes_batch"):
            raw = await loop.run_in_executor(
                executor, desk_model.score_face_desks_axes_batch, frame_bgr, boxes
            )
            for i, val in zip(indices, raw):
                desk_axes[i] = val
                desk_scores[i] = None if val is None else val.get("desk_minus_off")
        else:
            raw = await loop.run_in_executor(
                executor, desk_model.score_face_desks_batch, frame_bgr, boxes
            )
            for i, val in zip(indices, raw):
                desk_scores[i] = val

    def _deviation(self, student, pose: Optional[HeadPose]) -> tuple[float, float]:
        """Angles shown on the overlay are relative to the student's reference."""
        if pose is None:
            return 0.0, 0.0
        reference = student.reference
        if reference is None:
            return pose.yaw, pose.pitch
        smoothed = HeadPose(
            yaw=student.ema_yaw if student.ema_yaw is not None else pose.yaw,
            pitch=student.ema_pitch if student.ema_pitch is not None else pose.pitch,
            roll=0.0,
        )
        return angular_deviation(smoothed, reference)

    def _select_gaze_targets(self, tracked: list[tuple[int, FaceDetection]]) -> set[int]:
        """
        Choose which faces get an eye-gaze pass this frame.

        Eye gaze refines an EMA-smoothed signal read over a multi-second
        window, so every student does not need it every frame. Refreshing the
        stalest few keeps per-frame cost flat as the class grows — a 40-student
        room costs the same as a 10-student one — instead of making throughput
        a function of attendance.
        """
        if _get_gaze_model() is None:
            return set()
        eligible = [
            track_id for track_id, det in tracked
            if det.size_px >= self.config.min_face_px_for_gaze
        ]
        eligible.sort(key=lambda t: self._gaze_seen_at.get(t, -1))
        return set(eligible[: settings.GAZE_REFRESH_BUDGET])

    def _select_desk_context_targets(
        self,
        tracked: list[tuple[int, FaceDetection]],
        results: Optional[list] = None,
        skip_track_ids: Optional[set[int]] = None,
    ) -> set[int]:
        """Carbon-gated round-robin budget for batched visual desk-context scoring."""
        if self.engine.is_calibrating:
            return set()
        clf = self.engine.classifier
        if clf is None:
            return set()
        fnames = clf.feature_names
        uses_siglip = "siglip_desk_minus_off" in fnames
        uses_primary = any(f in fnames for f in _PRIMARY_VLM_FEATURES)
        if not uses_siglip and not uses_primary:
            return set()
        sig_model = _get_secondary_desk_context_model() if uses_siglip else None
        desk_model = _get_desk_context_model() if uses_primary else None
        active_model = sig_model if sig_model is not None else desk_model
        if active_model is None:
            return set()
        budget = max(0, int(getattr(settings, "DESK_CONTEXT_REFRESH_BUDGET", 4)))
        if (
            not getattr(active_model, "is_gpu", True)
            and getattr(active_model, "model_size_mb", 0.0) > 500.0
        ):
            budget = min(budget, 1)
            if not self._cpu_guard_logged:
                self._cpu_guard_logged = True
                logger.info(
                    "[pipeline] CPU host running large desk-context model (%.0f MB); "
                    "capping refresh budget to %d crop/frame to preserve FPS & energy.",
                    active_model.model_size_mb,
                    budget,
                )
        if budget == 0:
            return set()
        candidates: list[int] = []
        for idx, (track_id, det) in enumerate(tracked):
            if skip_track_ids and track_id in skip_track_ids:
                continue
            if results is not None and idx < len(results):
                pose, gaze = results[idx][0], results[idx][1]
                if self.engine.would_be_clear_on_task(track_id, pose, gaze, det.size_px):
                    continue
            elif self.engine.is_clear_on_task_for_carbon_gate(track_id):
                continue
            candidates.append(track_id)
        candidates.sort(key=lambda t: self._desk_context_seen_at.get(t, -1))
        return set(candidates[:budget])

    def _analyse_face(
        self, frame_bgr: np.ndarray, det: FaceDetection, want_gaze: bool
    ):
        """Runs on a worker thread: head pose always, eye gaze when budgeted, optional body events."""
        events = None
        if settings.HEAD_POSE_BACKEND == "sixdrepnet":
            pose = self._pose_sixdrepnet(frame_bgr, det)
        elif settings.HEAD_POSE_BACKEND == "cascade":
            pose = self._pose_mediapipe(frame_bgr, det) or self._pose_sixdrepnet(frame_bgr, det)
        elif settings.HEAD_POSE_BACKEND == "rtmpose_cascade":
            prefer_rtm = det.size_px < int(getattr(settings, "MIN_FACE_PX_FOR_MEDIAPIPE", 40))
            if settings.ENABLE_BODY_EVENTS:
                rtm_pose, events = self._pose_and_events_rtmpose(frame_bgr, det)
                if prefer_rtm and rtm_pose is not None:
                    pose = rtm_pose
                else:
                    pose = self._pose_mediapipe(frame_bgr, det) or rtm_pose
            elif prefer_rtm:
                pose = self._pose_rtmpose(frame_bgr, det) or self._pose_mediapipe(frame_bgr, det)
            else:
                pose = self._pose_mediapipe(frame_bgr, det) or self._pose_rtmpose(frame_bgr, det)
        else:
            pose = self._pose_mediapipe(frame_bgr, det)

        if settings.ENABLE_BODY_EVENTS and events is None:
            _, events = self._pose_and_events_rtmpose(frame_bgr, det)

        gaze = None
        if want_gaze:
            try:
                model = _get_gaze_model()
                if model is not None:
                    result = model.estimate(frame_bgr, det)
                    if result is not None:
                        gaze = (result.yaw, result.pitch)
            except Exception as exc:
                logger.debug("[pipeline] eye gaze failed: %s", exc)

        if settings.ENABLE_BODY_EVENTS:
            return pose, gaze, events
        return pose, gaze

    def _pose_mediapipe(self, frame_bgr: np.ndarray, det: FaceDetection) -> Optional[HeadPose]:
        try:
            crop = _crop_with_margin(frame_bgr, det, margin=0.15)
            if crop is None:
                return None
            result = _get_mp_pipeline().process_crop(crop)
            if not result.facial_transformation_matrixes:
                return None
            return pose_from_matrix(result.facial_transformation_matrixes[0])
        except Exception as exc:
            logger.debug("[pipeline] head pose (mediapipe) failed: %s", exc)
            return None

    def _pose_sixdrepnet(self, frame_bgr: np.ndarray, det: FaceDetection) -> Optional[HeadPose]:
        try:
            model = _get_sixdrepnet_model()
            if model is None:
                return None
            result = model.estimate(frame_bgr, det)
            if result is None:
                return None
            return HeadPose(
                yaw=result.yaw * settings.SIXDREPNET_YAW_SIGN,
                pitch=result.pitch * settings.SIXDREPNET_PITCH_SIGN,
                roll=result.roll,
            )
        except Exception as exc:
            logger.debug("[pipeline] head pose (sixdrepnet) failed: %s", exc)
            return None

    def _pose_rtmpose(self, frame_bgr: np.ndarray, det: FaceDetection) -> Optional[HeadPose]:
        try:
            model = _get_rtmpose_model()
            if model is None:
                return None
            return model.estimate_head_pose(frame_bgr, (det.x, det.y, det.w, det.h))
        except Exception as exc:
            logger.debug("[pipeline] head pose (rtmpose) failed: %s", exc)
            return None

    def _pose_and_events_rtmpose(self, frame_bgr: np.ndarray, det: FaceDetection):
        from .rtmpose_onnx import BodyEvents
        try:
            model = _get_rtmpose_model()
            if model is None:
                return None, BodyEvents()
            return model.predict_pose_and_events(frame_bgr, (det.x, det.y, det.w, det.h))
        except Exception as exc:
            logger.debug("[pipeline] pose+events (rtmpose) failed: %s", exc)
            return None, BodyEvents()

    def _forget_dropped_tracks(self) -> None:
        live = set(self.engine.students) & set(self.tracker._tracks)
        for track_id in list(self._gaze_cache):
            if track_id not in live:
                self._gaze_cache.pop(track_id, None)
                self._gaze_seen_at.pop(track_id, None)
        for track_id in list(self._desk_context_seen_at):
            if track_id not in live:
                self._desk_context_seen_at.pop(track_id, None)
        for track_id in list(self._ema_boxes):
            if track_id not in live:
                self._ema_boxes.pop(track_id, None)
        for track_id in list(self.engine.students):
            if track_id not in self.tracker._tracks:
                self.engine.drop(track_id)

    def aggregate_class_metrics(
        self, observations: list[FaceObservation], now: float, expected_count: Optional[int] = None
    ) -> dict:
        """
        Build the payload that crosses the privacy boundary.

        Everything here is either a class-level aggregate or this frame's
        geometry. No identifier, and nothing that links a box in one frame to a
        box in the next.
        """
        metrics = self.engine.class_metrics(
            now,
            expected_count=expected_count,
            active_track_ids=set(self.tracker.active_track_ids),
        )
        metrics["faces"] = [
            {
                "bbox":          o.bbox_norm,
                "yaw":           o.yaw_dev,
                "pitch":         o.pitch_dev,
                "state":         o.state.value,
                "on_task_ratio": None if o.on_task_ratio is None else round(o.on_task_ratio, 3),
                "measured":      o.state.is_measured,
                "has_gaze":      o.has_gaze,
                **({"hand_raising": o.hand_raising, "head_on_desk": o.head_on_desk}
                   if settings.ENABLE_BODY_EVENTS else {}),
            }
            for o in observations
        ]
        if settings.ENABLE_BODY_EVENTS:
            metrics["hand_raising_count"] = sum(1 for o in observations if o.hand_raising)
            metrics["head_on_desk_count"] = sum(1 for o in observations if o.head_on_desk)
        metrics["detected_count"] = len(observations)
        metrics["gaze_model_loaded"] = _gaze_model is not None
        return metrics


def _crop_with_margin(frame_bgr: np.ndarray, det: FaceDetection, margin: float) -> Optional[np.ndarray]:
    h, w = frame_bgr.shape[:2]
    mx, my = int(det.w * margin), int(det.h * margin)
    x1, y1 = max(0, det.x - mx), max(0, det.y - my)
    x2, y2 = min(w, det.x + det.w + mx), min(h, det.y + det.h + my)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    return crop if crop.size else None
