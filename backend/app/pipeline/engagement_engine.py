"""
Gaze-only attention model.

This module is the single definition of what "engaged" means. The previous
version was dead code — `frame_distributor` re-inlined its own copy of the
formula — so tuning constants here changed nothing at runtime. Everything now
routes through `AttentionEngine`.

Three decisions shape it:

1. Attention is measured RELATIVE to each student's own calibrated reference,
   not as an absolute cone around the camera axis. A camera-relative test
   confounds seat position with attention: a front-left student looking at the
   board has a large camera-relative yaw and would score as distracted, while
   a back-row student staring at the lens would score as attentive. Working in
   relative terms also cancels the camera-vs-board offset and the pose
   estimator's per-subject bias, which no absolute threshold can reach.

2. Looking DOWN is not the same as looking AWAY. A student reading notes is on
   task; scoring them off-task produces exactly the false negatives a teacher
   will reject. `desk_work` is therefore its own state, and how much it counts
   toward engagement is a weight the teacher-feedback loop fits rather than a
   number we guess.

3. The reported metric is an on-task RATIO over a rolling window, not a
   per-frame binary. Per-student instantaneous gaze at classroom distance is
   not reliable enough to act on frame by frame, and momentary time sampling
   over a window is what classroom-observation practice actually uses.
"""
import os
import statistics
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Optional

from .head_pose import HeadPose, _wrap180, angular_deviation


class AttentionState(str, Enum):
    ON_TASK   = "on_task"
    DESK_WORK = "desk_work"
    OFF_TASK  = "off_task"
    UNKNOWN   = "unknown"

    @property
    def is_measured(self) -> bool:
        """UNKNOWN is excluded from both numerator and denominator."""
        return self is not AttentionState.UNKNOWN


@dataclass(frozen=True)
class AttentionConfig:
    yaw_enter_deg: float = 25.0
    yaw_exit_deg: float = 32.0
    desk_work_pitch_deg: float = 18.0
    desk_work_max_yaw_deg: Optional[float] = None
    up_pitch_off_task_deg: Optional[float] = None
    desk_work_weight: float = 1.0
    ema_alpha: float = 0.4
    window_seconds: float = 20.0
    feature_window_seconds: float = 1.5
    on_task_floor: float = 0.5
    gaze_blend_weight: float = 0.3
    # gaze_onnx.py documents no sign convention of its own (unlike head_pose.py,
    # which fixes one and flags it TODO-unverified). If eval/verify_pose_signs.py
    # — extended to also compare gaze against head pose on the same detections —
    # shows they disagree, flip the matching value to -1.0 here rather than
    # guessing; a wrong sign makes gaze fight head pose instead of refining it.
    gaze_yaw_sign: float = 1.0
    gaze_pitch_sign: float = 1.0
    min_face_px: int = 24
    min_face_px_for_gaze: int = 80
    calibration_seconds: float = 5.0
    enable_room_vlm_calibration: bool = True
    classifier_path: str = ""

    @classmethod
    def from_settings(cls, settings) -> "AttentionConfig":
        config = cls(
            yaw_enter_deg=settings.ATTENTION_YAW_ENTER_DEG,
            yaw_exit_deg=settings.ATTENTION_YAW_EXIT_DEG,
            desk_work_pitch_deg=settings.DESK_WORK_PITCH_DEG,
            desk_work_max_yaw_deg=getattr(settings, "DESK_WORK_MAX_YAW_DEG", None),
            up_pitch_off_task_deg=getattr(settings, "UP_PITCH_OFF_TASK_DEG", None),
            desk_work_weight=settings.DESK_WORK_WEIGHT,
            ema_alpha=settings.EMA_ALPHA,
            window_seconds=settings.ONTASK_WINDOW_SECONDS,
            feature_window_seconds=float(getattr(settings, "FEATURE_WINDOW_SECONDS", 1.5)),
            on_task_floor=settings.ONTASK_FLOOR,
            gaze_blend_weight=settings.GAZE_BLEND_WEIGHT,
            gaze_yaw_sign=settings.GAZE_YAW_SIGN,
            gaze_pitch_sign=settings.GAZE_PITCH_SIGN,
            min_face_px=settings.MIN_FACE_PX,
            min_face_px_for_gaze=settings.MIN_FACE_PX_FOR_GAZE,
            calibration_seconds=settings.CALIBRATION_SECONDS,
            enable_room_vlm_calibration=bool(getattr(settings, "ENABLE_ROOM_VLM_CALIBRATION", True)),
            classifier_path=getattr(settings, "ATTENTION_CLASSIFIER_PATH", "") or "",
        )
        path = getattr(settings, "ATTENTION_CONFIG_PATH", "") or ""
        if path and os.path.exists(path):
            config = cls.from_yaml(path, base=config)
        return config

    @classmethod
    def from_yaml(cls, path: str, base: Optional["AttentionConfig"] = None) -> "AttentionConfig":
        """Overlay a YAML of tuned fields (from eval/sweep.py or tune_from_feedback.py)."""
        import yaml
        current = base or cls()
        with open(path, encoding="utf-8") as fh:
            overrides = yaml.safe_load(fh) or {}
        unknown = set(overrides) - set(current.__dict__)
        if unknown:
            raise ValueError(f"Unknown AttentionConfig keys in {path}: {sorted(unknown)}")
        return replace(current, **overrides)


@dataclass
class StudentAttention:
    """Per-track attention state. One instance per tracked student per session."""
    track_id: int
    reference: Optional[HeadPose] = None
    ref_nose_x: Optional[float] = None
    ref_nose_y: Optional[float] = None
    ema_yaw: Optional[float] = None
    ema_pitch: Optional[float] = None
    ref_gaze_yaw: Optional[float] = None
    ema_gaze_yaw: Optional[float] = None
    ref_gaze_pitch: Optional[float] = None
    ema_gaze_pitch: Optional[float] = None
    last_gaze_t: Optional[float] = None
    ema_desk_context: Optional[float] = None
    ema_desk_context_axes: Optional[dict[str, float]] = None
    last_desk_context_t: Optional[float] = None
    ema_secondary_desk_context: Optional[float] = None
    last_secondary_desk_context_t: Optional[float] = None
    last_obs_t: Optional[float] = None
    ema_probs: Optional[dict[str, float]] = None
    state: AttentionState = AttentionState.UNKNOWN
    _calibration: list[tuple[float, float]] = field(default_factory=list)
    _geom_calibration: list[tuple[float, float]] = field(default_factory=list)
    _gaze_yaw_calibration: list[float] = field(default_factory=list)
    _gaze_pitch_calibration: list[float] = field(default_factory=list)
    _pose_window: deque = field(default_factory=deque)  # (t, dev_yaw, dev_pitch, dev_roll)
    _gaze_window: deque = field(default_factory=deque)  # (t, gaze_dev_pitch)
    _history: deque = field(default_factory=deque)      # (timestamp, AttentionState)

    @property
    def is_calibrated(self) -> bool:
        return self.reference is not None

    def on_task_ratio(self, now: float, window_seconds: float, desk_work_weight: float) -> Optional[float]:
        """
        Fraction of measured samples in the window that were on task.

        None when the window holds no measured sample at all — that student is
        uncovered, which is reported separately rather than being averaged in
        as if it were disengagement.
        """
        self._evict(now, window_seconds)
        measured = [s for _, s in self._history if s.is_measured]
        if not measured:
            return None
        credit = sum(
            1.0 if s is AttentionState.ON_TASK else desk_work_weight if s is AttentionState.DESK_WORK else 0.0
            for s in measured
        )
        return credit / len(measured)

    def _evict(self, now: float, window_seconds: float) -> None:
        cutoff = now - window_seconds
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()


class AttentionEngine:
    """
    Holds per-student attention state for one session.

    Timestamps are passed in rather than read from the clock so the offline
    eval harness can replay a recording at any speed and get identical results.
    """

    def __init__(self, config: AttentionConfig, classifier=None):
        self.config = config
        self.students: dict[int, StudentAttention] = {}
        self._calibrating_until: Optional[float] = None
        self._reset_room_vlm_baselines()
        if classifier is None and config.classifier_path:
            from .attention_classifier import TabularAttentionClassifier

            resolved_path = config.classifier_path
            if not os.path.exists(resolved_path):
                candidate = os.path.abspath(
                    os.path.join(os.path.dirname(__file__), "..", "..", resolved_path)
                )
                if os.path.exists(candidate):
                    resolved_path = candidate
            if os.path.exists(resolved_path):
                classifier = TabularAttentionClassifier.load(resolved_path)
        self.classifier = classifier

    def _reset_room_vlm_baselines(self) -> None:
        """Initialize or clear causal seat-balanced room VLM calibration buffers."""
        self._room_vlm_other_flat: deque[float] = deque(maxlen=4000)
        self._room_vlm_phone_flat: deque[float] = deque(maxlen=4000)
        self._room_siglip_flat: deque[float] = deque(maxlen=4000)
        self._room_vlm_other_by_seat: dict[int, deque[float]] = {}
        self._room_vlm_phone_by_seat: dict[int, deque[float]] = {}
        self._room_siglip_by_seat: dict[int, deque[float]] = {}

    @staticmethod
    def _record_room_vlm_sample(
        flat_buf: deque[float],
        by_seat_buf: dict[int, deque[float]],
        seat_key: int,
        val: float,
    ) -> None:
        fval = float(val)
        flat_buf.append(fval)
        by_seat_buf.setdefault(seat_key, deque(maxlen=1000)).append(fval)

    @staticmethod
    def _room_vlm_baseline(
        flat_buf: deque[float],
        by_seat_buf: dict[int, deque[float]],
    ) -> Optional[float]:
        """Compute seat-balanced resting-desk VLM median baseline when enough samples exist."""
        meds = [float(statistics.median(v)) for v in by_seat_buf.values() if len(v) >= 2]
        if len(meds) >= 2:
            return float(statistics.median(meds))
        if len(flat_buf) >= 5:
            return float(statistics.median(flat_buf))
        return None

    def center_secondary_vlm_logit(self, score: Optional[float]) -> Optional[float]:
        """Center secondary SigLIP desk logit using the room's upright resting-desk baseline."""
        if score is None or not self.config.enable_room_vlm_calibration:
            return score
        base = self._room_vlm_baseline(self._room_siglip_flat, self._room_siglip_by_seat)
        return float(score) - base if base is not None else float(score)

    # ── Calibration ──────────────────────────────────────────────────────────

    def start_calibration(self, now: float) -> None:
        """Begin the "everyone look at the board" window."""
        self._calibrating_until = now + self.config.calibration_seconds
        self._reset_room_vlm_baselines()
        for student in self.students.values():
            student._calibration.clear()
            student._geom_calibration.clear()
            student._gaze_yaw_calibration.clear()
            student._gaze_pitch_calibration.clear()

    @property
    def is_calibrating(self) -> bool:
        return self._calibrating_until is not None

    def finish_calibration(self) -> int:
        """
        Freeze each student's reference pose as the median of their samples.

        Median rather than mean because a student who glanced away mid-window
        should not drag their own reference off the board.
        """
        self._calibrating_until = None
        calibrated = 0
        for student in self.students.values():
            if len(student._geom_calibration) >= 3:
                student.ref_nose_x = statistics.median([g[0] for g in student._geom_calibration])
                student.ref_nose_y = statistics.median([g[1] for g in student._geom_calibration])
                student._geom_calibration.clear()
            if len(student._gaze_yaw_calibration) >= 3:
                student.ref_gaze_yaw = statistics.median(student._gaze_yaw_calibration)
            student._gaze_yaw_calibration.clear()
            if len(student._gaze_pitch_calibration) >= 3:
                student.ref_gaze_pitch = statistics.median(student._gaze_pitch_calibration)
            student._gaze_pitch_calibration.clear()
            if len(student._calibration) < 3:
                continue
            yaws = [y for y, _ in student._calibration]
            pitches = [p for _, p in student._calibration]
            student.reference = HeadPose(
                yaw=statistics.median(yaws), pitch=statistics.median(pitches), roll=0.0
            )
            student._calibration.clear()
            calibrated += 1
        return calibrated

    def _fallback_reference(self) -> Optional[HeadPose]:
        """
        Class-median reference, used for students who arrived after calibration.

        Weaker than a personal reference — it carries that student's seat
        offset — but far better than an absolute camera-relative threshold.
        """
        refs = [s.reference for s in self.students.values() if s.reference is not None]
        if not refs:
            return None
        return HeadPose(
            yaw=statistics.median([r.yaw for r in refs]),
            pitch=statistics.median([r.pitch for r in refs]),
            roll=0.0,
        )

    def _fallback_geom_reference(self) -> Optional[tuple[float, float]]:
        refs = [
            (s.ref_nose_x, s.ref_nose_y)
            for s in self.students.values()
            if s.ref_nose_x is not None and s.ref_nose_y is not None
        ]
        if not refs:
            return None
        return (
            statistics.median([r[0] for r in refs]),
            statistics.median([r[1] for r in refs]),
        )

    def _fallback_gaze_pitch_reference(self) -> Optional[float]:
        refs = [s.ref_gaze_pitch for s in self.students.values() if s.ref_gaze_pitch is not None]
        if not refs:
            return None
        return statistics.median(refs)

    def _fallback_gaze_yaw_reference(self) -> Optional[float]:
        refs = [s.ref_gaze_yaw for s in self.students.values() if s.ref_gaze_yaw is not None]
        if not refs:
            return None
        return statistics.median(refs)

    def _uses_separate_gaze_feature(self) -> bool:
        return bool(
            self.classifier is not None and "gaze_minus_head_pitch" in self.classifier.feature_names
        )

    def is_clear_on_task_for_carbon_gate(self, track_id: int) -> bool:
        """
        Return True when smoothed head pose + calibrated eye gaze already place
        the student clearly on_task (|yaw|<=10, pitch<=2, gaze_pitch<=10), so
        heavy desk-context VLM inference can be skipped safely without losing
        shallow desk_work (e.g. far-side laptops).
        """
        if self.is_calibrating:
            return False
        student = self.students.get(track_id)
        if student is None or student.ema_yaw is None or student.ema_pitch is None:
            return False
        reference = student.reference or self._fallback_reference()
        if reference is None:
            return False
        dev_yaw, dev_pitch = angular_deviation(
            HeadPose(yaw=student.ema_yaw, pitch=student.ema_pitch, roll=0.0), reference
        )
        if abs(dev_yaw) > 10.0 or dev_pitch > 2.0:
            return False
        gaze_ref = (
            student.ref_gaze_pitch
            if student.ref_gaze_pitch is not None
            else self._fallback_gaze_pitch_reference()
        )
        if student.ema_gaze_pitch is None or gaze_ref is None:
            return False
        return (student.ema_gaze_pitch - gaze_ref) <= 10.0

    def _preview_deviation(
        self,
        track_id: int,
        head_pose: Optional[HeadPose],
        gaze: Optional[tuple[float, float]],
        face_px: int,
    ) -> Optional[tuple[float, float]]:
        """Side-effect-free preview of smoothed (dev_yaw, dev_pitch) for current frame."""
        if self.is_calibrating or face_px < self.config.min_face_px:
            return None
        student = self.students.get(track_id)
        if student is None:
            return None
        reference = student.reference or self._fallback_reference()
        if reference is None:
            return None

        ema_yaw = student.ema_yaw
        ema_pitch = student.ema_pitch
        if head_pose is not None:
            if self._uses_separate_gaze_feature():
                yaw, pitch = head_pose.yaw, head_pose.pitch
            else:
                yaw, pitch = self._blend(head_pose, gaze, face_px)
            ema_yaw = _ema(ema_yaw, yaw, self.config.ema_alpha)
            ema_pitch = _ema(ema_pitch, pitch, self.config.ema_alpha)
        if ema_yaw is None or ema_pitch is None:
            return None
        return angular_deviation(HeadPose(yaw=ema_yaw, pitch=ema_pitch, roll=0.0), reference)

    def preview_abs_dev_yaw(
        self,
        track_id: int,
        head_pose: Optional[HeadPose],
        gaze: Optional[tuple[float, float]],
        face_px: int,
    ) -> Optional[float]:
        """Return side-effect-free |dev_yaw| for cascade gating, or None if unavailable."""
        dev = self._preview_deviation(track_id, head_pose, gaze, face_px)
        return None if dev is None else abs(float(dev[0]))

    def would_be_clear_on_task(
        self,
        track_id: int,
        head_pose: Optional[HeadPose],
        gaze: Optional[tuple[float, float]],
        face_px: int,
    ) -> bool:
        """Pure side-effect-free Carbon Gate preview using current frame's (pose, gaze)."""
        dev = self._preview_deviation(track_id, head_pose, gaze, face_px)
        if dev is None:
            return False
        dev_yaw, dev_pitch = dev
        if abs(dev_yaw) > 10.0 or dev_pitch > 2.0:
            return False

        student = self.students.get(track_id)
        if student is None:
            return False
        ema_gp = student.ema_gaze_pitch
        if gaze is not None and face_px >= self.config.min_face_px_for_gaze:
            signed_gp = float(gaze[1] * self.config.gaze_pitch_sign)
            ema_gp = _ema(ema_gp, signed_gp, self.config.ema_alpha)
        gaze_ref = (
            student.ref_gaze_pitch
            if student.ref_gaze_pitch is not None
            else self._fallback_gaze_pitch_reference()
        )
        if ema_gp is None or gaze_ref is None:
            return False
        return (ema_gp - gaze_ref) <= 10.0

    # ── Per-frame observation ────────────────────────────────────────────────

    def _update_pose_and_calibration(
        self,
        track_id: int,
        head_pose: Optional[HeadPose],
        gaze: Optional[tuple[float, float]],
        face_px: int,
        yunet_geom: Optional[tuple[float, float]],
        now: float = 0.0,
    ) -> tuple[StudentAttention, bool]:
        """Update EMA pose and calibration buffers; return (student, ready_to_score)."""
        student = self.students.setdefault(track_id, StudentAttention(track_id=track_id))

        if face_px < self.config.min_face_px:
            return student, False

        if gaze is not None and face_px >= self.config.min_face_px_for_gaze:
            signed_gy = float(gaze[0] * self.config.gaze_yaw_sign)
            signed_gp = float(gaze[1] * self.config.gaze_pitch_sign)
            student.ema_gaze_yaw = _ema(student.ema_gaze_yaw, signed_gy, self.config.ema_alpha)
            student.ema_gaze_pitch = _ema(student.ema_gaze_pitch, signed_gp, self.config.ema_alpha)
            student.last_gaze_t = now
        elif (
            (gaze is None or face_px < self.config.min_face_px_for_gaze)
            and not self.is_calibrating
            and student.last_gaze_t is not None
            and (now - student.last_gaze_t) > 8.0
        ):
            student.ema_gaze_yaw = None
            student.ema_gaze_pitch = None
            student.last_gaze_t = None

        if head_pose is not None:
            if self._uses_separate_gaze_feature():
                yaw, pitch = head_pose.yaw, head_pose.pitch
            else:
                yaw, pitch = self._blend(head_pose, gaze, face_px)
            student.ema_yaw = _ema(student.ema_yaw, yaw, self.config.ema_alpha)
            student.ema_pitch = _ema(student.ema_pitch, pitch, self.config.ema_alpha)

        if self.is_calibrating:
            if head_pose is not None:
                student._calibration.append((student.ema_yaw, student.ema_pitch))
            if yunet_geom is not None:
                student._geom_calibration.append(yunet_geom)
            if student.ema_gaze_yaw is not None:
                student._gaze_yaw_calibration.append(student.ema_gaze_yaw)
            if student.ema_gaze_pitch is not None:
                student._gaze_pitch_calibration.append(student.ema_gaze_pitch)
            return student, False

        return student, True

    def observe(
        self,
        track_id: int,
        now: float,
        head_pose: Optional[HeadPose],
        gaze: Optional[tuple[float, float]] = None,
        face_px: int = 0,
        yunet_geom: Optional[tuple[float, float]] = None,
        extra_features: Optional[dict[str, float]] = None,
        desk_context_logit: Optional[float] = None,
        secondary_desk_context_logit: Optional[float] = None,
        desk_context_axes: Optional[dict[str, float]] = None,
        seat_id: Optional[int] = None,
    ) -> StudentAttention:
        """Fold one frame's measurement for one student into their state."""
        if self.classifier is not None:
            from .attention_classifier import hmm_filter_probs, smooth_class_probs

            student, features = self.extract_features(
                track_id=track_id,
                now=now,
                head_pose=head_pose,
                gaze=gaze,
                face_px=face_px,
                yunet_geom=yunet_geom,
                extra_features=extra_features,
                desk_context_logit=desk_context_logit,
                secondary_desk_context_logit=secondary_desk_context_logit,
                desk_context_axes=desk_context_axes,
                seat_id=seat_id,
            )
            if features is None:
                student.state = AttentionState.UNKNOWN
            else:
                raw_probs = self.classifier.predict_proba(features)
                if getattr(self.classifier, "temporal_filter", "ema") == "hmm":
                    dt = 0.5 if student.last_obs_t is None else max(0.05, min(5.0, float(now - student.last_obs_t)))
                    student.ema_probs = hmm_filter_probs(
                        student.ema_probs,
                        raw_probs,
                        dt=dt,
                        stay_1s=getattr(self.classifier, "hmm_stay_1s", 0.88),
                        gamma=getattr(self.classifier, "hmm_gamma", 0.40),
                    )
                else:
                    student.ema_probs = smooth_class_probs(
                        student.ema_probs, raw_probs, self.config.ema_alpha
                    )
                student.last_obs_t = float(now)
                best_cls, best_p = max(student.ema_probs.items(), key=lambda kv: kv[1])
                student.state = (
                    AttentionState.UNKNOWN
                    if best_p < self.classifier.min_confidence
                    else AttentionState(best_cls)
                )
            student._history.append((now, student.state))
            return student

        # Tier 1 rule-based path (avoids Tier-2 statistics overhead when unused)
        student, ready = self._update_pose_and_calibration(
            track_id, head_pose, gaze, face_px, yunet_geom, now=now
        )
        if not ready or head_pose is None:
            student.state = AttentionState.UNKNOWN
            student._history.append((now, AttentionState.UNKNOWN))
            return student

        reference = student.reference or self._fallback_reference()
        if reference is None:
            student.state = AttentionState.UNKNOWN
            student._history.append((now, AttentionState.UNKNOWN))
            return student

        smoothed = HeadPose(yaw=student.ema_yaw, pitch=student.ema_pitch, roll=0.0)
        student.state = self._classify(smoothed, reference, student.state)
        student._history.append((now, student.state))
        return student

    def extract_features(
        self,
        track_id: int,
        now: float,
        head_pose: Optional[HeadPose],
        gaze: Optional[tuple[float, float]] = None,
        face_px: int = 0,
        yunet_geom: Optional[tuple[float, float]] = None,
        extra_features: Optional[dict[str, float]] = None,
        desk_context_logit: Optional[float] = None,
        secondary_desk_context_logit: Optional[float] = None,
        desk_context_axes: Optional[dict[str, float]] = None,
        seat_id: Optional[int] = None,
    ) -> tuple[StudentAttention, Optional[dict[str, float]]]:
        """
        Update per-student EMA/calibration/temporal state and return a relative
        feature dict (or None during calibration / uncalibrated / sub-floor).
        Shared by both live Tier-2 inference and offline Tier-2 training so
        train and serving features match exactly.
        """
        student, ready = self._update_pose_and_calibration(
            track_id, head_pose, gaze, face_px, yunet_geom, now=now
        )
        if not self.is_calibrating:
            if desk_context_axes is not None:
                # Store latest fresh VLM axes (probabilities are EMA/HMM-smoothed downstream).
                student.ema_desk_context_axes = {k: float(v) for k, v in desk_context_axes.items()}
                if desk_context_logit is None and "desk_minus_off" in desk_context_axes:
                    desk_context_logit = float(desk_context_axes["desk_minus_off"])
                if desk_context_logit is not None:
                    student.ema_desk_context = float(desk_context_logit)
                student.last_desk_context_t = now
            elif desk_context_logit is not None:
                student.ema_desk_context = float(desk_context_logit)
                student.ema_desk_context_axes = None
                student.last_desk_context_t = now
            elif student.last_desk_context_t is not None and (now - student.last_desk_context_t) > 8.0:
                student.ema_desk_context = None
                student.ema_desk_context_axes = None
                student.last_desk_context_t = None

            if secondary_desk_context_logit is not None:
                student.ema_secondary_desk_context = float(secondary_desk_context_logit)
                student.last_secondary_desk_context_t = now
            elif (
                student.last_secondary_desk_context_t is not None
                and (now - student.last_secondary_desk_context_t) > 8.0
            ):
                student.ema_secondary_desk_context = None
                student.last_secondary_desk_context_t = None
        if not ready:
            return student, None

        reference = student.reference or self._fallback_reference()
        geom_ref = (
            (student.ref_nose_x, student.ref_nose_y)
            if student.ref_nose_x is not None and student.ref_nose_y is not None
            else self._fallback_geom_reference()
        )

        if head_pose is None and yunet_geom is None:
            return student, None
        if reference is None and geom_ref is None:
            return student, None

        if yunet_geom is not None and geom_ref is not None:
            dev_nose_x = float(yunet_geom[0] - geom_ref[0])
            dev_nose_y = float(yunet_geom[1] - geom_ref[1])
        else:
            dev_nose_x = 0.0
            dev_nose_y = 0.0

        cutoff = now - float(self.config.feature_window_seconds)
        while student._pose_window and student._pose_window[0][0] < cutoff:
            student._pose_window.popleft()

        if head_pose is not None and reference is not None:
            smoothed = HeadPose(yaw=student.ema_yaw, pitch=student.ema_pitch, roll=head_pose.roll)
            dev_yaw, dev_pitch = angular_deviation(smoothed, reference)
            dev_roll = _wrap180(head_pose.roll - reference.roll)
            prev_sample = student._pose_window[-1] if student._pose_window else None
            delta_yaw = dev_yaw - prev_sample[1] if prev_sample is not None else 0.0
            delta_pitch = dev_pitch - prev_sample[2] if prev_sample is not None else 0.0
            student._pose_window.append((now, dev_yaw, dev_pitch, dev_roll))
            mp_failed = 0.0
        else:
            # MediaPipe dropped out: keep last known smoothed/window pose and signal mp_failed=1.0
            last = student._pose_window[-1] if student._pose_window else None
            dev_yaw = last[1] if last is not None else 0.0
            dev_pitch = last[2] if last is not None else 0.0
            dev_roll = last[3] if last is not None else 0.0
            delta_yaw = 0.0
            delta_pitch = 0.0
            mp_failed = 1.0

        yaws = [p[1] for p in student._pose_window]
        pitches = [p[2] for p in student._pose_window]
        yaw_std_3s = statistics.pstdev(yaws) if len(yaws) >= 2 else 0.0
        pitch_std_3s = statistics.pstdev(pitches) if len(pitches) >= 2 else 0.0
        abs_yaw_max_3s = max((abs(y) for y in yaws), default=abs(dev_yaw))
        pitch_mean_3s = statistics.mean(pitches) if pitches else dev_pitch

        gaze_pitch_ref = (
            student.ref_gaze_pitch
            if student.ref_gaze_pitch is not None
            else self._fallback_gaze_pitch_reference()
        )
        if student.ema_gaze_pitch is not None and gaze_pitch_ref is not None:
            gaze_dev_pitch = float(student.ema_gaze_pitch - gaze_pitch_ref)
            gaze_minus_head_pitch = float(gaze_dev_pitch - dev_pitch)
        else:
            # Without measured eye-in-head pitch (e.g. back-row face_px < 40),
            # assume neutral eye-in-head (gaze follows head pitch) rather than
            # 0.0 deg, which otherwise injects a strong artificial ON_TASK bias.
            gaze_dev_pitch = float(dev_pitch)
            gaze_minus_head_pitch = 0.0

        while student._gaze_window and student._gaze_window[0][0] < cutoff:
            student._gaze_window.popleft()
        student._gaze_window.append((now, gaze_dev_pitch))
        gaze_pitch_mean_3s = float(statistics.mean(v for _, v in student._gaze_window))

        desk_clipped = bool(extra_features and float(extra_features.get("_desk_clipped", 0.0)) > 0.5)
        if (
            self.config.enable_room_vlm_calibration
            and not self.is_calibrating
            and not desk_clipped
            and abs(dev_yaw) < 12.0
            and dev_pitch < 8.0
        ):
            skey = track_id if seat_id is None else int(seat_id)
            if desk_context_axes is not None:
                if "desk_minus_other" in desk_context_axes:
                    self._record_room_vlm_sample(
                        self._room_vlm_other_flat,
                        self._room_vlm_other_by_seat,
                        skey,
                        desk_context_axes["desk_minus_other"],
                    )
                if "desk_minus_phone" in desk_context_axes:
                    self._record_room_vlm_sample(
                        self._room_vlm_phone_flat,
                        self._room_vlm_phone_by_seat,
                        skey,
                        desk_context_axes["desk_minus_phone"],
                    )
            if secondary_desk_context_logit is not None:
                self._record_room_vlm_sample(
                    self._room_siglip_flat,
                    self._room_siglip_by_seat,
                    skey,
                    secondary_desk_context_logit,
                )

        cg = self.is_clear_on_task_for_carbon_gate(track_id)
        vlm_off_val = 0.0 if (cg or student.ema_desk_context is None) else float(student.ema_desk_context)
        if cg:
            vlm_phone_val = 0.0
            vlm_other_val = 0.0
        else:
            axes_d = student.ema_desk_context_axes
            if axes_d and "desk_minus_phone" in axes_d:
                vlm_phone_val = float(axes_d["desk_minus_phone"])
                if self.config.enable_room_vlm_calibration:
                    b_ph = self._room_vlm_baseline(self._room_vlm_phone_flat, self._room_vlm_phone_by_seat)
                    if b_ph is not None:
                        vlm_phone_val -= b_ph
            else:
                vlm_phone_val = vlm_off_val
            if axes_d and "desk_minus_other" in axes_d:
                vlm_other_val = float(axes_d["desk_minus_other"])
                if self.config.enable_room_vlm_calibration:
                    b_ot = self._room_vlm_baseline(self._room_vlm_other_flat, self._room_vlm_other_by_seat)
                    if b_ot is not None:
                        vlm_other_val -= b_ot
            else:
                vlm_other_val = vlm_off_val

        siglip_val = (
            0.0
            if (student.ema_secondary_desk_context is None or cg)
            else float(self.center_secondary_vlm_logit(student.ema_secondary_desk_context))
        )

        gaze_yaw_ref = (
            student.ref_gaze_yaw
            if student.ref_gaze_yaw is not None
            else self._fallback_gaze_yaw_reference()
        )
        if student.ema_gaze_yaw is not None and gaze_yaw_ref is not None:
            abs_gaze_dev_yaw = abs(float(student.ema_gaze_yaw - gaze_yaw_ref))
        else:
            abs_gaze_dev_yaw = abs(dev_yaw)

        feats: dict[str, float] = {
            "abs_dev_yaw":           abs(dev_yaw),
            "dev_yaw":               dev_yaw,
            "dev_pitch":             dev_pitch,
            "abs_dev_roll":          abs(dev_roll),
            "yaw_std_3s":            yaw_std_3s,
            "pitch_std_3s":          pitch_std_3s,
            "abs_yaw_max_3s":        abs_yaw_max_3s,
            "pitch_mean_3s":         pitch_mean_3s,
            "delta_yaw":             delta_yaw,
            "delta_pitch":           delta_pitch,
            "abs_dev_nose_x":        abs(dev_nose_x),
            "dev_nose_y":            dev_nose_y,
            "mp_failed":             mp_failed,
            "yaw_x_pitch":           abs(dev_yaw) * max(0.0, dev_pitch) / 100.0,
            "abs_gaze_dev_yaw":      abs_gaze_dev_yaw,
            "gaze_dev_pitch":        gaze_dev_pitch,
            "gaze_pitch_mean_3s":    gaze_pitch_mean_3s,
            "gaze_minus_head_pitch": gaze_minus_head_pitch,
            "vlm_desk_minus_off":    vlm_off_val,
            "vlm_desk_minus_phone":  vlm_phone_val,
            "vlm_desk_minus_other":  vlm_other_val,
            "siglip_desk_minus_off": siglip_val,
        }
        if extra_features:
            feats.update(extra_features)
        return student, feats

    def _blend(
        self, head_pose: HeadPose, gaze: Optional[tuple[float, float]], face_px: int
    ) -> tuple[float, float]:
        """
        Combine head pose with eye gaze where the face is big enough to trust it.

        Both estimate the same quantity — where the student is looking, in
        camera-relative degrees — so this is a weighted average, not a sum.
        Below the pixel gate the gaze model is reading upsampling artifacts and
        is ignored entirely.
        """
        if gaze is None or face_px < self.config.min_face_px_for_gaze:
            return head_pose.yaw, head_pose.pitch
        w = self.config.gaze_blend_weight
        gaze_yaw, gaze_pitch = gaze
        gaze_yaw *= self.config.gaze_yaw_sign
        gaze_pitch *= self.config.gaze_pitch_sign
        return (
            (1.0 - w) * head_pose.yaw + w * gaze_yaw,
            (1.0 - w) * head_pose.pitch + w * gaze_pitch,
        )

    def _classify(
        self, pose: HeadPose, reference: HeadPose, previous: AttentionState
    ) -> AttentionState:
        dev_yaw, dev_pitch = angular_deviation(pose, reference)

        # Hysteresis: a student already counted as attentive has to swing
        # further to lose it, so borderline poses do not flap frame to frame.
        was_attentive = previous in (AttentionState.ON_TASK, AttentionState.DESK_WORK)
        threshold = self.config.yaw_exit_deg if was_attentive else self.config.yaw_enter_deg

        if abs(dev_yaw) > threshold:
            return AttentionState.OFF_TASK
        if self.config.up_pitch_off_task_deg is not None and dev_pitch < -self.config.up_pitch_off_task_deg:
            return AttentionState.OFF_TASK
        if dev_pitch > self.config.desk_work_pitch_deg:
            if self.config.desk_work_max_yaw_deg is not None and abs(dev_yaw) > self.config.desk_work_max_yaw_deg:
                return AttentionState.OFF_TASK
            return AttentionState.DESK_WORK
        return AttentionState.ON_TASK

    def drop(self, track_id: int) -> None:
        self.students.pop(track_id, None)

    # ── Class-level aggregation ──────────────────────────────────────────────

    def class_metrics(
        self,
        now: float,
        expected_count: Optional[int] = None,
        active_track_ids: Optional[set[int]] = None,
    ) -> dict:
        """
        Aggregate to the class level.

        Reports the mean on-task ratio AND the number of students below the
        floor: a plain mean hides a disengaged minority, which is precisely the
        situation a teacher needs surfaced. Coverage is reported explicitly so
        the dashboard can say "18 of 22 tracked" rather than quietly shrinking
        its own denominator.
        """
        cfg = self.config
        ratios: list[float] = []
        state_counts = {s.value: 0 for s in AttentionState}

        students = [
            st
            for tid, st in self.students.items()
            if active_track_ids is None or tid in active_track_ids
        ]
        for student in students:
            state_counts[student.state.value] += 1
            ratio = student.on_task_ratio(now, cfg.window_seconds, cfg.desk_work_weight)
            if ratio is not None:
                ratios.append(ratio)

        tracked = len(ratios)
        mean_ratio = sum(ratios) / tracked if tracked else 0.0

        return {
            "on_task_ratio":     round(mean_ratio, 4),
            "class_engagement":  round(mean_ratio * 100, 1),
            "tracked_count":     tracked,
            "student_count":     len(students),
            "expected_count":    expected_count,
            "below_floor_count": sum(1 for r in ratios if r < cfg.on_task_floor),
            "engaged_count":     sum(1 for r in ratios if r >= cfg.on_task_floor),
            "state_counts":      state_counts,
            "is_calibrating":    self.is_calibrating,
        }


def _ema(previous: Optional[float], value: float, alpha: float) -> float:
    return value if previous is None else alpha * value + (1.0 - alpha) * previous
