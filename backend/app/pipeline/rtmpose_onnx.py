"""
Pure-ONNX runtime inference for RTMPose (upper-body COCO keypoints 0..10)
plus a 4-second per-track temporal feature accumulator for hybrid fusion
with SCB5 YOLOv11s behavior detectors.

Zero mmpose/rtmlib/torch dependency at serving time — runs purely on OpenCV +
NumPy + ONNX Runtime.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import statistics
import threading
from typing import Optional

import cv2
import numpy as np

from .head_pose import HeadPose
from .ort_utils import create_ort_session

IMAGENET_MEAN_BGR = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD_BGR = np.array([58.395, 57.12, 57.375], dtype=np.float32)
SIMCC_SPLIT_RATIO = 2.0
UPPER_BODY_KEYPOINTS = 11

# COCO upper-body keypoint indices
KP_NOSE = 0
KP_LEFT_EYE = 1
KP_RIGHT_EYE = 2
KP_LEFT_EAR = 3
KP_RIGHT_EAR = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW = 7
KP_RIGHT_ELBOW = 8
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10

RTMPOSE_FEATURE_NAMES: tuple[str, ...] = (
    "pose_dev_head_x",
    "pose_abs_dev_head_x",
    "pose_dev_head_drop",
    "pose_shoulder_width_ratio",
    "pose_ear_asym",
    "pose_wrist_height",
    "pose_head_motion_std",
    "pose_wrist_motion_std",
)

SCB_SMOOTH_3_FEATURE_NAMES: tuple[str, ...] = (
    "scb_smooth_on_task",
    "scb_smooth_desk_work",
    "scb_smooth_off_task",
)

SCB_SMOOTH_9_FEATURE_NAMES: tuple[str, ...] = (
    "scb_smooth_hand_raising",
    "scb_smooth_read",
    "scb_smooth_write",
    "scb_smooth_bowhead",
    "scb_smooth_turnhead",
    "scb_smooth_discuss",
    "scb_smooth_on_task",
    "scb_smooth_desk_work",
    "scb_smooth_off_task",
)


@dataclass(frozen=True)
class UpperBodyPose:
    """Upper-body keypoints (0..10 in COCO layout) in original image pixels."""

    xy: np.ndarray      # shape (11, 2), float32
    scores: np.ndarray  # shape (11,), float32


def upper_body_bbox_from_face(
    face_box: tuple[int, int, int, int], frame_w: int, frame_h: int
) -> tuple[float, float, float, float]:
    """Expand a YuNet face box (x, y, w, h) to cover head, shoulders, arms, and hands."""
    x, y, w, h = face_box
    w = max(2, int(w))
    h = max(2, int(h))
    x1 = max(0.0, float(x - 1.6 * w))
    y1 = max(0.0, float(y - 0.6 * h))
    x2 = min(float(frame_w), float(x + 2.6 * w))
    y2 = min(float(frame_h), float(y + 3.4 * h))
    if x2 <= x1 + 1.0:
        x2 = min(float(frame_w), x1 + 2.0)
    if y2 <= y1 + 1.0:
        y2 = min(float(frame_h), y1 + 2.0)
    return x1, y1, x2, y2


def bbox_xyxy2cs(
    bbox: tuple[float, float, float, float],
    input_size: tuple[int, int] = (192, 256),
    padding: float = 1.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert xyxy bounding box into aspect-preserved (center, scale)."""
    x1, y1, x2, y2 = bbox
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = max(1.0, float(x2 - x1)) * padding
    bh = max(1.0, float(y2 - y1)) * padding

    w_in, h_in = input_size
    aspect = float(w_in) / float(h_in)
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect

    return (
        np.array([cx, cy], dtype=np.float32),
        np.array([bw, bh], dtype=np.float32),
    )


def top_down_affine(
    frame_bgr: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    input_size: tuple[int, int] = (192, 256),
) -> np.ndarray:
    """Warp crop centered at `center` with span `scale` into `(w_in, h_in)` without distortion."""
    w_in, h_in = input_size
    src = np.array(
        [
            center,
            center + np.array([-0.5 * scale[0], 0.0], dtype=np.float32),
            center + np.array([0.0, -0.5 * scale[1]], dtype=np.float32),
        ],
        dtype=np.float32,
    )
    dst = np.array(
        [
            [0.5 * w_in, 0.5 * h_in],
            [0.0, 0.5 * h_in],
            [0.5 * w_in, 0.0],
        ],
        dtype=np.float32,
    )
    mat = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(frame_bgr, mat, (w_in, h_in), flags=cv2.INTER_LINEAR)


def decode_simcc(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    input_size: tuple[int, int] = (192, 256),
    split_ratio: float = SIMCC_SPLIT_RATIO,
    max_keypoints: int = UPPER_BODY_KEYPOINTS,
) -> UpperBodyPose:
    """Decode 1D SimCC logits/probs back into original image `(x, y)` and confidence."""
    sx = np.asarray(simcc_x, dtype=np.float32)
    sy = np.asarray(simcc_y, dtype=np.float32)
    if sx.ndim == 3:
        sx = sx[0]
    if sy.ndim == 3:
        sy = sy[0]

    n_kp = min(max_keypoints, sx.shape[0], sy.shape[0])
    sx = sx[:n_kp]
    sy = sy[:n_kp]

    x_idx = np.argmax(sx, axis=1)
    y_idx = np.argmax(sy, axis=1)
    x_max = sx[np.arange(n_kp), x_idx]
    y_max = sy[np.arange(n_kp), y_idx]

    scores = np.where(
        (x_max > 0.0) & (y_max > 0.0),
        0.5 * (x_max + y_max),
        np.minimum(x_max, y_max),
    ).astype(np.float32)

    in_xy = np.stack(
        [x_idx.astype(np.float32) / split_ratio, y_idx.astype(np.float32) / split_ratio],
        axis=1,
    )
    wh = np.array([float(input_size[0]), float(input_size[1])], dtype=np.float32)
    xy = (center - 0.5 * scale) + (in_xy / wh) * scale
    return UpperBodyPose(xy=xy.astype(np.float32), scores=scores)


def _ear_asymmetry(scores: np.ndarray) -> float:
    l_ear = max(0.0, float(scores[KP_LEFT_EAR]))
    r_ear = max(0.0, float(scores[KP_RIGHT_EAR]))
    return (l_ear - r_ear) / (l_ear + r_ear + 1e-6)


def head_pose_from_upper_body(
    pose: UpperBodyPose, min_score: float = 0.25
) -> Optional[HeadPose]:
    """
    Estimate approximate head (yaw, pitch) in degrees from COCO keypoints 0..6
    as a fast fallback when MediaPipe FaceLandmarker fails on extreme turns or
    deep downward bowing.
    """
    xy, sc = pose.xy, pose.scores
    if (
        float(sc[KP_NOSE]) < min_score
        or float(sc[KP_LEFT_SHOULDER]) < min_score
        or float(sc[KP_RIGHT_SHOULDER]) < min_score
    ):
        return None

    sh_mid = 0.5 * (xy[KP_LEFT_SHOULDER] + xy[KP_RIGHT_SHOULDER])
    sh_w = max(1.0, float(np.linalg.norm(xy[KP_RIGHT_SHOULDER] - xy[KP_LEFT_SHOULDER])))
    nose_dx = float((xy[KP_NOSE, 0] - sh_mid[0]) / sh_w)
    ear_asym = _ear_asymmetry(sc)

    if float(sc[KP_LEFT_EYE]) >= min_score and float(sc[KP_RIGHT_EYE]) >= min_score:
        eye_mid = 0.5 * (xy[KP_LEFT_EYE] + xy[KP_RIGHT_EYE])
        eye_w = max(1.0, float(np.linalg.norm(xy[KP_RIGHT_EYE] - xy[KP_LEFT_EYE])))
        nose_eye_dx = float((xy[KP_NOSE, 0] - eye_mid[0]) / eye_w)
    else:
        nose_eye_dx = 0.0

    nose_dy = float((xy[KP_NOSE, 1] - sh_mid[1]) / sh_w)
    # Yaw coefficients calibrated against 2,763 paired MediaPipe frames (r=0.936, std ratio=1.659).
    yaw_deg = float(np.clip(74.25 * nose_eye_dx + 57.75 * nose_dx + 33.0 * ear_asym, -90.0, 90.0))
    pitch_deg = float(np.clip(90.0 * (nose_dy + 0.52), -60.0, 75.0))
    return HeadPose(yaw=yaw_deg, pitch=pitch_deg, roll=0.0)


@dataclass(frozen=True)
class BodyEvents:
    """Orthogonal classroom posture/action events extracted from upper-body keypoints."""

    hand_raising: bool = False
    head_on_desk: bool = False
    wrist_height: float = 0.0
    head_drop: float = 0.0


def detect_body_events(
    pose: UpperBodyPose,
    min_kp_score: float = 0.35,
    hand_raise_ratio: float = 0.25,
    head_drop_ratio: float = 0.20,
    eye_drop_ratio: float = 0.08,
) -> BodyEvents:
    """
    Detect explicit body events that 3D head pose alone cannot distinguish:
      - hand_raising: either wrist lifted clearly above the shoulder midpoint
      - head_on_desk: nose and eyes collapsed clearly below the shoulder line
    """
    xy, sc = pose.xy, pose.scores
    if float(sc[KP_LEFT_SHOULDER]) < min_kp_score or float(sc[KP_RIGHT_SHOULDER]) < min_kp_score:
        return BodyEvents()

    sh_mid = 0.5 * (xy[KP_LEFT_SHOULDER] + xy[KP_RIGHT_SHOULDER])
    sh_w = max(1.0, float(np.linalg.norm(xy[KP_RIGHT_SHOULDER] - xy[KP_LEFT_SHOULDER])))

    wrist_heights = [
        float((sh_mid[1] - xy[idx, 1]) / sh_w)
        for idx in (KP_LEFT_WRIST, KP_RIGHT_WRIST)
        if float(sc[idx]) >= min_kp_score
    ]
    max_wrist_h = max(wrist_heights) if wrist_heights else 0.0
    hand_raising = bool(wrist_heights and max_wrist_h >= hand_raise_ratio)

    nose_ok = float(sc[KP_NOSE]) >= min_kp_score
    head_drop = float((xy[KP_NOSE, 1] - sh_mid[1]) / sh_w) if nose_ok else 0.0
    eyes_ok = (
        float(sc[KP_LEFT_EYE]) >= min_kp_score
        and float(sc[KP_RIGHT_EYE]) >= min_kp_score
    )
    eye_mid_y = 0.5 * float(xy[KP_LEFT_EYE, 1] + xy[KP_RIGHT_EYE, 1])
    eye_drop = float((eye_mid_y - sh_mid[1]) / sh_w) if eyes_ok else head_drop
    head_on_desk = bool(
        nose_ok
        and head_drop >= head_drop_ratio
        and (not eyes_ok or eye_drop >= eye_drop_ratio)
    )

    return BodyEvents(
        hand_raising=hand_raising,
        head_on_desk=head_on_desk,
        wrist_height=max_wrist_h,
        head_drop=head_drop,
    )


class RTMPoseONNX:
    """Top-down RTMPose-M SimCC ONNX wrapper operating on YuNet face-expanded boxes."""

    def __init__(
        self,
        onnx_path: str | Path,
        input_size: tuple[int, int] = (192, 256),
        split_ratio: float = SIMCC_SPLIT_RATIO,
        intra_op_threads: int = 4,
    ):
        self._session = create_ort_session(str(onnx_path), intra_op_threads=intra_op_threads)
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [o.name for o in self._session.get_outputs()[:2]]
        self.input_size = input_size
        self.split_ratio = split_ratio
        self._lock = threading.Lock()

    def preprocess(
        self, frame_bgr: np.ndarray, face_box: tuple[int, int, int, int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = frame_bgr.shape[:2]
        bbox = upper_body_bbox_from_face(face_box, w, h)
        center, scale = bbox_xyxy2cs(bbox, input_size=self.input_size)
        warped = top_down_affine(frame_bgr, center, scale, input_size=self.input_size)
        norm = (warped.astype(np.float32) - IMAGENET_MEAN_BGR) / IMAGENET_STD_BGR
        tensor = np.expand_dims(norm.transpose(2, 0, 1), axis=0).astype(np.float32)
        return tensor, center, scale

    def predict_upper_body(
        self, frame_bgr: np.ndarray, face_box: tuple[int, int, int, int]
    ) -> Optional[UpperBodyPose]:
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        tensor, center, scale = self.preprocess(frame_bgr, face_box)
        with self._lock:
            simcc_x, simcc_y = self._session.run(self._output_names, {self._input_name: tensor})
        return decode_simcc(
            simcc_x,
            simcc_y,
            center=center,
            scale=scale,
            input_size=self.input_size,
            split_ratio=self.split_ratio,
        )

    def estimate_head_pose(
        self, frame_bgr: np.ndarray, face_box: tuple[int, int, int, int], min_score: float = 0.25
    ) -> Optional[HeadPose]:
        """Convenience wrapper returning fallback HeadPose degrees for one face box."""
        pose = self.predict_upper_body(frame_bgr, face_box)
        if pose is None:
            return None
        return head_pose_from_upper_body(pose, min_score=min_score)

    def predict_pose_and_events(
        self, frame_bgr: np.ndarray, face_box: tuple[int, int, int, int], min_score: float = 0.25
    ) -> tuple[Optional[HeadPose], BodyEvents]:
        """Run a single RTMPose pass to return both fallback HeadPose and BodyEvents."""
        pose = self.predict_upper_body(frame_bgr, face_box)
        if pose is None:
            return None, BodyEvents()
        return head_pose_from_upper_body(pose, min_score=min_score), detect_body_events(pose)


@dataclass
class _PoseReference:
    shoulder_w: float
    head_x: float
    head_drop: float
    ear_asym: float


@dataclass
class _TrackPoseState:
    cal_samples: list[_PoseReference] = field(default_factory=list)
    reference: Optional[_PoseReference] = None
    head_window: deque[tuple[float, float, float]] = field(default_factory=deque)
    wrist_window: deque[tuple[float, float, float]] = field(default_factory=deque)
    scb_window: deque[tuple[float, dict[str, float]]] = field(default_factory=deque)


def _rms_std_2d(window: deque[tuple[float, float, float]], cutoff: float) -> float:
    while window and window[0][0] < cutoff:
        window.popleft()
    if len(window) < 2:
        return 0.0
    xs = np.array([p[1] for p in window], dtype=np.float64)
    ys = np.array([p[2] for p in window], dtype=np.float64)
    return float(np.sqrt(np.var(xs) + np.var(ys)))


class HybridTemporalTracker:
    """
    Maintains per-student calibration + 4-second rolling motion/behavior windows
    for RTMPose upper-body keypoints (0..10) and optional SCB5 detection outputs.
    """

    def __init__(self, window_seconds: float = 4.0, kp_score_threshold: float = 0.3):
        self.window_seconds = window_seconds
        self.kp_score_threshold = kp_score_threshold
        self._calibrating = False
        self._tracks: dict[int, _TrackPoseState] = {}

    def start_calibration(self) -> None:
        self._calibrating = True
        for st in self._tracks.values():
            st.cal_samples.clear()

    def finish_calibration(self) -> int:
        self._calibrating = False
        calibrated = 0
        for st in self._tracks.values():
            if len(st.cal_samples) < 3:
                continue
            st.reference = _PoseReference(
                shoulder_w=max(1.0, statistics.median([s.shoulder_w for s in st.cal_samples])),
                head_x=statistics.median([s.head_x for s in st.cal_samples]),
                head_drop=statistics.median([s.head_drop for s in st.cal_samples]),
                ear_asym=statistics.median([s.ear_asym for s in st.cal_samples]),
            )
            st.cal_samples.clear()
            calibrated += 1
        return calibrated

    def _fallback_reference(self, face_w: int) -> _PoseReference:
        refs = [st.reference for st in self._tracks.values() if st.reference is not None]
        if refs:
            return _PoseReference(
                shoulder_w=max(1.0, statistics.median([r.shoulder_w for r in refs])),
                head_x=statistics.median([r.head_x for r in refs]),
                head_drop=statistics.median([r.head_drop for r in refs]),
                ear_asym=statistics.median([r.ear_asym for r in refs]),
            )
        return _PoseReference(
            shoulder_w=max(1.0, 2.4 * float(max(1, face_w))),
            head_x=0.0,
            head_drop=-0.45,
            ear_asym=0.0,
        )

    def _update_scb_window(
        self, st: _TrackPoseState, now: float, scb_det_raw: Optional[dict[str, float]]
    ) -> dict[str, float]:
        if scb_det_raw is not None:
            st.scb_window.append((now, dict(scb_det_raw)))
        cutoff = now - self.window_seconds
        while st.scb_window and st.scb_window[0][0] < cutoff:
            st.scb_window.popleft()

        out = {name: 0.0 for name in SCB_SMOOTH_9_FEATURE_NAMES}
        if not st.scb_window:
            return out
        n = float(len(st.scb_window))
        for smooth_name in SCB_SMOOTH_9_FEATURE_NAMES:
            raw_name = "scb_det_" + smooth_name.removeprefix("scb_smooth_")
            out[smooth_name] = sum(float(item[1].get(raw_name, 0.0)) for item in st.scb_window) / n
        return out

    def observe(
        self,
        track_id: int,
        now: float,
        face_box: tuple[int, int, int, int],
        pose: Optional[UpperBodyPose],
        scb_det_raw: Optional[dict[str, float]] = None,
    ) -> dict[str, float]:
        st = self._tracks.setdefault(track_id, _TrackPoseState())
        feats: dict[str, float] = {name: 0.0 for name in RTMPOSE_FEATURE_NAMES}
        feats.update(self._update_scb_window(st, now, scb_det_raw))

        if pose is None:
            return feats

        xy = pose.xy
        sc = pose.scores
        th = self.kp_score_threshold
        nose_ok = float(sc[KP_NOSE]) >= th
        sh_l_ok = float(sc[KP_LEFT_SHOULDER]) >= th
        sh_r_ok = float(sc[KP_RIGHT_SHOULDER]) >= th
        ears_asym = _ear_asymmetry(sc)

        if self._calibrating:
            if nose_ok and sh_l_ok and sh_r_ok:
                sh_mid = 0.5 * (xy[KP_LEFT_SHOULDER] + xy[KP_RIGHT_SHOULDER])
                sh_w = max(1.0, float(np.linalg.norm(xy[KP_RIGHT_SHOULDER] - xy[KP_LEFT_SHOULDER])))
                st.cal_samples.append(
                    _PoseReference(
                        shoulder_w=sh_w,
                        head_x=float((xy[KP_NOSE, 0] - sh_mid[0]) / sh_w),
                        head_drop=float((xy[KP_NOSE, 1] - sh_mid[1]) / sh_w),
                        ear_asym=ears_asym,
                    )
                )
            return feats

        ref = st.reference or self._fallback_reference(face_box[2])
        ref_w = max(1.0, ref.shoulder_w)
        cutoff = now - self.window_seconds

        if nose_ok:
            st.head_window.append((now, float(xy[KP_NOSE, 0] / ref_w), float(xy[KP_NOSE, 1] / ref_w)))
        feats["pose_head_motion_std"] = _rms_std_2d(st.head_window, cutoff)
        feats["pose_ear_asym"] = abs(ears_asym - ref.ear_asym)

        if sh_l_ok and sh_r_ok:
            sh_mid = 0.5 * (xy[KP_LEFT_SHOULDER] + xy[KP_RIGHT_SHOULDER])
            curr_sh_w = max(1.0, float(np.linalg.norm(xy[KP_RIGHT_SHOULDER] - xy[KP_LEFT_SHOULDER])))
            feats["pose_shoulder_width_ratio"] = curr_sh_w / ref_w
            if nose_ok:
                dev_x = float((xy[KP_NOSE, 0] - sh_mid[0]) / ref_w) - ref.head_x
                feats["pose_dev_head_x"] = dev_x
                feats["pose_abs_dev_head_x"] = abs(dev_x)
                feats["pose_dev_head_drop"] = float((xy[KP_NOSE, 1] - sh_mid[1]) / ref_w) - ref.head_drop

            visible_wrists = [idx for idx in (KP_LEFT_WRIST, KP_RIGHT_WRIST) if float(sc[idx]) >= th]
            if visible_wrists:
                best_wrist = min(visible_wrists, key=lambda idx: float(xy[idx, 1]))
                feats["pose_wrist_height"] = float((sh_mid[1] - xy[best_wrist, 1]) / ref_w)
                st.wrist_window.append(
                    (now, float(xy[best_wrist, 0] / ref_w), float(xy[best_wrist, 1] / ref_w))
                )
        else:
            feats["pose_shoulder_width_ratio"] = 1.0

        feats["pose_wrist_motion_std"] = _rms_std_2d(st.wrist_window, cutoff)
        return feats
