#!/usr/bin/env python3
"""
Frame-level anonymised posture cross-validation.

    # 1. extract a posture/motion proxy from a recording (and compare in one go)
    python eval/posture_crossval.py extract ../frontend/public/demo/reel.mp4 \
        --out eval/out/reel_proxy.csv \
        --model-scores ../frontend/public/demo/timeline.json

    # 2. re-compare an existing proxy against another model run (no video work)
    python eval/posture_crossval.py compare eval/out/reel_proxy.csv model_scores.csv

What it is for. ReLi scores engagement from head pose against a calibrated
"looking at the board" reference. This script builds an *independent* proxy
from a different signal family — body posture (YOLO-pose / MediaPipe) and
optical-flow motion — and reports how closely the two time series agree. It is
a convergent-validity check, not ground truth: two proxies that agree can still
both be wrong, and a low r can mean the proxy is measuring a different
construct (see the desk-work note on PostureConfig). Per-student labels from
`prepare_annotations.py` remain the accuracy reference.

Privacy. Mirrors the live pipeline's invariant:
  * Every decoded frame has detected faces pixelated in place before any other
    model sees it; the raw pixels are overwritten, not copied.
  * Head regions the pose model finds but YuNet missed (profiles, turned-away
    students) get a second redaction pass before a frame can be written out.
  * Frames exist only as numpy arrays in RAM and are `del`'d after use. Only
    class-level aggregates are written — no per-student rows, no track ids.
  * Trade-off: pixelation also destroys the head keypoints posture depends
    on (measured on the demo reel: head keypoint confidence falls to 0.01-0.2
    and boxes start at the shoulders). `--pose-input raw` runs pose on the
    in-RAM frame and redacts it immediately afterwards, before flow, scoring
    or any write. That is the live pipeline's boundary, but it is weaker than
    "no model ever sees a face", so it is opt-in.
  * `--save-frames` writes anonymised audit JPEGs. They still show bodies and
    clothing, so they go under eval/out/ (gitignored) and are opt-in.

Pose backends. `yolo` (Ultralytics, default) is multi-person and handles small
back-row students at --imgsz 1280. `mediapipe` uses the Tasks PoseLandmarker
with num_poses > 1; it needs no extra install but is markedly weaker on many
small people. The legacy `mp.solutions.pose` is single-person and is therefore
not offered. Both backends emit COCO-17 keypoints so the scoring is shared.
"""
import argparse
import csv
import json
import math
import os
import sys
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Iterator, Optional, Protocol

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import settings                          # noqa: E402
from app.pipeline.yunet_detector import YuNetDetector    # noqa: E402

BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
POSE_MODEL_DIR = os.path.join(BACKEND_ROOT, "models", "pose")
MP_POSE_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)

# COCO-17 keypoint indices (the layout both backends are normalised to)
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10
HEAD_KPS = (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)

# MediaPipe 33-landmark index for each COCO-17 slot
_MP_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

PROXY_COLUMNS = [
    # the five requested columns first, in order
    "timestamp", "anonymized_student_count", "posture_score", "motion_score",
    "aggregate_proxy_score",
    # diagnostics — class-level counts only
    "faces_anonymized", "posture_coverage", "hands_raised", "desk_work_count",
]


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PostureConfig:
    """
    Every threshold here is an assumption until fitted on annotated footage,
    like the attention model's own (`app/config.py`). Distances are in units of
    the student's shoulder width, so they hold from the front row to the back.

    head_down_policy decides what a lowered head means:
      * "desk_work_aware" (default) — head down with a wrist below the shoulders
        and in front of the body counts as desk work and earns
        desk_work_credit. This matches ReLi's own definition, where notebook
        work is engaged (survey: 3.74/5). Without it the proxy disagrees with
        ReLi on every desk-work stretch by construction, and r collapses for a
        reason that has nothing to do with accuracy.
      * "penalize" — classic slump heuristic: head down is low posture.
      * "neutral" — drop the uprightness term; score on facing direction only.
    """
    kp_conf: float = 0.35          # keypoint confidence to trust a keypoint
    upright_lo: float = 0.15       # head rise above shoulders <= this → slumped (0)
    upright_hi: float = 0.55       # head rise >= this → fully upright (1)
    facing_lo: float = 0.15        # nose offset from shoulder midline <= this → facing front (1)
    facing_hi: float = 0.50        # offset >= this → turned away (0)
    hand_raise_margin: float = 0.10  # wrist this far above the higher shoulder = raised
    head_down_policy: str = "desk_work_aware"
    desk_work_credit: float = 0.75
    desk_reach: float = 1.25       # wrist within this many shoulder widths of the midline
    min_scale_frac: float = 0.40   # floor on the scale as a fraction of bbox width (side-on guard)
    w_upright: float = 0.5
    w_facing: float = 0.5


@dataclass
class MotionConfig:
    gap_s: float = 0.5             # flow is measured between t - gap and t
    flow_width: int = 640          # frames are downscaled to this width for flow
    still_below: float = 0.02      # body-heights/sec at or below → fully still (1)
    ceiling: float = 0.25          # body-heights/sec at or above → maximal motion (0)
    # Share of the frame moving > 1 px above which the pair is a cut or a
    # camera move, not students. Demo reel: ~0.60 at clip cuts, <= 0.12 otherwise.
    cut_moving_frac: float = 0.35


@dataclass
class ExtractConfig:
    interval_s: float = 2.0
    start_s: float = 0.0
    max_duration_s: Optional[float] = None
    backend: str = "yolo"
    yolo_weights: str = os.path.join(POSE_MODEL_DIR, "yolo11n-pose.pt")
    imgsz: int = 1280
    person_conf: float = 0.25
    max_people: int = 40
    face_score: float = 0.5
    face_tiling: bool = True
    face_pad: float = 0.35
    anon_mode: str = "pixelate"
    # "anonymized": pose runs on the redacted frame (strict data minimisation).
    # "raw": pose runs on the in-RAM frame first, then it is redacted before
    #   flow, scoring or any write — the same boundary as the live pipeline.
    #   Pixelation destroys head keypoints, so "anonymized" loses the
    #   uprightness/facing signal for most students; see the module docstring.
    pose_input: str = "anonymized"
    roi: Optional[tuple[float, float, float, float]] = None   # normalised x, y, w, h
    min_box_h_frac: float = 0.04
    w_posture: float = 0.7
    w_motion: float = 0.3
    posture: PostureConfig = field(default_factory=PostureConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Frame extraction & data minimisation
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SampleFrames:
    t: float
    frame: np.ndarray              # anonymised by YuNet, unless cfg.pose_input == "raw"
    ref_gray: Optional[np.ndarray]  # anonymised, downscaled, gray; None for t < gap
    faces_anonymized: int          # -1 when the caller still has to anonymise


def iter_samples(video_path: str, cfg: ExtractConfig, anonymizer: "FaceAnonymizer") -> Iterator[SampleFrames]:
    """
    Decode sequentially and yield one sample every interval_s, plus the
    anonymised frame gap_s earlier for motion. Samples are anonymised here
    unless cfg.pose_input == "raw", in which case extract() redacts them
    straight after pose and before anything else touches them.

    Sequential decode instead of CAP_PROP_POS_MSEC seeking: seeking is
    keyframe-approximate on most codecs and would silently misalign the
    timestamps we later join on. Skipped frames are grab()'d, never retrieved,
    so their pixels are never materialised as an array.
    """
    if cfg.motion.gap_s >= cfg.interval_s:
        raise ValueError("motion gap must be shorter than the sampling interval")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    duration = n_frames / fps if n_frames else float("inf")
    if cfg.max_duration_s is not None:
        duration = min(duration, cfg.start_s + cfg.max_duration_s)

    # frame index → ("ref" | "sample", sample time)
    wanted: dict[int, tuple[str, float]] = {}
    t = cfg.start_s
    while t < duration:
        s_idx = int(round(t * fps))
        r_idx = int(round((t - cfg.motion.gap_s) * fps))
        if r_idx >= 0 and r_idx != s_idx:
            wanted[r_idx] = ("ref", t)
        wanted[s_idx] = ("sample", t)
        t = round(t + cfg.interval_s, 6)
    last_idx = max(wanted) if wanted else -1

    ref_gray: Optional[np.ndarray] = None
    idx = 0
    try:
        while idx <= last_idx and cap.grab():
            role = wanted.get(idx)
            if role is not None:
                ok, frame = cap.retrieve()
                if ok:
                    if role[0] == "ref":
                        anonymizer(frame)   # in place: raw pixels are gone after this
                        ref_gray = to_flow_gray(frame, cfg.motion.flow_width)
                        del frame
                    else:
                        n_faces = anonymizer(frame) if cfg.pose_input == "anonymized" else -1
                        yield SampleFrames(role[1], frame, ref_gray, n_faces)
                        del frame
                        ref_gray = None
            idx += 1
    finally:
        cap.release()


class FaceAnonymizer:
    """
    Pixelate every detected face in place.

    YuNet with tiling on: anonymisation is the one place where recall matters
    more than cost, and tiling is what recovers the back rows. The box is
    padded because YuNet's box is tight to the face and hair/ears identify too.
    """

    def __init__(self, cfg: ExtractConfig):
        self._detector = YuNetDetector(
            settings.YUNET_MODEL_PATH,
            score_threshold=cfg.face_score,
            nms_threshold=settings.YUNET_NMS_THRESHOLD,
            tiling=cfg.face_tiling,
        )
        self._pad = cfg.face_pad
        self._mode = cfg.anon_mode

    def __call__(self, frame: np.ndarray) -> int:
        dets = self._detector.detect(frame)
        for d in dets:
            redact(frame, (d.x, d.y, d.w, d.h), self._pad, self._mode)
        return len(dets)


def redact(frame: np.ndarray, box: tuple[float, float, float, float], pad: float, mode: str) -> None:
    """Destroy the pixels in a padded (x, y, w, h) box, in place."""
    h, w = frame.shape[:2]
    x, y, bw, bh = box
    px, py = bw * pad, bh * pad
    x1, y1 = max(0, int(x - px)), max(0, int(y - py))
    x2, y2 = min(w, int(x + bw + px)), min(h, int(y + bh + py))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = frame[y1:y2, x1:x2]
    if mode == "fill":
        roi[:] = 0
    elif mode == "blur":
        k = max(3, (max(x2 - x1, y2 - y1) // 2) | 1)
        roi[:] = cv2.GaussianBlur(roi, (k, k), 0)
    else:
        # ~6 blocks across: no facial structure survives, the head blob does
        blocks = 6
        small = cv2.resize(roi, (blocks, max(1, round(blocks * roi.shape[0] / roi.shape[1]))),
                           interpolation=cv2.INTER_AREA)
        roi[:] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)


def redact_pose_heads(frame: np.ndarray, people: list["Person"], kp_conf: float, mode: str) -> int:
    """Second pass: redact heads the pose model located, including faces YuNet missed."""
    n = 0
    for p in people:
        k = p.kps
        head = [i for i in HEAD_KPS if k[i, 2] >= kp_conf]
        if not head:
            continue
        cx, cy = k[head, 0].mean(), k[head, 1].mean()
        sw = float(np.linalg.norm(k[L_SH, :2] - k[R_SH, :2])) if min(k[L_SH, 2], k[R_SH, 2]) >= kp_conf else 0.0
        size = max(sw * 0.9, (p.bbox[2] - p.bbox[0]) * 0.45, 12.0)
        redact(frame, (cx - size / 2, cy - size / 2, size, size), 0.15, mode)
        n += 1
    return n


def to_flow_gray(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = min(1.0, width / w)
    small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Pose estimation (pluggable)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Person:
    bbox: np.ndarray   # x1, y1, x2, y2 in px
    kps: np.ndarray    # (17, 3): x px, y px, confidence
    score: float


class PoseBackend(Protocol):
    def __call__(self, frame_bgr: np.ndarray) -> list[Person]: ...


class YoloPoseBackend:
    """Ultralytics YOLO-pose. Multi-person, COCO-17 natively."""

    def __init__(self, cfg: ExtractConfig):
        try:
            from ultralytics import YOLO
            from ultralytics.utils.downloads import attempt_download_asset
        except ImportError as e:
            raise SystemExit(
                "ultralytics is not installed. Run: pip install -r eval/requirements-crossval.txt\n"
                "or use --backend mediapipe."
            ) from e
        os.makedirs(os.path.dirname(cfg.yolo_weights), exist_ok=True)
        # Download into backend/models/pose (gitignored) rather than the CWD
        weights = attempt_download_asset(cfg.yolo_weights)
        self._model = YOLO(weights)
        self._imgsz = cfg.imgsz
        self._conf = cfg.person_conf
        self._max = cfg.max_people

    def __call__(self, frame_bgr: np.ndarray) -> list[Person]:
        r = self._model.predict(frame_bgr, imgsz=self._imgsz, conf=self._conf,
                                max_det=self._max, verbose=False)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return []
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        xy = r.keypoints.xy.cpu().numpy()
        conf = (r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None
                else np.ones(xy.shape[:2], np.float32))
        return [
            Person(boxes[i], np.concatenate([xy[i], conf[i][:, None]], axis=1), float(scores[i]))
            for i in range(len(boxes))
        ]


class MediaPipePoseBackend:
    """MediaPipe Tasks PoseLandmarker with num_poses > 1, remapped to COCO-17."""

    def __init__(self, cfg: ExtractConfig):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        path = os.path.join(POSE_MODEL_DIR, "pose_landmarker_full.task")
        if not os.path.exists(path):
            os.makedirs(POSE_MODEL_DIR, exist_ok=True)
            print(f"[pose] downloading {os.path.basename(path)} ...", file=sys.stderr)
            urllib.request.urlretrieve(MP_POSE_URL, path)
        self._mp = mp
        self._landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=cfg.max_people,
            min_pose_detection_confidence=cfg.person_conf,
            min_pose_presence_confidence=cfg.person_conf,
        ))

    def __call__(self, frame_bgr: np.ndarray) -> list[Person]:
        h, w = frame_bgr.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect(image)
        people = []
        for lms in result.pose_landmarks:
            kps = np.array([
                [lms[j].x * w, lms[j].y * h, lms[j].visibility if lms[j].visibility is not None else 1.0]
                for j in _MP_TO_COCO
            ], np.float32)
            x1, y1 = kps[:, 0].min(), kps[:, 1].min()
            x2, y2 = kps[:, 0].max(), kps[:, 1].max()
            people.append(Person(np.array([x1, y1, x2, y2], np.float32), kps, float(kps[:, 2].mean())))
        return people


def make_pose_backend(cfg: ExtractConfig) -> PoseBackend:
    if cfg.backend == "yolo":
        return YoloPoseBackend(cfg)
    if cfg.backend == "mediapipe":
        return MediaPipePoseBackend(cfg)
    raise ValueError(f"unknown pose backend {cfg.backend!r}")


def filter_people(people: list[Person], frame_shape: tuple[int, ...], cfg: ExtractConfig) -> list[Person]:
    """
    Keep students only: drop tiny detections and anything outside the seating
    ROI. The ROI is how the teacher at the front is excluded — otherwise a
    standing, moving, front-facing adult is scored as the most engaged student.
    """
    h, w = frame_shape[:2]
    kept = []
    for p in people:
        x1, y1, x2, y2 = p.bbox
        if (y2 - y1) < cfg.min_box_h_frac * h:
            continue
        if cfg.roi is not None:
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            rx, ry, rw, rh = cfg.roi
            if not (rx <= cx <= rx + rw and ry <= cy <= ry + rh):
                continue
        kept.append(p)
    return _drop_contained(kept)


def _drop_contained(people: list[Person], frac: float = 0.8) -> list[Person]:
    """
    Drop a detection lying mostly inside a larger one. YOLO-pose sometimes adds
    a partial-body box (an arm, a torso half behind a laptop) on a student it
    already has, which would count that student twice.
    """
    area = lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])   # noqa: E731
    order = sorted(people, key=lambda p: area(p.bbox), reverse=True)
    kept: list[Person] = []
    for p in order:
        a = area(p.bbox)
        inside = False
        for q in kept:
            ix = max(0.0, min(p.bbox[2], q.bbox[2]) - max(p.bbox[0], q.bbox[0]))
            iy = max(0.0, min(p.bbox[3], q.bbox[3]) - max(p.bbox[1], q.bbox[1]))
            if a > 0 and ix * iy / a >= frac:
                inside = True
                break
        if not inside:
            kept.append(p)
    return kept


# ─────────────────────────────────────────────────────────────────────────────
# 3. Posture & motion heuristics
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PersonPosture:
    upright: Optional[float]
    facing: Optional[float]
    hand_raised: bool
    desk_work: bool
    score: Optional[float]


def ramp(x: float, lo: float, hi: float) -> float:
    """0 at lo, 1 at hi, linear between, clipped."""
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def person_posture(p: Person, cfg: PostureConfig) -> Optional[PersonPosture]:
    """
    (a) orientation: head rise above the shoulder line (upright vs slumped) and
        nose offset from the shoulder midline (facing the front vs turned);
    (b) hand raise: a wrist above the higher shoulder overrides to 1.0.

    Returns None when both shoulders are not visible: without them there is no
    scale and no reference line, and guessing would inflate the score — the
    same reason ReLi reports such students as `unknown`.
    """
    k = p.kps
    ok = k[:, 2] >= cfg.kp_conf
    if not (ok[L_SH] and ok[R_SH]):
        return None

    sh_mid = (k[L_SH, :2] + k[R_SH, :2]) / 2.0
    sw = float(np.linalg.norm(k[L_SH, :2] - k[R_SH, :2]))
    # Side-on students foreshorten the shoulders toward zero, which would blow
    # every ratio up; floor the scale on the body's bbox width.
    scale = max(sw, cfg.min_scale_frac * float(p.bbox[2] - p.bbox[0]), 1e-3)

    upright = facing = None
    head = [i for i in HEAD_KPS if ok[i]]
    if head:
        rise = (sh_mid[1] - k[head, 1].mean()) / scale     # image y grows downward
        upright = ramp(rise, cfg.upright_lo, cfg.upright_hi)
    if ok[NOSE]:
        offset = abs(k[NOSE, 0] - sh_mid[0]) / scale
        facing = 1.0 - ramp(offset, cfg.facing_lo, cfg.facing_hi)

    wrists = [i for i in (L_WR, R_WR) if ok[i]]
    shoulder_top = min(k[L_SH, 1], k[R_SH, 1])
    hand_raised = any(k[i, 1] < shoulder_top - cfg.hand_raise_margin * scale for i in wrists)

    desk_work = False
    if upright is not None and upright < 0.5:
        if cfg.head_down_policy == "desk_work_aware":
            desk_work = any(
                k[i, 1] > sh_mid[1] and abs(k[i, 0] - sh_mid[0]) <= cfg.desk_reach * scale
                for i in wrists
            )
            if desk_work:
                upright = max(upright, cfg.desk_work_credit)
    if cfg.head_down_policy == "neutral":
        upright = None

    if hand_raised:
        score: Optional[float] = 1.0
    else:
        parts = [(v, wt) for v, wt in ((upright, cfg.w_upright), (facing, cfg.w_facing)) if v is not None]
        score = sum(v * wt for v, wt in parts) / sum(wt for _, wt in parts) if parts else None

    return PersonPosture(upright, facing, hand_raised, desk_work, score)


def flow_magnitude(ref_gray: np.ndarray, cur_gray: np.ndarray, cfg: MotionConfig) -> Optional[np.ndarray]:
    """
    Dense Farneback flow magnitude, with the frame-wide median vector removed so
    small camera shake does not register as the whole class moving. Assumes a
    fixed camera, as the live deployment does.

    Returns None when most of the frame moves at once: that is an edit cut or
    the camera being bumped, and scoring it would read as the whole class
    fidgeting (on the demo reel it dragged motion to ~30 at both clip cuts).
    """
    flow = cv2.calcOpticalFlowFarneback(ref_gray, cur_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    if float((np.linalg.norm(flow, axis=2) > 1.0).mean()) > cfg.cut_moving_frac:
        return None
    flow -= np.median(flow.reshape(-1, 2), axis=0)
    return np.linalg.norm(flow, axis=2)


def person_motion(mag: np.ndarray, p: Person, frame_w: int, gap_s: float) -> Optional[float]:
    """(c) mean flow inside the person's box, in body-heights per second."""
    s = mag.shape[1] / frame_w
    x1, y1, x2, y2 = (int(round(v * s)) for v in p.bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(mag.shape[1], x2), min(mag.shape[0], y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return float(mag[y1:y2, x1:x2].mean()) / (y2 - y1) / gap_s


def motion_to_score(m: float, cfg: MotionConfig) -> float:
    """
    Stillness → 1, large movement → 0. This is the conventional proxy, and it
    is the weakest assumption in the script: writing is low motion (fine), but
    so is staring out of the window, and a hand going up is high motion. Hence
    the lower default weight and the separate hand-raise override in posture.
    """
    return 1.0 - ramp(m, cfg.still_below, cfg.ceiling)


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ProxyRow:
    timestamp: float
    anonymized_student_count: int
    posture_score: Optional[float]           # 0-100
    motion_score: Optional[float]            # 0-100
    aggregate_proxy_score: Optional[float]   # 0-100
    faces_anonymized: int
    posture_coverage: float                  # share of students with a usable posture
    hands_raised: int
    desk_work_count: int


def aggregate_frame(t: float, people: list[Person], postures: list[Optional[PersonPosture]],
                    motions: list[Optional[float]], faces_anonymized: int, cfg: ExtractConfig) -> ProxyRow:
    """
    Class means on a 0-100 scale, to sit on the same axis as ReLi's
    class_engagement. Students with no usable posture are excluded from the
    mean and surfaced through posture_coverage, never scored as engaged.
    """
    p_scores = [pp.score for pp in postures if pp is not None and pp.score is not None]
    m_scores = [motion_to_score(m, cfg.motion) for m in motions if m is not None]

    posture = float(np.mean(p_scores)) if p_scores else None
    motion = float(np.mean(m_scores)) if m_scores else None

    parts = [(v, w) for v, w in ((posture, cfg.w_posture), (motion, cfg.w_motion)) if v is not None]
    # Posture is the primary signal; motion alone is too ambiguous to stand in for it.
    aggregate = (sum(v * w for v, w in parts) / sum(w for _, w in parts)) if posture is not None else None

    pct = lambda v: None if v is None else round(100.0 * v, 2)   # noqa: E731
    return ProxyRow(
        timestamp=round(t, 3),
        anonymized_student_count=len(people),
        posture_score=pct(posture),
        motion_score=pct(motion),
        aggregate_proxy_score=pct(aggregate),
        faces_anonymized=faces_anonymized,
        posture_coverage=round(len(p_scores) / len(people), 3) if people else 0.0,
        hands_raised=sum(1 for pp in postures if pp is not None and pp.hand_raised),
        desk_work_count=sum(1 for pp in postures if pp is not None and pp.desk_work),
    )


def extract(video_path: str, cfg: ExtractConfig, save_frames: Optional[str] = None) -> list[ProxyRow]:
    anonymizer = FaceAnonymizer(cfg)
    pose = make_pose_backend(cfg)
    if save_frames:
        os.makedirs(save_frames, exist_ok=True)

    rows: list[ProxyRow] = []
    for s in iter_samples(video_path, cfg, anonymizer):
        frame = s.frame
        h, w = frame.shape[:2]
        people = filter_people(pose(frame), frame.shape, cfg)
        faces = s.faces_anonymized if s.faces_anonymized >= 0 else anonymizer(frame)
        redact_pose_heads(frame, people, cfg.posture.kp_conf, cfg.anon_mode)

        postures = [person_posture(p, cfg.posture) for p in people]
        mag = (flow_magnitude(s.ref_gray, to_flow_gray(frame, cfg.motion.flow_width), cfg.motion)
               if s.ref_gray is not None else None)
        motions = ([person_motion(mag, p, w, cfg.motion.gap_s) for p in people]
                   if mag is not None else [None] * len(people))
        del mag

        rows.append(aggregate_frame(s.t, people, postures, motions, faces, cfg))
        if save_frames:
            cv2.imwrite(os.path.join(save_frames, f"t{s.t:07.2f}.jpg"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
        del frame, s, people, postures, motions

        r = rows[-1]
        print(f"[extract] t={r.timestamp:6.1f}s  students={r.anonymized_student_count:2d}  "
              f"faces={r.faces_anonymized:2d}  posture={_fmt(r.posture_score)}  "
              f"motion={_fmt(r.motion_score)}  proxy={_fmt(r.aggregate_proxy_score)}", file=sys.stderr)
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Output
# ─────────────────────────────────────────────────────────────────────────────

def write_csv(rows: list[ProxyRow], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PROXY_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in asdict(r).items()})


def read_proxy_csv(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Timestamps and aggregate_proxy_score, dropping rows with no score."""
    ts, ys = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("aggregate_proxy_score"):
                ts.append(float(row["timestamp"]))
                ys.append(float(row["aggregate_proxy_score"]))
    return np.array(ts), np.array(ys)


def write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def _fmt(v: Optional[float]) -> str:
    return "  -  " if v is None else f"{v:5.1f}"


# ─────────────────────────────────────────────────────────────────────────────
# Statistical evaluation
# ─────────────────────────────────────────────────────────────────────────────

def load_model_series(path: str, time_col: str = "timestamp", score_col: str = "score",
                      scale: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Your model's scores as (t seconds, score 0-100).

    * `.json` — a ReLi demo timeline (`render_demo.py` output): uses
      frames[].t / class_engagement and drops calibration ticks and ticks with
      nobody tracked, where ReLi reports 0 meaning "no measurement", not
      "nobody engaged". Comparing against those zeros would be a free win
      for whichever proxy also happens to be low.
    * `.csv` — any file with a time column and a score column.

    scale: multiply scores by this; None = ×100 when every score is ≤ 1.
    """
    if path.lower().endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        frames = data["frames"] if isinstance(data, dict) else data
        pts = [(fr["t"], fr["class_engagement"]) for fr in frames
               if not fr.get("is_calibrating") and fr.get("tracked_count", 1) > 0
               and fr.get("class_engagement") is not None]
    else:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            missing = {time_col, score_col} - set(reader.fieldnames or [])
            if missing:
                raise SystemExit(f"{path}: missing column(s) {sorted(missing)}; "
                                 f"have {reader.fieldnames}. Use --model-time-col/--model-score-col.")
            pts = [(float(r[time_col]), float(r[score_col])) for r in reader if r[score_col] not in ("", None)]
    if not pts:
        raise SystemExit(f"{path}: no usable model scores")

    t, s = np.array(pts, float).T
    order = np.argsort(t)
    t, s = t[order], s[order]
    if scale is None:
        scale = 100.0 if s.max() <= 1.0 else 1.0
    return t, s * scale


def align(proxy_t: np.ndarray, proxy_s: np.ndarray, model_t: np.ndarray, model_s: np.ndarray,
          tolerance_s: float, lag_s: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pair each proxy sample with the last model tick at or before t + lag —
    exactly what the dashboard would be displaying at that moment. Pairs whose
    nearest tick is further than tolerance_s are dropped, not interpolated.

    Positive lag compares the proxy at t with the model at t + lag, i.e. tests
    whether the model reacts *late* (ReLi's EMA and rolling window do lag).
    """
    target = proxy_t + lag_s
    idx = np.searchsorted(model_t, target, side="right") - 1
    keep = (idx >= 0)
    keep &= np.abs(model_t[np.clip(idx, 0, None)] - target) <= tolerance_s
    return proxy_t[keep], model_s[idx[keep]], proxy_s[keep]


def lag1_autocorr(x: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0:
        return 0.0
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def effective_n(x: np.ndarray, y: np.ndarray) -> float:
    """
    Bartlett's approximation for two AR(1) series. Samples 2 s apart from a
    smoothed score are far from independent; the naive pearsonr p-value treats
    45 samples as 45 independent observations and is badly over-confident.
    """
    n = len(x)
    rr = lag1_autocorr(x) * lag1_autocorr(y)
    return float(np.clip(n * (1 - rr) / (1 + rr), 3.0, n))


def block_bootstrap_r(x: np.ndarray, y: np.ndarray, block: int, n_boot: int = 2000,
                      seed: int = 0) -> tuple[float, float]:
    """95% CI for Pearson r by moving-block bootstrap (keeps autocorrelation intact)."""
    n = len(x)
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    rs = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        xb, yb = x[idx], y[idx]
        if np.std(xb) > 0 and np.std(yb) > 0:
            rs.append(np.corrcoef(xb, yb)[0, 1])
    if len(rs) < n_boot * 0.5:
        return float("nan"), float("nan")
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate(model: np.ndarray, proxy: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Pearson r (naive + autocorrelation-adjusted p, block-bootstrap CI), Spearman, MAE, bias, RMSE."""
    from scipy import stats

    n = len(model)
    out: dict = {"n": n}
    diff = model - proxy
    out["mae"] = float(np.mean(np.abs(diff)))
    out["rmse"] = float(np.sqrt(np.mean(diff ** 2)))
    out["bias_model_minus_proxy"] = float(np.mean(diff))
    out["model_mean"], out["proxy_mean"] = float(model.mean()), float(proxy.mean())
    out["model_std"], out["proxy_std"] = float(model.std()), float(proxy.std())

    if n < 3 or model.std() == 0 or proxy.std() == 0:
        # A flat series has no variance to correlate; r is undefined, not 0.
        out.update(pearson_r=None, pearson_p_naive=None, pearson_p_adjusted=None,
                   pearson_ci95=None, spearman_rho=None, n_effective=None,
                   note="r undefined: fewer than 3 pairs or one series is constant")
        return out

    r, p = stats.pearsonr(model, proxy)
    rho, _ = stats.spearmanr(model, proxy)
    n_eff = effective_n(model, proxy)
    t_stat = r * math.sqrt(max(n_eff - 2, 1) / max(1 - r * r, 1e-12))
    p_adj = float(2 * stats.t.sf(abs(t_stat), max(n_eff - 2, 1)))
    block = max(2, round(n ** (1 / 3)))
    lo, hi = block_bootstrap_r(model, proxy, block, n_boot, seed)

    out.update(
        pearson_r=float(r), pearson_p_naive=float(p), pearson_p_adjusted=p_adj,
        pearson_ci95=[lo, hi], spearman_rho=float(rho), n_effective=round(n_eff, 1),
        bootstrap_block=block,
    )
    return out


def compare(proxy_t: np.ndarray, proxy_s: np.ndarray, model_t: np.ndarray, model_s: np.ndarray,
            tolerance_s: float = 1.0, max_lag_s: float = 10.0, lag_step_s: float = 2.0) -> dict:
    """Primary result at lag 0, plus a lag scan as a diagnostic for model latency."""
    _, m, p = align(proxy_t, proxy_s, model_t, model_s, tolerance_s)
    result = {"lag_0": evaluate(m, p), "lag_scan": []}

    lags = np.arange(-max_lag_s, max_lag_s + 1e-9, lag_step_s) if max_lag_s > 0 else []
    for lag in lags:
        _, m_l, p_l = align(proxy_t, proxy_s, model_t, model_s, tolerance_s, float(lag))
        ok = len(m_l) >= 3 and m_l.std() > 0 and p_l.std() > 0
        r_l = float(np.corrcoef(m_l, p_l)[0, 1]) if ok else None
        result["lag_scan"].append({"lag_s": round(float(lag), 2), "n": int(len(m_l)), "pearson_r": r_l})
    scored = [x for x in result["lag_scan"] if x["pearson_r"] is not None]
    result["best_lag"] = max(scored, key=lambda x: x["pearson_r"]) if scored else None
    return result


def print_report(result: dict) -> None:
    e = result["lag_0"]
    # ASCII only: the Windows console is cp1252 and would raise on box-drawing characters
    print("\n== Cross-validation: model vs posture proxy (0-100 scale) ==")
    print(f"  paired samples        n = {e['n']}")
    if e.get("pearson_r") is None:
        print(f"  Pearson r             undefined ({e.get('note')})")
    else:
        lo, hi = e["pearson_ci95"]
        print(f"  Pearson r             {e['pearson_r']:+.3f}   95% block-bootstrap CI [{lo:+.3f}, {hi:+.3f}]")
        print(f"  p (naive / adjusted)  {e['pearson_p_naive']:.3g} / {e['pearson_p_adjusted']:.3g}"
              f"   (n_eff ~ {e['n_effective']})")
        print(f"  Spearman rho          {e['spearman_rho']:+.3f}")
    print(f"  MAE                   {e['mae']:.2f} points")
    print(f"  RMSE                  {e['rmse']:.2f} points")
    print(f"  bias (model - proxy)  {e['bias_model_minus_proxy']:+.2f} points")
    print(f"  means  model / proxy  {e['model_mean']:.1f} / {e['proxy_mean']:.1f}")
    if result.get("best_lag"):
        b = result["best_lag"]
        print(f"  best lag              {b['lag_s']:+.1f}s  (r = {b['pearson_r']:+.3f}, n = {b['n']})")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _add_compare_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model-time-col", default="timestamp")
    ap.add_argument("--model-score-col", default="score")
    ap.add_argument("--model-scale", type=float, default=None,
                    help="multiply model scores by this (default: x100 if all scores <= 1)")
    ap.add_argument("--tolerance", type=float, default=1.0,
                    help="max seconds between a proxy sample and the model tick it is paired with")
    ap.add_argument("--max-lag", type=float, default=10.0, help="lag scan range in seconds (0 = off)")


def _run_compare(proxy_csv: str, model_path: str, args, out_json: str, extra: Optional[dict] = None) -> None:
    pt, ps = read_proxy_csv(proxy_csv)
    mt, ms = load_model_series(model_path, args.model_time_col, args.model_score_col, args.model_scale)
    result = compare(pt, ps, mt, ms, args.tolerance, args.max_lag,
                     lag_step_s=float(np.median(np.diff(pt))) if len(pt) > 1 else 2.0)
    print_report(result)
    payload = {"proxy_csv": proxy_csv, "model_scores": model_path, **(extra or {}), "evaluation": result}
    write_json(out_json, payload)

    # The lag-0 pairs the statistics were computed on, one row per timestamp:
    # the file to hand to anyone re-checking the numbers independently.
    pairs_csv = os.path.splitext(out_json)[0] + "_pairs.csv"
    t, m, p = align(pt, ps, mt, ms, args.tolerance)
    with open(pairs_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "model_score", "proxy_score"])
        writer.writerows(zip(t.round(3), m.round(2), p.round(2)))
    print(f"\n[compare] wrote {out_json} and {pairs_csv}", file=sys.stderr)


def _parse_roi(s: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    if not s:
        return None
    vals = tuple(float(v) for v in s.split(","))
    if len(vals) != 4 or not all(0 <= v <= 1 for v in vals):
        raise argparse.ArgumentTypeError("--roi takes four normalised numbers: x,y,w,h")
    return vals  # type: ignore[return-value]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract", help="video -> anonymised posture/motion proxy CSV + JSON")
    ex.add_argument("video")
    ex.add_argument("--out", default="eval/out/posture_proxy.csv", help="proxy CSV; a .json sits beside it")
    ex.add_argument("--interval", type=float, default=2.0, help="seconds between sampled frames")
    ex.add_argument("--start", type=float, default=0.0)
    ex.add_argument("--max-duration", type=float, default=None)
    ex.add_argument("--backend", choices=["yolo", "mediapipe"], default="yolo")
    ex.add_argument("--yolo-weights", default=ExtractConfig.yolo_weights,
                    help="YOLO-pose weights; a known name (e.g. yolov8n-pose.pt) auto-downloads")
    ex.add_argument("--imgsz", type=int, default=1280, help="YOLO input size; 1280 keeps back rows")
    ex.add_argument("--roi", type=str, default=None,
                    help="seating area as normalised x,y,w,h — excludes the teacher")
    ex.add_argument("--anon-mode", choices=["pixelate", "blur", "fill"], default="pixelate")
    ex.add_argument("--pose-input", choices=["anonymized", "raw"], default="anonymized",
                    help="frame pose sees: redacted (strict) or in-RAM raw, redacted right after")
    ex.add_argument("--motion-gap", type=float, default=0.5)
    ex.add_argument("--head-down-policy", choices=["desk_work_aware", "penalize", "neutral"],
                    default="desk_work_aware")
    ex.add_argument("--w-posture", type=float, default=0.7)
    ex.add_argument("--w-motion", type=float, default=0.3)
    ex.add_argument("--save-frames", default=None,
                    help="write anonymised audit JPEGs here (keep under eval/out/, never commit)")
    ex.add_argument("--model-scores", default=None,
                    help="also compare against this model output (.json ReLi timeline or .csv)")
    _add_compare_args(ex)

    cp = sub.add_parser("compare", help="proxy CSV vs model scores -> r, MAE")
    cp.add_argument("proxy_csv")
    cp.add_argument("model_scores")
    cp.add_argument("--out", default=None, help="JSON report (default: beside the proxy CSV)")
    _add_compare_args(cp)

    args = ap.parse_args()

    if args.cmd == "extract":
        cfg = ExtractConfig(
            interval_s=args.interval, start_s=args.start, max_duration_s=args.max_duration,
            backend=args.backend, yolo_weights=args.yolo_weights, imgsz=args.imgsz,
            roi=_parse_roi(args.roi), anon_mode=args.anon_mode, pose_input=args.pose_input,
            w_posture=args.w_posture, w_motion=args.w_motion,
            posture=PostureConfig(head_down_policy=args.head_down_policy),
            motion=MotionConfig(gap_s=args.motion_gap),
        )
        rows = extract(args.video, cfg, args.save_frames)
        write_csv(rows, args.out)
        base = os.path.splitext(args.out)[0]
        write_json(base + ".json", {"video": args.video, "config": asdict(cfg),
                                    "rows": [asdict(r) for r in rows]})
        print(f"[extract] wrote {args.out} and {base}.json ({len(rows)} samples)", file=sys.stderr)
        if args.model_scores:
            _run_compare(args.out, args.model_scores, args, base + "_compare.json",
                         {"video": args.video, "config": asdict(cfg)})
    else:
        out = args.out or os.path.splitext(args.proxy_csv)[0] + "_compare.json"
        _run_compare(args.proxy_csv, args.model_scores, args, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
