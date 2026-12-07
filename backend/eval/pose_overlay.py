#!/usr/bin/env python3
"""
Demo-only body-pose overlay.

Runs MediaPipe PoseLandmarker (lite) on a crop expanded from a face box and
returns 33 landmarks in full-frame pixel coordinates, plus the few posture
readings the demo overlay needs.

Why a per-student crop. Full-frame multi-person pose is weak on this footage:
with five front-row students it finds two to four of them, because the bodies
overlap and the detector has no identity to anchor on. The face boxes already
carry that identity, and a crop of one student gives the landmarker an
unambiguous subject. Measured on the annotated clips: 98-100% of students found
per crop, versus 40-80% full-frame.

Scope. This is NOT part of the serving pipeline. It exists so
`render_demo.py` can draw the skeleton and show the moments where facial
landmarks are lost but the body is still trackable. Nothing here is imported by
`app/`, and no keypoint leaves the renderer — the MP4 is the only output.

Model. `pose_landmarker_lite` (Apache-2.0, ~5.5 MB), auto-downloaded next to
the full model. Lite was both faster and more robust on these crops than full:
98-100% detection at ~165 ms per student, versus 78-100% at ~205 ms. It needs
no dependency the backend does not already ship.
"""
from __future__ import annotations

import os
import threading
import urllib.request
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

MODEL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models", "pose")
)
MODEL_NAME = "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

# MediaPipe pose landmark indices we use.
NOSE = 0
L_SH, R_SH = 11, 12
L_EL, R_EL = 13, 14
L_WR, R_WR = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANK, R_ANK = 27, 28

# Skeleton edges. Nose-to-shoulder stands in for a neck; the model has no neck
# landmark. Legs are included because the front row is framed full-body.
EDGES = (
    (NOSE, L_SH), (NOSE, R_SH),
    (L_SH, R_SH),
    (L_SH, L_EL), (L_EL, L_WR),
    (R_SH, R_EL), (R_EL, R_WR),
    (L_SH, L_HIP), (R_SH, R_HIP), (L_HIP, R_HIP),
    (L_HIP, L_KNEE), (L_KNEE, L_ANK),
    (R_HIP, R_KNEE), (R_KNEE, R_ANK),
)

MIN_VIS = 0.35          # landmark confidence to draw or trust
INPUT_PX = 256          # PoseLandmarker's native input size

# Crop around the face box, in face-widths / face-heights. Wide enough for both
# shoulders and the arms, tall enough for the desk and the hips. Clipped to the
# frame, so a student at the bottom edge still works.
PAD_X = 1.2
PAD_TOP = 0.6
PAD_BOTTOM = 5.0


@dataclass(frozen=True)
class Posture:
    """Scale-free readings, in shoulder widths, so they hold across the room."""
    nose_ratio: float       # signed nose offset from the shoulder midline
    rise: float             # nose above the shoulder line
    shoulder_width: float   # px, for diagnostics only
    hand_raised: bool
    desk_work: bool


@dataclass(frozen=True)
class BodyPose:
    points: np.ndarray        # (33, 2) frame pixels
    visibility: np.ndarray    # (33,)
    posture: Optional[Posture]


_model_lock = threading.Lock()
_model_cache: dict[str, object] = {}


def _model_path() -> str:
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, MODEL_NAME)
    if not os.path.exists(path):
        print(f"[pose] downloading {MODEL_NAME} ...", flush=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def _load_landmarker():
    """Process-wide singleton, behind a lock like the live pipeline's models."""
    with _model_lock:
        landmarker = _model_cache.get(MODEL_NAME)
        if landmarker is None:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            landmarker = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=_model_path()),
                    running_mode=vision.RunningMode.IMAGE,
                    num_poses=1,
                    min_pose_detection_confidence=0.2,
                    min_pose_presence_confidence=0.2,
                )
            )
            _model_cache[MODEL_NAME] = landmarker
        return landmarker


def _posture(points: np.ndarray, visibility: np.ndarray) -> Optional[Posture]:
    """
    Shoulder-relative posture, the same construction as
    `posture_crossval.person_posture`, minus the motion term.

    Returns None when both shoulders or the nose are not visible: without them
    there is no scale and no midline, and guessing would invent a state.
    """
    if min(visibility[NOSE], visibility[L_SH], visibility[R_SH]) < MIN_VIS:
        return None

    sh_mid = (points[L_SH] + points[R_SH]) / 2.0
    shoulder_width = float(np.linalg.norm(points[L_SH] - points[R_SH]))
    if shoulder_width < 1e-3:
        return None

    nose = points[NOSE]
    nose_ratio = float((nose[0] - sh_mid[0]) / shoulder_width)
    rise = float((sh_mid[1] - nose[1]) / shoulder_width)

    wrists = [i for i in (L_WR, R_WR) if visibility[i] >= MIN_VIS]
    shoulder_top = min(points[L_SH][1], points[R_SH][1])
    hand_raised = any(
        points[i][1] < shoulder_top - 0.10 * shoulder_width for i in wrists
    )
    head_down = rise < 0.35
    desk_work = head_down and any(
        points[i][1] > sh_mid[1]
        and abs(points[i][0] - sh_mid[0]) <= 1.25 * shoulder_width
        for i in wrists
    )

    return Posture(
        nose_ratio=nose_ratio,
        rise=rise,
        shoulder_width=shoulder_width,
        hand_raised=bool(hand_raised),
        desk_work=bool(desk_work),
    )


class BodyPoseEstimator:
    """Per-student body pose from a face box. Single-threaded, demo use."""

    def estimate(self, frame: np.ndarray, det) -> Optional[BodyPose]:
        h, w = frame.shape[:2]
        x1 = max(0, int(det.x - PAD_X * det.w))
        x2 = min(w, int(det.x + (1.0 + PAD_X) * det.w))
        y1 = max(0, int(det.y - PAD_TOP * det.h))
        y2 = min(h, int(det.y + (1.0 + PAD_BOTTOM) * det.h))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None

        crop = frame[y1:y2, x1:x2]
        resized = cv2.resize(crop, (INPUT_PX, INPUT_PX), interpolation=cv2.INTER_AREA)

        import mediapipe as mp

        landmarker = _load_landmarker()
        result = landmarker.detect(
            mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(resized, cv2.COLOR_BGR2RGB),
            )
        )
        if not result.pose_landmarks:
            return None

        lms = result.pose_landmarks[0]
        cw, ch = x2 - x1, y2 - y1
        points = np.array(
            [[lm.x * cw + x1, lm.y * ch + y1] for lm in lms], dtype=np.float32
        )
        visibility = np.array(
            [lm.visibility if lm.visibility is not None else 0.0 for lm in lms],
            dtype=np.float32,
        )
        return BodyPose(points=points, visibility=visibility, posture=_posture(points, visibility))


def draw_skeleton(frame: np.ndarray, body: BodyPose, colour: tuple[int, int, int],
                  emphasis: bool = False) -> None:
    """
    Draw the visible bones. `emphasis` thickens the lines for the student whose
    state came from the body rather than the face, so the audience can see
    which signal is doing the work.
    """
    pts, vis = body.points, body.visibility
    thickness = 3 if emphasis else 2
    for a, b in EDGES:
        if vis[a] < MIN_VIS or vis[b] < MIN_VIS:
            continue
        cv2.line(
            frame,
            (int(pts[a][0]), int(pts[a][1])),
            (int(pts[b][0]), int(pts[b][1])),
            colour,
            thickness,
            cv2.LINE_AA,
        )
    for i in (NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP):
        if vis[i] < MIN_VIS:
            continue
        cv2.circle(frame, (int(pts[i][0]), int(pts[i][1])), 3, colour, -1, cv2.LINE_AA)
