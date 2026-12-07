"""
Face + 5-landmark detection with InsightFace SCRFD ONNX (`scrfd_10g.onnx`).

Drop-in replacement for YuNetDetector returning `FaceDetection` objects with
bbox `(x, y, w, h)`, score, and 5 facial landmarks (right_eye, left_eye, nose,
right_mouth, left_mouth) matching YuNet's landmark order.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Optional

import cv2
import numpy as np

from .ort_utils import create_ort_session
from .yunet_detector import FaceDetection, YuNetDetector, _MODEL_SEARCH_ROOT

logger = logging.getLogger(__name__)


def distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Decode SCRFD center-to-edge distances `(N, 4)` into `[x1, y1, x2, y2]`."""
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Decode SCRFD center-to-landmark offsets `(N, 10)` into `(N, 5, 2)`."""
    n = points.shape[0]
    pts = distance.reshape(n, -1, 2) + points[:, None, :]
    return pts.astype(np.float32)


def decode_scrfd_outputs(
    outputs: list[np.ndarray],
    input_size: tuple[int, int],
    scale: float,
    orig_w: int,
    orig_h: int,
    score_threshold: float = 0.5,
    nms_threshold: float = 0.4,
    strides: tuple[int, ...] = (8, 16, 32),
    num_anchors: int = 2,
    center_cache: Optional[dict[tuple[int, int, int], np.ndarray]] = None,
) -> list[FaceDetection]:
    """Decode raw 9-tensor SCRFD FPN outputs into NMS-filtered `FaceDetection`s."""
    in_w, in_h = input_size
    by_cols_and_rows: dict[int, dict[int, np.ndarray]] = {1: {}, 4: {}, 10: {}}
    for raw in outputs:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] not in by_cols_and_rows:
            continue
        by_cols_and_rows[arr.shape[1]][arr.shape[0]] = arr

    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_kps: list[np.ndarray] = []

    for stride in strides:
        h_grid = max(1, in_h // stride)
        w_grid = max(1, in_w // stride)
        n_rows = h_grid * w_grid * num_anchors
        score_map = by_cols_and_rows[1].get(n_rows)
        bbox_map = by_cols_and_rows[4].get(n_rows)
        if score_map is None or bbox_map is None:
            continue

        scores = score_map.reshape(-1)
        pos = np.where(scores >= score_threshold)[0]
        if len(pos) == 0:
            continue

        key = (h_grid, w_grid, stride)
        if center_cache is not None and key in center_cache:
            anchor_centers = center_cache[key]
        else:
            anchor_centers = np.stack(np.mgrid[:h_grid, :w_grid][::-1], axis=-1).astype(np.float32)
            anchor_centers = (anchor_centers * float(stride)).reshape(-1, 2)
            if num_anchors > 1:
                anchor_centers = np.stack([anchor_centers] * num_anchors, axis=1).reshape(-1, 2)
            if center_cache is not None:
                center_cache[key] = anchor_centers

        pos_centers = anchor_centers[pos]
        boxes = distance2bbox(pos_centers, bbox_map[pos] * float(stride)) / scale
        all_boxes.append(boxes)
        all_scores.append(scores[pos])

        kps_map = by_cols_and_rows[10].get(n_rows)
        if kps_map is not None:
            kps = distance2kps(pos_centers, kps_map[pos] * float(stride)) / scale
        else:
            kps = np.zeros((len(pos), 5, 2), dtype=np.float32)
        all_kps.append(kps)

    if not all_boxes:
        return []

    boxes_cat = np.vstack(all_boxes)
    scores_cat = np.concatenate(all_scores)
    kps_cat = np.vstack(all_kps)

    # Sort descending so cv2 NMS prefers higher confidence reliably
    order = scores_cat.argsort()[::-1]
    boxes_cat = boxes_cat[order]
    scores_cat = scores_cat[order]
    kps_cat = kps_cat[order]

    xywh_nms = [
        [float(b[0]), float(b[1]), float(max(0.0, b[2] - b[0])), float(max(0.0, b[3] - b[1]))]
        for b in boxes_cat
    ]
    keep = cv2.dnn.NMSBoxes(xywh_nms, scores_cat.tolist(), score_threshold, nms_threshold)
    if keep is None or len(keep) == 0:
        return []

    detections: list[FaceDetection] = []
    for idx in np.array(keep).flatten().tolist():
        x1, y1, x2, y2 = boxes_cat[idx]
        ix1 = max(0, int(round(float(x1))))
        iy1 = max(0, int(round(float(y1))))
        ix2 = min(orig_w, int(round(float(x2))))
        iy2 = min(orig_h, int(round(float(y2))))
        bw, bh = ix2 - ix1, iy2 - iy1
        if bw <= 0 or bh <= 0:
            continue
        lm = kps_cat[idx].copy()
        lm[:, 0] = np.clip(lm[:, 0], 0.0, float(orig_w))
        lm[:, 1] = np.clip(lm[:, 1], 0.0, float(orig_h))
        detections.append(
            FaceDetection(
                x=ix1,
                y=iy1,
                w=bw,
                h=bh,
                score=float(scores_cat[idx]),
                landmarks=lm.astype(np.float32),
            )
        )
    return detections


class SCRFDDetector:
    """Thread-safe SCRFD ONNX face detector matching `YuNetDetector.detect()`."""

    def __init__(
        self,
        model_path: str,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        input_size: tuple[int, int] | int = (640, 640),
        intra_op_threads: int = 4,
    ):
        path = model_path if os.path.isabs(model_path) else os.path.join(_MODEL_SEARCH_ROOT, model_path)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"SCRFD model not found at {path}. Run: python scripts/fetch_models.py"
            )

        if isinstance(input_size, int):
            input_size = (input_size, input_size)

        self._session = create_ort_session(path, intra_op_threads=intra_op_threads)
        self._input_name = self._session.get_inputs()[0].name
        self._input_size = (int(input_size[0]), int(input_size[1]))
        self._score_threshold = float(score_threshold)
        self._nms_threshold = float(nms_threshold)
        self._center_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._lock = threading.Lock()
        logger.info("[scrfd] loaded %s (input=%s)", os.path.basename(path), self._input_size)

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        in_w, in_h = self._input_size
        im_ratio = float(h) / float(max(1, w))
        model_ratio = float(in_h) / float(max(1, in_w))
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = max(1, int(round(new_h / im_ratio)))
        else:
            new_w = in_w
            new_h = max(1, int(round(new_w * im_ratio)))
        scale = float(new_h) / float(max(1, h))

        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w, :] = resized
        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True
        )
        with self._lock:
            outputs = self._session.run(None, {self._input_name: blob})
        return decode_scrfd_outputs(
            outputs,
            input_size=self._input_size,
            scale=scale,
            orig_w=w,
            orig_h=h,
            score_threshold=self._score_threshold,
            nms_threshold=self._nms_threshold,
            center_cache=self._center_cache,
        )


def create_face_detector(settings_obj, backend_override: Optional[str] = None):
    """Instantiate SCRFD or YuNet face detector from settings, falling back to YuNet if SCRFD is absent."""
    backend = (backend_override or getattr(settings_obj, "FACE_DETECTOR_BACKEND", "yunet")).lower()
    if backend == "scrfd":
        try:
            in_sz = int(getattr(settings_obj, "SCRFD_INPUT_SIZE", 640))
            return SCRFDDetector(
                model_path=getattr(settings_obj, "SCRFD_MODEL_PATH", "models/face-detection/scrfd_10g.onnx"),
                score_threshold=float(getattr(settings_obj, "SCRFD_SCORE_THRESHOLD", 0.5)),
                nms_threshold=float(getattr(settings_obj, "SCRFD_NMS_THRESHOLD", 0.4)),
                input_size=(in_sz, in_sz),
                intra_op_threads=int(getattr(settings_obj, "ONNX_INTRA_OP_THREADS", 4)),
            )
        except FileNotFoundError as exc:
            logger.warning("[pipeline] %s; falling back to YuNet.", exc)

    return YuNetDetector(
        settings_obj.YUNET_MODEL_PATH,
        score_threshold=settings_obj.YUNET_SCORE_THRESHOLD,
        nms_threshold=settings_obj.YUNET_NMS_THRESHOLD,
        tiling=settings_obj.DETECT_TILING,
        tile_overlap=settings_obj.DETECT_TILE_OVERLAP,
    )
