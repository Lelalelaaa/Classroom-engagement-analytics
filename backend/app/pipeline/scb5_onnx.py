"""
Pure-ONNX runtime inference for Tier 3 SCB5 student behavior models.

Supports:
  - Setup B: SCB5CropClassifierONNX (unified 6-class YOLO11s-cls on upper-body crops)
  - Setup A: SCB5DetectorONNX (3 high-res 1280px YOLO11s detectors mapped onto student zones)

Zero ultralytics/torch dependency at serving time — runs purely on OpenCV +
NumPy + ONNX Runtime and outputs per-student feature dicts that plug directly
into AttentionEngine(..., extra_features=...).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

# Upper-body expansion factors relative to a YuNet face box (x, y, w, h)
BODY_PAD_X = 1.35
BODY_PAD_TOP = 0.45
BODY_PAD_BOTTOM = 2.80

DEFAULT_SIX_CLASSES = ("BowHead", "TurnHead", "discuss", "hand-raising", "read", "write")

# Mapping from SCB5 behavior labels -> ReLi's 3 engagement groups
SCB_ON_TASK_CLASSES = ("hand-raising",)
SCB_DESK_WORK_CLASSES = ("read", "write", "BowHead")
SCB_OFF_TASK_CLASSES = ("TurnHead", "discuss")


@dataclass(frozen=True)
class BehaviorDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    score: float


def upper_body_box(
    face_box: tuple[int, int, int, int], frame_w: int, frame_h: int
) -> tuple[int, int, int, int]:
    """Expand a face box (x, y, w, h) to cover head + torso + desk arms."""
    x, y, w, h = face_box
    x1 = max(0, int(round(x - BODY_PAD_X * w)))
    x2 = min(frame_w, int(round(x + (1.0 + BODY_PAD_X) * w)))
    y1 = max(0, int(round(y - BODY_PAD_TOP * h)))
    y2 = min(frame_h, int(round(y + (1.0 + BODY_PAD_BOTTOM) * h)))
    return x1, y1, x2, y2


def load_class_names(metrics_json_path: str | Path, fallback: tuple[str, ...]) -> list[str]:
    p = Path(metrics_json_path)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        names = data.get("names")
        if isinstance(names, list) and names:
            return [str(n) for n in names]
    return list(fallback)


def collapse_scb_probs(raw_probs: dict[str, float], prefix: str) -> dict[str, float]:
    """Summarize 6 behavior scores into 3 ReLi-aligned Tier 3 features."""
    on_task = max((raw_probs.get(c, 0.0) for c in SCB_ON_TASK_CLASSES), default=0.0)
    desk_work = max((raw_probs.get(c, 0.0) for c in SCB_DESK_WORK_CLASSES), default=0.0)
    off_task = max((raw_probs.get(c, 0.0) for c in SCB_OFF_TASK_CLASSES), default=0.0)
    return {
        f"{prefix}_on_task":   float(on_task),
        f"{prefix}_desk_work": float(desk_work),
        f"{prefix}_off_task":  float(off_task),
    }


def _safe_key(name: str) -> str:
    return name.lower().replace("-", "_").replace(" ", "_")


class SCB5CropClassifierONNX:
    """Runs the unified 6-class YOLO11s-cls ONNX model on one student's upper-body crop."""

    def __init__(
        self,
        onnx_path: str | Path,
        class_names: Optional[list[str]] = None,
        imgsz: int = 224,
        intra_op_threads: int = 4,
    ):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, intra_op_threads)
        self._session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        self._imgsz = imgsz
        self.class_names = list(class_names or DEFAULT_SIX_CLASSES)

    def preprocess_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(crop_bgr, (self._imgsz, self._imgsz), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.expand_dims(rgb.transpose(2, 0, 1), 0).astype(np.float32)

    def predict_crop(self, crop_bgr: np.ndarray) -> dict[str, float]:
        if crop_bgr is None or crop_bgr.size == 0:
            return {c: 0.0 for c in self.class_names}
        out = self._session.run([self._output_name], {self._input_name: self.preprocess_crop(crop_bgr)})[0]
        vec = np.asarray(out, dtype=np.float64).reshape(-1)
        # Ultralytics YOLO-cls ONNX outputs softmax probabilities directly; re-normalize if logits
        if vec.min() < 0.0 or not np.isclose(vec.sum(), 1.0, atol=1e-2):
            e = np.exp(vec - np.max(vec))
            vec = e / np.sum(e)
        return {name: float(p) for name, p in zip(self.class_names, vec)}

    def predict_student(
        self, frame_bgr: np.ndarray, face_box: tuple[int, int, int, int]
    ) -> dict[str, float]:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = upper_body_box(face_box, w, h)
        if x2 - x1 < 8 or y2 - y1 < 8:
            probs = {c: 0.0 for c in self.class_names}
        else:
            probs = self.predict_crop(frame_bgr[y1:y2, x1:x2])

        feats = {f"scb_cls_{_safe_key(c)}": float(probs.get(c, 0.0)) for c in self.class_names}
        feats.update(collapse_scb_probs(probs, prefix="scb_cls"))
        return feats


def letterbox_image(
    frame_bgr: np.ndarray, imgsz: int
) -> tuple[np.ndarray, float, float, float]:
    """Resize with aspect ratio preserved + gray (114) padding to (imgsz, imgsz)."""
    h, w = frame_bgr.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (imgsz - new_w) / 2.0
    pad_h = (imgsz - new_h) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    canvas = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    if canvas.shape[:2] != (imgsz, imgsz):
        canvas = cv2.resize(canvas, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, float(left), float(top)


def decode_yolo11_detections(
    raw_output: np.ndarray,
    class_names: list[str],
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_w: int,
    orig_h: int,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> list[BehaviorDetection]:
    """
    Decode Ultralytics YOLO11 detection ONNX output of shape (1, 4+nc, N)
    into original-frame BehaviorDetections after NMS.
    """
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] < 5:
        return []
    preds = arr.T  # (N, 4 + nc)

    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(preds)), cls_ids]
    keep_mask = scores >= conf_threshold
    if not np.any(keep_mask):
        return []

    preds = preds[keep_mask]
    cls_ids = cls_ids[keep_mask]
    scores = scores[keep_mask]

    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = np.clip((cx - 0.5 * bw - pad_x) / scale, 0.0, float(orig_w))
    y1 = np.clip((cy - 0.5 * bh - pad_y) / scale, 0.0, float(orig_h))
    x2 = np.clip((cx + 0.5 * bw - pad_x) / scale, 0.0, float(orig_w))
    y2 = np.clip((cy + 0.5 * bh - pad_y) / scale, 0.0, float(orig_h))

    boxes_xywh = np.stack([x1, y1, np.maximum(0.0, x2 - x1), np.maximum(0.0, y2 - y1)], axis=1).tolist()
    keep_idx = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), conf_threshold, iou_threshold)
    if keep_idx is None or len(keep_idx) == 0:
        return []

    out: list[BehaviorDetection] = []
    for idx in np.array(keep_idx).flatten().tolist():
        cid = int(cls_ids[idx])
        cname = class_names[cid] if cid < len(class_names) else f"cls_{cid}"
        out.append(BehaviorDetection(
            x1=float(x1[idx]),
            y1=float(y1[idx]),
            x2=float(x2[idx]),
            y2=float(y2[idx]),
            class_id=cid,
            class_name=cname,
            score=float(scores[idx]),
        ))
    return out


class SCB5DetectorONNX:
    """Runs one high-res YOLO11s SCB5 detector ONNX model on a full classroom frame."""

    def __init__(
        self,
        onnx_path: str | Path,
        class_names: list[str],
        imgsz: int = 1280,
        conf_threshold: float = 0.20,
        iou_threshold: float = 0.45,
        intra_op_threads: int = 4,
    ):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, intra_op_threads)
        self._session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        self.class_names = list(class_names)
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def detect(self, frame_bgr: np.ndarray) -> list[BehaviorDetection]:
        h, w = frame_bgr.shape[:2]
        canvas, scale, pad_x, pad_y = letterbox_image(frame_bgr, self.imgsz)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.expand_dims(rgb.transpose(2, 0, 1), 0).astype(np.float32)
        raw = self._session.run([self._output_name], {self._input_name: inp})[0]
        return decode_yolo11_detections(
            raw,
            self.class_names,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            orig_w=w,
            orig_h=h,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
        )


def match_detections_to_student(
    face_box: tuple[int, int, int, int],
    detections: list[BehaviorDetection],
    all_class_names: list[str],
    frame_w: int,
    frame_h: int,
) -> dict[str, float]:
    """
    Match full-frame SCB5 behavior boxes onto one student's upper-body zone.

    Takes max confidence per class where either the detection center sits
    inside the student's upper-body zone or intersection/min-area >= 0.25.
    """
    zx1, zy1, zx2, zy2 = upper_body_box(face_box, frame_w, frame_h)
    z_area = max(1.0, float((zx2 - zx1) * (zy2 - zy1)))

    scores: dict[str, float] = {c: 0.0 for c in all_class_names}
    for det in detections:
        dcx = 0.5 * (det.x1 + det.x2)
        dcy = 0.5 * (det.y1 + det.y2)
        center_inside = (zx1 <= dcx <= zx2) and (zy1 <= dcy <= zy2)

        ix1, iy1 = max(float(zx1), det.x1), max(float(zy1), det.y1)
        ix2, iy2 = min(float(zx2), det.x2), min(float(zy2), det.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        d_area = max(1.0, (det.x2 - det.x1) * (det.y2 - det.y1))
        overlap = inter / min(z_area, d_area)

        if center_inside or overlap >= 0.25:
            if det.score > scores.get(det.class_name, 0.0):
                scores[det.class_name] = det.score

    feats = {f"scb_det_{_safe_key(c)}": float(scores.get(c, 0.0)) for c in all_class_names}
    feats.update(collapse_scb_probs(scores, prefix="scb_det"))
    return feats
