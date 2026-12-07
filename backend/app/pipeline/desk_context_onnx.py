"""
Pure-ONNX CLIP-ViT-B/32 visual desk-context scorer.

Scores each student's expanded upper-body + desk crop against frozen zero-shot
text embeddings for `desk_work` (open laptop / notebook / textbook) vs
`off_task` (smartphone / drink / turned away), emitting a single scalar
`vlm_desk_minus_off = (max_desk_cos - max_off_cos) * logit_scale`.

Zero PyTorch / HuggingFace / PIL dependencies at runtime.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Optional

import cv2
import numpy as np

from .ort_utils import create_ort_session

logger = logging.getLogger(__name__)

_BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def _resolve_backend_path(path: str) -> str:
    if os.path.isabs(path) or os.path.exists(path):
        return path
    candidate = os.path.join(_BACKEND_ROOT, path)
    return candidate if os.path.exists(candidate) else path


def desk_crop_from_face(
    frame_bgr: np.ndarray, face_box: tuple[int, int, int, int]
) -> Optional[np.ndarray]:
    """Expand a face box (x, y, w, h) to cover upper body, hands, laptop, and desk."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    fx, fy, fw, fh = face_box
    fw = max(2, int(fw))
    fh = max(2, int(fh))
    x1 = max(0, int(fx - 1.5 * fw))
    x2 = min(w, int(fx + 2.5 * fw))
    y1 = max(0, int(fy - 0.3 * fh))
    y2 = min(h, int(fy + 4.5 * fh))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    return crop if crop.size else None


def desk_crop_visibility(
    frame_shape: tuple[int, ...], face_box: tuple[int, int, int, int]
) -> float:
    """Fraction of the vertical desk crop (fy .. fy + 4.5*fh) inside the frame."""
    h = int(frame_shape[0])
    if h <= 0:
        return 0.0
    _, fy, _, fh = face_box
    fh = max(2, int(fh))
    ideal_span = 4.5 * fh
    vis_span = max(0.0, float(min(h, int(fy + ideal_span)) - max(0, int(fy))))
    return float(min(1.0, vis_span / ideal_span))


def preprocess_clip_bgr(
    crop_bgr: np.ndarray,
    input_size: int = 224,
    mean: np.ndarray = _CLIP_MEAN,
    std: np.ndarray = _CLIP_STD,
    resize_mode: str = "center_crop",
) -> np.ndarray:
    """Resize/crop BGR patch for CLIP (`center_crop`) or SigLIP (`direct`), and normalize."""
    h, w = crop_bgr.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Empty crop passed to preprocess_clip_bgr")
    rgb_raw = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    if resize_mode == "direct":
        try:
            from PIL import Image

            pil = Image.fromarray(rgb_raw).resize((input_size, input_size), Image.Resampling.BICUBIC)
            rgb = np.asarray(pil, dtype=np.float32) / 255.0
        except ImportError:
            resized = cv2.resize(rgb_raw, (input_size, input_size), interpolation=cv2.INTER_AREA)
            rgb = resized.astype(np.float32) / 255.0
    else:
        if h < w:
            new_h = input_size
            new_w = max(input_size, int(input_size * w / h))
        else:
            new_w = input_size
            new_h = max(input_size, int(input_size * h / w))

        try:
            from PIL import Image

            pil = Image.fromarray(rgb_raw).resize((new_w, new_h), Image.Resampling.BICUBIC)
            top = max(0, (new_h - input_size) // 2)
            left = max(0, (new_w - input_size) // 2)
            cropped = pil.crop((left, top, left + input_size, top + input_size))
            rgb = np.asarray(cropped, dtype=np.float32) / 255.0
        except ImportError:
            resized = cv2.resize(rgb_raw, (new_w, new_h), interpolation=cv2.INTER_AREA)
            top = max(0, (new_h - input_size) // 2)
            left = max(0, (new_w - input_size) // 2)
            rgb = resized[top:top + input_size, left:left + input_size].astype(np.float32) / 255.0

    norm = (rgb - mean) / std
    return np.expand_dims(norm.transpose(2, 0, 1), axis=0).astype(np.float32)


class DeskContextONNX:
    """Thread-safe CLIP-ViT-B/32 visual ONNX scorer against frozen classroom prompts."""

    def __init__(
        self,
        model_path: str,
        prompts_path: str,
        intra_op_threads: int = 4,
    ):
        m_path = _resolve_backend_path(model_path)
        p_path = _resolve_backend_path(prompts_path)
        if not os.path.exists(m_path):
            raise FileNotFoundError(f"Desk context ONNX model not found: {m_path}")
        if not os.path.exists(p_path):
            raise FileNotFoundError(f"Desk context prompts JSON not found: {p_path}")

        with open(p_path, encoding="utf-8") as fh:
            meta = json.load(fh)

        self.input_size = int(meta.get("input_size", 224))
        self.resize_mode = str(meta.get("resize_mode", "center_crop"))
        self.score_mode = str(meta.get("score_mode", "max"))
        self.flip_tta = bool(meta.get("flip_tta", False))
        self.mean = np.asarray(meta.get("image_mean", _CLIP_MEAN), dtype=np.float32)
        self.std = np.asarray(meta.get("image_std", _CLIP_STD), dtype=np.float32)
        self.logit_scale = float(meta.get("logit_scale", 100.0))
        self.logit_bias = float(meta.get("logit_bias", 0.0))
        self.desk_T = np.asarray(meta["desk_embeddings"], dtype=np.float32).T
        self.off_T = np.asarray(meta["off_embeddings"], dtype=np.float32).T
        n_off = self.off_T.shape[1]
        raw_phone = meta.get("phone_prompt_indices")
        raw_other = meta.get("other_prompt_indices")
        self.phone_prompt_indices: Optional[list[int]] = (
            [int(i) for i in raw_phone if 0 <= int(i) < n_off] if raw_phone is not None else None
        ) or None
        self.other_prompt_indices: Optional[list[int]] = (
            [int(i) for i in raw_other if 0 <= int(i) < n_off] if raw_other is not None else None
        ) or None

        self._model_path = m_path
        self._session = create_ort_session(m_path, intra_op_threads=intra_op_threads)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self._input_dtype = np.float16 if "float16" in str(getattr(inp, "type", "float32")).lower() else np.float32
        self._output_name = self._session.get_outputs()[0].name
        self._lock = threading.Lock()
        logger.info(
            "[desk_context] loaded %s (provider=%s, dtype=%s, score_mode=%s)",
            os.path.basename(m_path),
            self._session.get_providers()[0],
            self._input_dtype.__name__,
            self.score_mode,
        )

    @property
    def is_gpu(self) -> bool:
        try:
            return self._session.get_providers()[0] == "CUDAExecutionProvider"
        except Exception:
            return False

    @property
    def model_size_mb(self) -> float:
        try:
            return os.path.getsize(self._model_path) / (1024.0 * 1024.0)
        except OSError:
            return 0.0

    @staticmethod
    def _agg_logits(logits: np.ndarray, mode: str) -> float:
        if mode == "max":
            return float(np.max(logits))
        if mode == "top2_mean":
            s = np.sort(logits)
            return float(np.mean(s[-min(2, len(s)):]))
        if mode == "mean":
            return float(np.mean(logits))
        if mode == "lse":
            m = float(np.max(logits))
            return m + float(np.log(np.mean(np.exp(logits - m))))
        raise ValueError(f"Unknown score_mode: {mode!r}")

    def score_embedding_axes(self, image_embed: np.ndarray) -> dict[str, float]:
        """Compute zero-cost multi-axis desk-vs-off / phone / other scores from one image embedding."""
        emb = np.asarray(image_embed, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-6:
            emb = emb / norm
        desk_logits = (emb @ self.desk_T) * self.logit_scale
        off_logits = (emb @ self.off_T) * self.logit_scale
        desk_agg = self._agg_logits(desk_logits, self.score_mode)
        off_agg = self._agg_logits(off_logits, self.score_mode)
        phone_agg = (
            self._agg_logits(off_logits[self.phone_prompt_indices], self.score_mode)
            if self.phone_prompt_indices is not None
            else off_agg
        )
        other_agg = (
            self._agg_logits(off_logits[self.other_prompt_indices], self.score_mode)
            if self.other_prompt_indices is not None
            else off_agg
        )
        return {
            "desk_minus_off":   desk_agg - off_agg,
            "desk_minus_phone": desk_agg - phone_agg,
            "desk_minus_other": desk_agg - other_agg,
        }

    def score_embedding(self, image_embed: np.ndarray) -> float:
        return self.score_embedding_axes(image_embed)["desk_minus_off"]

    def _run_batch_tensors(self, tensors: list[np.ndarray]) -> np.ndarray:
        batch = np.concatenate(tensors, axis=0).astype(self._input_dtype, copy=False)
        with self._lock:
            return self._session.run([self._output_name], {self._input_name: batch})[0]

    def score_crop_bgr(self, crop_bgr: np.ndarray) -> Optional[float]:
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        t_orig = preprocess_clip_bgr(
            crop_bgr,
            input_size=self.input_size,
            mean=self.mean,
            std=self.std,
            resize_mode=self.resize_mode,
        )
        if self.flip_tta:
            t_flip = preprocess_clip_bgr(
                cv2.flip(crop_bgr, 1),
                input_size=self.input_size,
                mean=self.mean,
                std=self.std,
                resize_mode=self.resize_mode,
            )
            embeds = self._run_batch_tensors([t_orig, t_flip])
            score = 0.5 * (self.score_embedding(embeds[0]) + self.score_embedding(embeds[1]))
            return round(score, 4)
        embeds = self._run_batch_tensors([t_orig])
        return round(self.score_embedding(embeds[0]), 4)

    def score_face_desk(
        self, frame_bgr: np.ndarray, face_box: tuple[int, int, int, int]
    ) -> Optional[float]:
        crop = desk_crop_from_face(frame_bgr, face_box)
        if crop is None:
            return None
        return self.score_crop_bgr(crop)

    def score_face_desks_batch(
        self, frame_bgr: np.ndarray, face_boxes: list[tuple[int, int, int, int]]
    ) -> list[Optional[float]]:
        """Score multiple student desk crops in one batched ONNX Runtime forward pass."""
        if not face_boxes:
            return []
        tensors: list[np.ndarray] = []
        valid_indices: list[int] = []
        for idx, box in enumerate(face_boxes):
            crop = desk_crop_from_face(frame_bgr, box)
            if crop is None:
                continue
            tensors.append(
                preprocess_clip_bgr(
                    crop,
                    input_size=self.input_size,
                    mean=self.mean,
                    std=self.std,
                    resize_mode=self.resize_mode,
                )
            )
            if self.flip_tta:
                tensors.append(
                    preprocess_clip_bgr(
                        cv2.flip(crop, 1),
                        input_size=self.input_size,
                        mean=self.mean,
                        std=self.std,
                        resize_mode=self.resize_mode,
                    )
                )
            valid_indices.append(idx)

        out: list[Optional[float]] = [None] * len(face_boxes)
        if not tensors:
            return out
        embeds = self._run_batch_tensors(tensors)
        if self.flip_tta:
            for k, idx in enumerate(valid_indices):
                sc = 0.5 * (self.score_embedding(embeds[2 * k]) + self.score_embedding(embeds[2 * k + 1]))
                out[idx] = round(sc, 4)
        else:
            for idx, emb in zip(valid_indices, embeds):
                out[idx] = round(self.score_embedding(emb), 4)
        return out

    def score_face_desks_axes_batch(
        self, frame_bgr: np.ndarray, face_boxes: list[tuple[int, int, int, int]]
    ) -> list[Optional[dict[str, float]]]:
        """Score multiple student desk crops in one batched ONNX pass, returning multi-axis dicts."""
        if not face_boxes:
            return []
        tensors: list[np.ndarray] = []
        valid_indices: list[int] = []
        for idx, box in enumerate(face_boxes):
            crop = desk_crop_from_face(frame_bgr, box)
            if crop is None:
                continue
            tensors.append(
                preprocess_clip_bgr(
                    crop,
                    input_size=self.input_size,
                    mean=self.mean,
                    std=self.std,
                    resize_mode=self.resize_mode,
                )
            )
            if self.flip_tta:
                tensors.append(
                    preprocess_clip_bgr(
                        cv2.flip(crop, 1),
                        input_size=self.input_size,
                        mean=self.mean,
                        std=self.std,
                        resize_mode=self.resize_mode,
                    )
                )
            valid_indices.append(idx)

        out: list[Optional[dict[str, float]]] = [None] * len(face_boxes)
        if not tensors:
            return out
        embeds = self._run_batch_tensors(tensors)
        if self.flip_tta:
            for k, idx in enumerate(valid_indices):
                a0 = self.score_embedding_axes(embeds[2 * k])
                a1 = self.score_embedding_axes(embeds[2 * k + 1])
                out[idx] = {ak: round(0.5 * (a0[ak] + a1[ak]), 4) for ak in a0}
        else:
            for idx, emb in zip(valid_indices, embeds):
                ax = self.score_embedding_axes(emb)
                out[idx] = {ak: round(val, 4) for ak, val in ax.items()}
        return out
