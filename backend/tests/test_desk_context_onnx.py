import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import settings
from app.pipeline.desk_context_onnx import (
    DeskContextONNX,
    desk_crop_from_face,
    desk_crop_visibility,
    preprocess_clip_bgr,
)


def test_desk_crop_from_face_expands_and_clips():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    crop = desk_crop_from_face(frame, (400, 600, 70, 90))
    assert crop is not None
    # width = 4.0*70 = 280, height = 4.8*90 = 432
    assert crop.shape[1] == 280
    assert crop.shape[0] == 432

    # Edge clipping safety near top-left
    edge_crop = desk_crop_from_face(frame, (5, 5, 50, 60))
    assert edge_crop is not None
    assert edge_crop.shape[0] > 0 and edge_crop.shape[1] > 0

    assert desk_crop_from_face(np.empty((0, 0, 3), dtype=np.uint8), (0, 0, 10, 10)) is None


def test_preprocess_clip_bgr_shape_and_dtype():
    crop = np.full((320, 240, 3), 128, dtype=np.uint8)
    tensor = preprocess_clip_bgr(crop, input_size=224)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert np.all(np.isfinite(tensor))

    rect = np.random.default_rng(3).integers(0, 255, size=(120, 320, 3), dtype=np.uint8)
    t_center = preprocess_clip_bgr(rect, input_size=224, resize_mode="center_crop")
    t_direct = preprocess_clip_bgr(rect, input_size=224, resize_mode="direct")
    assert t_direct.shape == (1, 3, 224, 224)
    assert not np.allclose(t_center, t_direct)


def test_desk_context_scoring_math_with_stub_session(tmp_path, monkeypatch):
    prompts = {
        "input_size": 224,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "logit_scale": 100.0,
        "desk_embeddings": [[1.0, 0.0, 0.0]],
        "off_embeddings": [[0.0, 1.0, 0.0]],
    }
    p_path = tmp_path / "prompts.json"
    p_path.write_text(json.dumps(prompts), encoding="utf-8")
    m_path = tmp_path / "dummy.onnx"
    m_path.write_bytes(b"stub")

    class _IO:
        def __init__(self, name):
            self.name = name

    class _StubSession:
        def __init__(self, *args, **kwargs):
            self._vec = np.array([[0.8, 0.6, 0.0]], dtype=np.float32)

        def get_inputs(self):
            return [_IO("pixel_values")]

        def get_outputs(self):
            return [_IO("image_embeds")]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, outputs, feeds):
            return [self._vec]

    monkeypatch.setattr("app.pipeline.desk_context_onnx.create_ort_session", lambda *a, **kw: _StubSession())
    ctx = DeskContextONNX(str(m_path), str(p_path))
    score = ctx.score_crop_bgr(np.zeros((240, 200, 3), dtype=np.uint8))
    # (0.8 - 0.6) * 100.0 == 20.0
    assert score == pytest.approx(20.0, abs=1e-3)


def test_desk_context_batch_runs_once_and_preserves_none_boxes(tmp_path, monkeypatch):
    prompts = {
        "input_size": 224,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "logit_scale": 100.0,
        "desk_embeddings": [[1.0, 0.0, 0.0]],
        "off_embeddings": [[0.0, 1.0, 0.0]],
    }
    p_path = tmp_path / "prompts.json"
    p_path.write_text(json.dumps(prompts), encoding="utf-8")
    m_path = tmp_path / "dummy.onnx"
    m_path.write_bytes(b"stub")

    class _IO:
        def __init__(self, name):
            self.name = name

    calls = {"runs": 0, "batch_shapes": []}

    class _BatchStubSession:
        def get_inputs(self):
            return [_IO("pixel_values")]

        def get_outputs(self):
            return [_IO("image_embeds")]

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def run(self, outputs, feeds):
            calls["runs"] += 1
            x = feeds["pixel_values"]
            calls["batch_shapes"].append(x.shape)
            # First valid crop -> desk (+20), second valid crop -> off (-20)
            return [np.array([[0.8, 0.6, 0.0], [0.6, 0.8, 0.0]], dtype=np.float32)]

    monkeypatch.setattr("app.pipeline.desk_context_onnx.create_ort_session", lambda *a, **kw: _BatchStubSession())
    ctx = DeskContextONNX(str(m_path), str(p_path))
    assert ctx.is_gpu is True

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    scores = ctx.score_face_desks_batch(
        frame,
        [
            (200, 200, 60, 80),
            (5000, 5000, 50, 50),  # out of bounds -> None
            (600, 220, 60, 80),
        ],
    )
    assert calls["runs"] == 1
    assert calls["batch_shapes"] == [(2, 3, 224, 224)]
    assert len(scores) == 3
    assert scores[0] == pytest.approx(20.0, abs=1e-3)
    assert scores[1] is None
    assert scores[2] == pytest.approx(-20.0, abs=1e-3)


def test_desk_context_live_onnx_smoke_if_present():
    backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    for m_rel, p_rel in (
        (settings.DESK_CONTEXT_MODEL_PATH, settings.DESK_CONTEXT_PROMPTS_PATH),
        (settings.SECONDARY_DESK_CONTEXT_MODEL_PATH, settings.SECONDARY_DESK_CONTEXT_PROMPTS_PATH),
    ):
        m_path = os.path.join(backend_dir, m_rel)
        if not os.path.exists(m_path):
            pytest.skip(f"{m_rel} not downloaded/exported")
        ctx = DeskContextONNX(m_rel, p_rel)
        frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        score = ctx.score_face_desk(frame, (500, 300, 80, 100))
        assert score is not None and np.isfinite(score)


def test_desk_context_top2_mean_lse_flip_tta_and_fp16_input_cast(tmp_path, monkeypatch):
    prompts = {
        "input_size": 224,
        "resize_mode": "direct",
        "score_mode": "top2_mean",
        "flip_tta": True,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "logit_scale": 100.0,
        "desk_embeddings": [
            [1.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        "off_embeddings": [
            [0.0, 0.8, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
    }
    p_path = tmp_path / "prompts_fp16.json"
    p_path.write_text(json.dumps(prompts), encoding="utf-8")
    m_path = tmp_path / "dummy_fp16.onnx"
    m_path.write_bytes(b"stub")

    class _IO:
        def __init__(self, name, typ="tensor(float16)"):
            self.name = name
            self.type = typ

    seen = {"dtypes": [], "shapes": []}

    class _FP16StubSession:
        def get_inputs(self):
            return [_IO("pixel_values", "tensor(float16)")]

        def get_outputs(self):
            return [_IO("image_embeds", "tensor(float16)")]

        def get_providers(self):
            return ["CUDAExecutionProvider"]

        def run(self, outputs, feeds):
            x = feeds["pixel_values"]
            seen["dtypes"].append(x.dtype)
            seen["shapes"].append(x.shape)
            # 2 views (orig + flip) -> unit-norm [0.6, 0.8, 0.0] (float16 ~ 5.0176)
            # desk logits * 100 = [60, 30, 0, 0] -> top2_mean ~ 45.0
            # off  logits * 100 = [64, 16, 0, 0] -> top2_mean ~ 40.0
            # diff ~ +5.0 (whereas max would be 60 - 64 = -4.0!)
            return [np.array([[0.6, 0.8, 0.0], [0.6, 0.8, 0.0]], dtype=np.float16)]

    monkeypatch.setattr("app.pipeline.desk_context_onnx.create_ort_session", lambda *a, **kw: _FP16StubSession())
    ctx = DeskContextONNX(str(m_path), str(p_path))
    score = ctx.score_crop_bgr(np.zeros((240, 200, 3), dtype=np.uint8))
    assert seen["dtypes"] == [np.float16]
    assert seen["shapes"] == [(2, 3, 224, 224)]
    assert score == pytest.approx(5.0, abs=0.05)

    # Verify lse aggregation differs cleanly from max
    lse_val = DeskContextONNX._agg_logits(np.array([1.0, 1.0], dtype=np.float32), "lse")
    assert lse_val == pytest.approx(1.0, abs=1e-5)


def test_desk_context_multi_axis_phone_other_batch(tmp_path, monkeypatch):
    prompts = {
        "input_size": 224,
        "resize_mode": "direct",
        "score_mode": "top2_mean",
        "flip_tta": False,
        "phone_prompt_indices": [0, 2, 3],
        "other_prompt_indices": [1],
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "logit_scale": 100.0,
        "desk_embeddings": [
            [1.0, 0.0, 0.0],
            [0.6, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.2, 0.0, 0.0],
        ],
        "off_embeddings": [
            [0.0, 0.9, 0.0],  # phone0
            [0.0, 0.1, 0.0],  # other1
            [0.0, 0.7, 0.0],  # phone2
            [0.0, 0.3, 0.0],  # phone3
        ],
    }
    p_path = tmp_path / "prompts_axes.json"
    p_path.write_text(json.dumps(prompts), encoding="utf-8")
    m_path = tmp_path / "dummy_axes.onnx"
    m_path.write_bytes(b"stub")

    class _IO:
        def __init__(self, name, typ="tensor(float32)"):
            self.name = name
            self.type = typ

    calls = {"runs": 0}

    class _StubSess:
        def get_inputs(self):
            return [_IO("pixel_values")]

        def get_outputs(self):
            return [_IO("image_embeds")]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, outputs, feeds):
            calls["runs"] += 1
            return [np.array([[0.6, 0.8, 0.0]], dtype=np.float32)]

    monkeypatch.setattr("app.pipeline.desk_context_onnx.create_ort_session", lambda *a, **kw: _StubSess())
    ctx = DeskContextONNX(str(m_path), str(p_path))
    res = ctx.score_face_desks_axes_batch(np.zeros((720, 1280, 3), dtype=np.uint8), [(200, 200, 60, 80), (5000, 5000, 40, 40)])
    assert calls["runs"] == 1
    assert res[1] is None
    # desk top2 = (60+36)/2 = 48.0; phone top2 = (72+56)/2 = 64.0; other = 8.0
    assert res[0]["desk_minus_off"] == pytest.approx(48.0 - 64.0, abs=1e-3)
    assert res[0]["desk_minus_phone"] == pytest.approx(48.0 - 64.0, abs=1e-3)
    assert res[0]["desk_minus_other"] == pytest.approx(48.0 - 8.0, abs=1e-3)


def test_desk_crop_visibility_detects_bottom_clipped_front_row():
    # Mid/back row face inside 1080p frame -> full desk visible (1.0)
    assert desk_crop_visibility((1080, 1920), (800, 480, 40, 50)) == pytest.approx(1.0)
    # Front-row bottom-edge face: fy=740, fh=155 -> 4.5*155=697.5, only 340px visible (~0.487 < 0.70)
    vis = desk_crop_visibility((1080, 1920), (240, 740, 125, 155))
    assert vis < 0.70
    assert vis == pytest.approx(340.0 / (4.5 * 155.0), abs=1e-4)
