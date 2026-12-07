"""Tests for SCRFD ONNX decoding, landmarks, and detector factory fallback."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.pipeline.scrfd_detector import (
    create_face_detector,
    decode_scrfd_outputs,
    distance2bbox,
    distance2kps,
)
from app.pipeline.yunet_detector import YuNetDetector


def test_distance2bbox_and_distance2kps():
    pts = np.array([[100.0, 200.0], [300.0, 400.0]], dtype=np.float32)
    dist = np.array([[10.0, 20.0, 30.0, 40.0], [5.0, 5.0, 15.0, 25.0]], dtype=np.float32)
    boxes = distance2bbox(pts, dist)
    assert np.allclose(boxes[0], [90.0, 180.0, 130.0, 240.0])
    assert np.allclose(boxes[1], [295.0, 395.0, 315.0, 425.0])

    kps_off = np.array([[-5.0, -5.0, 5.0, -5.0, 0.0, 0.0, -4.0, 6.0, 4.0, 6.0]], dtype=np.float32)
    kps = distance2kps(pts[:1], kps_off)
    assert kps.shape == (1, 5, 2)
    assert np.allclose(kps[0, 0], [95.0, 195.0])
    assert np.allclose(kps[0, 2], [100.0, 200.0])


def test_decode_scrfd_outputs_and_nms():
    # Minimal 640x640 FPN output shapes: stride 8 (12800), 16 (3200), 32 (800)
    s8 = np.zeros((12800, 1), dtype=np.float32)
    b8 = np.zeros((12800, 4), dtype=np.float32)
    k8 = np.zeros((12800, 10), dtype=np.float32)

    s16 = np.zeros((3200, 1), dtype=np.float32)
    b16 = np.zeros((3200, 4), dtype=np.float32)
    k16 = np.zeros((3200, 10), dtype=np.float32)

    s32 = np.zeros((800, 1), dtype=np.float32)
    b32 = np.zeros((800, 4), dtype=np.float32)
    k32 = np.zeros((800, 10), dtype=np.float32)

    # Plant two overlapping candidates at anchor row 200 (stride 8, grid col=20, row=1 -> x=160, y=8? wait: row 200 // 2 = 100 -> y=1, x=20 => (160, 8))
    # Row 2000 // 2 = 1000 -> y=1000//80=12, x=40 => anchor center (320, 96)
    idx_hi, idx_lo = 2000, 2001
    s8[idx_hi, 0] = 0.92
    s8[idx_lo, 0] = 0.65
    b8[idx_hi] = [2.5, 3.0, 2.5, 3.0]  # * stride 8 -> +-20, +-24 -> w=40, h=48
    b8[idx_lo] = [2.4, 2.9, 2.4, 2.9]
    k8[idx_hi] = [-1.0, -1.0, 1.0, -1.0, 0.0, 0.0, -0.8, 1.0, 0.8, 1.0]

    dets = decode_scrfd_outputs(
        [s32, s8, s16, b16, b8, b32, k8, k32, k16],
        input_size=(640, 640),
        scale=0.5,
        orig_w=1280,
        orig_h=720,
        score_threshold=0.5,
        nms_threshold=0.4,
    )
    assert len(dets) == 1  # NMS suppressed lower-scoring overlapping anchor
    d = dets[0]
    assert d.score == pytest.approx(0.92, abs=1e-4)
    # Center (320, 96) / 0.5 = (640, 192); box half-size (20, 24) / 0.5 = (40, 48)
    assert (d.x, d.y, d.w, d.h) == (600, 144, 80, 96)
    assert d.landmarks.shape == (5, 2)
    assert d.landmarks[0, 0] < d.landmarks[1, 0]


def test_create_face_detector_falls_back_to_yunet_when_scrfd_missing():
    fake_settings = SimpleNamespace(
        FACE_DETECTOR_BACKEND="scrfd",
        SCRFD_MODEL_PATH="models/face-detection/nonexistent_scrfd.onnx",
        SCRFD_INPUT_SIZE=640,
        SCRFD_SCORE_THRESHOLD=0.5,
        SCRFD_NMS_THRESHOLD=0.4,
        ONNX_INTRA_OP_THREADS=2,
        YUNET_MODEL_PATH="models/face-detection/face_detection_yunet_2023mar.onnx",
        YUNET_SCORE_THRESHOLD=0.6,
        YUNET_NMS_THRESHOLD=0.3,
        DETECT_TILING=False,
        DETECT_TILE_OVERLAP=0.2,
    )
    det = create_face_detector(fake_settings)
    assert isinstance(det, YuNetDetector)
