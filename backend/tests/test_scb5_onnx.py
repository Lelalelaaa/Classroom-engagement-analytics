import numpy as np
import pytest

from app.pipeline.scb5_onnx import (
    BehaviorDetection,
    collapse_scb_probs,
    decode_yolo11_detections,
    letterbox_image,
    match_detections_to_student,
    upper_body_box,
)


def test_letterbox_and_decode_yolo11_detections():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    canvas, scale, pad_x, pad_y = letterbox_image(img, 1280)
    assert canvas.shape == (1280, 1280, 3)
    assert scale == pytest.approx(1.0)
    assert pad_x == pytest.approx(0.0)
    assert pad_y == pytest.approx(280.0)

    # Construct synthetic YOLO11 output (1, 4+3, 2) with 1 high-conf box and 1 low-conf box
    raw = np.zeros((1, 7, 2), dtype=np.float32)
    # Anchor 0: center (640, 280 + 360) = (640, 640), size 100x120 -> class 2 ("write") = 0.88
    raw[0, :4, 0] = [640.0, 640.0, 100.0, 120.0]
    raw[0, 6, 0] = 0.88
    # Anchor 1: below conf threshold
    raw[0, :4, 1] = [100.0, 400.0, 50.0, 50.0]
    raw[0, 4, 1] = 0.10

    dets = decode_yolo11_detections(
        raw,
        class_names=["hand-raising", "read", "write"],
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        orig_w=1280,
        orig_h=720,
        conf_threshold=0.25,
    )
    assert len(dets) == 1
    d = dets[0]
    assert d.class_name == "write"
    assert d.score == pytest.approx(0.88)
    assert d.x1 == pytest.approx(590.0)
    assert d.y1 == pytest.approx(300.0)
    assert d.x2 == pytest.approx(690.0)
    assert d.y2 == pytest.approx(420.0)


def test_upper_body_box_and_student_matching():
    face = (400, 200, 60, 60)
    zx1, zy1, zx2, zy2 = upper_body_box(face, 1280, 720)
    assert (zx1, zy1, zx2, zy2) == (319, 173, 541, 428)

    dets = [
        BehaviorDetection(340, 210, 510, 410, 2, "write", 0.82),
        BehaviorDetection(900, 210, 1050, 410, 1, "TurnHead", 0.91),
    ]
    feats = match_detections_to_student(
        face,
        dets,
        all_class_names=["hand-raising", "read", "write", "BowHead", "TurnHead", "discuss"],
        frame_w=1280,
        frame_h=720,
    )
    assert feats["scb_det_write"] == pytest.approx(0.82)
    assert feats["scb_det_turnhead"] == pytest.approx(0.0)
    assert feats["scb_det_desk_work"] == pytest.approx(0.82)
    assert feats["scb_det_off_task"] == pytest.approx(0.0)


def test_collapse_scb_probs():
    collapsed = collapse_scb_probs(
        {"hand-raising": 0.1, "read": 0.2, "write": 0.75, "BowHead": 0.3, "TurnHead": 0.4, "discuss": 0.15},
        prefix="scb_cls",
    )
    assert collapsed == {
        "scb_cls_on_task": pytest.approx(0.1),
        "scb_cls_desk_work": pytest.approx(0.75),
        "scb_cls_off_task": pytest.approx(0.4),
    }
