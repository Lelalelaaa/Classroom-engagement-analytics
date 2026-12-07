"""Tests for pure-ONNX RTMPose upper-body preprocessing, SimCC decoding, and temporal features."""
import cv2
import numpy as np
import pytest

from app.pipeline.rtmpose_onnx import (
    HybridTemporalTracker,
    KP_LEFT_EAR,
    KP_LEFT_EYE,
    KP_LEFT_SHOULDER,
    KP_LEFT_WRIST,
    KP_NOSE,
    KP_RIGHT_EAR,
    KP_RIGHT_EYE,
    KP_RIGHT_SHOULDER,
    KP_RIGHT_WRIST,
    RTMPOSE_FEATURE_NAMES,
    SCB_SMOOTH_3_FEATURE_NAMES,
    SCB_SMOOTH_9_FEATURE_NAMES,
    UPPER_BODY_KEYPOINTS,
    UpperBodyPose,
    bbox_xyxy2cs,
    decode_simcc,
    detect_body_events,
    head_pose_from_upper_body,
    top_down_affine,
    upper_body_bbox_from_face,
)


def _make_pose(
    nose=(200.0, 158.0),
    l_eye=(188.0, 148.0),
    r_eye=(212.0, 148.0),
    l_sh=(160.0, 200.0),
    r_sh=(240.0, 200.0),
    l_wr=(170.0, 260.0),
    r_wr=(230.0, 260.0),
    ear_scores=(0.8, 0.8),
    wrist_scores=(0.8, 0.8),
    nose_score=0.85,
    sh_scores=(0.85, 0.85),
) -> UpperBodyPose:
    xy = np.zeros((UPPER_BODY_KEYPOINTS, 2), dtype=np.float32)
    scores = np.full((UPPER_BODY_KEYPOINTS,), 0.85, dtype=np.float32)
    xy[KP_NOSE] = nose
    xy[KP_LEFT_EYE] = l_eye
    xy[KP_RIGHT_EYE] = r_eye
    xy[KP_LEFT_SHOULDER] = l_sh
    xy[KP_RIGHT_SHOULDER] = r_sh
    xy[KP_LEFT_WRIST] = l_wr
    xy[KP_RIGHT_WRIST] = r_wr
    scores[KP_NOSE] = nose_score
    scores[KP_LEFT_EAR] = ear_scores[0]
    scores[KP_RIGHT_EAR] = ear_scores[1]
    scores[KP_LEFT_SHOULDER] = sh_scores[0]
    scores[KP_RIGHT_SHOULDER] = sh_scores[1]
    scores[KP_LEFT_WRIST] = wrist_scores[0]
    scores[KP_RIGHT_WRIST] = wrist_scores[1]
    return UpperBodyPose(xy=xy, scores=scores)


def test_top_down_affine_and_simcc_decode_roundtrip():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    target_x, target_y = 642.0, 388.0
    cv2.circle(img, (int(target_x), int(target_y)), 4, (255, 255, 255), -1)

    bbox = upper_body_bbox_from_face((600, 350, 80, 90), 1280, 720)
    center, scale = bbox_xyxy2cs(bbox, input_size=(192, 256), padding=1.25)
    warped = top_down_affine(img, center, scale, input_size=(192, 256))
    assert warped.shape == (256, 192, 3)

    # Locate the white marker in warped input space and encode synthetic SimCC spikes
    ys, xs = np.where(warped[:, :, 0] > 200)
    assert len(xs) > 0
    u_peak = float(np.mean(xs))
    v_peak = float(np.mean(ys))

    simcc_x = np.full((1, 17, 384), -5.0, dtype=np.float32)
    simcc_y = np.full((1, 17, 512), -5.0, dtype=np.float32)
    simcc_x[0, 0, int(round(u_peak * 2.0))] = 0.92
    simcc_y[0, 0, int(round(v_peak * 2.0))] = 0.88

    pose = decode_simcc(simcc_x, simcc_y, center=center, scale=scale, input_size=(192, 256))
    assert pose.xy.shape == (UPPER_BODY_KEYPOINTS, 2)
    assert float(pose.scores[0]) == pytest.approx(0.90, abs=1e-4)
    assert abs(float(pose.xy[0, 0]) - target_x) < 1.5
    assert abs(float(pose.xy[0, 1]) - target_y) < 1.5


def test_hybrid_temporal_tracker_calibration_posture_motion_and_scb_smooth():
    tracker = HybridTemporalTracker(window_seconds=4.0, kp_score_threshold=0.3)
    face_box = (180, 100, 40, 50)

    # Calibrate 4 frames looking upright at board: nose=(200,120), shoulders width=80
    tracker.start_calibration()
    for i in range(4):
        feats = tracker.observe(
            track_id=1,
            now=float(i) * 0.5,
            face_box=face_box,
            pose=_make_pose(nose=(200.0, 120.0)),
            scb_det_raw={"scb_det_on_task": 0.0, "scb_det_desk_work": 0.0, "scb_det_off_task": 0.0},
        )
        assert feats["pose_dev_head_drop"] == 0.0
    assert tracker.finish_calibration() == 1

    # Desk work: nose drops down (+y increases from 120 -> 165), shoulders unchanged
    desk = tracker.observe(
        track_id=1,
        now=5.0,
        face_box=face_box,
        pose=_make_pose(nose=(200.0, 165.0)),
        scb_det_raw={"scb_det_on_task": 0.0, "scb_det_desk_work": 0.8, "scb_det_off_task": 0.0},
    )
    assert desk["pose_dev_head_drop"] > 0.5
    assert desk["pose_shoulder_width_ratio"] == pytest.approx(1.0, abs=1e-4)
    assert desk["pose_wrist_height"] < 0.0  # wrist below shoulder midpoint

    # Off task twist: shoulders narrow (48 vs 80), nose shifts right, left ear drops out
    twist = tracker.observe(
        track_id=1,
        now=6.0,
        face_box=face_box,
        pose=_make_pose(
            nose=(235.0, 120.0),
            l_sh=(180.0, 200.0),
            r_sh=(228.0, 200.0),
            l_wr=(170.0, 160.0),  # raised wrist above shoulder line
            ear_scores=(0.05, 0.85),
        ),
        scb_det_raw={"scb_det_on_task": 0.0, "scb_det_desk_work": 0.2, "scb_det_off_task": 0.6},
    )
    assert twist["pose_shoulder_width_ratio"] == pytest.approx(0.6, abs=1e-4)
    assert twist["pose_abs_dev_head_x"] > 0.3
    assert twist["pose_ear_asym"] > 0.7
    assert twist["pose_wrist_height"] > 0.4
    assert twist["pose_head_motion_std"] > 0.0
    assert twist["pose_wrist_motion_std"] > 0.0
    assert twist["scb_smooth_desk_work"] > 0.3  # 4s smoothed over (0.0, 0.8, 0.2) or recent window
    assert set(RTMPOSE_FEATURE_NAMES).issubset(twist.keys())
    assert set(SCB_SMOOTH_3_FEATURE_NAMES).issubset(twist.keys())
    assert set(SCB_SMOOTH_9_FEATURE_NAMES).issubset(twist.keys())


def test_head_pose_from_upper_body_upright_desk_turn_and_low_conf():
    upright = head_pose_from_upper_body(_make_pose())
    assert upright is not None
    assert abs(upright.yaw) < 3.0
    assert abs(upright.pitch) < 5.0

    bowed = head_pose_from_upper_body(_make_pose(nose=(200.0, 185.0)))
    assert bowed is not None
    assert abs(bowed.yaw) < 5.0
    assert bowed.pitch > 20.0

    turned = head_pose_from_upper_body(
        _make_pose(nose=(232.0, 158.0), l_eye=(198.0, 148.0), r_eye=(214.0, 148.0), ear_scores=(0.05, 0.85))
    )
    assert turned is not None
    assert abs(turned.yaw) > 45.0

    # Moderate side turn reflects calibrated 1.65x yaw scale relative to shoulder midpoint
    mod_turn = head_pose_from_upper_body(
        _make_pose(nose=(208.0, 158.0), l_eye=(192.0, 148.0), r_eye=(216.0, 148.0))
    )
    assert mod_turn is not None
    assert 15.0 < mod_turn.yaw < 30.0

    assert head_pose_from_upper_body(_make_pose(nose_score=0.1)) is None
    assert head_pose_from_upper_body(_make_pose(sh_scores=(0.1, 0.9))) is None


def test_detect_body_events_hand_raise_and_head_on_desk():
    normal = detect_body_events(_make_pose())
    assert not normal.hand_raising
    assert not normal.head_on_desk

    raised = detect_body_events(_make_pose(l_wr=(170.0, 150.0)))
    assert raised.hand_raising
    assert not raised.head_on_desk

    sleeping = detect_body_events(
        _make_pose(nose=(200.0, 224.0), l_eye=(188.0, 212.0), r_eye=(212.0, 212.0))
    )
    assert not sleeping.hand_raising
    assert sleeping.head_on_desk

    reading_notebook = detect_body_events(
        _make_pose(nose=(200.0, 209.0), l_eye=(188.0, 198.0), r_eye=(212.0, 198.0))
    )
    assert not reading_notebook.head_on_desk

    eyes_buried = _make_pose(nose=(200.0, 222.0))
    eyes_buried.scores[KP_LEFT_EYE] = 0.1
    eyes_buried.scores[KP_RIGHT_EYE] = 0.1
    assert detect_body_events(eyes_buried).head_on_desk

    low_conf = detect_body_events(_make_pose(l_wr=(170.0, 150.0), wrist_scores=(0.1, 0.1)))
    assert not low_conf.hand_raising
