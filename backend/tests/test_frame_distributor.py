import asyncio

import numpy as np
import pytest

from app.pipeline import frame_distributor as fd
from app.pipeline.engagement_engine import AttentionConfig, AttentionState
from app.pipeline.head_pose import HeadPose
from app.pipeline.yunet_detector import FaceDetection


class _FakeDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, frame):
        return list(self.detections)


@pytest.fixture
def pipeline(monkeypatch):
    """A distributor with the heavy models stubbed out, so tests run without weights."""
    detections = [
        FaceDetection(x=100, y=100, w=120, h=120, score=0.95),
        FaceDetection(x=600, y=120, w=110, h=110, score=0.92),
    ]
    monkeypatch.setattr(fd, "_detector", _FakeDetector(detections))
    monkeypatch.setattr(fd, "_get_detector", lambda: fd._detector)
    monkeypatch.setattr(fd, "_get_mp_pipeline", lambda: None)

    config = AttentionConfig(ema_alpha=1.0, window_seconds=10.0, calibration_seconds=2.0)
    return fd.FrameDistributor(max_faces=10, config=config), detections


def _frame():
    return np.zeros((1080, 1920, 3), np.uint8)


def test_missing_gaze_model_never_reports_engagement(monkeypatch, pipeline):
    """
    The bug this replaces: `g_score = gaze_res.is_looking_at_screen if gaze_res
    else True` made a missing model score every detected face as engaged, so
    the dashboard sat at ~88-100% no matter what the room was doing.
    """
    distributor, _ = pipeline
    monkeypatch.setattr(fd, "_gaze_model", None)
    monkeypatch.setattr(fd, "_gaze_load_failed", True)
    monkeypatch.setattr(distributor, "_analyse_face", lambda frame, det, want: (None, None))

    observations = asyncio.run(distributor.process_frame(_frame(), now=1.0))
    metrics = distributor.aggregate_class_metrics(observations, now=1.0, expected_count=2)

    assert len(observations) == 2
    assert all(o.state is AttentionState.UNKNOWN for o in observations)
    assert metrics["engaged_count"] == 0
    assert metrics["class_engagement"] == 0.0
    assert metrics["tracked_count"] == 0
    assert metrics["detected_count"] == 2
    assert metrics["gaze_model_loaded"] is False


def test_coverage_is_reported_not_hidden(monkeypatch, pipeline):
    """Detected-but-unmeasurable students must be visible as a coverage gap
    rather than quietly shrinking the denominator."""
    distributor, _ = pipeline
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, det, want: ((HeadPose(0.0, 0.0, 0.0), None) if det.x == 100 else (None, None)),
    )

    distributor.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        asyncio.run(distributor.process_frame(_frame(), now=t))
    distributor.finish_calibration()

    observations = asyncio.run(distributor.process_frame(_frame(), now=3.0))
    metrics = distributor.aggregate_class_metrics(observations, now=3.0, expected_count=2)

    assert metrics["detected_count"] == 2
    assert metrics["tracked_count"] == 1
    assert metrics["expected_count"] == 2


def test_payload_carries_no_cross_frame_identifier(monkeypatch, pipeline):
    """
    Privacy invariant: the overlay may carry this frame's geometry, but
    nothing that lets a viewer follow one person through the session.
    """
    distributor, _ = pipeline
    monkeypatch.setattr(
        distributor, "_analyse_face", lambda frame, det, want: (HeadPose(0.0, 0.0, 0.0), None)
    )

    observations = asyncio.run(distributor.process_frame(_frame(), now=1.0))
    metrics = distributor.aggregate_class_metrics(observations, now=1.0)

    forbidden = {"track_id", "student_id", "face_id", "id", "name"}
    for face in metrics["faces"]:
        assert not forbidden & set(face)
    assert set(metrics["faces"][0]) == {
        "bbox", "yaw", "pitch", "state", "on_task_ratio", "measured", "has_gaze"
    }


def test_bboxes_are_normalised(monkeypatch, pipeline):
    distributor, detections = pipeline
    monkeypatch.setattr(
        distributor, "_analyse_face", lambda frame, det, want: (HeadPose(0.0, 0.0, 0.0), None)
    )
    observations = asyncio.run(distributor.process_frame(_frame(), now=1.0))
    for observation in observations:
        assert all(0.0 <= v <= 1.0 for v in observation.bbox_norm)


def test_no_detections_yields_empty_payload(monkeypatch, pipeline):
    distributor, _ = pipeline
    monkeypatch.setattr(fd, "_detector", _FakeDetector([]))
    monkeypatch.setattr(fd, "_get_detector", lambda: fd._detector)

    observations = asyncio.run(distributor.process_frame(_frame(), now=1.0))
    metrics = distributor.aggregate_class_metrics(observations, now=1.0)
    assert observations == []
    assert metrics["faces"] == []
    assert metrics["class_engagement"] == 0.0


def test_gaze_budget_limits_faces_per_frame(monkeypatch, pipeline):
    """Frame cost must stay flat as the class grows, not scale with attendance."""
    distributor, _ = pipeline
    many = [FaceDetection(x=100 + i * 150, y=100, w=120, h=120, score=0.9) for i in range(12)]
    monkeypatch.setattr(fd, "_detector", _FakeDetector(many))
    monkeypatch.setattr(fd, "_get_detector", lambda: fd._detector)
    monkeypatch.setattr(fd, "_get_gaze_model", lambda: object())
    monkeypatch.setattr(fd.settings, "GAZE_REFRESH_BUDGET", 4)

    tracked = distributor.tracker.update(many)
    assert len(distributor._select_gaze_targets(tracked)) == 4


def test_cascade_falls_back_to_sixdrepnet_only_when_mediapipe_fails(monkeypatch, pipeline):
    distributor, detections = pipeline
    calls = {"mp": 0, "sd": 0}

    def fake_mp(frame, det):
        calls["mp"] += 1
        return HeadPose(1.0, 2.0, 0.0) if det.x == 100 else None

    def fake_sd(frame, det):
        calls["sd"] += 1
        return HeadPose(3.0, 4.0, 0.0)

    monkeypatch.setattr(fd.settings, "HEAD_POSE_BACKEND", "cascade")
    monkeypatch.setattr(fd, "_gaze_model", None)
    monkeypatch.setattr(fd, "_gaze_load_failed", True)
    monkeypatch.setattr(distributor, "_pose_mediapipe", fake_mp)
    monkeypatch.setattr(distributor, "_pose_sixdrepnet", fake_sd)

    res_ok = distributor._analyse_face(_frame(), detections[0], want_gaze=False)
    assert res_ok == (HeadPose(1.0, 2.0, 0.0), None)
    assert calls == {"mp": 1, "sd": 0}

    res_fb = distributor._analyse_face(_frame(), detections[1], want_gaze=False)
    assert res_fb == (HeadPose(3.0, 4.0, 0.0), None)
    assert calls == {"mp": 2, "sd": 1}


def test_rtmpose_cascade_falls_back_to_rtmpose_only_when_mediapipe_fails(monkeypatch, pipeline):
    distributor, detections = pipeline
    calls = {"mp": 0, "rtm": 0}

    def fake_mp(frame, det):
        calls["mp"] += 1
        return HeadPose(1.0, 2.0, 0.0) if det.x == 100 else None

    def fake_rtm(frame, det):
        calls["rtm"] += 1
        return HeadPose(25.0, 18.0, 0.0)

    monkeypatch.setattr(fd.settings, "HEAD_POSE_BACKEND", "rtmpose_cascade")
    monkeypatch.setattr(fd, "_gaze_model", None)
    monkeypatch.setattr(fd, "_gaze_load_failed", True)
    monkeypatch.setattr(distributor, "_pose_mediapipe", fake_mp)
    monkeypatch.setattr(distributor, "_pose_rtmpose", fake_rtm)

    res_ok = distributor._analyse_face(_frame(), detections[0], want_gaze=False)
    assert res_ok == (HeadPose(1.0, 2.0, 0.0), None)
    assert calls == {"mp": 1, "rtm": 0}

    res_fb = distributor._analyse_face(_frame(), detections[1], want_gaze=False)
    assert res_fb == (HeadPose(25.0, 18.0, 0.0), None)
    assert calls == {"mp": 2, "rtm": 1}


def test_body_events_opt_in_emits_counts_without_leaking_ids(monkeypatch, pipeline):
    from app.pipeline.rtmpose_onnx import BodyEvents

    distributor, detections = pipeline

    def fake_mp(frame, det):
        return HeadPose(0.0, 0.0, 0.0)

    def fake_rtm_events(frame, det):
        return (
            HeadPose(0.0, 0.0, 0.0),
            BodyEvents(hand_raising=(det.x == 100), head_on_desk=(det.x != 100)),
        )

    monkeypatch.setattr(fd.settings, "HEAD_POSE_BACKEND", "rtmpose_cascade")
    monkeypatch.setattr(fd.settings, "ENABLE_BODY_EVENTS", True)
    monkeypatch.setattr(fd, "_gaze_model", None)
    monkeypatch.setattr(fd, "_gaze_load_failed", True)
    monkeypatch.setattr(distributor, "_pose_mediapipe", fake_mp)
    monkeypatch.setattr(distributor, "_pose_and_events_rtmpose", fake_rtm_events)

    observations = asyncio.run(distributor.process_frame(_frame(), now=1.0))
    metrics = distributor.aggregate_class_metrics(observations, now=1.0)
    assert metrics["hand_raising_count"] == 1
    assert metrics["head_on_desk_count"] == 1
    forbidden = {"track_id", "student_id", "face_id", "id", "name"}
    for face in metrics["faces"]:
        assert not forbidden & set(face)
        assert "hand_raising" in face
        assert "head_on_desk" in face


def test_get_rtmpose_model_actually_instantiates_when_weight_present(monkeypatch):
    import os
    backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    m_path = os.path.join(backend_dir, fd.settings.RTMPOSE_MODEL_PATH)
    if not os.path.exists(m_path):
        pytest.skip("RTMPose ONNX model not downloaded")
    monkeypatch.setattr(fd, "_rtmpose_model", None)
    monkeypatch.setattr(fd, "_rtmpose_load_failed", False)
    rtm = fd._get_rtmpose_model()
    assert rtm is not None


def test_desk_context_carbon_gate_skips_cal_and_clear_on_task_and_batches(monkeypatch):
    from app.pipeline.attention_classifier import TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES, fit_logreg

    dets = [
        FaceDetection(x=200, y=400, w=80, h=100, score=0.95),  # student 0: will be clearly on_task
        FaceDetection(x=900, y=400, w=80, h=100, score=0.95),  # student 1: will pitch down (needs VLM)
    ]
    monkeypatch.setattr(fd, "_detector", _FakeDetector(dets))
    monkeypatch.setattr(fd, "_get_detector", lambda: fd._detector)
    monkeypatch.setattr(fd, "_get_mp_pipeline", lambda: None)

    X = np.zeros((40, len(TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES)), dtype=np.float64)
    idx_p = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES.index("dev_pitch")
    idx_v = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES.index("vlm_desk_minus_off")
    X[20:, idx_p] = 20.0
    X[20:, idx_v] = -2.0
    clf = fit_logreg(
        X, ["on_task"] * 20 + ["off_task"] * 20,
        feature_names=TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES, l2=0.5,
    )

    cfg = AttentionConfig(ema_alpha=1.0, min_face_px_for_gaze=40, calibration_seconds=2.0)
    distributor = fd.FrameDistributor(max_faces=10, config=cfg)
    distributor.engine.classifier = clf

    batch_calls = []

    class _StubDesk:
        is_gpu = True
        model_size_mb = 100.0

        def score_face_desks_batch(self, frame, boxes):
            batch_calls.append(list(boxes))
            return [-2.0 for _ in boxes]

    monkeypatch.setattr(fd.settings, "ENABLE_DESK_CONTEXT", True)
    monkeypatch.setattr(fd.settings, "DESK_CONTEXT_REFRESH_BUDGET", 4)
    monkeypatch.setattr(fd, "_get_desk_context_model", lambda: _StubDesk())

    # Student 0 looking straight ahead (+0 gaze), student 1 looking straight ahead (+0 gaze) during cal
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, det, want: (HeadPose(0.0, 0.0, 0.0), (0.0, 0.0)),
    )
    distributor.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        asyncio.run(distributor.process_frame(_frame(), now=t))
    # Never run VLM during calibration
    assert batch_calls == []
    assert distributor.finish_calibration() == 2

    # Post-cal: student 0 stays looking straight ahead; student 1 pitches down +20 deg
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, det, want: (
            (HeadPose(1.0, 1.0, 0.0), (0.0, 0.0)) if det.x == 200
            else (HeadPose(2.0, 20.0, 0.0), (0.0, -25.0))
        ),
    )
    obs = asyncio.run(distributor.process_frame(_frame(), now=3.0))
    # Carbon gate MUST skip student 0 (det.x=200) and ONLY score student 1 (det.x=900) in 1 batch!
    assert len(batch_calls) == 1
    assert len(batch_calls[0]) == 1
    assert batch_calls[0][0][0] == 900
    assert obs[0].state is AttentionState.ON_TASK


def test_seat_reference_reattaches_after_long_track_dropout(monkeypatch):
    det_side = FaceDetection(x=100, y=500, w=60, h=80, score=0.95)
    monkeypatch.setattr(fd, "_detector", _FakeDetector([det_side]))
    monkeypatch.setattr(fd, "_get_detector", lambda: fd._detector)
    monkeypatch.setattr(fd, "_get_mp_pipeline", lambda: None)

    cfg = AttentionConfig(ema_alpha=1.0, calibration_seconds=2.0)
    distributor = fd.FrameDistributor(max_faces=10, config=cfg)
    distributor.tracker.max_lost_frames = 1

    # Side student calibrated with natural +22 deg seat yaw offset
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, det, want: (HeadPose(22.0, 0.0, 0.0), None),
    )
    distributor.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        asyncio.run(distributor.process_frame(_frame(), now=t))
    assert distributor.finish_calibration() == 1

    # Drop student for > max_lost_frames (tracker deletes track 0)
    monkeypatch.setattr(fd, "_detector", _FakeDetector([]))
    asyncio.run(distributor.process_frame(_frame(), now=2.5))
    asyncio.run(distributor.process_frame(_frame(), now=3.0))
    assert len(distributor.tracker._tracks) == 0

    # Student returns at the same seat -> new track_id inherits calibrated yaw=22.0 -> ON_TASK (not OFF_TASK!)
    monkeypatch.setattr(fd, "_detector", _FakeDetector([det_side]))
    obs = asyncio.run(distributor.process_frame(_frame(), now=3.5))
    assert len(obs) == 1
    assert obs[0].state is AttentionState.ON_TASK


def test_ema_stabilized_desk_boxes_and_2tier_carbon_cascade(monkeypatch):
    from app.pipeline.attention_classifier import (
        TIER2_COMPACT7_GAZE_FEATURE_NAMES,
        TIER2_COMPACT9_GAZE_DUAL_VLM_FEATURE_NAMES,
        fit_blend_classifier,
    )

    dets = [
        FaceDetection(x=200, y=400, w=80, h=100, score=0.95),  # student 0: strong SigLIP -> NO CLIP escalation!
        FaceDetection(x=900, y=400, w=80, h=100, score=0.95),  # student 1: ambiguous SigLIP -> escalate to CLIP!
    ]
    monkeypatch.setattr(fd, "_detector", _FakeDetector(dets))
    monkeypatch.setattr(fd, "_get_detector", lambda: fd._detector)
    monkeypatch.setattr(fd, "_get_mp_pipeline", lambda: None)

    ff = TIER2_COMPACT9_GAZE_DUAL_VLM_FEATURE_NAMES
    feat_dicts = []
    y = []
    for i in range(60):
        d = {k: 0.0 for k in ff}
        if i < 20:
            y.append("on_task")
        elif i < 40:
            d["dev_pitch"] = 20.0
            d["vlm_desk_minus_off"] = 3.0
            d["siglip_desk_minus_off"] = 3.0
            y.append("desk_work")
        else:
            d["dev_pitch"] = 20.0
            d["vlm_desk_minus_off"] = -3.0
            d["siglip_desk_minus_off"] = -3.0
            y.append("off_task")
        feat_dicts.append(d)

    clf = fit_blend_classifier(
        feat_dicts, y,
        flat_features=ff,
        stage1_features=TIER2_COMPACT7_GAZE_FEATURE_NAMES,
        stage2_features=("abs_dev_yaw", "vlm_desk_minus_off", "siglip_desk_minus_off"),
        l2=1.0,
        temporal_filter="hmm",
        cascade_feature="siglip_desk_minus_off",
        cascade_tau=1.5,
        fast_flat_features=TIER2_COMPACT7_GAZE_FEATURE_NAMES + ("siglip_desk_minus_off",),
        fast_stage2_features=("abs_dev_yaw", "siglip_desk_minus_off"),
    )

    cfg = AttentionConfig(ema_alpha=1.0, min_face_px_for_gaze=40, calibration_seconds=2.0)
    distributor = fd.FrameDistributor(max_faces=10, config=cfg)
    distributor.engine.classifier = clf

    sig_calls, clip_calls = [], []

    class _StubSig:
        is_gpu = True
        model_size_mb = 350.0

        def score_face_desks_batch(self, frame, boxes):
            sig_calls.append(list(boxes))
            return [3.0 if b[0] < 500 else 0.5 for b in boxes]

    class _StubClip:
        is_gpu = True
        model_size_mb = 1160.0

        def score_face_desks_batch(self, frame, boxes):
            clip_calls.append(list(boxes))
            return [-3.0 for _ in boxes]

    monkeypatch.setattr(fd.settings, "ENABLE_DESK_CONTEXT", True)
    monkeypatch.setattr(fd.settings, "DESK_CONTEXT_REFRESH_BUDGET", 4)
    monkeypatch.setattr(fd, "_get_secondary_desk_context_model", lambda: _StubSig())
    monkeypatch.setattr(fd, "_get_desk_context_model", lambda: _StubClip())
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, det, want: (HeadPose(0.0, 0.0, 0.0), (0.0, 0.0)),
    )
    distributor.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        asyncio.run(distributor.process_frame(_frame(), now=t))
    distributor.finish_calibration()

    # Post-cal jitter +20px on student 1: EMA box smoothing keeps box < 920 (0.35*920 + 0.65*900 = 907)
    jitter_dets = [
        FaceDetection(x=200, y=400, w=80, h=100, score=0.95),
        FaceDetection(x=920, y=400, w=80, h=100, score=0.95),
    ]
    monkeypatch.setattr(fd, "_detector", _FakeDetector(jitter_dets))
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, det, want: (HeadPose(2.0, 20.0, 0.0), (0.0, -25.0)),
    )
    asyncio.run(distributor.process_frame(_frame(), now=3.0))

    assert len(sig_calls) == 1 and len(sig_calls[0]) == 2  # SigLIP scored both pitched students
    assert len(clip_calls) == 1 and len(clip_calls[0]) == 1  # CLIP ONLY escalated for ambiguous student 1!
    assert clip_calls[0][0][0] == 907  # EMA-stabilized x instead of raw 920!


def test_cascade_max_yaw_skips_heavy_vlm_and_cpu_routes_to_fast(monkeypatch):
    from app.pipeline.attention_classifier import (
        TIER2_COMPACT7_GAZE_FEATURE_NAMES,
        TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
        TIER2_COMPACT9_GAZE_DUAL_VLM_FEATURE_NAMES,
        fit_cascade_logreg,
    )

    dets = [
        FaceDetection(x=200, y=400, w=80, h=100, score=0.95),  # student 0: frontal + ambiguous -> heavy VLM
        FaceDetection(x=900, y=400, w=80, h=100, score=0.95),  # student 1: sideways (yaw=30 >= 24) -> skip heavy VLM
    ]
    monkeypatch.setattr(fd, "_detector", _FakeDetector(dets))
    monkeypatch.setattr(fd, "_get_detector", lambda: fd._detector)
    monkeypatch.setattr(fd, "_get_mp_pipeline", lambda: None)

    ff = TIER2_COMPACT9_GAZE_DUAL_VLM_FEATURE_NAMES
    feat_dicts, y = [], []
    for i in range(60):
        d = {k: 0.0 for k in ff}
        if i < 20:
            y.append("on_task")
        elif i < 40:
            d["dev_pitch"] = 20.0
            d["vlm_desk_minus_off"] = 3.0
            d["siglip_desk_minus_off"] = 3.0
            y.append("desk_work")
        else:
            d["dev_pitch"] = 20.0
            d["vlm_desk_minus_off"] = -3.0
            d["siglip_desk_minus_off"] = -3.0
            y.append("off_task")
        feat_dicts.append(d)

    clf = fit_cascade_logreg(
        feat_dicts, y,
        heavy_features=TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
        fast_features=TIER2_COMPACT7_GAZE_FEATURE_NAMES + ("siglip_desk_minus_off",),
        l2=1.0,
        cascade_tau=3.0,
        cascade_max_yaw=24.0,
    )
    cfg = AttentionConfig(ema_alpha=1.0, min_face_px_for_gaze=40, calibration_seconds=2.0)
    distributor = fd.FrameDistributor(max_faces=10, config=cfg)
    distributor.engine.classifier = clf

    sig_calls, heavy_calls = [], []

    class _StubSig:
        is_gpu = True
        model_size_mb = 355.0

        def score_face_desks_batch(self, frame, boxes):
            sig_calls.append(list(boxes))
            return [0.5 for _ in boxes]

    class _StubHeavy:
        def __init__(self, gpu: bool):
            self.is_gpu = gpu
            self.model_size_mb = 817.4

        def score_face_desks_batch(self, frame, boxes):
            heavy_calls.append(list(boxes))
            return [-3.0 for _ in boxes]

    heavy_stub = _StubHeavy(gpu=True)
    monkeypatch.setattr(fd.settings, "ENABLE_DESK_CONTEXT", True)
    monkeypatch.setattr(fd.settings, "DESK_CONTEXT_REFRESH_BUDGET", 4)
    monkeypatch.setattr(fd, "_get_secondary_desk_context_model", lambda: _StubSig())
    monkeypatch.setattr(fd, "_get_desk_context_model", lambda: heavy_stub)
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, det, want: (HeadPose(0.0, 0.0, 0.0), (0.0, 0.0)),
    )
    distributor.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        asyncio.run(distributor.process_frame(_frame(), now=t))
    distributor.finish_calibration()

    # GPU: both students get SigLIP=0.5, but sideways student 1 (yaw=30 >= 24) skips SO400M!
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, det, want: (
            (HeadPose(3.0, 20.0, 0.0), (0.0, -25.0)) if det.x == 200
            else (HeadPose(30.0, 20.0, 0.0), (0.0, -25.0))
        ),
    )
    asyncio.run(distributor.process_frame(_frame(), now=3.0))
    assert len(sig_calls) == 1 and len(sig_calls[0]) == 2
    assert len(heavy_calls) == 1 and len(heavy_calls[0]) == 1
    assert heavy_calls[0][0][0] == 200

    # CPU: large primary model (>500MB on CPU) must NOT run at all; routes cleanly to fast head
    heavy_stub.is_gpu = False
    asyncio.run(distributor.process_frame(_frame(), now=3.5))
    assert len(sig_calls) == 2
    assert len(heavy_calls) == 1  # unchanged!


def test_gaze_estimator_auto_backbone_selects_r50_on_cuda_and_m1_on_cpu(monkeypatch, tmp_path):
    from app.pipeline import gaze_onnx

    (tmp_path / "resnet50_gaze.onnx").write_bytes(b"r50")
    (tmp_path / "mobileone_s0_gaze.onnx").write_bytes(b"m1")
    monkeypatch.setattr(gaze_onnx, "_WEIGHTS_DIR", str(tmp_path))

    class _IO:
        def __init__(self, name):
            self.name = name

    def make_stub(provider):
        class _StubSess:
            def get_providers(self):
                return [provider]

            def get_inputs(self):
                return [_IO("input")]

            def get_outputs(self):
                return [_IO("yaw"), _IO("pitch")]

        return _StubSess()

    monkeypatch.setattr(gaze_onnx, "create_ort_session", lambda *a, **kw: make_stub("CUDAExecutionProvider"))
    assert gaze_onnx.GazeEstimatorONNX(backbone="auto").backbone == "resnet50"

    monkeypatch.setattr(gaze_onnx, "create_ort_session", lambda *a, **kw: make_stub("CPUExecutionProvider"))
    assert gaze_onnx.GazeEstimatorONNX(backbone="auto").backbone == "mobileone_s0"


def test_frame_distributor_forwards_multi_axis_vlm_scores_for_axes_classifier(monkeypatch):
    from app.pipeline.attention_classifier import (
        TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
        TIER2_BENCHMAX_V2_UNION_FEATURE_NAMES,
        fit_cascade_logreg,
    )

    det = FaceDetection(x=200, y=400, w=80, h=100, score=0.95)
    monkeypatch.setattr(fd, "_detector", _FakeDetector([det]))
    monkeypatch.setattr(fd, "_get_detector", lambda: fd._detector)
    monkeypatch.setattr(fd, "_get_mp_pipeline", lambda: None)

    feat_dicts, y = [], []
    for i in range(60):
        d = {k: 0.0 for k in TIER2_BENCHMAX_V2_UNION_FEATURE_NAMES}
        if i < 20:
            y.append("on_task")
        elif i < 40:
            d["dev_pitch"] = 20.0
            d["vlm_desk_minus_phone"] = 3.0
            d["vlm_desk_minus_other"] = 3.0
            d["siglip_desk_minus_off"] = 3.0
            y.append("desk_work")
        else:
            d["dev_pitch"] = 20.0
            d["vlm_desk_minus_phone"] = -3.0
            d["vlm_desk_minus_other"] = -1.0
            d["siglip_desk_minus_off"] = -3.0
            y.append("off_task")
        feat_dicts.append(d)

    clf = fit_cascade_logreg(
        feat_dicts, y,
        heavy_features=TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
        fast_features=TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        l2=1.0,
        cascade_tau=3.5,
        cascade_max_yaw=24.0,
    )
    cfg = AttentionConfig(ema_alpha=1.0, min_face_px_for_gaze=40, calibration_seconds=2.0)
    distributor = fd.FrameDistributor(max_faces=10, config=cfg)
    distributor.engine.classifier = clf

    axes_calls = []

    class _StubSig:
        is_gpu = True
        model_size_mb = 355.0

        def score_face_desks_batch(self, frame, boxes):
            return [0.5 for _ in boxes]

    class _StubAxesHeavy:
        is_gpu = True
        model_size_mb = 817.4

        def score_face_desks_axes_batch(self, frame, boxes):
            axes_calls.append(list(boxes))
            return [{"desk_minus_off": -2.0, "desk_minus_phone": -4.0, "desk_minus_other": 1.0} for _ in boxes]

    monkeypatch.setattr(fd.settings, "ENABLE_DESK_CONTEXT", True)
    monkeypatch.setattr(fd.settings, "DESK_CONTEXT_REFRESH_BUDGET", 4)
    monkeypatch.setattr(fd, "_get_secondary_desk_context_model", lambda: _StubSig())
    monkeypatch.setattr(fd, "_get_desk_context_model", lambda: _StubAxesHeavy())
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, d, want: (HeadPose(0.0, 0.0, 0.0), (0.0, 0.0)),
    )
    distributor.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        asyncio.run(distributor.process_frame(_frame(), now=t))
    distributor.finish_calibration()

    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, d, want: (HeadPose(3.0, 20.0, 0.0), (0.0, -25.0)),
    )
    obs = asyncio.run(distributor.process_frame(_frame(), now=3.0))
    assert len(axes_calls) == 1
    tid = next(iter(distributor.engine.students))
    assert distributor.engine.students[tid].ema_desk_context_axes["desk_minus_phone"] == pytest.approx(-4.0)
    assert obs[0].state is AttentionState.OFF_TASK


def test_ghost_lost_tracks_excluded_from_class_metrics(monkeypatch):
    det_a = FaceDetection(x=100, y=400, w=80, h=100, score=0.95)
    det_b = FaceDetection(x=900, y=400, w=80, h=100, score=0.95)
    det_b_far = FaceDetection(x=1250, y=400, w=80, h=100, score=0.95)  # spawns new track while det_b is lost

    monkeypatch.setattr(fd, "_detector", _FakeDetector([det_a, det_b]))
    monkeypatch.setattr(fd, "_get_detector", lambda: fd._detector)
    monkeypatch.setattr(fd, "_get_mp_pipeline", lambda: None)

    cfg = AttentionConfig(ema_alpha=1.0, calibration_seconds=2.0)
    distributor = fd.FrameDistributor(max_faces=10, config=cfg)
    distributor.tracker.max_lost_frames = 5
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, d, want: (HeadPose(0.0, 0.0, 0.0), None),
    )
    distributor.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        asyncio.run(distributor.process_frame(_frame(), now=t))
    assert distributor.finish_calibration() == 2

    # Frame with shifted detection spawns track 2 while track 1 still coasts in tracker._tracks
    monkeypatch.setattr(fd, "_detector", _FakeDetector([det_a, det_b_far]))
    obs = asyncio.run(distributor.process_frame(_frame(), now=3.0))
    metrics = distributor.aggregate_class_metrics(obs, now=3.0)
    assert len(distributor.tracker._tracks) == 3  # ghost track kept for brief recovery
    assert metrics["student_count"] == 2
    assert metrics["tracked_count"] == 2
    assert sum(metrics["state_counts"].values()) == 2

    # Track 1 can still re-attach cleanly within max_lost_frames
    monkeypatch.setattr(fd, "_detector", _FakeDetector([det_a, det_b]))
    obs2 = asyncio.run(distributor.process_frame(_frame(), now=3.5))
    metrics2 = distributor.aggregate_class_metrics(obs2, now=3.5)
    assert metrics2["student_count"] == 2


def test_2d_seat_reattachment_separates_front_and_back_rows(monkeypatch):
    # Two students sharing nearly identical x, separated vertically in front vs back rows
    front = FaceDetection(x=860, y=760, w=120, h=140, score=0.95)
    back = FaceDetection(x=880, y=380, w=34, h=42, score=0.90)

    monkeypatch.setattr(fd, "_detector", _FakeDetector([front, back]))
    monkeypatch.setattr(fd, "_get_detector", lambda: fd._detector)
    monkeypatch.setattr(fd, "_get_mp_pipeline", lambda: None)

    cfg = AttentionConfig(ema_alpha=1.0, calibration_seconds=2.0)
    distributor = fd.FrameDistributor(max_faces=10, config=cfg)
    distributor.tracker.max_lost_frames = 1
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, d, want: (HeadPose(-18.0 if d.y > 500 else 18.0, 0.0, 0.0), None),
    )
    distributor.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        asyncio.run(distributor.process_frame(_frame(), now=t))
    assert distributor.finish_calibration() == 2

    # Drop both past max_lost_frames so track IDs expire
    monkeypatch.setattr(fd, "_detector", _FakeDetector([]))
    asyncio.run(distributor.process_frame(_frame(), now=2.5))
    asyncio.run(distributor.process_frame(_frame(), now=3.0))
    assert len(distributor.tracker._tracks) == 0

    # Both return -> each inherits their own row's +/-18 deg yaw reference instead of 1D x-collision
    monkeypatch.setattr(fd, "_detector", _FakeDetector([front, back]))
    obs = asyncio.run(distributor.process_frame(_frame(), now=3.5))
    assert all(o.state is AttentionState.ON_TASK for o in obs)


def test_bottom_clipped_front_row_skips_vlm_and_routes_to_pose_only(monkeypatch):
    from app.pipeline.attention_classifier import (
        TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
        TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES,
        fit_cascade_logreg,
    )

    # Bottom-clipped front-row student (y=760, h=155 -> vis ~0.46 < 0.70) + normal mid-row student (y=400, h=80 -> vis=1.0)
    dets = [
        FaceDetection(x=240, y=760, w=125, h=155, score=0.95),
        FaceDetection(x=900, y=400, w=70, h=80, score=0.95),
    ]
    monkeypatch.setattr(fd, "_detector", _FakeDetector(dets))
    monkeypatch.setattr(fd, "_get_detector", lambda: fd._detector)
    monkeypatch.setattr(fd, "_get_mp_pipeline", lambda: None)

    union = list(dict.fromkeys([
        *TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
        *TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        *TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES,
    ]))
    rows, y = [], []
    for i in range(60):
        d = {k: 0.0 for k in union}
        if i < 20:
            y.append("on_task")
        elif i < 40:
            d["dev_pitch"] = 20.0
            d["vlm_desk_minus_phone"] = 3.0
            d["siglip_desk_minus_off"] = 3.0
            y.append("desk_work")
        else:
            d["abs_dev_yaw"] = 30.0
            d["dev_pitch"] = 20.0
            d["vlm_desk_minus_phone"] = -3.0
            d["siglip_desk_minus_off"] = -3.0
            y.append("off_task")
        rows.append(d)

    clf = fit_cascade_logreg(
        rows, y,
        heavy_features=TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
        fast_features=TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        pose_only_features=TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES,
        l2=1.0,
        cascade_tau=5.0,
        cascade_max_yaw=35.0,
    )
    cfg = AttentionConfig(ema_alpha=1.0, min_face_px_for_gaze=40, calibration_seconds=2.0)
    distributor = fd.FrameDistributor(max_faces=10, config=cfg)
    distributor.engine.classifier = clf

    sig_calls, heavy_calls = [], []

    class _StubSig:
        is_gpu = True
        model_size_mb = 355.0

        def score_face_desks_batch(self, frame, boxes):
            sig_calls.append(list(boxes))
            return [0.5 for _ in boxes]

    class _StubHeavy:
        is_gpu = True
        model_size_mb = 817.4

        def score_face_desks_axes_batch(self, frame, boxes):
            heavy_calls.append(list(boxes))
            return [{"desk_minus_off": -3.0, "desk_minus_phone": -4.0, "desk_minus_other": -2.0} for _ in boxes]

    monkeypatch.setattr(fd.settings, "ENABLE_DESK_CONTEXT", True)
    monkeypatch.setattr(fd.settings, "DESK_CONTEXT_REFRESH_BUDGET", 4)
    monkeypatch.setattr(fd.settings, "MIN_DESK_CROP_VISIBILITY", 0.70)
    monkeypatch.setattr(fd, "_get_secondary_desk_context_model", lambda: _StubSig())
    monkeypatch.setattr(fd, "_get_desk_context_model", lambda: _StubHeavy())
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, d, want: (HeadPose(0.0, 0.0, 0.0), (0.0, 0.0)),
    )
    distributor.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        asyncio.run(distributor.process_frame(_frame(), now=t))
    distributor.finish_calibration()

    # Both students pitch down +20 deg: front clipped student skips BOTH VLMs and routes to pose_only (-> DESK_WORK),
    # while unclipped mid-row student runs VLM (receives -4.0 phone -> OFF_TASK)
    monkeypatch.setattr(
        distributor, "_analyse_face",
        lambda frame, d, want: (HeadPose(2.0, 20.0, 0.0), (0.0, -20.0)),
    )
    obs = asyncio.run(distributor.process_frame(_frame(), now=3.0))
    assert len(sig_calls) == 1 and len(sig_calls[0]) == 1
    assert sig_calls[0][0][0] == 900  # only unclipped mid-row student!
    assert len(heavy_calls) == 1 and heavy_calls[0][0][0] == 900
    assert obs[0].state is AttentionState.DESK_WORK
    assert obs[1].state is AttentionState.OFF_TASK


def test_rtmpose_cascade_prefers_rtmpose_for_small_back_row_faces(monkeypatch, pipeline):
    distributor, detections = pipeline
    back_det = FaceDetection(x=860, y=470, w=32, h=40, score=0.45)  # size_px=32 (<40px)
    front_det = detections[0]  # size_px=120 (>=40px)
    calls = {"mp": 0, "rtm": 0}

    def fake_mp(frame, det):
        calls["mp"] += 1
        return HeadPose(1.0, 2.0, 0.0)

    def fake_rtm(frame, det):
        calls["rtm"] += 1
        return HeadPose(2.0, 19.0, 0.0)

    monkeypatch.setattr(fd.settings, "HEAD_POSE_BACKEND", "rtmpose_cascade")
    monkeypatch.setattr(fd.settings, "MIN_FACE_PX_FOR_MEDIAPIPE", 40)
    monkeypatch.setattr(fd.settings, "ENABLE_BODY_EVENTS", False)
    monkeypatch.setattr(fd, "_gaze_model", None)
    monkeypatch.setattr(fd, "_gaze_load_failed", True)
    monkeypatch.setattr(distributor, "_pose_mediapipe", fake_mp)
    monkeypatch.setattr(distributor, "_pose_rtmpose", fake_rtm)

    res_back = distributor._analyse_face(_frame(), back_det, want_gaze=False)
    assert res_back == (HeadPose(2.0, 19.0, 0.0), None)
    assert calls == {"mp": 0, "rtm": 1}

    res_front = distributor._analyse_face(_frame(), front_det, want_gaze=False)
    assert res_front == (HeadPose(1.0, 2.0, 0.0), None)
    assert calls == {"mp": 1, "rtm": 1}




