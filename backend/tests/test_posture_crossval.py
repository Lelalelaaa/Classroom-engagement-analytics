import json

import cv2
import numpy as np
import pytest

from eval.posture_crossval import (
    L_SH, L_WR, NOSE, R_SH, R_WR, ExtractConfig, Person, PostureConfig,
    aggregate_frame, align, compare, evaluate, load_model_series, person_posture, redact,
)


def _person(head_y: float, nose_x: float = 100.0, wrists=None) -> Person:
    """A seated student: shoulders 60 px apart at y=200, centred on x=100."""
    kps = np.zeros((17, 3), np.float32)
    kps[L_SH] = (130, 200, 0.9)
    kps[R_SH] = (70, 200, 0.9)
    kps[NOSE] = (nose_x, head_y, 0.9)
    for idx, (x, y) in zip((L_WR, R_WR), wrists or []):
        kps[idx] = (x, y, 0.9)
    return Person(np.array([60, 120, 140, 320], np.float32), kps, 0.9)


def test_upright_and_facing_front_scores_high():
    pp = person_posture(_person(head_y=160), PostureConfig())
    assert pp.upright == pytest.approx(1.0)
    assert pp.facing == pytest.approx(1.0)
    assert pp.score == pytest.approx(1.0)


def test_turned_head_lowers_facing():
    pp = person_posture(_person(head_y=160, nose_x=135), PostureConfig())
    assert pp.facing < 0.5
    assert pp.score < 0.8


def test_head_down_is_desk_work_only_with_hands_in_front():
    cfg = PostureConfig()
    slumped = person_posture(_person(head_y=198), cfg)
    writing = person_posture(_person(head_y=198, wrists=[(110, 260)]), cfg)
    assert not slumped.desk_work and slumped.upright == pytest.approx(0.0)
    assert writing.desk_work and writing.upright == pytest.approx(cfg.desk_work_credit)

    penalize = person_posture(_person(head_y=198, wrists=[(110, 260)]),
                              PostureConfig(head_down_policy="penalize"))
    assert not penalize.desk_work and penalize.upright == pytest.approx(0.0)


def test_hand_raise_overrides_to_full_score():
    pp = person_posture(_person(head_y=198, nose_x=140, wrists=[(140, 120)]), PostureConfig())
    assert pp.hand_raised
    assert pp.score == 1.0


def test_missing_shoulder_is_unknown_not_engaged():
    p = _person(head_y=160)
    p.kps[L_SH, 2] = 0.0
    assert person_posture(p, PostureConfig()) is None


def test_aggregate_excludes_unknown_and_reports_coverage():
    cfg = ExtractConfig()
    people = [_person(160), _person(160)]
    postures = [person_posture(people[0], cfg.posture), None]
    row = aggregate_frame(4.0, people, postures, [0.0, None], faces_anonymized=2, cfg=cfg)
    assert row.anonymized_student_count == 2
    assert row.posture_coverage == 0.5
    assert row.posture_score == 100.0
    assert row.motion_score == 100.0
    assert row.aggregate_proxy_score == 100.0


def test_redact_destroys_face_pixels():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    before = frame[40:60, 40:60].copy()
    redact(frame, (40, 40, 20, 20), pad=0.0, mode="pixelate")
    # pixelation leaves at most a handful of distinct colours where there were hundreds
    assert len(np.unique(frame[40:60, 40:60].reshape(-1, 3), axis=0)) < 50
    assert not np.array_equal(before, frame[40:60, 40:60])


def test_align_uses_last_tick_at_or_before_and_drops_far_pairs():
    model_t = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 10.0])
    model_s = np.array([10, 20, 30, 40, 50, 60], float)
    proxy_t = np.array([0.7, 2.0, 6.0])
    proxy_s = np.array([1.0, 2.0, 3.0])
    t, m, p = align(proxy_t, proxy_s, model_t, model_s, tolerance_s=1.0)
    assert list(t) == [0.7, 2.0]
    assert list(m) == [20, 50]
    assert list(p) == [1.0, 2.0]


def test_evaluate_perfect_and_offset_series():
    x = np.linspace(20, 90, 30) + np.sin(np.arange(30))
    res = evaluate(x, x + 5.0, n_boot=200)
    assert res["pearson_r"] == pytest.approx(1.0)
    assert res["mae"] == pytest.approx(5.0)
    assert res["bias_model_minus_proxy"] == pytest.approx(-5.0)
    assert res["n_effective"] <= res["n"]


def test_evaluate_constant_series_is_undefined_not_zero():
    res = evaluate(np.full(10, 100.0), np.linspace(0, 100, 10))
    assert res["pearson_r"] is None
    assert res["mae"] > 0


def test_lag_scan_finds_a_delayed_model():
    t = np.arange(0, 60, 2.0)
    signal = np.sin(t / 5.0) * 30 + 50
    # the model shows at time t what the proxy showed 4 s earlier
    model_t = t
    model_s = np.interp(t - 4.0, t, signal)
    res = compare(t, signal, model_t, model_s, tolerance_s=1.0, max_lag_s=8, lag_step_s=2)
    assert res["best_lag"]["lag_s"] == pytest.approx(4.0)


def test_load_reli_timeline_drops_calibration_and_untracked(tmp_path):
    path = tmp_path / "timeline.json"
    path.write_text(json.dumps({"frames": [
        {"t": 0.0, "class_engagement": 0.0, "is_calibrating": True, "tracked_count": 0},
        {"t": 6.0, "class_engagement": 0.0, "is_calibrating": False, "tracked_count": 0},
        {"t": 6.5, "class_engagement": 80.0, "is_calibrating": False, "tracked_count": 5},
    ]}))
    t, s = load_model_series(str(path))
    assert list(t) == [6.5]
    assert list(s) == [80.0]


def test_load_csv_rescales_unit_interval(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text("timestamp,score\n0,0.5\n2,0.75\n")
    t, s = load_model_series(str(path))
    assert list(s) == [50.0, 75.0]


def test_flow_treats_whole_frame_shift_as_a_cut():
    from eval.posture_crossval import MotionConfig, flow_magnitude

    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.integers(0, 255, (120, 160), dtype=np.uint8), (7, 7), 0)
    still = flow_magnitude(base, base.copy(), MotionConfig())
    assert still is not None and still.mean() < 0.1

    patch = base.copy()
    patch[40:80, 60:100] = np.roll(base[40:80, 60:100], 3, axis=1)   # one student moves
    assert flow_magnitude(base, patch, MotionConfig()) is not None

    unrelated = cv2.GaussianBlur(rng.integers(0, 255, (120, 160), dtype=np.uint8), (7, 7), 0)
    assert flow_magnitude(base, unrelated, MotionConfig()) is None


def test_contained_partial_detection_is_dropped():
    from eval.posture_crossval import _drop_contained

    whole = _person(160)
    part = _person(160)
    part.bbox = np.array([70, 200, 130, 300], np.float32)   # inside whole's 60-140 x 120-320
    other = _person(160)
    other.bbox = np.array([300, 120, 380, 320], np.float32)
    kept = _drop_contained([part, whole, other])
    assert {id(p) for p in kept} == {id(whole), id(other)}
