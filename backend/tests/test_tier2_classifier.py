import numpy as np
import pytest

from app.config import settings
from app.pipeline.attention_classifier import (
    TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
    TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
    TIER2_BENCHMAX_V2_UNION_FEATURE_NAMES,
    TIER2_BENCHMAX_V5_UNION_FEATURE_NAMES,
    TIER2_COMPACT_FEATURE_NAMES,
    TIER2_COMPACT7_GAZE_FEATURE_NAMES,
    TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
    TIER2_COMPACT9_GAZE_DUAL_VLM_FEATURE_NAMES,
    TIER2_FEATURE_NAMES,
    TabularAttentionClassifier,
    compute_yunet_geometry,
    fit_blend_classifier,
    fit_cascade_logreg,
    fit_hierarchical_logreg,
    fit_logreg,
    fit_mlp,
    hmm_filter_probs,
)
from app.pipeline.engagement_engine import (
    AttentionConfig,
    AttentionEngine,
    AttentionState,
)
from app.pipeline.head_pose import HeadPose


def test_compute_yunet_geometry_detects_horizontal_and_vertical_shift():
    # Centered frontal face: right_eye=(40,40), left_eye=(80,40), nose=(60,55), mouths=(45,75),(75,75)
    frontal = np.array([
        [40.0, 40.0],
        [80.0, 40.0],
        [60.0, 55.0],
        [45.0, 75.0],
        [75.0, 75.0],
    ], dtype=np.float32)
    geom_front = compute_yunet_geometry(frontal)
    assert geom_front is not None
    assert geom_front[0] == pytest.approx(0.0, abs=1e-5)
    assert geom_front[1] == pytest.approx(15.0 / 35.0, abs=1e-5)

    # Turned right and looking down (nose moves +x and +y)
    turned = frontal.copy()
    turned[2] = [72.0, 68.0]
    geom_turned = compute_yunet_geometry(turned)
    assert geom_turned is not None
    assert geom_turned[0] > geom_front[0]
    assert geom_turned[1] > geom_front[1]

    # Zero-initialized landmarks must safely return None
    assert compute_yunet_geometry(np.zeros((5, 2), dtype=np.float32)) is None


def test_logreg_and_mlp_fit_predict_and_json_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    n_per = 60
    d = len(TIER2_FEATURE_NAMES)
    idx_yaw = TIER2_FEATURE_NAMES.index("abs_dev_yaw")
    idx_pitch = TIER2_FEATURE_NAMES.index("dev_pitch")
    idx_std = TIER2_FEATURE_NAMES.index("yaw_std_3s")

    X = rng.normal(0.0, 1.0, size=(3 * n_per, d))
    y = []
    # on_task: low yaw, near-zero pitch
    X[:n_per, idx_yaw] = rng.normal(3.0, 1.5, n_per)
    X[:n_per, idx_pitch] = rng.normal(-2.0, 2.0, n_per)
    X[:n_per, idx_std] = rng.normal(1.0, 0.5, n_per)
    y.extend(["on_task"] * n_per)

    # desk_work: low yaw, positive downward pitch, low std
    X[n_per:2*n_per, idx_yaw] = rng.normal(5.0, 2.0, n_per)
    X[n_per:2*n_per, idx_pitch] = rng.normal(18.0, 2.5, n_per)
    X[n_per:2*n_per, idx_std] = rng.normal(1.2, 0.5, n_per)
    y.extend(["desk_work"] * n_per)

    # off_task: high yaw, high std
    X[2*n_per:, idx_yaw] = rng.normal(25.0, 3.0, n_per)
    X[2*n_per:, idx_pitch] = rng.normal(2.0, 3.0, n_per)
    X[2*n_per:, idx_std] = rng.normal(8.0, 1.5, n_per)
    y.extend(["off_task"] * n_per)

    for clf in (
        fit_logreg(X, y, l2=0.5),
        fit_logreg(X, y, l2=0.5, poly_squared=True),
        fit_mlp(X, y, hidden=8, l2=0.5, seed=42),
    ):
        correct = 0
        for row, truth in zip(X, y):
            feats = dict(zip(TIER2_FEATURE_NAMES, row))
            probs = clf.predict_proba(feats)
            assert sum(probs.values()) == pytest.approx(1.0, abs=1e-6)
            if clf.predict(feats).value == truth:
                correct += 1
        assert correct / len(y) >= 0.95

        save_path = tmp_path / f"{clf.model_type}.json"
        clf.save(save_path)
        reloaded = TabularAttentionClassifier.load(save_path)
        sample = dict(zip(TIER2_FEATURE_NAMES, X[0]))
        assert reloaded.predict_proba(sample) == pytest.approx(clf.predict_proba(sample), abs=1e-6)

    # Confidence gate returns UNKNOWN when threshold is unreachably high
    gated = fit_logreg(X, y, min_confidence=1.01)
    assert gated.predict(dict(zip(TIER2_FEATURE_NAMES, X[0]))) is AttentionState.UNKNOWN


def test_attention_engine_uses_tier2_classifier_including_mp_failed_fallback(tmp_path):
    # Train a clean logreg where large dev_pitch -> desk_work, large abs_dev_nose_x -> off_task
    idx_yaw = TIER2_FEATURE_NAMES.index("abs_dev_yaw")
    idx_pitch = TIER2_FEATURE_NAMES.index("dev_pitch")
    idx_nose_x = TIER2_FEATURE_NAMES.index("abs_dev_nose_x")
    idx_mp_fail = TIER2_FEATURE_NAMES.index("mp_failed")
    d = len(TIER2_FEATURE_NAMES)

    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 0.2, size=(90, d))
    y = []
    # on_task
    X[:30, idx_yaw] = 1.0
    X[:30, idx_pitch] = 0.0
    X[:30, idx_nose_x] = 0.02
    X[:30, idx_mp_fail] = 0.0
    y.extend(["on_task"] * 30)
    # desk_work
    X[30:60, idx_yaw] = 2.0
    X[30:60, idx_pitch] = 20.0
    X[30:60, idx_nose_x] = 0.03
    X[30:60, idx_mp_fail] = 0.0
    y.extend(["desk_work"] * 30)
    # off_task: half high-yaw with MediaPipe, half MediaPipe dropout with large YuNet nose shift
    X[60:75, idx_yaw] = 30.0
    X[60:75, idx_pitch] = 0.0
    X[60:75, idx_nose_x] = 0.45
    X[60:75, idx_mp_fail] = 0.0
    X[75:, idx_yaw] = 2.0
    X[75:, idx_pitch] = 10.0
    X[75:, idx_nose_x] = 0.45
    X[75:, idx_mp_fail] = 1.0
    y.extend(["off_task"] * 30)

    model_path = tmp_path / "tier2.json"
    fit_logreg(X, y, l2=0.5).save(model_path)

    cfg = AttentionConfig(ema_alpha=1.0, calibration_seconds=2.0, classifier_path=str(model_path))
    engine = AttentionEngine(cfg)
    assert engine.classifier is not None

    engine.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0, 1.5):
        engine.observe(0, t, HeadPose(0.0, 0.0, 0.0), face_px=100, yunet_geom=(0.0, 0.4))
    assert engine.finish_calibration() == 1
    assert engine.students[0].ref_nose_x == pytest.approx(0.0)

    engine.observe(0, 3.0, HeadPose(1.0, 0.0, 0.0), face_px=100, yunet_geom=(0.01, 0.4))
    assert engine.students[0].state is AttentionState.ON_TASK

    engine.observe(0, 3.5, HeadPose(2.0, 20.0, 0.0), face_px=100, yunet_geom=(0.02, 0.55))
    assert engine.students[0].state is AttentionState.DESK_WORK

    # Even with head_pose=None (MediaPipe failed), YuNet geometry drives Tier 2 instead of UNKNOWN
    engine.observe(0, 4.0, None, face_px=100, yunet_geom=(0.50, 0.4))
    assert engine.students[0].state is AttentionState.OFF_TASK


def test_attention_engine_tier2_prob_ema_smooths_single_frame_spike(tmp_path):
    idx_yaw = TIER2_FEATURE_NAMES.index("abs_dev_yaw")
    d = len(TIER2_FEATURE_NAMES)
    X = np.zeros((60, d), dtype=np.float64)
    y = ["on_task"] * 30 + ["off_task"] * 30
    X[:30, idx_yaw] = 1.0
    X[30:, idx_yaw] = 30.0

    model_path = tmp_path / "tier2_ema.json"
    fit_logreg(X, y, l2=0.5).save(model_path)

    cfg = AttentionConfig(ema_alpha=0.25, calibration_seconds=2.0, classifier_path=str(model_path))
    engine = AttentionEngine(cfg)
    engine.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0):
        engine.observe(0, t, HeadPose(0.0, 0.0, 0.0), face_px=100)
    engine.finish_calibration()

    # Build strong on_task probability mass, then inject one sharp single-frame head-turn outlier
    for t in (2.5, 3.0, 3.5):
        engine.observe(0, t, HeadPose(1.0, 0.0, 0.0), face_px=100)
        assert engine.students[0].state is AttentionState.ON_TASK

    engine.observe(0, 4.0, HeadPose(45.0, 0.0, 0.0), face_px=100)
    assert engine.students[0].state is AttentionState.ON_TASK


def test_default_settings_load_tier2_compact8_gaze_clip_classifier():
    cfg = AttentionConfig.from_settings(settings)
    engine = AttentionEngine(cfg)
    assert engine.classifier is not None
    assert engine.classifier.feature_names == list(TIER2_BENCHMAX_V5_UNION_FEATURE_NAMES)
    assert engine.classifier.model_type == "cascade_logreg"
    assert engine.classifier.temporal_filter == "hmm"
    assert engine.classifier.hmm_stay_1s == pytest.approx(0.35)
    assert engine.classifier.hmm_gamma == pytest.approx(1.00)
    assert engine.classifier.cascade_tau == pytest.approx(6.0)
    assert engine.classifier.cascade_max_yaw == pytest.approx(40.0)
    assert "pose_only" in engine.classifier.submodels


def test_attention_engine_desk_context_separates_looking_down_desk_vs_off_task(tmp_path):
    X = np.zeros((40, len(TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES)), dtype=np.float64)
    idx_pitch = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES.index("dev_pitch")
    idx_vlm = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES.index("vlm_desk_minus_off")
    # Same downward head pitch (+20 deg) for both desk_work and phone off_task, separated by vlm_desk_minus_off
    X[:20, idx_pitch] = 20.0
    X[:20, idx_vlm] = 1.5
    X[20:, idx_pitch] = 20.0
    X[20:, idx_vlm] = -2.0
    y = ["desk_work"] * 20 + ["off_task"] * 20

    model_path = tmp_path / "compact8.json"
    fit_logreg(
        X, y, feature_names=TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES, l2=0.5
    ).save(model_path)

    cfg = AttentionConfig(
        ema_alpha=1.0,
        calibration_seconds=2.0,
        min_face_px_for_gaze=40,
        classifier_path=str(model_path),
    )
    engine = AttentionEngine(cfg)
    engine.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0):
        engine.observe(0, t, HeadPose(0.0, 0.0, 0.0), face_px=60)
    engine.finish_calibration()

    # No desk_context_logit yet -> defaults cleanly to 0.0
    _, feats_none = engine.extract_features(0, 3.0, HeadPose(2.0, 20.0, 0.0), face_px=60)
    assert feats_none["vlm_desk_minus_off"] == 0.0

    # Positive CLIP desk logit -> desk_work; negative CLIP phone/off logit -> off_task
    st_desk = engine.observe(0, 3.5, HeadPose(2.0, 20.0, 0.0), face_px=60, desk_context_logit=1.5)
    assert st_desk.state is AttentionState.DESK_WORK

    st_off = engine.observe(0, 4.0, HeadPose(2.0, 20.0, 0.0), face_px=60, desk_context_logit=-2.5)
    assert st_off.state is AttentionState.OFF_TASK


def test_attention_engine_gaze_minus_head_pitch_feature_and_no_yaw_bleed(tmp_path):
    X = np.zeros((20, len(TIER2_COMPACT7_GAZE_FEATURE_NAMES)), dtype=np.float64)
    y = ["on_task"] * 10 + ["desk_work"] * 10
    X[10:, TIER2_COMPACT7_GAZE_FEATURE_NAMES.index("gaze_minus_head_pitch")] = 20.0
    model_path = tmp_path / "compact7.json"
    fit_logreg(
        X, y, feature_names=TIER2_COMPACT7_GAZE_FEATURE_NAMES, l2=0.5
    ).save(model_path)

    cfg = AttentionConfig(
        ema_alpha=1.0,
        calibration_seconds=2.0,
        min_face_px_for_gaze=40,
        gaze_yaw_sign=-1.0,
        gaze_pitch_sign=-1.0,
        classifier_path=str(model_path),
    )
    engine = AttentionEngine(cfg)
    engine.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0):
        engine.observe(0, t, HeadPose(0.0, 0.0, 0.0), gaze=(0.0, 0.0), face_px=50)
    assert engine.finish_calibration() == 1

    # Noisy gaze yaw (-50.0) must NOT bleed into head abs_dev_yaw, and gaze pitch (-30.0 * -1 = +30)
    # minus head pitch (+4.0) must equal +26.0.
    _, feats = engine.extract_features(
        0, 3.0, HeadPose(2.0, 4.0, 0.0), gaze=(-50.0, -30.0), face_px=50
    )
    assert feats is not None
    assert feats["abs_dev_yaw"] == pytest.approx(2.0)
    assert feats["dev_pitch"] == pytest.approx(4.0)
    assert feats["gaze_minus_head_pitch"] == pytest.approx(26.0)

    # Track 1 has no gaze measurement yet -> gaze_minus_head_pitch defaults cleanly to 0.0
    engine.extract_features(1, 3.0, HeadPose(0.0, 0.0, 0.0), gaze=None, face_px=50)
    _, feats_no_gaze = engine.extract_features(
        1, 3.5, HeadPose(1.0, 2.0, 0.0), gaze=None, face_px=50
    )
    assert feats_no_gaze is not None
    assert feats_no_gaze["gaze_minus_head_pitch"] == 0.0


def test_desk_context_does_not_bleed_in_calibration_and_expires_stale(tmp_path):
    X = np.zeros((20, len(TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES)), dtype=np.float64)
    y = ["on_task"] * 10 + ["off_task"] * 10
    X[10:, TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES.index("vlm_desk_minus_off")] = -3.0
    model_path = tmp_path / "compact8_cal.json"
    fit_logreg(
        X, y, feature_names=TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES, l2=0.5
    ).save(model_path)

    cfg = AttentionConfig(
        ema_alpha=1.0,
        calibration_seconds=2.0,
        min_face_px_for_gaze=40,
        classifier_path=str(model_path),
    )
    engine = AttentionEngine(cfg)
    engine.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0):
        # Negative VLM logit during board calibration must NOT pollute post-cal state
        engine.observe(0, t, HeadPose(0.0, 0.0, 0.0), gaze=(0.0, 0.0), face_px=60, desk_context_logit=-5.0)
    engine.finish_calibration()

    # Post-cal with head pitched down (so carbon gate does not suppress VLM), no fresh VLM -> must be 0.0
    _, feats0 = engine.extract_features(0, 2.5, HeadPose(2.0, 15.0, 0.0), face_px=60)
    assert feats0["vlm_desk_minus_off"] == 0.0

    # Fresh VLM logit updates ema_desk_context, then decays cleanly back to 0.0 after > 8.0s staleness
    _, feats1 = engine.extract_features(
        0, 3.0, HeadPose(2.0, 15.0, 0.0), face_px=60, desk_context_logit=-2.5
    )
    assert feats1["vlm_desk_minus_off"] == pytest.approx(-2.5)

    _, feats_stale = engine.extract_features(0, 12.0, HeadPose(2.0, 15.0, 0.0), face_px=60)
    assert feats_stale["vlm_desk_minus_off"] == 0.0


def test_hierarchical_and_blend_classifier_json_roundtrip_and_cascade(tmp_path):
    rng = np.random.default_rng(19)
    n = 90
    s1 = TIER2_COMPACT7_GAZE_FEATURE_NAMES
    s2 = ("abs_dev_yaw", "abs_yaw_max_3s", "yaw_std_3s", "vlm_desk_minus_off", "siglip_desk_minus_off")
    s2_fast = ("abs_dev_yaw", "abs_yaw_max_3s", "yaw_std_3s", "siglip_desk_minus_off")
    ff = TIER2_COMPACT9_GAZE_DUAL_VLM_FEATURE_NAMES
    ff_fast = TIER2_COMPACT7_GAZE_FEATURE_NAMES + ("siglip_desk_minus_off",)

    feat_dicts = []
    y = []
    for i in range(n):
        d = {k: 0.0 for k in ff}
        if i < 30:
            d["abs_dev_yaw"] = float(rng.normal(2.0, 0.5))
            d["dev_pitch"] = float(rng.normal(0.0, 1.0))
            y.append("on_task")
        elif i < 60:
            d["abs_dev_yaw"] = float(rng.normal(5.0, 1.0))
            d["dev_pitch"] = float(rng.normal(20.0, 1.0))
            d["vlm_desk_minus_off"] = 3.0
            d["siglip_desk_minus_off"] = 3.5
            y.append("desk_work")
        else:
            d["abs_dev_yaw"] = float(rng.normal(8.0, 1.0))
            d["dev_pitch"] = float(rng.normal(20.0, 1.0))
            d["vlm_desk_minus_off"] = -3.0
            d["siglip_desk_minus_off"] = -3.5
            y.append("off_task")
        feat_dicts.append(d)

    hier = fit_hierarchical_logreg(feat_dicts, y, s1, s2, l2_stage1=1.0, l2_stage2=1.0)
    hier_path = tmp_path / "hier.json"
    hier.save(hier_path)
    hier_reloaded = TabularAttentionClassifier.load(hier_path)

    blend = fit_blend_classifier(
        feat_dicts, y,
        flat_features=ff, stage1_features=s1, stage2_features=s2,
        l2=1.0, temporal_filter="hmm", hmm_stay_1s=0.88, hmm_gamma=0.40,
        cascade_feature="siglip_desk_minus_off", cascade_tau=1.5,
        fast_flat_features=ff_fast, fast_stage2_features=s2_fast,
    )
    blend_path = tmp_path / "blend.json"
    blend.save(blend_path)
    reloaded = TabularAttentionClassifier.load(blend_path)

    sample = {k: 0.0 for k in ff}
    sample["dev_pitch"] = 20.0
    sample["siglip_desk_minus_off"] = 3.5  # |siglip| >= 1.5 -> routes to fast submodel (ignores vlm_desk_minus_off!)
    sample["vlm_desk_minus_off"] = -10.0
    p_fast_a = reloaded.predict_proba(sample)
    sample["vlm_desk_minus_off"] = +10.0
    p_fast_b = reloaded.predict_proba(sample)
    assert p_fast_a == pytest.approx(p_fast_b, abs=1e-9)
    assert reloaded.predict_proba(sample) == pytest.approx(blend.predict_proba(sample), abs=1e-6)
    assert hier_reloaded.predict_proba(sample) == pytest.approx(hier.predict_proba(sample), abs=1e-6)

    # Inside ambiguous band (0 < |siglip| < 1.5), dual model reads vlm_desk_minus_off
    amb = dict(sample)
    amb["siglip_desk_minus_off"] = 0.5
    amb["vlm_desk_minus_off"] = 3.0
    p_desk_amb = reloaded.predict_proba(amb)
    amb["vlm_desk_minus_off"] = -3.0
    p_off_amb = reloaded.predict_proba(amb)
    assert p_desk_amb["desk_work"] > p_off_amb["desk_work"]


def test_hmm_filter_probs_and_engine_secondary_vlm_ttl(tmp_path):
    prev = {"on_task": 0.90, "desk_work": 0.05, "off_task": 0.05}
    spike_off = {"on_task": 0.05, "desk_work": 0.05, "off_task": 0.90}

    p_short = hmm_filter_probs(prev, spike_off, dt=0.5, stay_1s=0.88, gamma=0.40)
    p_long = hmm_filter_probs(prev, spike_off, dt=3.0, stay_1s=0.88, gamma=0.40)
    assert sum(p_short.values()) == pytest.approx(1.0, abs=1e-6)
    assert p_short["on_task"] > p_long["on_task"]  # shorter dt retains stronger prior stickiness

    # Engine HMM + secondary VLM TTL/carbon gate check
    ff = TIER2_COMPACT9_GAZE_DUAL_VLM_FEATURE_NAMES
    feat_dicts = []
    y = []
    for i in range(40):
        d = {k: 0.0 for k in ff}
        if i < 20:
            d["dev_pitch"] = 20.0
            d["siglip_desk_minus_off"] = 2.0
            y.append("desk_work")
        else:
            d["dev_pitch"] = 20.0
            d["siglip_desk_minus_off"] = -2.5
            y.append("off_task")
        feat_dicts.append(d)

    model_path = tmp_path / "hmm_dual.json"
    fit_blend_classifier(
        feat_dicts, y,
        flat_features=ff,
        stage1_features=TIER2_COMPACT7_GAZE_FEATURE_NAMES,
        stage2_features=("abs_dev_yaw", "siglip_desk_minus_off"),
        l2=0.5,
        temporal_filter="hmm",
        hmm_stay_1s=0.88,
        hmm_gamma=0.40,
    ).save(model_path)

    cfg = AttentionConfig(
        ema_alpha=1.0, calibration_seconds=2.0, min_face_px_for_gaze=40, classifier_path=str(model_path)
    )
    eng = AttentionEngine(cfg)
    eng.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0):
        eng.observe(0, t, HeadPose(0.0, 0.0, 0.0), gaze=(0.0, 0.0), face_px=60, secondary_desk_context_logit=-5.0)
    eng.finish_calibration()

    st = eng.observe(0, 3.0, HeadPose(2.0, 20.0, 0.0), gaze=(0.0, -20.0), face_px=60, secondary_desk_context_logit=-2.5)
    assert st.state is AttentionState.OFF_TASK
    _, f_stale = eng.extract_features(0, 12.0, HeadPose(2.0, 20.0, 0.0), face_px=60)
    assert f_stale["siglip_desk_minus_off"] == 0.0


def test_cascade_logreg_json_roundtrip_and_yaw_and_force_fast_routing(tmp_path):
    rng = np.random.default_rng(29)
    heavy_ff = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES
    fast_ff = TIER2_COMPACT7_GAZE_FEATURE_NAMES + ("siglip_desk_minus_off",)
    ff = TIER2_COMPACT9_GAZE_DUAL_VLM_FEATURE_NAMES

    feat_dicts = []
    y = []
    for i in range(90):
        d = {k: 0.0 for k in ff}
        if i < 30:
            d["abs_dev_yaw"] = float(rng.normal(2.0, 0.5))
            d["dev_pitch"] = float(rng.normal(0.0, 1.0))
            y.append("on_task")
        elif i < 60:
            d["abs_dev_yaw"] = float(rng.normal(5.0, 1.0))
            d["dev_pitch"] = float(rng.normal(20.0, 1.0))
            d["vlm_desk_minus_off"] = 3.5
            d["siglip_desk_minus_off"] = 3.5
            y.append("desk_work")
        else:
            d["abs_dev_yaw"] = float(rng.normal(8.0, 1.0))
            d["dev_pitch"] = float(rng.normal(20.0, 1.0))
            d["vlm_desk_minus_off"] = -3.5
            d["siglip_desk_minus_off"] = -3.5
            y.append("off_task")
        feat_dicts.append(d)

    cas = fit_cascade_logreg(
        feat_dicts, y,
        heavy_features=heavy_ff,
        fast_features=fast_ff,
        l2=1.0,
        temporal_filter="hmm",
        hmm_stay_1s=0.86,
        hmm_gamma=0.40,
        cascade_feature="siglip_desk_minus_off",
        cascade_tau=3.0,
        cascade_max_yaw=24.0,
    )
    path = tmp_path / "cascade.json"
    cas.save(path)
    reloaded = TabularAttentionClassifier.load(path)
    assert reloaded.model_type == "cascade_logreg"
    assert reloaded.cascade_max_yaw == pytest.approx(24.0)

    # 1. Ambiguous frontal (|sig|=0.8 < 3.0, |yaw|=5 < 24) -> uses heavy (reads vlm_desk_minus_off)
    amb_frontal = {k: 0.0 for k in ff}
    amb_frontal["abs_dev_yaw"] = 5.0
    amb_frontal["dev_pitch"] = 20.0
    amb_frontal["siglip_desk_minus_off"] = 0.8
    amb_frontal["vlm_desk_minus_off"] = 3.5
    p_desk = reloaded.predict_proba(amb_frontal)
    amb_frontal["vlm_desk_minus_off"] = -3.5
    p_off = reloaded.predict_proba(amb_frontal)
    assert p_desk["desk_work"] > p_off["desk_work"]

    # 2. Ambiguous sideways (|yaw|=30 >= 24) -> routes to fast (ignores vlm_desk_minus_off!)
    amb_side = dict(amb_frontal)
    amb_side["abs_dev_yaw"] = 30.0
    amb_side["vlm_desk_minus_off"] = +10.0
    p_side_a = reloaded.predict_proba(amb_side)
    amb_side["vlm_desk_minus_off"] = -10.0
    p_side_b = reloaded.predict_proba(amb_side)
    assert p_side_a == pytest.approx(p_side_b, abs=1e-9)

    # 3. Confident SigLIP (|sig|=3.5 >= 3.0) -> routes to fast (ignores vlm_desk_minus_off!)
    conf = dict(amb_frontal)
    conf["siglip_desk_minus_off"] = 3.5
    conf["vlm_desk_minus_off"] = -10.0
    p_conf_a = reloaded.predict_proba(conf)
    conf["vlm_desk_minus_off"] = +10.0
    p_conf_b = reloaded.predict_proba(conf)
    assert p_conf_a == pytest.approx(p_conf_b, abs=1e-9)

    # 4. _force_fast=1.0 bypasses heavy even on ambiguous frontal sample
    forced = dict(amb_frontal)
    forced["_force_fast"] = 1.0
    forced["vlm_desk_minus_off"] = +10.0
    p_f1 = reloaded.predict_proba(forced)
    forced["vlm_desk_minus_off"] = -10.0
    p_f2 = reloaded.predict_proba(forced)
    assert p_f1 == pytest.approx(p_f2, abs=1e-9)


def test_gaze_pitch_mean_3s_and_desk_context_axes_ttl_and_carbon_gate(tmp_path):
    X = np.zeros((20, len(TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES)), dtype=np.float64)
    y = ["on_task"] * 10 + ["off_task"] * 10
    X[10:, TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES.index("vlm_desk_minus_phone")] = -3.0
    model_path = tmp_path / "axes_v2.json"
    fit_logreg(X, y, feature_names=TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, l2=0.5).save(model_path)

    cfg = AttentionConfig(
        ema_alpha=1.0,
        calibration_seconds=2.0,
        min_face_px_for_gaze=40,
        gaze_yaw_sign=-1.0,
        gaze_pitch_sign=-1.0,
        classifier_path=str(model_path),
    )
    eng = AttentionEngine(cfg)
    eng.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0):
        eng.observe(
            0, t, HeadPose(0.0, 0.0, 0.0), gaze=(0.0, 0.0), face_px=60,
            desk_context_axes={"desk_minus_off": -5.0, "desk_minus_phone": -5.0, "desk_minus_other": -5.0},
        )
    eng.finish_calibration()

    # Pitch down (+18 head, +25 gaze) -> non-carbon-gated; calibration axes must NOT bleed
    _, f0 = eng.extract_features(0, 2.5, HeadPose(2.0, 18.0, 0.0), gaze=(0.0, -25.0), face_px=60)
    assert f0["vlm_desk_minus_phone"] == 0.0
    assert f0["vlm_desk_minus_other"] == 0.0
    assert f0["gaze_dev_pitch"] == pytest.approx(25.0)
    assert f0["gaze_pitch_mean_3s"] == pytest.approx(25.0)

    # Inject fresh multi-axis scores and a second gaze sample inside the 3s window
    _, f1 = eng.extract_features(
        0, 3.5, HeadPose(2.0, 18.0, 0.0), gaze=(0.0, -15.0), face_px=60,
        desk_context_axes={"desk_minus_off": -2.0, "desk_minus_phone": -3.0, "desk_minus_other": 1.5},
    )
    assert f1["vlm_desk_minus_off"] == pytest.approx(-2.0)
    assert f1["vlm_desk_minus_phone"] == pytest.approx(-3.0)
    assert f1["vlm_desk_minus_other"] == pytest.approx(1.5)
    assert f1["gaze_pitch_mean_3s"] == pytest.approx(20.0)  # mean(25.0, 15.0)

    # Clear on_task carbon-gated frame zeros axes without wiping cache; > 8s evicts axes & > 3s evicts gaze window
    _, f_cg = eng.extract_features(0, 4.0, HeadPose(0.0, 0.0, 0.0), gaze=(0.0, 0.0), face_px=60)
    assert f_cg["vlm_desk_minus_phone"] == 0.0
    assert f_cg["vlm_desk_minus_other"] == 0.0

    _, f_stale = eng.extract_features(0, 13.0, HeadPose(2.0, 18.0, 0.0), gaze=(0.0, -10.0), face_px=60)
    assert f_stale["vlm_desk_minus_phone"] == 0.0
    assert f_stale["vlm_desk_minus_other"] == 0.0
    assert f_stale["gaze_pitch_mean_3s"] == pytest.approx(10.0)  # older 3s samples evicted!


def test_sub_gaze_face_px_assumes_neutral_eye_in_head(tmp_path):
    X = np.zeros((20, len(TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES)), dtype=np.float64)
    y = ["on_task"] * 10 + ["desk_work"] * 10
    X[10:, TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES.index("dev_pitch")] = 20.0
    model_path = tmp_path / "axes_v2.json"
    fit_logreg(X, y, feature_names=TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, l2=0.5).save(model_path)

    cfg = AttentionConfig(
        ema_alpha=1.0,
        calibration_seconds=2.0,
        min_face_px=24,
        min_face_px_for_gaze=40,
        classifier_path=str(model_path),
    )
    eng = AttentionEngine(cfg)
    eng.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0):
        eng.observe(0, t, HeadPose(0.0, 0.0, 0.0), gaze=None, face_px=32)
    eng.finish_calibration()

    # Back-row 32px face pitches head down +20 deg without measured gaze -> gaze_dev_pitch follows dev_pitch
    _, f = eng.extract_features(0, 2.5, HeadPose(0.0, 20.0, 0.0), gaze=None, face_px=32)
    assert f["gaze_dev_pitch"] == pytest.approx(20.0)
    assert f["gaze_minus_head_pitch"] == pytest.approx(0.0)
    assert f["gaze_pitch_mean_3s"] == pytest.approx(20.0)


def test_cascade_pose_only_head_and_benchmax_v3_checkpoint(tmp_path):
    from pathlib import Path

    from app.pipeline.attention_classifier import (
        TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
        TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES,
        fit_cascade_logreg,
    )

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
            d["dev_pitch"] = 22.0
            d["pitch_mean_3s"] = 22.0
            d["vlm_desk_minus_phone"] = 3.0
            d["siglip_desk_minus_off"] = 3.0
            y.append("desk_work")
        else:
            d["dev_pitch"] = 22.0
            d["pitch_mean_3s"] = 22.0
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
    out_p = tmp_path / "v3_cascade.json"
    clf.save(out_p)
    reloaded = TabularAttentionClassifier.load(out_p)
    assert "pose_only" in reloaded.submodels

    clipped = {
        k: 0.0 for k in union
    }
    clipped.update({
        "dev_pitch": 22.0, "pitch_mean_3s": 22.0,
        "vlm_desk_minus_phone": -8.0, "siglip_desk_minus_off": -8.0,
        "_desk_clipped": 1.0,
    })
    p1 = reloaded.predict_proba(clipped)
    clipped["vlm_desk_minus_phone"] = 8.0
    clipped["siglip_desk_minus_off"] = 8.0
    p2 = reloaded.predict_proba(clipped)
    assert p1 == pytest.approx(p2, abs=1e-9)

    # Also verify shipped Benchmax v3, v4, and v5 checkpoints load and score all 3 heads cleanly
    for fname in (
        "tier2_benchmax_v3_2room_cascade_hmm.json",
        "tier2_benchmax_v4_roomcal_cascade_hmm.json",
        "tier2_benchmax_v5_roomcal_gazeyaw_geom_cascade_hmm.json",
    ):
        ckpt_path = Path(__file__).resolve().parents[1] / "eval" / "configs" / fname
        ckpt = TabularAttentionClassifier.load(ckpt_path)
        assert set(ckpt.submodels) == {"heavy", "fast", "pose_only"}
        assert sum(ckpt.predict_proba({"dev_pitch": 20.0, "pitch_mean_3s": 20.0, "_desk_clipped": 1.0}).values()) == pytest.approx(1.0)
        assert sum(ckpt.predict_proba({"dev_pitch": 20.0, "siglip_desk_minus_off": -1.0, "vlm_desk_minus_phone": -3.0}).values()) == pytest.approx(1.0)
        assert sum(ckpt.predict_proba({"dev_pitch": 20.0, "siglip_desk_minus_off": 1.5, "_force_fast": 1.0}).values()) == pytest.approx(1.0)


def test_room_vlm_baseline_calibration_centers_cross_room_shift_and_resets():
    def _run_room(offset: float):
        cfg = AttentionConfig(
            ema_alpha=1.0,
            calibration_seconds=2.0,
            feature_window_seconds=1.5,
            min_face_px=24,
            min_face_px_for_gaze=40,
            enable_room_vlm_calibration=True,
            gaze_pitch_sign=1.0,
        )
        engine = AttentionEngine(cfg)
        engine.start_calibration(0.0)
        for t in (0.0, 0.5, 1.0):
            for sid in (1, 2):
                engine.extract_features(sid, t, HeadPose(0.0, 0.0, 0.0), gaze=(0.0, 0.0), face_px=80, seat_id=sid)
        engine.finish_calibration()

        # Upright visible-desk samples establish seat-balanced resting baseline (dev_yaw=2, dev_pitch=2 -> clear on_task;
        # use dev_yaw=11, dev_pitch=2 so carbon gate stays off while still inside upright baseline band |yaw|<12, pitch<8)
        for t in (2.5, 3.0):
            for sid in (1, 2):
                _, up_f = engine.extract_features(
                    sid, t, HeadPose(11.0, 2.0, 0.0), gaze=(0.0, 2.0), face_px=80,
                    secondary_desk_context_logit=offset,
                    desk_context_axes={"desk_minus_off": offset, "desk_minus_phone": offset, "desk_minus_other": offset},
                    seat_id=sid,
                )

        # Clipped off-frame desk (_desk_clipped=1.0) must NOT pollute the room baseline
        engine.extract_features(
            3, 3.2, HeadPose(0.0, 0.0, 0.0), gaze=(0.0, 0.0), face_px=120,
            extra_features={"_desk_clipped": 1.0},
            secondary_desk_context_logit=offset + 50.0,
            desk_context_axes={"desk_minus_off": offset + 50.0, "desk_minus_phone": offset + 50.0, "desk_minus_other": offset + 50.0},
            seat_id=3,
        )

        # Desk-work frame (+4.0 above resting baseline) should center identically regardless of room offset
        _, desk_f = engine.extract_features(
            1, 4.5, HeadPose(0.0, 22.0, 0.0), gaze=(0.0, 22.0), face_px=80,
            secondary_desk_context_logit=offset + 4.0,
            desk_context_axes={"desk_minus_off": offset + 4.0, "desk_minus_phone": offset + 4.0, "desk_minus_other": offset + 4.0},
            seat_id=1,
        )
        return engine, up_f, desk_f

    eng_bright, up_bright, desk_bright = _run_room(+3.0)
    eng_dark, up_dark, desk_dark = _run_room(-1.0)

    assert up_bright["vlm_desk_minus_other"] == pytest.approx(0.0, abs=1e-6)
    assert up_dark["vlm_desk_minus_other"] == pytest.approx(0.0, abs=1e-6)
    assert up_bright["siglip_desk_minus_off"] == pytest.approx(0.0, abs=1e-6)
    assert desk_bright["vlm_desk_minus_other"] == pytest.approx(4.0, abs=1e-6)
    assert desk_dark["vlm_desk_minus_other"] == pytest.approx(4.0, abs=1e-6)
    assert desk_bright["vlm_desk_minus_phone"] == pytest.approx(4.0, abs=1e-6)
    assert desk_dark["siglip_desk_minus_off"] == pytest.approx(4.0, abs=1e-6)
    assert eng_bright.center_secondary_vlm_logit(3.0 + 1.5) == pytest.approx(1.5, abs=1e-6)

    # Window=1.5s at t=4.5 evicts samples from t<=2.99s -> pitch_mean_3s reflects only t=3.0 (2.0) and t=4.5 (22.0) => 12.0
    assert desk_bright["pitch_mean_3s"] == pytest.approx(12.0, abs=1e-6)

    # start_calibration clears room VLM baselines
    eng_bright.start_calibration(10.0)
    assert eng_bright.center_secondary_vlm_logit(4.5) == pytest.approx(4.5, abs=1e-6)


def test_attention_engine_calibrates_abs_gaze_dev_yaw_and_falls_back_under_40px():
    cfg = AttentionConfig(
        ema_alpha=1.0,
        calibration_seconds=2.0,
        feature_window_seconds=1.5,
        min_face_px=24,
        min_face_px_for_gaze=40,
        gaze_yaw_sign=-1.0,
        gaze_pitch_sign=-1.0,
    )
    sep_clf = TabularAttentionClassifier(
        "logreg",
        ["on_task", "desk_work", "off_task"],
        list(TIER2_BENCHMAX_V5_UNION_FEATURE_NAMES),
        np.zeros(len(TIER2_BENCHMAX_V5_UNION_FEATURE_NAMES)),
        np.ones(len(TIER2_BENCHMAX_V5_UNION_FEATURE_NAMES)),
        {"W": np.zeros((len(TIER2_BENCHMAX_V5_UNION_FEATURE_NAMES), 3)), "b": np.zeros(3)},
    )
    engine = AttentionEngine(cfg, classifier=sep_clf)
    engine.start_calibration(0.0)
    for t in (0.0, 0.5, 1.0):
        # Raw gaze yaw = +5.0 with gaze_yaw_sign=-1.0 -> calibrated ref_gaze_yaw = -5.0
        engine.extract_features(1, t, HeadPose(0.0, 0.0, 0.0), gaze=(5.0, 0.0), face_px=80)
    engine.finish_calibration()
    assert engine.students[1].ref_gaze_yaw == pytest.approx(-5.0)

    # Head still straight (0 deg), eyes glance 22 deg sideways (raw gaze_yaw = -17.0 -> signed = +17.0, dev = 22.0)
    _, glance_f = engine.extract_features(1, 3.0, HeadPose(0.0, 0.0, 0.0), gaze=(-17.0, 0.0), face_px=80)
    assert glance_f["abs_dev_yaw"] == pytest.approx(0.0, abs=1e-6)
    assert glance_f["abs_gaze_dev_yaw"] == pytest.approx(22.0, abs=1e-6)

    # Sub-40px face drops gaze updates; once stale (>8.0s), abs_gaze_dev_yaw falls back to abs(dev_yaw)
    _, stale_f = engine.extract_features(1, 12.0, HeadPose(14.0, 0.0, 0.0), gaze=None, face_px=31)
    assert stale_f["abs_gaze_dev_yaw"] == pytest.approx(14.0, abs=1e-6)




