import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.pipeline.attention_classifier import TIER2_COMPACT_FEATURE_NAMES, TabularAttentionClassifier
from app.pipeline.engagement_engine import AttentionConfig
from eval.train_tier2 import FeatureRow, RawObs, _predict_rows_with_ema, build_feature_rows


def test_shared_calibration_propagates_across_clips_and_excludes_cal_frames():
    cal_sec = 5.0
    # Clip 0: students look straight at board (yaw=0, pitch=0) during 0..5s, then s2 looks away.
    clip0 = [
        # Calibration frames (t=0.0, t=2.0, t=4.0) - t=0.0 even has a truth label that MUST be excluded
        RawObs("clip0", 0, 0.0, 1, 0.2, 70, (0.0, 0.0, 0.0), None, (0.0, 0.0), "on_board", "s1", None, True),
        RawObs("clip0", 0, 0.0, 2, 0.8, 70, (2.0, -5.0, 0.0), None, (0.0, 0.0), "on_board", "s2", None, True),
        RawObs("clip0", 4, 2.0, 1, 0.2, 70, (0.0, 0.0, 0.0), None, (0.0, 0.0), None, None, None, True),
        RawObs("clip0", 4, 2.0, 2, 0.8, 70, (2.0, -5.0, 0.0), None, (0.0, 0.0), None, None, None, True),
        RawObs("clip0", 8, 4.0, 1, 0.2, 70, (0.0, 0.0, 0.0), None, (0.0, 0.0), None, None, None, True),
        RawObs("clip0", 8, 4.0, 2, 0.8, 70, (2.0, -5.0, 0.0), None, (0.0, 0.0), None, None, None, True),
        # Post-calibration frames in clip0
        RawObs("clip0", 10, 5.0, 1, 0.2, 70, (0.0, 0.0, 0.0), None, (0.0, 0.0), "on_board", "s1", None, True),
        RawObs("clip0", 10, 5.0, 2, 0.8, 70, (32.0, -5.0, 0.0), None, (0.0, 0.0), "off_board", "s2", None, True),
    ]
    # Clip 1: starts at t=0.0 immediately with desk_work (+25 deg pitch relative to clip0 baseline) and NEW track_ids!
    clip1 = [
        RawObs("clip1", 0, 0.0, 101, 0.21, 70, (0.0, 25.0, 0.0), None, (0.0, 0.0), "desk_work", "s1", None, True),
        RawObs("clip1", 0, 0.0, 102, 0.79, 70, (2.0, 20.0, 0.0), None, (0.0, 0.0), "desk_work", "s2", None, True),
    ]

    cfg = AttentionConfig(ema_alpha=1.0, calibration_seconds=cal_sec)
    rows = build_feature_rows(
        {"clip0": (clip0, cal_sec), "clip1": (clip1, cal_sec)},
        backend="rtmpose_cascade",
        base_cfg=cfg,
        shared_calibration=True,
    )

    # Calibration frame (t=0.0 in clip0) is excluded: only 2 post-cal rows from clip0 + 2 rows from clip1
    assert len(rows) == 4
    assert {r.group_id for r in rows} == {"s1", "s2"}

    clip1_rows = [r for r in rows if r.clip_id == "clip1"]
    assert len(clip1_rows) == 2
    for r in clip1_rows:
        assert r.features is not None
        assert math.isclose(r.features["dev_pitch"], 25.0, abs_tol=1e-6)
        assert math.isclose(r.features["abs_dev_yaw"], 0.0, abs_tol=1e-6)


def test_predict_rows_with_ema_isolates_clips():
    # Simple linear classifier on Compact-6 where positive dev_pitch predicts desk_work, 0 predicts on_task.
    classes = ["on_task", "desk_work", "off_task"]
    # 6 features -> 3 classes, non-zero weights on dev_pitch (index 1)
    W = np.zeros((6, 3), dtype=np.float64)
    W[1] = [-0.5, 0.5, 0.0]
    clf = TabularAttentionClassifier(
        model_type="logreg",
        classes=classes,
        feature_names=list(TIER2_COMPACT_FEATURE_NAMES),
        mean=np.zeros(6, dtype=np.float64),
        std=np.ones(6, dtype=np.float64),
        weights={"W": W, "b": np.array([2.0, -2.0, -5.0], dtype=np.float64)},
        min_confidence=0.0,
    )

    def make_row(clip_id: str, dev_pitch: float) -> FeatureRow:
        feats = {name: 0.0 for name in TIER2_COMPACT_FEATURE_NAMES}
        feats["dev_pitch"] = dev_pitch
        return FeatureRow(
            group_id="s1",
            truth_state="on_task",
            face_px=70,
            row=None,
            detected=True,
            features=feats,
            track_id=1,
            t=0.0,
            clip_id=clip_id,
        )

    # Strongly push clip0 EMA into desk_work, then start clip1 with same group_id="s1" & track_id=1 looking at board.
    rows = [make_row("clip0", 30.0) for _ in range(10)] + [make_row("clip1", 0.0)]
    preds = _predict_rows_with_ema(rows, clf, prob_ema_alpha=0.2)

    assert preds[9] == "desk_work"
    # If EMA had leaked from clip0, clip1[0] with alpha=0.2 would stay desk_work; isolated clip1[0] must be on_task.
    assert preds[-1] == "on_task"
