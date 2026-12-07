#!/usr/bin/env python3
"""
Train and cross-validate the Tier 2 tabular attention classifier.

Replaces the rule-based if/else thresholds in AttentionEngine with a small
trained model (Logistic Regression, Poly-2 Logistic Regression, or 1-hidden-layer
tanh MLP) using relative pose, 3s temporal motion, and YuNet 5-point geometry.

Usage:
  1) Single timeline-labeled demo video:
       python eval/train_tier2.py eval/out/demo/reel.mp4 \
           --timeline eval/out/demo/timeline.json --fps 2 \
           --out-model eval/out/tier2_reel_model.json \
           --out-report eval/out/tier2_reel_report.json

  2) One or more per-student CSV recordings:
       python eval/train_tier2.py \
           --pair recordings/lesson1.mp4 annotations/lesson1.csv \
           --pair recordings/lesson2.mp4 annotations/lesson2.csv \
           --fps 2 --out-model eval/out/tier2_model.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import statistics
import sys
import time
from dataclasses import dataclass, replace
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import settings                                             # noqa: E402
from app.pipeline.attention_classifier import (                             # noqa: E402
    DEFAULT_CLASSES,
    TIER2_COMPACT_FEATURE_NAMES,
    TIER2_FEATURE_NAMES,
    TabularAttentionClassifier,
    compute_yunet_geometry,
    fit_logreg,
    fit_mlp,
    smooth_class_probs,
)
from app.pipeline.engagement_engine import (                             # noqa: E402
    AttentionConfig,
    AttentionEngine,
    StudentAttention,
)
from app.pipeline.head_pose import HeadPose, pose_from_matrix               # noqa: E402
from app.pipeline.mediapipe_init import FacePipelineConfig                  # noqa: E402
from app.pipeline.scrfd_detector import create_face_detector                # noqa: E402
from app.pipeline.tracker import FaceTracker                                # noqa: E402
from eval.annotations import LABEL_TO_STATE, load_annotations               # noqa: E402
from eval.metrics import CORE_LABELS, Case, Scorer, iou                     # noqa: E402

MATCH_IOU = 0.3
L2_GRID = (0.1, 0.5, 1.0, 3.0, 10.0)

SEGMENT_TITLE_TO_LABEL = {
    "CALIBRATION": "on_board",
    "ON BOARD":    "on_board",
    "DESK WORK":   "desk_work",
    "OFF TASK":    "off_board",
}


@dataclass
class RawObs:
    clip_id: str
    frame_idx: int
    t: float
    track_id: Optional[int]
    x_center: float
    face_px: int
    mp_pose: Optional[tuple[float, float, float]]
    sd_pose: Optional[tuple[float, float, float]]
    yunet_geom: Optional[tuple[float, float]]
    truth: Optional[str]
    student_id: Optional[str]
    row: Optional[int]
    detected: bool
    rtm_pose: Optional[tuple[float, float, float]] = None


@dataclass
class FeatureRow:
    group_id: str
    truth_state: str
    face_px: int
    row: Optional[int]
    detected: bool
    features: Optional[dict[str, float]]
    track_id: Optional[int] = None
    t: float = 0.0
    clip_id: str = ""


def _ema_alpha_for_fps(fps: float) -> float:
    frames = max(1e-6, settings.EMA_SMOOTHING_SECONDS * fps)
    return 1.0 - math.exp(-1.0 / frames)


def _timeline_segments(timeline_path: str) -> tuple[float, list[tuple[float, float, str]]]:
    with open(timeline_path, encoding="utf-8") as fh:
        tl = json.load(fh)
    cal_sec = float(tl.get("calibration_seconds", settings.CALIBRATION_SECONDS))
    cursor = 0.0
    intervals: list[tuple[float, float, str]] = []
    for seg in tl.get("segments", []):
        dur = float(seg["duration"])
        title = str(seg.get("title", "")).strip().upper()
        label = SEGMENT_TITLE_TO_LABEL.get(title)
        if label is not None:
            intervals.append((cursor, cursor + dur, label))
        cursor += dur
    return cal_sec, intervals


def _segment_truth(t: float, cal_sec: float, intervals: list[tuple[float, float, str]]) -> Optional[str]:
    if t < cal_sec:
        return None
    for i, (start, end, label) in enumerate(intervals):
        is_last = i == len(intervals) - 1
        if (start <= t < end) or (is_last and start <= t <= end + 1e-6):
            return label
    return None


def _load_sixdrepnet():
    try:
        from app.pipeline.head_pose_sixdrepnet import SixDRepNetONNX
        return SixDRepNetONNX(
            margin=settings.SIXDREPNET_CROP_MARGIN,
            intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
        )
    except Exception as exc:
        print(f"[train_tier2] 6DRepNet360 unavailable ({exc})")
        return None


def _load_rtmpose():
    try:
        from app.pipeline.rtmpose_onnx import RTMPoseONNX
        return RTMPoseONNX(
            settings.RTMPOSE_MODEL_PATH,
            intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
        )
    except Exception as exc:
        print(f"[train_tier2] RTMPose-M unavailable ({exc})")
        return None


def _mp_head_pose(mp_pipeline: FacePipelineConfig, frame: np.ndarray, det) -> Optional[HeadPose]:
    h, w = frame.shape[:2]
    mx, my = int(det.w * 0.15), int(det.h * 0.15)
    x1, y1 = max(0, det.x - mx), max(0, det.y - my)
    x2, y2 = min(w, det.x + det.w + mx), min(h, det.y + det.h + my)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    res = mp_pipeline.process_crop(frame[y1:y2, x1:x2])
    if not res.facial_transformation_matrixes:
        return None
    return pose_from_matrix(res.facial_transformation_matrixes[0])


def _best_csv_match(det, truths, claimed: set[int]):
    best_i, best_iou = None, MATCH_IOU
    for i, ann in enumerate(truths):
        if i in claimed:
            continue
        score = iou((det.x, det.y, det.w, det.h), (ann.x, ann.y, ann.w, ann.h))
        if score >= best_iou:
            best_i, best_iou = i, score
    return best_i, (truths[best_i] if best_i is not None else None)


def extract_clips(
    sources: list[tuple[str, Optional[str], Optional[str]]],
    target_fps: float,
    skip_slow: bool = False,
    face_detector: Optional[str] = None,
) -> tuple[dict[str, tuple[list[RawObs], float]], dict]:
    detector = create_face_detector(settings, backend_override=face_detector)
    mp_pipeline = FacePipelineConfig(max_faces=settings.MAX_FACES_PER_CAMERA, crop_pool_size=1)
    sixd_model = None if skip_slow else _load_sixdrepnet()
    rtmpose_model = _load_rtmpose()

    timings = {
        "frames_processed": 0,
        "faces_detected": 0,
        "fallback_faces_total": 0,
        "rtmpose_fallback_faces_total": 0,
        "yunet_total_s": 0.0,
        "mediapipe_total_s": 0.0,
        "sixdrepnet_total_s": 0.0,
        "rtmpose_fallback_total_s": 0.0,
    }
    by_clip: dict[str, tuple[list[RawObs], float]] = {}

    for idx_clip, (video_path, annotations_path, timeline_path) in enumerate(sources):
        clip_id = f"clip{idx_clip}_{os.path.splitext(os.path.basename(video_path))[0]}"
        print(
            f"[train_tier2] clip {idx_clip + 1}/{len(sources)}: {os.path.basename(video_path)} ...",
            flush=True,
        )
        by_frame = load_annotations(annotations_path) if annotations_path else {}
        annotated_frames = set(by_frame)
        cal_sec, intervals = (
            _timeline_segments(timeline_path)
            if timeline_path
            else (settings.CALIBRATION_SECONDS, [])
        )

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {video_path}")
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(video_fps / target_fps)))

        tracker = FaceTracker(
            iou_threshold=settings.TRACK_IOU_THRESHOLD,
            max_lost_frames=max(1, round(settings.TRACK_LOST_SECONDS * target_fps)),
        )
        obs_list: list[RawObs] = []
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step and frame_idx not in annotated_frames:
                frame_idx += 1
                continue

            t = frame_idx / video_fps
            h_fr, w_fr = frame.shape[:2]
            timings["frames_processed"] += 1

            t0 = time.perf_counter()
            detections = detector.detect(frame)
            timings["yunet_total_s"] += time.perf_counter() - t0

            tracked = tracker.update(detections)
            timings["faces_detected"] += len(tracked)

            truths = list(by_frame.get(frame_idx, []))
            claimed: set[int] = set()
            seg_label = _segment_truth(t, cal_sec, intervals) if timeline_path else None

            for track_id, det in tracked:
                t1 = time.perf_counter()
                mp_p = _mp_head_pose(mp_pipeline, frame, det)
                timings["mediapipe_total_s"] += time.perf_counter() - t1

                sd_p = None
                if sixd_model is not None:
                    t2 = time.perf_counter()
                    raw_sd = sixd_model.estimate(frame, det)
                    timings["sixdrepnet_total_s"] += time.perf_counter() - t2
                    if raw_sd is not None:
                        sd_p = (
                            raw_sd.yaw * settings.SIXDREPNET_YAW_SIGN,
                            raw_sd.pitch * settings.SIXDREPNET_PITCH_SIGN,
                            raw_sd.roll,
                        )
                if mp_p is None and sd_p is not None:
                    timings["fallback_faces_total"] += 1

                rtm_p = None
                if mp_p is None and rtmpose_model is not None:
                    tr = time.perf_counter()
                    raw_rtm = rtmpose_model.estimate_head_pose(frame, (det.x, det.y, det.w, det.h))
                    timings["rtmpose_fallback_total_s"] += time.perf_counter() - tr
                    if raw_rtm is not None:
                        timings["rtmpose_fallback_faces_total"] += 1
                        rtm_p = (raw_rtm.yaw, raw_rtm.pitch, raw_rtm.roll)

                if annotations_path:
                    match_i, match = _best_csv_match(det, truths, claimed)
                    if match_i is not None:
                        claimed.add(match_i)
                    truth = match.label if match else None
                    student_id = match.student_id if match else None
                    row = match.row if match else None
                else:
                    truth = seg_label
                    student_id = None
                    row = None

                obs_list.append(RawObs(
                    clip_id=clip_id,
                    frame_idx=frame_idx,
                    t=t,
                    track_id=track_id,
                    x_center=(det.x + det.w / 2.0) / max(1, w_fr),
                    face_px=det.size_px,
                    mp_pose=None if mp_p is None else (mp_p.yaw, mp_p.pitch, mp_p.roll),
                    sd_pose=sd_p,
                    yunet_geom=compute_yunet_geometry(det.landmarks),
                    truth=truth,
                    student_id=student_id,
                    row=row,
                    detected=True,
                    rtm_pose=rtm_p,
                ))

            if annotations_path:
                for i, ann in enumerate(truths):
                    if i in claimed:
                        continue
                    obs_list.append(RawObs(
                        clip_id=clip_id,
                        frame_idx=frame_idx,
                        t=t,
                        track_id=None,
                        x_center=(ann.x + ann.w / 2.0) / max(1, w_fr),
                        face_px=ann.size_px,
                        mp_pose=None,
                        sd_pose=None,
                        yunet_geom=None,
                        truth=ann.label,
                        student_id=ann.student_id,
                        row=ann.row,
                        detected=False,
                    ))

            if timings["frames_processed"] % 30 == 0:
                print(
                    f"[train_tier2] processed {timings['frames_processed']} frames ({timings['faces_detected']} faces)...",
                    flush=True,
                )

            frame_idx += 1

        cap.release()
        by_clip[clip_id] = (obs_list, cal_sec)
        print(
            f"[train_tier2] finished clip {idx_clip + 1}/{len(sources)}: {clip_id} ({len(obs_list)} obs)",
            flush=True,
        )

    n_fr = max(1, timings["frames_processed"])
    n_fa = max(1, timings["faces_detected"])
    yunet_ms = 1000.0 * timings["yunet_total_s"] / n_fr
    mp_ms = 1000.0 * timings["mediapipe_total_s"] / n_fr
    sd_ms_face = 1000.0 * timings["sixdrepnet_total_s"] / n_fa
    cascade_extra = (timings["fallback_faces_total"] / n_fr) * sd_ms_face
    rtm_extra = 1000.0 * timings["rtmpose_fallback_total_s"] / n_fr

    latency = {
        "frames_processed":             timings["frames_processed"],
        "faces_detected":               timings["faces_detected"],
        "fallback_faces_total":         timings["fallback_faces_total"],
        "rtmpose_fallback_faces_total": timings["rtmpose_fallback_faces_total"],
        "yunet_ms_frame":               round(yunet_ms, 2),
        "mp_ms_frame":                  round(mp_ms, 2),
        "cascade_ms_frame":             round(yunet_ms + mp_ms + cascade_extra, 2),
        "rtmpose_cascade_ms_frame":     round(yunet_ms + mp_ms + rtm_extra, 2),
    }
    return by_clip, latency


def _assign_clip_groups(obs_list: list[RawObs], shared_students: bool = False) -> dict[int, str]:
    scorable = [(idx, o) for idx, o in enumerate(obs_list) if o.truth in LABEL_TO_STATE]
    if not scorable:
        return {}
    if all(o.student_id for _, o in scorable):
        if shared_students:
            return {idx: str(o.student_id) for idx, o in scorable}
        return {idx: f"{o.clip_id}:{o.student_id}" for idx, o in scorable}
    track_ids = {o.track_id for _, o in scorable if o.track_id is not None}
    if 1 < len(track_ids) <= 6:
        return {idx: f"{o.clip_id}:track_{o.track_id}" for idx, o in scorable}

    xs = sorted(o.x_center for _, o in scorable)
    n_seats = min(5, len(xs))
    centers = [xs[int((i + 0.5) * len(xs) / n_seats)] for i in range(n_seats)]
    for _ in range(10):
        buckets = [[] for _ in range(n_seats)]
        for _, o in scorable:
            nearest = min(range(n_seats), key=lambda k: abs(o.x_center - centers[k]))
            buckets[nearest].append(o.x_center)
        centers = [statistics.mean(b) if b else centers[k] for k, b in enumerate(buckets)]
    return {
        idx: f"{o.clip_id}:seat_{min(range(n_seats), key=lambda k: abs(o.x_center - centers[k])) + 1}"
        for idx, o in scorable
    }


def build_feature_rows(
    by_clip: dict[str, tuple[list[RawObs], float]],
    backend: str,
    base_cfg: AttentionConfig,
    shared_calibration: bool = False,
) -> list[FeatureRow]:
    rows: list[FeatureRow] = []
    shared_seat_refs: list[tuple[float, HeadPose, Optional[float], Optional[float]]] = []
    for clip_idx, (clip_id, (obs_list, cal_sec)) in enumerate(by_clip.items()):
        group_map = _assign_clip_groups(obs_list, shared_students=shared_calibration)
        cfg = replace(base_cfg, calibration_seconds=cal_sec)
        engine = AttentionEngine(cfg)
        first_t = obs_list[0].t if obs_list else 0.0
        cal_track_xs: dict[int, list[float]] = {}
        if not shared_calibration or clip_idx == 0:
            engine.start_calibration(first_t)
            cal_end: Optional[float] = first_t + cal_sec
        else:
            cal_end = None

        for idx, obs in enumerate(obs_list):
            if not obs.detected or obs.track_id is None:
                if cal_end is None and obs.truth in LABEL_TO_STATE:
                    rows.append(FeatureRow(
                        group_id=group_map[idx],
                        truth_state=LABEL_TO_STATE[obs.truth],
                        face_px=obs.face_px,
                        row=obs.row,
                        detected=False,
                        features=None,
                        track_id=None,
                        t=obs.t,
                        clip_id=clip_id,
                    ))
                continue

            if cal_end is not None and obs.t >= cal_end:
                engine.finish_calibration()
                cal_end = None
                if shared_calibration and clip_idx == 0:
                    for tid, st in engine.students.items():
                        if st.is_calibrated and st.reference is not None and cal_track_xs.get(tid):
                            shared_seat_refs.append((
                                statistics.median(cal_track_xs[tid]),
                                st.reference,
                                st.ref_nose_x,
                                st.ref_nose_y,
                            ))

            if cal_end is None and shared_calibration and shared_seat_refs:
                existing = engine.students.get(obs.track_id)
                if existing is None or not existing.is_calibrated:
                    _, ref_pose, ref_nx, ref_ny = min(
                        shared_seat_refs, key=lambda sr: abs(obs.x_center - sr[0])
                    )
                    st = engine.students.setdefault(
                        obs.track_id, StudentAttention(track_id=obs.track_id)
                    )
                    st.reference = ref_pose
                    st.ref_nose_x = ref_nx
                    st.ref_nose_y = ref_ny

            if backend == "cascade":
                raw_pose = obs.mp_pose if obs.mp_pose is not None else obs.sd_pose
            elif backend == "rtmpose_cascade":
                raw_pose = obs.mp_pose if obs.mp_pose is not None else obs.rtm_pose
            else:
                raw_pose = obs.mp_pose
            pose = None if raw_pose is None else HeadPose(*raw_pose)

            _, feats = engine.extract_features(
                track_id=obs.track_id,
                now=obs.t,
                head_pose=pose,
                face_px=obs.face_px,
                yunet_geom=obs.yunet_geom,
            )
            if cal_end is not None:
                cal_track_xs.setdefault(obs.track_id, []).append(obs.x_center)
                continue
            if obs.truth in LABEL_TO_STATE:
                rows.append(FeatureRow(
                    group_id=group_map[idx],
                    truth_state=LABEL_TO_STATE[obs.truth],
                    face_px=obs.face_px,
                    row=obs.row,
                    detected=True,
                    features=feats,
                    track_id=obs.track_id,
                    t=obs.t,
                    clip_id=clip_id,
                ))
    return rows


def _to_matrix(rows: list[FeatureRow], feature_names: tuple[str, ...]) -> tuple[np.ndarray, list[str]]:
    X = np.array(
        [[float(r.features.get(name, 0.0)) for name in feature_names] for r in rows],
        dtype=np.float64,
    )
    y = [r.truth_state for r in rows]
    return X, y


def _fit_family(
    family: str,
    X: np.ndarray,
    y: list[str],
    l2: float,
    feature_names: tuple[str, ...] = TIER2_FEATURE_NAMES,
) -> TabularAttentionClassifier:
    if family == "logreg":
        return fit_logreg(X, y, feature_names=feature_names, classes=DEFAULT_CLASSES, l2=l2)
    if family == "poly2":
        return fit_logreg(
            X, y, feature_names=feature_names, classes=DEFAULT_CLASSES, l2=l2, poly_squared=True
        )
    if family == "mlp":
        return fit_mlp(X, y, feature_names=feature_names, classes=DEFAULT_CLASSES, hidden=12, l2=l2)
    raise ValueError(f"Unknown family: {family}")


def _predict_rows_with_ema(
    rows: list[FeatureRow],
    clf: TabularAttentionClassifier,
    prob_ema_alpha: Optional[float],
) -> list[Optional[str]]:
    ema_state: dict[object, dict[str, float]] = {}
    preds: list[Optional[str]] = []
    for r in rows:
        if not r.detected:
            preds.append(None)
        elif r.features is None:
            preds.append("unknown")
        elif prob_ema_alpha is None:
            preds.append(clf.predict(r.features).value)
        else:
            key = (r.clip_id, r.group_id, r.track_id) if r.track_id is not None else (r.clip_id, r.group_id)
            prev = ema_state.get(key)
            smoothed = smooth_class_probs(prev, clf.predict_proba(r.features), prob_ema_alpha)
            ema_state[key] = smoothed
            best_cls, best_p = max(smoothed.items(), key=lambda kv: kv[1])
            preds.append("unknown" if best_p < clf.min_confidence else best_cls)
    return preds


def run_loso_cv(
    rows: list[FeatureRow],
    family: str,
    feature_names: tuple[str, ...] = TIER2_FEATURE_NAMES,
    prob_ema_alpha: Optional[float] = None,
) -> tuple[dict, float]:
    folds = sorted({r.group_id for r in rows})
    if len(folds) < 2:
        raise SystemExit("LOSO CV requires at least 2 student/seat groups")

    pooled_scorer = Scorer()
    fold_summaries: list[dict] = []
    chosen_l2s: list[float] = []

    for held_out in folds:
        train_rows = [r for r in rows if r.group_id != held_out]
        val_rows = [r for r in rows if r.group_id == held_out]
        train_trainable = [r for r in train_rows if r.detected and r.features is not None]

        # Inner LOSO on training groups to pick L2 without touching held_out.
        inner_groups = sorted({r.group_id for r in train_rows})
        best_l2 = L2_GRID[2]
        best_inner = -1.0
        if len(inner_groups) >= 2:
            for l2 in L2_GRID:
                inner_cases: list[Case] = []
                for inner_val in inner_groups:
                    in_tr = [r for r in train_trainable if r.group_id != inner_val]
                    in_va = [r for r in train_rows if r.group_id == inner_val]
                    if not in_tr or not in_va:
                        continue
                    X_tr, y_tr = _to_matrix(in_tr, feature_names)
                    clf = _fit_family(family, X_tr, y_tr, l2, feature_names=feature_names)
                    for r, pred in zip(in_va, _predict_rows_with_ema(in_va, clf, prob_ema_alpha)):
                        inner_cases.append(Case(r.truth_state, pred, r.face_px, r.row, r.detected))
                mac = Scorer._classification(inner_cases).get("macro_f1_all") or -1.0
                if mac > best_inner:
                    best_inner = mac
                    best_l2 = l2

        chosen_l2s.append(best_l2)
        X_train, y_train = _to_matrix(train_trainable, feature_names)
        fold_clf = _fit_family(family, X_train, y_train, best_l2, feature_names=feature_names)

        val_scorer = Scorer()
        for r, pred in zip(val_rows, _predict_rows_with_ema(val_rows, fold_clf, prob_ema_alpha)):
            val_scorer.add(r.truth_state, pred, r.face_px, r.row, r.detected)
            pooled_scorer.add(r.truth_state, pred, r.face_px, r.row, r.detected)

        val_ov = val_scorer.report()["overall"]
        fold_summaries.append({
            "held_out": held_out,
            "n": val_ov["n_total"],
            "l2": best_l2,
            "val_macro_f1_all": val_ov.get("macro_f1_all"),
            "val_accuracy_all": val_ov.get("accuracy_all"),
        })

    rep = pooled_scorer.report()
    rep["loso_folds"] = fold_summaries
    median_l2 = float(statistics.median(chosen_l2s))
    return rep, median_l2


def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:.3f}"


def _print_summary(variants: list[dict], linear_model: TabularAttentionClassifier) -> None:
    print("\n=== TIER 2 (5-FOLD LEAVE-ONE-STUDENT-OUT CV) SCOREBOARD ===")
    header = (
        f"{'Variant':<34} | {'AccAll':>6} {'MacF1':>6} {'MCC':>6} | "
        f"{'on_task P/R/F1':>17} | {'desk_work P/R/F1':>17} | {'off_task P/R/F1':>17} | {'Drop%':>5} {'ms/fr':>5}"
    )
    print(header)
    print("-" * len(header))
    for v in variants:
        ov = v["report"]["overall"]
        pl = ov["per_label"]
        off_drop = (pl["off_task"]["dropout_rate"] or 0.0) * 100.0

        def trio(lbl: str) -> str:
            d = pl[lbl]
            return f"{_fmt(d['precision'])}/{_fmt(d['recall_all'])}/{_fmt(d['f1_all'])}"

        print(
            f"{v['name']:<34} | "
            f"{_fmt(ov['accuracy_all']):>6} {_fmt(ov['macro_f1_all']):>6} {_fmt(ov['mcc']):>6} | "
            f"{trio('on_task'):>17} | {trio('desk_work'):>17} | {trio('off_task'):>17} | "
            f"{off_drop:>4.1f}% {v['ms_frame']:>5.1f}"
        )

    best = max(variants, key=lambda x: x["report"]["overall"].get("macro_f1_all") or -1.0)
    print(f"\n--- Per-Seat Breakdown ({best['name']}) ---")
    for f in best["report"]["loso_folds"]:
        print(
            f"  {f['held_out']:<18} n={f['n']:<4} l2={f['l2']:<4} "
            f"val_Acc={_fmt(f['val_accuracy_all'])} val_MacF1={_fmt(f['val_macro_f1_all'])}"
        )

    cols = ["on_task", "desk_work", "off_task", "unknown", "undetected"]
    cf = best["report"]["overall"]["confusion_full"]
    print(f"\n=== CONFUSION MATRIX ({best['name']}) ===")
    print(f"  {'truth':<10} " + " ".join(f"{c:>10}" for c in cols))
    for t in CORE_LABELS:
        print(f"  {t:<10} " + " ".join(f"{cf[t][c]:>10}" for c in cols))

    print("\n=== TOP LEARNED FEATURE WEIGHTS (Linear LogReg on Cascade) ===")
    W = linear_model.weights["W"]
    for c_idx, cls in enumerate(linear_model.classes):
        ranked = sorted(
            zip(linear_model.feature_names, W[:, c_idx]),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )[:5]
        joined = ", ".join(f"{name}={w:+.2f}" for name, w in ranked)
        print(f"  {cls:<10}: {joined}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", help="single video path (with --timeline or --annotations)")
    parser.add_argument("--timeline", help="timeline JSON path for single video")
    parser.add_argument("--annotations", help="annotations CSV path for single video")
    parser.add_argument("--pair", nargs=2, action="append", metavar=("VIDEO", "CSV"),
                        help="video + annotation CSV pair (repeatable)")
    parser.add_argument("--fps", type=float, default=2.0, help="analysis FPS (default: 2.0)")
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="skip 6DRepNet360 extraction (benchmark MediaPipe and rtmpose_cascade only)",
    )
    parser.add_argument(
        "--face-detector",
        choices=("scrfd", "yunet"),
        default=None,
        help="override FACE_DETECTOR_BACKEND (default: settings.FACE_DETECTOR_BACKEND)",
    )
    parser.add_argument(
        "--shared-calibration",
        action="store_true",
        help="calibrate on clip 0 only, propagate seat baselines to clips 1+, exclude cal frames, and pool LOSO folds by student_id",
    )
    parser.add_argument("--save-cache", default=None, help="optional pickle path to save extracted (by_clip, latency)")
    parser.add_argument("--load-cache", default=None, help="optional pickle path to load cached (by_clip, latency)")
    parser.add_argument("--out-model", default="eval/out/tier2_model.json", help="output JSON model path")
    parser.add_argument("--out-report", help="optional JSON CV report path")
    args = parser.parse_args()

    if args.load_cache:
        with open(args.load_cache, "rb") as fh:
            by_clip, latency = pickle.load(fh)
    else:
        sources: list[tuple[str, Optional[str], Optional[str]]] = []
        if args.pair:
            sources.extend((v, csv_p, None) for v, csv_p in args.pair)
        elif args.video:
            if bool(args.timeline) == bool(args.annotations):
                raise SystemExit("With a positional video, pass exactly one of --timeline or --annotations")
            sources.append((args.video, args.annotations, args.timeline))
        else:
            raise SystemExit("Pass --load-cache, a video + --timeline/--annotations, or one or more --pair VIDEO CSV")

        by_clip, latency = extract_clips(
            sources, args.fps, skip_slow=args.skip_slow, face_detector=args.face_detector
        )
        if args.save_cache:
            os.makedirs(os.path.dirname(args.save_cache) or ".", exist_ok=True)
            with open(args.save_cache, "wb") as fh:
                pickle.dump((by_clip, latency), fh, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"[train_tier2] saved extraction cache -> {args.save_cache}", flush=True)

    ema_alpha = _ema_alpha_for_fps(args.fps)
    base_cfg = AttentionConfig.from_settings(settings)
    base_cfg = replace(base_cfg, ema_alpha=ema_alpha, classifier_path="")

    rows_by_backend = {
        "mediapipe":       build_feature_rows(by_clip, "mediapipe", base_cfg, shared_calibration=args.shared_calibration),
        "rtmpose_cascade": build_feature_rows(by_clip, "rtmpose_cascade", base_cfg, shared_calibration=args.shared_calibration),
    }
    has_sd = any(
        o.sd_pose is not None
        for obs_list, _ in by_clip.values()
        for o in obs_list
    )
    if has_sd:
        rows_by_backend["cascade"] = build_feature_rows(
            by_clip, "cascade", base_cfg, shared_calibration=args.shared_calibration
        )

    mp_ms = latency["yunet_ms_frame"] + latency["mp_ms_frame"]
    rtm_ms = latency["rtmpose_cascade_ms_frame"]

    specs = [
        ("Full-14 LogReg (mediapipe)",         "mediapipe",       "logreg", TIER2_FEATURE_NAMES,         None,      mp_ms),
        ("Full-14 MLP-12 (mediapipe)",         "mediapipe",       "mlp",    TIER2_FEATURE_NAMES,         None,      mp_ms),
        ("Full-14 LogReg (rtmpose_cas)",       "rtmpose_cascade", "logreg", TIER2_FEATURE_NAMES,         None,      rtm_ms),
        ("Full-14 MLP-12 (rtmpose_cas)",       "rtmpose_cascade", "mlp",    TIER2_FEATURE_NAMES,         None,      rtm_ms),
        ("Compact-6 LogReg (rtmpose_cas)",     "rtmpose_cascade", "logreg", TIER2_COMPACT_FEATURE_NAMES, None,      rtm_ms),
        ("Compact-6 MLP-12 (rtmpose_cas)",     "rtmpose_cascade", "mlp",    TIER2_COMPACT_FEATURE_NAMES, None,      rtm_ms),
        ("Compact-6+EMA LogReg (rtmpose_cas)", "rtmpose_cascade", "logreg", TIER2_COMPACT_FEATURE_NAMES, ema_alpha, rtm_ms),
        ("Compact-6+EMA MLP-12 (rtmpose_cas)", "rtmpose_cascade", "mlp",    TIER2_COMPACT_FEATURE_NAMES, ema_alpha, rtm_ms),
    ]
    if has_sd:
        cas_ms = latency["cascade_ms_frame"]
        specs.extend([
            ("Full-14 LogReg (6drep_cascade)",     "cascade", "logreg", TIER2_FEATURE_NAMES,         None,      cas_ms),
            ("Full-14 MLP-12 (6drep_cascade)",     "cascade", "mlp",    TIER2_FEATURE_NAMES,         None,      cas_ms),
            ("Compact-6+EMA MLP-12 (6drep_cas)",   "cascade", "mlp",    TIER2_COMPACT_FEATURE_NAMES, ema_alpha, cas_ms),
        ])

    variants: list[dict] = []
    for name, backend, family, feat_names, prob_alpha, ms in specs:
        rep, med_l2 = run_loso_cv(
            rows_by_backend[backend],
            family,
            feature_names=feat_names,
            prob_ema_alpha=prob_alpha,
        )
        variants.append({
            "name": name,
            "backend": backend,
            "family": family,
            "feature_names": list(feat_names),
            "prob_ema_alpha": prob_alpha,
            "median_l2": med_l2,
            "ms_frame": round(ms, 2),
            "report": rep,
        })

    # Fit interpretable linear logreg on rtmpose_cascade (or cascade) for weight inspection.
    inspect_backend = "rtmpose_cascade" if "rtmpose_cascade" in rows_by_backend else "mediapipe"
    cas_trainable = [r for r in rows_by_backend[inspect_backend] if r.detected and r.features is not None]
    X_cas, y_cas = _to_matrix(cas_trainable, TIER2_FEATURE_NAMES)
    cas_logreg_l2 = next(
        (v["median_l2"] for v in variants if v["backend"] == inspect_backend and v["family"] == "logreg"),
        1.0,
    )
    linear_inspect = fit_logreg(X_cas, y_cas, TIER2_FEATURE_NAMES, DEFAULT_CLASSES, l2=cas_logreg_l2)

    _print_summary(variants, linear_inspect)

    best = max(variants, key=lambda x: x["report"]["overall"].get("macro_f1_all") or -1.0)
    win_feats = tuple(best["feature_names"])
    win_rows = [r for r in rows_by_backend[best["backend"]] if r.detected and r.features is not None]
    X_win, y_win = _to_matrix(win_rows, win_feats)
    final_model = _fit_family(
        best["family"], X_win, y_win, best["median_l2"], feature_names=win_feats
    )
    final_model.metadata.update({
        "selected_variant": best["name"],
        "backend": best["backend"],
        "prob_ema_alpha": best["prob_ema_alpha"],
        "loso_macro_f1_all": best["report"]["overall"].get("macro_f1_all"),
        "loso_accuracy_all": best["report"]["overall"].get("accuracy_all"),
        "train_samples": len(win_rows),
        "shared_calibration": args.shared_calibration,
        "n_clips": len(by_clip),
    })
    final_model.save(args.out_model)
    print(f"\n[train_tier2] saved winning model ({best['name']}) -> {args.out_model}")

    # Verify the saved JSON model loads and executes cleanly inside AttentionEngine.
    verify_cfg = replace(base_cfg, classifier_path=args.out_model)
    verify_engine = AttentionEngine(verify_cfg)
    assert verify_engine.classifier is not None
    sample_state = verify_engine.classifier.predict(win_rows[0].features)
    print(f"[train_tier2] live AttentionEngine reload check OK (sample state={sample_state.value})")

    if args.out_report:
        os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
        with open(args.out_report, "w", encoding="utf-8") as fh:
            json.dump({"latency": latency, "variants": variants}, fh, indent=2)
        print(f"[train_tier2] saved CV report -> {args.out_report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
