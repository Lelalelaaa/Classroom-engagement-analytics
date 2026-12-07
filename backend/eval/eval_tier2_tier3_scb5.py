#!/usr/bin/env python3
"""
Benchmark & train Tier 2 + Tier 3 (SCB5) fusion models on local classroom footage.

Supports pulling trained ONNX weights directly from Modal's `reli-scb5-vol`:
    python eval/eval_tier2_tier3_scb5.py eval/out/demo/reel.mp4 \
        --timeline eval/out/demo/timeline.json \
        --pull-from-modal --fps 2 \
        --out-model eval/out/tier2_tier3_scb5_model.json \
        --out-report eval/out/tier2_tier3_scb5_report.json

Compares (via 5-fold Leave-One-Student-Out CV):
  1. Tier 2 only (14 head + motion + YuNet features)
  2. Tier 2 + Setup B (SCB5 6-class crop classifier)
  3. Tier 2 + Setup A (SCB5 3x high-res 1280px detectors)
  4. Tier 2 + Setup A + Setup B (Combined)
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import settings                                             # noqa: E402
from app.pipeline.attention_classifier import (                             # noqa: E402
    DEFAULT_CLASSES,
    TIER2_FEATURE_NAMES,
    TabularAttentionClassifier,
    compute_yunet_geometry,
    fit_logreg,
    fit_mlp,
)
from app.pipeline.engagement_engine import AttentionConfig, AttentionEngine  # noqa: E402
from app.pipeline.head_pose import HeadPose, pose_from_matrix               # noqa: E402
from app.pipeline.mediapipe_init import FacePipelineConfig                  # noqa: E402
from app.pipeline.scb5_onnx import (                                        # noqa: E402
    DEFAULT_SIX_CLASSES,
    SCB5CropClassifierONNX,
    SCB5DetectorONNX,
    load_class_names,
    match_detections_to_student,
)
from app.pipeline.tracker import FaceTracker                                # noqa: E402
from app.pipeline.yunet_detector import YuNetDetector                       # noqa: E402
from eval.annotations import LABEL_TO_STATE, load_annotations               # noqa: E402
from eval.metrics import CORE_LABELS, Scorer, iou                           # noqa: E402
from eval.train_tier2 import (                                              # noqa: E402
    L2_GRID,
    SEGMENT_TITLE_TO_LABEL,
    _ema_alpha_for_fps,
    _segment_truth,
    _timeline_segments,
)

MATCH_IOU = 0.3

DETECTOR_SPECS = (
    ("handrise_read_write", ("hand-raising", "read", "write")),
    ("bow_turn_head",       ("BowHead", "TurnHead")),
    ("discuss",             ("discuss",)),
)

CLS_FEATURE_NAMES: tuple[str, ...] = (
    "scb_cls_hand_raising",
    "scb_cls_read",
    "scb_cls_write",
    "scb_cls_bowhead",
    "scb_cls_turnhead",
    "scb_cls_discuss",
    "scb_cls_on_task",
    "scb_cls_desk_work",
    "scb_cls_off_task",
)

DET_FEATURE_NAMES: tuple[str, ...] = (
    "scb_det_hand_raising",
    "scb_det_read",
    "scb_det_write",
    "scb_det_bowhead",
    "scb_det_turnhead",
    "scb_det_discuss",
    "scb_det_on_task",
    "scb_det_desk_work",
    "scb_det_off_task",
)


@dataclass
class FusionRow:
    group_id: str
    truth_state: str
    face_px: int
    row: Optional[int]
    detected: bool
    features: Optional[dict[str, float]]


def pull_modal_exports(models_dir: Path, modal_profile: str) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MODAL_PROFILE"] = modal_profile
    cmd = [
        sys.executable, "-m", "modal", "volume", "get",
        "reli-scb5-vol", "exports/", str(models_dir), "--force",
    ]
    print(f"[pull] running: {' '.join(cmd)} (profile={modal_profile})", flush=True)
    subprocess.run(cmd, env=env, check=True)


def _find_export(models_dir: Path, filename: str) -> Optional[Path]:
    for cand in (models_dir / filename, models_dir / "exports" / filename):
        if cand.is_file():
            return cand
    return None


def _load_scb5_models(models_dir: Path, imgsz: int) -> tuple[Optional[SCB5CropClassifierONNX], list[SCB5DetectorONNX]]:
    cls_model = None
    cls_onnx = _find_export(models_dir, "cls_scb5_6class.onnx")
    if cls_onnx is not None:
        cls_metrics = _find_export(models_dir, "cls_scb5_6class_metrics.json")
        names = load_class_names(cls_metrics, DEFAULT_SIX_CLASSES) if cls_metrics else list(DEFAULT_SIX_CLASSES)
        cls_model = SCB5CropClassifierONNX(cls_onnx, class_names=names)
        print(f"[scb5] loaded Setup B crop classifier: {cls_onnx} names={names}")

    det_models: list[SCB5DetectorONNX] = []
    for subset, fallback_names in DETECTOR_SPECS:
        det_onnx = _find_export(models_dir, f"det_{subset}.onnx")
        if det_onnx is None:
            continue
        det_metrics = _find_export(models_dir, f"det_{subset}_metrics.json")
        names = load_class_names(det_metrics, fallback_names) if det_metrics else list(fallback_names)
        det_models.append(SCB5DetectorONNX(det_onnx, class_names=names, imgsz=imgsz))
        print(f"[scb5] loaded Setup A detector ({subset}): {det_onnx} names={names}")

    return cls_model, det_models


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


def _assign_groups(records: list[tuple]) -> list[str]:
    if all(r[2] for r in records):
        return [str(r[2]) for r in records]
    track_ids = {r[1] for r in records if r[1] is not None}
    if 1 < len(track_ids) <= 6:
        return [f"track_{r[1]}" for r in records]

    xs = sorted(r[0] for r in records)
    n_seats = min(5, len(xs))
    centers = [xs[int((i + 0.5) * len(xs) / n_seats)] for i in range(n_seats)]
    for _ in range(10):
        buckets = [[] for _ in range(n_seats)]
        for r in records:
            nearest = min(range(n_seats), key=lambda k: abs(r[0] - centers[k]))
            buckets[nearest].append(r[0])
        centers = [statistics.mean(b) if b else centers[k] for k, b in enumerate(buckets)]
    return [f"seat_{min(range(n_seats), key=lambda k: abs(r[0] - centers[k])) + 1}" for r in records]


def extract_fusion_rows(
    sources: list[tuple[str, Optional[str], Optional[str]]],
    target_fps: float,
    cls_model: Optional[SCB5CropClassifierONNX],
    det_models: list[SCB5DetectorONNX],
    base_cfg: AttentionConfig,
) -> tuple[list[FusionRow], dict]:
    detector = YuNetDetector(
        settings.YUNET_MODEL_PATH,
        score_threshold=settings.YUNET_SCORE_THRESHOLD,
        nms_threshold=settings.YUNET_NMS_THRESHOLD,
        tiling=settings.DETECT_TILING,
        tile_overlap=settings.DETECT_TILE_OVERLAP,
    )
    mp_pipeline = FacePipelineConfig(max_faces=settings.MAX_FACES_PER_CAMERA, crop_pool_size=1)

    timings = {
        "frames": 0, "faces": 0,
        "base_s": 0.0, "cls_s": 0.0, "det_s": 0.0,
    }
    raw_rows: list[tuple[float, Optional[int], Optional[str], str, int, Optional[int], bool, Optional[dict[str, float]]]] = []
    all_det_classes = [c for _, names in DETECTOR_SPECS for c in names]

    for clip_idx, (video_path, annotations_path, timeline_path) in enumerate(sources):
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
        engine = AttentionEngine(replace(base_cfg, calibration_seconds=cal_sec))
        started = False
        cal_end: Optional[float] = None
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step and frame_idx not in annotated_frames:
                frame_idx += 1
                continue

            t = frame_idx / video_fps
            if not started:
                engine.start_calibration(t)
                cal_end = t + cal_sec
                started = True
            elif cal_end is not None and t >= cal_end:
                engine.finish_calibration()
                cal_end = None

            h_fr, w_fr = frame.shape[:2]
            timings["frames"] += 1

            t0 = time.perf_counter()
            detections = detector.detect(frame)
            tracked = tracker.update(detections)
            timings["base_s"] += time.perf_counter() - t0
            timings["faces"] += len(tracked)

            det_boxes = []
            if det_models:
                td0 = time.perf_counter()
                for dm in det_models:
                    det_boxes.extend(dm.detect(frame))
                timings["det_s"] += time.perf_counter() - td0

            truths = list(by_frame.get(frame_idx, []))
            claimed: set[int] = set()
            seg_label = _segment_truth(t, cal_sec, intervals) if timeline_path else None

            for track_id, det in tracked:
                tb = time.perf_counter()
                mp_p = _mp_head_pose(mp_pipeline, frame, det)
                timings["base_s"] += time.perf_counter() - tb

                extra: dict[str, float] = {}
                if cls_model is not None:
                    tc0 = time.perf_counter()
                    extra.update(cls_model.predict_student(frame, (det.x, det.y, det.w, det.h)))
                    timings["cls_s"] += time.perf_counter() - tc0

                if det_models:
                    extra.update(
                        match_detections_to_student(
                            (det.x, det.y, det.w, det.h),
                            det_boxes,
                            all_det_classes,
                            w_fr,
                            h_fr,
                        )
                    )

                _, feats = engine.extract_features(
                    track_id=track_id,
                    now=t,
                    head_pose=mp_p,
                    face_px=det.size_px,
                    yunet_geom=compute_yunet_geometry(det.landmarks),
                    extra_features=extra,
                )

                if annotations_path:
                    match_i, match = _best_csv_match(det, truths, claimed)
                    if match_i is not None:
                        claimed.add(match_i)
                    truth = match.label if match else None
                    sid = f"c{clip_idx}:{match.student_id}" if match else None
                    row = match.row if match else None
                else:
                    truth = seg_label
                    sid = None
                    row = None

                if truth in LABEL_TO_STATE:
                    raw_rows.append((
                        (det.x + det.w / 2.0) / max(1, w_fr),
                        track_id, sid, LABEL_TO_STATE[truth], det.size_px, row, True, feats,
                    ))

            if annotations_path:
                for i, ann in enumerate(truths):
                    if i in claimed or ann.label not in LABEL_TO_STATE:
                        continue
                    raw_rows.append((
                        (ann.x + ann.w / 2.0) / max(1, w_fr),
                        None, f"c{clip_idx}:{ann.student_id}", LABEL_TO_STATE[ann.label], ann.size_px, ann.row, False, None,
                    ))

            frame_idx += 1
        cap.release()

    groups = _assign_groups(raw_rows)
    fusion_rows = [
        FusionRow(group_id=g, truth_state=r[3], face_px=r[4], row=r[5], detected=r[6], features=r[7])
        for g, r in zip(groups, raw_rows)
    ]

    n_fr = max(1, timings["frames"])
    latency = {
        "frames": timings["frames"],
        "faces": timings["faces"],
        "base_ms_frame": round(1000.0 * timings["base_s"] / n_fr, 2),
        "cls_ms_frame":  round(1000.0 * timings["cls_s"] / n_fr, 2),
        "det_ms_frame":  round(1000.0 * timings["det_s"] / n_fr, 2),
    }
    return fusion_rows, latency


def _to_matrix(rows: list[FusionRow], feat_names: tuple[str, ...]) -> tuple[np.ndarray, list[str]]:
    X = np.array(
        [[float(r.features.get(name, 0.0)) for name in feat_names] for r in rows],
        dtype=np.float64,
    )
    return X, [r.truth_state for r in rows]


def _fit_family(family: str, X: np.ndarray, y: list[str], feat_names: tuple[str, ...], l2: float) -> TabularAttentionClassifier:
    if family == "logreg":
        return fit_logreg(X, y, feature_names=feat_names, classes=DEFAULT_CLASSES, l2=l2)
    return fit_mlp(X, y, feature_names=feat_names, classes=DEFAULT_CLASSES, hidden=12, l2=l2)


def run_loso_cv(rows: list[FusionRow], feat_names: tuple[str, ...], family: str) -> tuple[dict, float]:
    folds = sorted({r.group_id for r in rows})
    pooled = Scorer()
    chosen_l2s: list[float] = []
    fold_summaries: list[dict] = []

    for held_out in folds:
        train_rows = [r for r in rows if r.group_id != held_out]
        val_rows = [r for r in rows if r.group_id == held_out]
        train_ok = [r for r in train_rows if r.detected and r.features is not None]

        inner_groups = sorted({r.group_id for r in train_rows})
        best_l2 = L2_GRID[2]
        best_mac = -1.0
        if len(inner_groups) >= 2:
            for l2 in L2_GRID:
                in_scorer = Scorer()
                for iv in inner_groups:
                    in_tr = [r for r in train_ok if r.group_id != iv]
                    in_va = [r for r in train_rows if r.group_id == iv]
                    if not in_tr or not in_va:
                        continue
                    X_tr, y_tr = _to_matrix(in_tr, feat_names)
                    clf = _fit_family(family, X_tr, y_tr, feat_names, l2)
                    for r in in_va:
                        pred = None if not r.detected else ("unknown" if r.features is None else clf.predict(r.features).value)
                        in_scorer.add(r.truth_state, pred, r.face_px, r.row, r.detected)
                mac = in_scorer.report()["overall"].get("macro_f1_all") or -1.0
                if mac > best_mac:
                    best_mac = mac
                    best_l2 = l2

        chosen_l2s.append(best_l2)
        X_train, y_train = _to_matrix(train_ok, feat_names)
        fold_clf = _fit_family(family, X_train, y_train, feat_names, best_l2)

        val_scorer = Scorer()
        for r in val_rows:
            pred = None if not r.detected else ("unknown" if r.features is None else fold_clf.predict(r.features).value)
            val_scorer.add(r.truth_state, pred, r.face_px, r.row, r.detected)
            pooled.add(r.truth_state, pred, r.face_px, r.row, r.detected)
        val_ov = val_scorer.report()["overall"]
        fold_summaries.append({
            "held_out": held_out,
            "n": val_ov["n_total"],
            "l2": best_l2,
            "val_macro_f1_all": val_ov.get("macro_f1_all"),
            "val_accuracy_all": val_ov.get("accuracy_all"),
        })

    rep = pooled.report()
    rep["loso_folds"] = fold_summaries
    return rep, float(statistics.median(chosen_l2s))


def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", help="single video path")
    parser.add_argument("--timeline", help="timeline JSON path")
    parser.add_argument("--annotations", help="annotations CSV path")
    parser.add_argument("--pair", nargs=2, action="append", metavar=("VIDEO", "CSV"))
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--models-dir", default="models/scb5")
    parser.add_argument("--pull-from-modal", action="store_true")
    parser.add_argument("--modal-profile", default="hengpanhavuth9")
    parser.add_argument("--out-model", default="eval/out/tier2_tier3_scb5_model.json")
    parser.add_argument("--out-report", default="eval/out/tier2_tier3_scb5_report.json")
    args = parser.parse_args()

    sources: list[tuple[str, Optional[str], Optional[str]]] = []
    if args.pair:
        sources.extend((v, csv_p, None) for v, csv_p in args.pair)
    elif args.video:
        if bool(args.timeline) == bool(args.annotations):
            raise SystemExit("Pass exactly one of --timeline or --annotations with a positional video")
        sources.append((args.video, args.annotations, args.timeline))
    else:
        raise SystemExit("Pass a video + --timeline/--annotations or --pair VIDEO CSV")

    models_dir = Path(args.models_dir)
    if args.pull_from_modal:
        pull_modal_exports(models_dir, args.modal_profile)

    cls_model, det_models = _load_scb5_models(models_dir, imgsz=args.imgsz)
    if cls_model is None and not det_models:
        raise SystemExit(f"No SCB5 ONNX models found under {models_dir}. Pass --pull-from-modal after Modal training finishes.")

    base_cfg = replace(AttentionConfig.from_settings(settings), ema_alpha=_ema_alpha_for_fps(args.fps))
    rows, latency = extract_fusion_rows(sources, args.fps, cls_model, det_models, base_cfg)

    feature_sets: list[tuple[str, tuple[str, ...], float]] = [
        ("Tier2 only (head+motion)", TIER2_FEATURE_NAMES, latency["base_ms_frame"]),
    ]
    if cls_model is not None:
        feature_sets.append((
            "Tier2 + SetupB (SCB5 6-cls)",
            TIER2_FEATURE_NAMES + CLS_FEATURE_NAMES,
            latency["base_ms_frame"] + latency["cls_ms_frame"],
        ))
    if det_models:
        feature_sets.append((
            "Tier2 + SetupA (SCB5 1280 det)",
            TIER2_FEATURE_NAMES + DET_FEATURE_NAMES,
            latency["base_ms_frame"] + latency["det_ms_frame"],
        ))
    if cls_model is not None and det_models:
        feature_sets.append((
            "Tier2 + SetupA + SetupB",
            TIER2_FEATURE_NAMES + CLS_FEATURE_NAMES + DET_FEATURE_NAMES,
            latency["base_ms_frame"] + latency["cls_ms_frame"] + latency["det_ms_frame"],
        ))

    results = []
    for label, feat_names, ms in feature_sets:
        for fam in ("logreg", "mlp"):
            rep, med_l2 = run_loso_cv(rows, feat_names, fam)
            results.append({
                "name": f"{label} [{fam}]",
                "feature_names": list(feat_names),
                "family": fam,
                "median_l2": med_l2,
                "ms_frame": round(ms, 2),
                "report": rep,
            })

    print("\n=== TIER 2 + TIER 3 (SCB5) LOSO CV SCOREBOARD ===")
    header = (
        f"{'Variant':<42} | {'AccAll':>6} {'MacF1':>6} {'MCC':>6} | "
        f"{'on_task P/R/F1':>17} | {'desk_work P/R/F1':>17} | {'off_task P/R/F1':>17} | {'ms/fr':>6}"
    )
    print(header)
    print("-" * len(header))
    for v in results:
        ov = v["report"]["overall"]
        pl = ov["per_label"]

        def trio(lbl: str) -> str:
            d = pl[lbl]
            return f"{_fmt(d['precision'])}/{_fmt(d['recall_all'])}/{_fmt(d['f1_all'])}"

        print(
            f"{v['name']:<42} | "
            f"{_fmt(ov['accuracy_all']):>6} {_fmt(ov['macro_f1_all']):>6} {_fmt(ov['mcc']):>6} | "
            f"{trio('on_task'):>17} | {trio('desk_work'):>17} | {trio('off_task'):>17} | {v['ms_frame']:>6.1f}"
        )

    best = max(results, key=lambda x: x["report"]["overall"].get("macro_f1_all") or -1.0)
    ok_rows = [r for r in rows if r.detected and r.features is not None]
    best_feats = tuple(best["feature_names"])
    X_full, y_full = _to_matrix(ok_rows, best_feats)
    final_model = _fit_family(best["family"], X_full, y_full, best_feats, best["median_l2"])
    final_model.metadata.update({
        "selected_variant": best["name"],
        "loso_macro_f1_all": best["report"]["overall"].get("macro_f1_all"),
        "loso_accuracy_all": best["report"]["overall"].get("accuracy_all"),
    })
    final_model.save(args.out_model)
    print(f"\n[eval] saved winning fusion model ({best['name']}) -> {args.out_model}")

    os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump({"latency": latency, "variants": results}, fh, indent=2)
    print(f"[eval] saved report -> {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
