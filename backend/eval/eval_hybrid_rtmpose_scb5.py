#!/usr/bin/env python3
"""
Benchmark & train the Hybrid RTMPose (upper-body keypoints 0..10) + SCB5-Trained
YOLOv11s + 4s temporal smoothing pipeline via 5-fold Leave-One-Student-Out CV.

Usage:
    python eval/eval_hybrid_rtmpose_scb5.py eval/out/demo/reel.mp4 \
        --timeline eval/out/demo/timeline.json \
        --rtmpose-model models/rtmpose/rtmpose_m_body7_256x192.onnx \
        --scb5-dir models/scb5 --fps 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import settings                                             # noqa: E402
from app.pipeline.attention_classifier import (                             # noqa: E402
    TIER2_FEATURE_NAMES,
    compute_yunet_geometry,
)
from app.pipeline.engagement_engine import AttentionConfig, AttentionEngine  # noqa: E402
from app.pipeline.mediapipe_init import FacePipelineConfig                  # noqa: E402
from app.pipeline.rtmpose_onnx import (                                     # noqa: E402
    HybridTemporalTracker,
    RTMPOSE_FEATURE_NAMES,
    RTMPoseONNX,
    SCB_SMOOTH_3_FEATURE_NAMES,
    SCB_SMOOTH_9_FEATURE_NAMES,
)
from app.pipeline.scb5_onnx import (                                        # noqa: E402
    SCB5DetectorONNX,
    load_class_names,
    match_detections_to_student,
)
from app.pipeline.tracker import FaceTracker                                # noqa: E402
from app.pipeline.yunet_detector import YuNetDetector                       # noqa: E402
from eval.annotations import LABEL_TO_STATE, load_annotations               # noqa: E402
from eval.eval_tier2_tier3_scb5 import (                                    # noqa: E402
    DETECTOR_SPECS,
    FusionRow,
    _assign_groups,
    _best_csv_match,
    _find_export,
    _fit_family,
    _fmt,
    _mp_head_pose,
    _to_matrix,
    run_loso_cv,
)
from eval.train_tier2 import (                                              # noqa: E402
    _ema_alpha_for_fps,
    _segment_truth,
    _timeline_segments,
)


def _load_detectors(scb5_dir: Path, imgsz: int) -> list[SCB5DetectorONNX]:
    det_models: list[SCB5DetectorONNX] = []
    for subset, fallback_names in DETECTOR_SPECS:
        det_onnx = _find_export(scb5_dir, f"det_{subset}.onnx")
        if det_onnx is None:
            continue
        det_metrics = _find_export(scb5_dir, f"det_{subset}_metrics.json")
        names = load_class_names(det_metrics, fallback_names) if det_metrics else list(fallback_names)
        det_models.append(SCB5DetectorONNX(det_onnx, class_names=names, imgsz=imgsz))
        print(f"[scb5] loaded detector ({subset}): {det_onnx} names={names}")
    return det_models


def extract_hybrid_rows(
    sources: list[tuple[str, Optional[str], Optional[str]]],
    target_fps: float,
    rtmpose_model: RTMPoseONNX,
    det_models: list[SCB5DetectorONNX],
    base_cfg: AttentionConfig,
    window_seconds: float = 4.0,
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
        "frames": 0,
        "faces": 0,
        "yunet_s": 0.0,
        "mp_s": 0.0,
        "rtmpose_s": 0.0,
        "scb_det_s": 0.0,
    }
    raw_rows: list[tuple] = []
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
        hybrid_tracker = HybridTemporalTracker(window_seconds=window_seconds)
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
                hybrid_tracker.start_calibration()
                cal_end = t + cal_sec
                started = True
            elif cal_end is not None and t >= cal_end:
                engine.finish_calibration()
                hybrid_tracker.finish_calibration()
                cal_end = None

            h_fr, w_fr = frame.shape[:2]
            timings["frames"] += 1

            ty0 = time.perf_counter()
            detections = detector.detect(frame)
            tracked = tracker.update(detections)
            timings["yunet_s"] += time.perf_counter() - ty0
            timings["faces"] += len(tracked)

            det_boxes = []
            if det_models:
                td0 = time.perf_counter()
                for dm in det_models:
                    det_boxes.extend(dm.detect(frame))
                timings["scb_det_s"] += time.perf_counter() - td0

            truths = list(by_frame.get(frame_idx, []))
            claimed: set[int] = set()
            seg_label = _segment_truth(t, cal_sec, intervals) if timeline_path else None

            for track_id, det in tracked:
                tb = time.perf_counter()
                mp_p = _mp_head_pose(mp_pipeline, frame, det)
                timings["mp_s"] += time.perf_counter() - tb

                tr0 = time.perf_counter()
                pose = rtmpose_model.predict_upper_body(frame, (det.x, det.y, det.w, det.h))
                timings["rtmpose_s"] += time.perf_counter() - tr0

                scb_raw: Optional[dict[str, float]] = None
                if det_models:
                    scb_raw = match_detections_to_student(
                        (det.x, det.y, det.w, det.h),
                        det_boxes,
                        all_det_classes,
                        w_fr,
                        h_fr,
                    )

                hybrid_feats = hybrid_tracker.observe(
                    track_id=track_id,
                    now=t,
                    face_box=(det.x, det.y, det.w, det.h),
                    pose=pose,
                    scb_det_raw=scb_raw,
                )
                _, feats = engine.extract_features(
                    track_id=track_id,
                    now=t,
                    head_pose=mp_p,
                    face_px=det.size_px,
                    yunet_geom=compute_yunet_geometry(det.landmarks),
                    extra_features=hybrid_feats,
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
    yunet_ms = 1000.0 * timings["yunet_s"] / n_fr
    mp_ms = 1000.0 * timings["mp_s"] / n_fr
    rtm_ms = 1000.0 * timings["rtmpose_s"] / n_fr
    scb_ms = 1000.0 * timings["scb_det_s"] / n_fr
    latency = {
        "frames": timings["frames"],
        "faces": timings["faces"],
        "yunet_ms_frame": round(yunet_ms, 2),
        "mp_ms_frame": round(mp_ms, 2),
        "base_ms_frame": round(yunet_ms + mp_ms, 2),
        "rtmpose_ms_frame": round(rtm_ms, 2),
        "scb_det_ms_frame": round(scb_ms, 2),
    }
    return fusion_rows, latency


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", help="single video path")
    parser.add_argument("--timeline", help="timeline JSON path")
    parser.add_argument("--annotations", help="annotations CSV path")
    parser.add_argument("--pair", nargs=2, action="append", metavar=("VIDEO", "CSV"))
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--window-seconds", type=float, default=4.0)
    parser.add_argument("--rtmpose-model", default="models/rtmpose/rtmpose_m_body7_256x192.onnx")
    parser.add_argument("--scb5-dir", default="models/scb5")
    parser.add_argument("--out-model", default="eval/out/hybrid_rtmpose_scb5_model.json")
    parser.add_argument("--out-report", default="eval/out/hybrid_rtmpose_scb5_report.json")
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

    rtm_path = Path(args.rtmpose_model)
    if not rtm_path.is_file():
        raise SystemExit(f"RTMPose ONNX model not found: {rtm_path}")
    rtmpose_model = RTMPoseONNX(rtm_path)
    print(f"[rtmpose] loaded {rtm_path}")

    det_models = _load_detectors(Path(args.scb5_dir), imgsz=args.imgsz)
    base_cfg = replace(AttentionConfig.from_settings(settings), ema_alpha=_ema_alpha_for_fps(args.fps))
    rows, latency = extract_hybrid_rows(
        sources, args.fps, rtmpose_model, det_models, base_cfg, window_seconds=args.window_seconds
    )

    y_ms = latency["yunet_ms_frame"]
    mp_ms = latency["mp_ms_frame"]
    r_ms = latency["rtmpose_ms_frame"]
    d_ms = latency["scb_det_ms_frame"]

    feature_sets: list[tuple[str, tuple[str, ...], float]] = [
        ("Tier2 only (head+motion)", TIER2_FEATURE_NAMES, y_ms + mp_ms),
        ("RTMPose upper-body (kp0-10 + 4s)", RTMPOSE_FEATURE_NAMES, y_ms + r_ms),
        ("Tier2 + RTMPose (kp0-10 + 4s)", TIER2_FEATURE_NAMES + RTMPOSE_FEATURE_NAMES, y_ms + mp_ms + r_ms),
    ]
    if det_models:
        feature_sets.extend([
            (
                "Tier2 + RTMPose + SCB5 det (4s, 3-cue)",
                TIER2_FEATURE_NAMES + RTMPOSE_FEATURE_NAMES + SCB_SMOOTH_3_FEATURE_NAMES,
                y_ms + mp_ms + r_ms + d_ms,
            ),
            (
                "Tier2 + RTMPose + SCB5 det (4s, 9-cue)",
                TIER2_FEATURE_NAMES + RTMPOSE_FEATURE_NAMES + SCB_SMOOTH_9_FEATURE_NAMES,
                y_ms + mp_ms + r_ms + d_ms,
            ),
            (
                "RTMPose + SCB5 det (4s, 3-cue)",
                RTMPOSE_FEATURE_NAMES + SCB_SMOOTH_3_FEATURE_NAMES,
                y_ms + r_ms + d_ms,
            ),
        ])

    results = []
    for label, feat_names, ms in feature_sets:
        for fam in ("logreg", "mlp"):
            rep, med_l2 = run_loso_cv(rows, feat_names, fam)
            results.append({
                "name": f"{label} [{fam}]",
                "feature_names": list(feat_names),
                "n_features": len(feat_names),
                "family": fam,
                "median_l2": med_l2,
                "ms_frame": round(ms, 2),
                "report": rep,
            })

    print("\n=== HYBRID RTMPOSE + SCB5 LOSO CV SCOREBOARD ===")
    header = (
        f"{'Variant':<48} | {'AccAll':>6} {'MacF1':>6} {'MCC':>6} | "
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
            f"{v['name']:<48} | "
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
    print(f"\n[eval] saved winning hybrid model ({best['name']}) -> {args.out_model}")

    os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump({"latency": latency, "variants": results}, fh, indent=2)
    print(f"[eval] saved report -> {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
