#!/usr/bin/env python3
"""
Per-label ML evaluation & model comparison benchmark for ReLi.

Supports two ground-truth modes:
  1) Segment-labeled demo video (e.g. reel.mp4 + timeline.json):
       python eval/benchmark.py eval/out/demo/reel.mp4 \
           --timeline eval/out/demo/timeline.json --fps 2 \
           --out eval/out/benchmark_reel.json

  2) Per-student CSV annotations (e.g. IMG_6587.mp4 + IMG_6587.csv):
       python eval/benchmark.py path/to/lesson.mp4 \
           --annotations path/to/lesson.csv --fps 2 \
           --out eval/out/benchmark_lesson.json

Extracts detections, MediaPipe head pose, 6DRepNet360 head pose, and ResNet34
eye gaze in a single video pass (while timing each stage on CPU), checks sign
conventions empirically, and replays AttentionEngine across model + Tier 1 rule
variants (including Leave-One-Student-Out CV) to report per-label Precision,
Recall, F1, Dropout%, Macro-F1, and MCC.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass, replace
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import settings                                             # noqa: E402
from app.pipeline.engagement_engine import AttentionConfig, AttentionEngine  # noqa: E402
from app.pipeline.head_pose import HeadPose, pose_from_matrix               # noqa: E402
from app.pipeline.mediapipe_init import FacePipelineConfig                  # noqa: E402
from app.pipeline.scrfd_detector import create_face_detector                # noqa: E402
from app.pipeline.tracker import FaceTracker                                # noqa: E402
from eval.annotations import LABEL_TO_STATE, load_annotations               # noqa: E402
from eval.metrics import CORE_LABELS, Case, Scorer, iou                     # noqa: E402

MATCH_IOU = 0.3

SEGMENT_TITLE_TO_LABEL = {
    "CALIBRATION": "on_board",
    "ON BOARD":    "on_board",
    "DESK WORK":   "desk_work",
    "OFF TASK":    "off_board",
}

TIER1_LOSO_GRID: dict[str, list[Optional[float]]] = {
    "yaw_enter_deg":         [12.0, 15.0, 18.0, 22.0, 25.0],
    "yaw_exit_deg":          [16.0, 20.0, 24.0, 28.0, 32.0],
    "desk_work_pitch_deg":   [10.0, 12.0, 15.0, 18.0],
    "desk_work_max_yaw_deg": [10.0, 12.0, 15.0, None],
    "up_pitch_off_task_deg": [15.0, None],
}


@dataclass
class ExtractedObs:
    frame_idx: int
    t: float
    track_id: Optional[int]
    x_center: float
    face_px: int
    mp_pose: Optional[tuple[float, float, float]]
    sd_pose: Optional[tuple[float, float, float]]
    gaze: Optional[tuple[float, float]]
    truth: Optional[str]          # on_board | desk_work | off_board
    student_id: Optional[str]
    row: Optional[int]
    detected: bool
    rtm_pose: Optional[tuple[float, float, float]] = None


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
        print(f"[benchmark] 6DRepNet360 unavailable ({exc})")
        return None


def _load_gaze():
    try:
        from app.pipeline.gaze_onnx import GazeEstimatorONNX
        return GazeEstimatorONNX(
            backbone=settings.GAZE_BACKBONE,
            margin=settings.GAZE_CROP_MARGIN,
            intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
        )
    except Exception as exc:
        print(f"[benchmark] Gaze model unavailable ({exc})")
        return None


def _load_rtmpose():
    try:
        from app.pipeline.rtmpose_onnx import RTMPoseONNX
        return RTMPoseONNX(
            settings.RTMPOSE_MODEL_PATH,
            intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
        )
    except Exception as exc:
        print(f"[benchmark] RTMPose-M unavailable ({exc})")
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


def extract_observations(
    video_path: str,
    target_fps: float,
    annotations_path: Optional[str] = None,
    timeline_path: Optional[str] = None,
    skip_slow: bool = False,
    face_detector: Optional[str] = None,
) -> tuple[list[ExtractedObs], dict, float]:
    if bool(annotations_path) == bool(timeline_path):
        raise SystemExit("Provide exactly one of --annotations or --timeline")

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

    detector = create_face_detector(settings, backend_override=face_detector)
    mp_pipeline = FacePipelineConfig(max_faces=settings.MAX_FACES_PER_CAMERA, crop_pool_size=1)
    sixd_model = None if skip_slow else _load_sixdrepnet()
    rtmpose_model = _load_rtmpose()
    gaze_model = None if skip_slow else _load_gaze()
    tracker = FaceTracker(
        iou_threshold=settings.TRACK_IOU_THRESHOLD,
        max_lost_frames=max(1, round(settings.TRACK_LOST_SECONDS * target_fps)),
    )

    observations: list[ExtractedObs] = []
    timings = {
        "frames_processed": 0,
        "faces_detected": 0,
        "fallback_faces_total": 0,
        "rtmpose_fallback_faces_total": 0,
        "yunet_total_s": 0.0,
        "mediapipe_total_s": 0.0,
        "sixdrepnet_total_s": 0.0,
        "rtmpose_fallback_total_s": 0.0,
        "gaze_total_s": 0.0,
    }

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

            gz_p = None
            if gaze_model is not None:
                t3 = time.perf_counter()
                raw_gz = gaze_model.estimate(frame, det)
                timings["gaze_total_s"] += time.perf_counter() - t3
                if raw_gz is not None:
                    gz_p = (raw_gz.yaw, raw_gz.pitch)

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

            observations.append(ExtractedObs(
                frame_idx=frame_idx,
                t=t,
                track_id=track_id,
                x_center=(det.x + det.w / 2.0) / max(1, w_fr),
                face_px=det.size_px,
                mp_pose=None if mp_p is None else (mp_p.yaw, mp_p.pitch, mp_p.roll),
                sd_pose=sd_p,
                gaze=gz_p,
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
                observations.append(ExtractedObs(
                    frame_idx=frame_idx,
                    t=t,
                    track_id=None,
                    x_center=(ann.x + ann.w / 2.0) / max(1, w_fr),
                    face_px=ann.size_px,
                    mp_pose=None,
                    sd_pose=None,
                    gaze=None,
                    truth=ann.label,
                    student_id=ann.student_id,
                    row=ann.row,
                    detected=False,
                ))

        if timings["frames_processed"] % 30 == 0:
            print(
                f"[benchmark] processed {timings['frames_processed']} frames ({timings['faces_detected']} faces)...",
                flush=True,
            )

        frame_idx += 1

    cap.release()

    n_fr = max(1, timings["frames_processed"])
    n_fa = max(1, timings["faces_detected"])
    sd_ms_face = 1000.0 * timings["sixdrepnet_total_s"] / n_fa
    yunet_ms_frame = 1000.0 * timings["yunet_total_s"] / n_fr
    mp_ms_frame = 1000.0 * timings["mediapipe_total_s"] / n_fr
    cascade_extra_ms = (timings["fallback_faces_total"] / n_fr) * sd_ms_face
    rtm_fb_n = timings["rtmpose_fallback_faces_total"]
    rtm_ms_face = 1000.0 * timings["rtmpose_fallback_total_s"] / max(1, rtm_fb_n)
    rtm_extra_ms = 1000.0 * timings["rtmpose_fallback_total_s"] / n_fr

    latency = {
        "frames_processed":             timings["frames_processed"],
        "faces_detected":               timings["faces_detected"],
        "fallback_faces_total":         timings["fallback_faces_total"],
        "rtmpose_fallback_faces_total": rtm_fb_n,
        "yunet_ms_frame":               round(yunet_ms_frame, 2),
        "mp_ms_frame":                  round(mp_ms_frame, 2),
        "mp_ms_face":                   round(1000.0 * timings["mediapipe_total_s"] / n_fa, 2),
        "sd_ms_frame":                  round(1000.0 * timings["sixdrepnet_total_s"] / n_fr, 2),
        "sd_ms_face":                   round(sd_ms_face, 2),
        "cascade_ms_frame":             round(yunet_ms_frame + mp_ms_frame + cascade_extra_ms, 2),
        "rtmpose_ms_face":              round(rtm_ms_face, 2),
        "rtmpose_cascade_ms_frame":     round(yunet_ms_frame + mp_ms_frame + rtm_extra_ms, 2),
        "gaze_ms_frame":                round(1000.0 * timings["gaze_total_s"] / n_fr, 2),
        "gaze_ms_face":                 round(1000.0 * timings["gaze_total_s"] / n_fa, 2),
    }
    return observations, latency, cal_sec


def sign_diagnostics(observations: list[ExtractedObs]) -> dict:
    """Verify configured signs against actual on_board / desk_work / off_board samples."""
    def _stats_for(getter):
        pitch = {"on_board": [], "desk_work": [], "off_board": []}
        yaw_abs = {"on_board": [], "off_board": []}
        for o in observations:
            if not o.detected or o.truth not in pitch:
                continue
            val = getter(o)
            if val is None:
                continue
            yaw, p = val[0], val[1]
            pitch[o.truth].append(p)
            if o.truth in yaw_abs:
                yaw_abs[o.truth].append(abs(yaw))

        med_board = statistics.median(pitch["on_board"]) if pitch["on_board"] else None
        med_desk = statistics.median(pitch["desk_work"]) if pitch["desk_work"] else None
        med_yaw_board = statistics.median(yaw_abs["on_board"]) if yaw_abs["on_board"] else None
        med_yaw_off = statistics.median(yaw_abs["off_board"]) if yaw_abs["off_board"] else None
        pitch_ok = (
            med_board is not None and med_desk is not None and (med_desk - med_board) >= 4.0
        )
        yaw_ok = (
            med_yaw_board is not None and med_yaw_off is not None and med_yaw_off > med_yaw_board
        )
        return {
            "n_on_board":        len(pitch["on_board"]),
            "n_desk_work":       len(pitch["desk_work"]),
            "n_off_board":       len(pitch["off_board"]),
            "pitch_on_board":    None if med_board is None else round(med_board, 2),
            "pitch_desk_work":   None if med_desk is None else round(med_desk, 2),
            "abs_yaw_on_board":  None if med_yaw_board is None else round(med_yaw_board, 2),
            "abs_yaw_off_board": None if med_yaw_off is None else round(med_yaw_off, 2),
            "pitch_ok":          pitch_ok,
            "yaw_ok":            yaw_ok,
        }

    def _corr(get_a, get_b):
        ys_a, ys_b, ps_a, ps_b = [], [], [], []
        for o in observations:
            if not o.detected:
                continue
            a, b = get_a(o), get_b(o)
            if a is None or b is None:
                continue
            ys_a.append(a[0]); ys_b.append(b[0])
            ps_a.append(a[1]); ps_b.append(b[1])
        if len(ys_a) < 10:
            return {"n": len(ys_a), "yaw_r": None, "pitch_r": None}
        return {
            "n": len(ys_a),
            "yaw_r": round(statistics.correlation(ys_a, ys_b), 3),
            "pitch_r": round(statistics.correlation(ps_a, ps_b), 3),
        }

    gz_signed = lambda o: None if o.gaze is None else (
        o.gaze[0] * settings.GAZE_YAW_SIGN,
        o.gaze[1] * settings.GAZE_PITCH_SIGN,
    )
    return {
        "mediapipe": _stats_for(lambda o: o.mp_pose),
        "sixdrepnet": _stats_for(lambda o: o.sd_pose),
        "gaze_signed": _stats_for(gz_signed),
        "corr_mp_vs_gaze": _corr(lambda o: o.mp_pose, gz_signed),
        "corr_sd_vs_gaze": _corr(lambda o: o.sd_pose, gz_signed),
        "corr_mp_vs_sd":   _corr(lambda o: o.mp_pose, lambda o: o.sd_pose),
    }


def _select_pose(obs: ExtractedObs, backend: str) -> tuple[Optional[tuple[float, float, float]], bool]:
    if backend == "sixdrepnet":
        return obs.sd_pose, False
    if backend == "cascade":
        if obs.mp_pose is not None:
            return obs.mp_pose, False
        return obs.sd_pose, obs.sd_pose is not None
    if backend == "rtmpose_cascade":
        if obs.mp_pose is not None:
            return obs.mp_pose, False
        return obs.rtm_pose, obs.rtm_pose is not None
    return obs.mp_pose, False


def _replay_predictions(
    observations: list[ExtractedObs],
    backend: str,
    use_gaze: bool,
    config: AttentionConfig,
    cal_sec: float,
) -> tuple[list[tuple[ExtractedObs, Optional[str]]], int, int, int]:
    engine = AttentionEngine(config)
    first_t = observations[0].t if observations else 0.0
    engine.start_calibration(first_t)
    calibration_end: Optional[float] = first_t + cal_sec

    preds: list[tuple[ExtractedObs, Optional[str]]] = []
    gaze_used_count = 0
    pose_present_count = 0
    fallback_used_count = 0

    for obs in observations:
        if not obs.detected or obs.track_id is None:
            if obs.truth in LABEL_TO_STATE:
                preds.append((obs, None))
            continue

        if calibration_end is not None and obs.t >= calibration_end:
            engine.finish_calibration()
            calibration_end = None

        raw_pose, used_fb = _select_pose(obs, backend)
        pose = None if raw_pose is None else HeadPose(*raw_pose)
        gaze = obs.gaze if use_gaze else None

        if obs.truth in LABEL_TO_STATE:
            if used_fb:
                fallback_used_count += 1
            if pose is not None:
                pose_present_count += 1
                if gaze is not None and obs.face_px >= config.min_face_px_for_gaze:
                    gaze_used_count += 1

        student = engine.observe(
            track_id=obs.track_id,
            now=obs.t,
            head_pose=pose,
            gaze=gaze,
            face_px=obs.face_px,
        )
        if obs.truth in LABEL_TO_STATE:
            preds.append((obs, student.state.value))

    return preds, gaze_used_count, pose_present_count, fallback_used_count


def evaluate_variant(
    observations: list[ExtractedObs],
    backend: str,
    use_gaze: bool,
    config: AttentionConfig,
    cal_sec: float,
) -> dict:
    preds, gaze_used_count, pose_present_count, fallback_used_count = _replay_predictions(
        observations, backend, use_gaze, config, cal_sec
    )
    scorer = Scorer()
    for obs, pred in preds:
        scorer.add(LABEL_TO_STATE[obs.truth], pred, obs.face_px, obs.row, obs.detected)

    rep = scorer.report()
    rep["gaze_applied_faces"] = gaze_used_count
    rep["pose_present_faces"] = pose_present_count
    rep["fallback_used_count"] = fallback_used_count
    return rep


def _assign_seat_groups(observations: list[ExtractedObs]) -> dict[int, str]:
    """
    Map each scorable observation index (in `observations`) to a fold group.

    Uses `student_id` when present (CSV mode). Otherwise uses `track_id` if
    there are <= 6 tracks, or clusters into 5 spatial seat columns by `x_center`
    so hard scene cuts in a demo reel do not split one student across folds.
    """
    scorable = [(idx, obs) for idx, obs in enumerate(observations) if obs.truth in LABEL_TO_STATE]
    if not scorable:
        return {}

    if all(obs.student_id for _, obs in scorable):
        return {idx: str(obs.student_id) for idx, obs in scorable}

    track_ids = {obs.track_id for _, obs in scorable if obs.track_id is not None}
    if 1 < len(track_ids) <= 6:
        return {idx: f"track_{obs.track_id}" for idx, obs in scorable}

    # 5-cluster 1D seat assignment along horizontal frame position.
    xs = sorted(obs.x_center for _, obs in scorable)
    n_seats = min(5, len(xs))
    centers = [xs[int((i + 0.5) * len(xs) / n_seats)] for i in range(n_seats)]
    for _ in range(10):
        buckets = [[] for _ in range(n_seats)]
        for _, obs in scorable:
            nearest = min(range(n_seats), key=lambda k: abs(obs.x_center - centers[k]))
            buckets[nearest].append(obs.x_center)
        centers = [
            statistics.mean(b) if b else centers[k]
            for k, b in enumerate(buckets)
        ]

    groups: dict[int, str] = {}
    for idx, obs in scorable:
        nearest = min(range(n_seats), key=lambda k: abs(obs.x_center - centers[k]))
        groups[idx] = f"seat_{nearest + 1}"
    return groups


def _tier1_candidates(base_cfg: AttentionConfig) -> list[AttentionConfig]:
    keys = list(TIER1_LOSO_GRID)
    configs: list[AttentionConfig] = []
    for combo in itertools.product(*(TIER1_LOSO_GRID[k] for k in keys)):
        overrides = dict(zip(keys, combo))
        if overrides["yaw_exit_deg"] <= overrides["yaw_enter_deg"]:
            continue
        configs.append(replace(base_cfg, **overrides))
    return configs


def loso_cv_tier1(
    observations: list[ExtractedObs],
    backend: str,
    base_cfg: AttentionConfig,
    cal_sec: float,
) -> dict:
    """
    Leave-One-Student-Out CV over the Tier 1 rule grid.

    Replays AttentionEngine once per candidate config (since per-student tracks
    only interact via the calibration fallback, which is threshold-invariant),
    then selects the best config on each fold's training seats and evaluates it
    on the held-out seat.
    """
    group_map = _assign_seat_groups(observations)
    folds = sorted(set(group_map.values()))
    if len(folds) < 2:
        raise SystemExit("LOSO CV needs at least 2 student/seat groups")

    # Tag observations with group ids matching the replay output order.
    scorable_groups = [
        group_map[idx]
        for idx, obs in enumerate(observations)
        if obs.truth in LABEL_TO_STATE
    ]

    candidates = _tier1_candidates(base_cfg)
    replayed: list[tuple[AttentionConfig, list[tuple[ExtractedObs, Optional[str]]], int]] = []
    for cfg in candidates:
        preds, _, _, fb_count = _replay_predictions(observations, backend, False, cfg, cal_sec)
        replayed.append((cfg, preds, fb_count))

    pooled_scorer = Scorer()
    fold_summaries: list[dict] = []

    for held_out in folds:
        best_score = (-1.0, -1.0)
        best_entry = replayed[0]

        for cfg, preds, fb_count in replayed:
            train_cases = [
                Case(LABEL_TO_STATE[obs.truth], pred, obs.face_px, obs.row, obs.detected)
                for grp, (obs, pred) in zip(scorable_groups, preds)
                if grp != held_out
            ]
            ov = Scorer._classification(train_cases)
            key = (ov.get("macro_f1_all") or -1.0, ov.get("mcc") or -1.0)
            if key > best_score:
                best_score = key
                best_entry = (cfg, preds, fb_count)

        win_cfg, win_preds, _ = best_entry
        val_scorer = Scorer()
        for grp, (obs, pred) in zip(scorable_groups, win_preds):
            if grp != held_out:
                continue
            val_scorer.add(LABEL_TO_STATE[obs.truth], pred, obs.face_px, obs.row, obs.detected)
            pooled_scorer.add(LABEL_TO_STATE[obs.truth], pred, obs.face_px, obs.row, obs.detected)

        val_ov = val_scorer.report()["overall"]
        fold_summaries.append({
            "held_out": held_out,
            "n": val_ov["n_total"],
            "selected": {k: getattr(win_cfg, k) for k in TIER1_LOSO_GRID},
            "train_macro_f1_all": round(best_score[0], 4),
            "val_macro_f1_all": val_ov.get("macro_f1_all"),
            "val_accuracy_all": val_ov.get("accuracy_all"),
        })

    rep = pooled_scorer.report()
    rep["gaze_applied_faces"] = 0
    rep["fallback_used_count"] = replayed[0][2]
    rep["loso_folds"] = fold_summaries
    rep["candidates_tested"] = len(candidates)
    return rep


def _fmt_pct(val: Optional[float]) -> str:
    return "  n/a" if val is None else f"{val:.3f}"


def _print_scoreboard(variants: list[dict], latency: dict, signs: dict) -> None:
    print("\n=== SIGN-CONVENTION CHECK (with current config signs) ===")
    for name in ("mediapipe", "sixdrepnet", "gaze_signed"):
        s = signs[name]
        print(
            f"  {name:<12} pitch(board -> desk): {s['pitch_on_board']} -> {s['pitch_desk_work']} "
            f"[{'PASS' if s['pitch_ok'] else 'FAIL'}] | "
            f"|yaw|(board -> off): {s['abs_yaw_on_board']} -> {s['abs_yaw_off_board']} "
            f"[{'PASS' if s['yaw_ok'] else 'FAIL'}]"
        )
    for k in ("corr_mp_vs_gaze", "corr_sd_vs_gaze", "corr_mp_vs_sd"):
        c = signs[k]
        print(f"  {k:<16} n={c['n']:<4} yaw_r={c['yaw_r']}  pitch_r={c['pitch_r']}")

    print("\n=== LATENCY SUMMARY (CPU) ===")
    print(
        f"  Frames={latency['frames_processed']}  Faces={latency['faces_detected']}  "
        f"CascadeFallbacks={latency['fallback_faces_total']}  "
        f"RTMPoseFallbacks={latency.get('rtmpose_fallback_faces_total', 0)} | "
        f"YuNet={latency['yunet_ms_frame']:.1f}ms | "
        f"MediaPipe={latency['mp_ms_frame']:.1f}ms ({latency['mp_ms_face']:.1f}/face) | "
        f"6DRepNetCascade={latency['cascade_ms_frame']:.1f}ms | "
        f"RTMPoseCascade={latency.get('rtmpose_cascade_ms_frame', 0.0):.1f}ms ({latency.get('rtmpose_ms_face', 0.0):.1f}/face) | "
        f"6DRepNet={latency['sd_ms_frame']:.1f}ms ({latency['sd_ms_face']:.1f}/face)"
    )

    print("\n=== PER-LABEL BENCHMARK SCOREBOARD ===")
    header = (
        f"{'Variant':<46} | {'AccAll':>6} {'MacF1':>6} {'MCC':>6} | "
        f"{'on_task P/R/F1':>17} | {'desk_work P/R/F1':>17} | {'off_task P/R/F1':>17} | {'ms/fr':>6}"
    )
    print(header)
    print("-" * len(header))
    for v in variants:
        ov = v["report"]["overall"]
        pl = ov["per_label"]

        def trio(lbl: str) -> str:
            d = pl[lbl]
            return f"{_fmt_pct(d['precision'])}/{_fmt_pct(d['recall_all'])}/{_fmt_pct(d['f1_all'])}"

        print(
            f"{v['name']:<46} | "
            f"{_fmt_pct(ov['accuracy_all']):>6} {_fmt_pct(ov['macro_f1_all']):>6} {_fmt_pct(ov['mcc']):>6} | "
            f"{trio('on_task'):>17} | {trio('desk_work'):>17} | {trio('off_task'):>17} | "
            f"{v['est_ms_frame']:>6.1f}"
        )

    for v in variants:
        folds = v["report"].get("loso_folds")
        if folds:
            print(f"\n--- LOSO Folds ({v['name']}, {v['report']['candidates_tested']} configs/fold) ---")
            for f in folds:
                sel = f["selected"]
                print(
                    f"  held_out={f['held_out']:<8} n={f['n']:<4} "
                    f"val_MacF1={_fmt_pct(f['val_macro_f1_all'])} "
                    f"selected=(yaw={sel['yaw_enter_deg']}/{sel['yaw_exit_deg']}, "
                    f"pitch={sel['desk_work_pitch_deg']}, dw_yaw={sel['desk_work_max_yaw_deg']}, "
                    f"up={sel['up_pitch_off_task_deg']})"
                )

    best_fixed = max(
        [v for v in variants if not v["report"].get("loso_folds")],
        key=lambda x: x["report"]["overall"].get("macro_f1_all") or -1.0,
    )
    best_loso = max(
        [v for v in variants if v["report"].get("loso_folds")],
        key=lambda x: x["report"]["overall"].get("macro_f1_all") or -1.0,
        default=None,
    )
    to_show = [variants[0]]
    if best_fixed["name"] != variants[0]["name"]:
        to_show.append(best_fixed)
    if best_loso is not None:
        to_show.append(best_loso)

    print("\n=== CONFUSION MATRICES (rows=truth, cols=predicted; R uses ALL true cases) ===")
    cols = ["on_task", "desk_work", "off_task", "unknown", "undetected"]
    for v in to_show:
        cf = v["report"]["overall"]["confusion_full"]
        pl = v["report"]["overall"]["per_label"]
        drops = {k: f"{pl[k]['dropout_rate']*100:.1f}%" for k in CORE_LABELS}
        print(
            f"\n[{v['name']}]  fallback_used={v['report'].get('fallback_used_count', 0)}  "
            f"dropout={drops}"
        )
        print(f"  {'truth':<10} " + " ".join(f"{c:>10}" for c in cols))
        for t in CORE_LABELS:
            print(f"  {t:<10} " + " ".join(f"{cf[t][c]:>10}" for c in cols))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", help="path to video file")
    parser.add_argument("--timeline", help="segment timeline JSON (e.g. eval/out/demo/timeline.json)")
    parser.add_argument("--annotations", help="per-student CSV annotations")
    parser.add_argument("--fps", type=float, default=2.0, help="analysis FPS (default: 2.0)")
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="skip 6DRepNet360 and eye-gaze extraction (fast MediaPipe + RTMPose benchmark)",
    )
    parser.add_argument(
        "--face-detector",
        choices=("scrfd", "yunet"),
        default=None,
        help="override FACE_DETECTOR_BACKEND (default: settings.FACE_DETECTOR_BACKEND)",
    )
    parser.add_argument("--out", help="optional JSON output path")
    args = parser.parse_args()

    observations, latency, cal_sec = extract_observations(
        args.video,
        args.fps,
        annotations_path=args.annotations,
        timeline_path=args.timeline,
        skip_slow=args.skip_slow,
        face_detector=args.face_detector,
    )
    signs = sign_diagnostics(observations)

    base_cfg = AttentionConfig.from_settings(settings)
    base_cfg = replace(
        base_cfg,
        ema_alpha=_ema_alpha_for_fps(args.fps),
        calibration_seconds=cal_sec,
        classifier_path="",
    )
    prev_tuned_cfg = replace(base_cfg, desk_work_pitch_deg=12.0, yaw_enter_deg=25.0, yaw_exit_deg=28.0)
    tier1_cfg = replace(
        base_cfg,
        yaw_enter_deg=15.0,
        yaw_exit_deg=20.0,
        desk_work_pitch_deg=12.0,
        desk_work_max_yaw_deg=12.0,
        up_pitch_off_task_deg=15.0,
    )

    mp_ms = latency["yunet_ms_frame"] + latency["mp_ms_frame"]
    sd_ms = latency["yunet_ms_frame"] + latency["sd_ms_frame"]
    cas_ms = latency["cascade_ms_frame"]
    rtm_cas_ms = latency["rtmpose_cascade_ms_frame"]
    has_sd = any(o.sd_pose is not None for o in observations)
    has_rtm = latency["rtmpose_fallback_faces_total"] > 0 or any(o.rtm_pose is not None for o in observations)

    specs = [
        ("mediapipe (baseline: yaw 25/32, p18)",              "mediapipe",       base_cfg,       mp_ms),
        ("mediapipe (prev tuned: yaw 25/28, p12)",            "mediapipe",       prev_tuned_cfg, mp_ms),
        ("mediapipe + Tier1 (15/20, p12, dw<=12, up15)",      "mediapipe",       tier1_cfg,      mp_ms),
    ]
    if has_sd:
        specs.extend([
            ("cascade (6DRepNet) + Tier1 (15/20, p12, dw<=12)", "cascade",    tier1_cfg, cas_ms),
            ("sixdrepnet360 + Tier1 (15/20, p12, dw<=12)",      "sixdrepnet", tier1_cfg, sd_ms),
        ])
    if has_rtm:
        specs.append(
            ("rtmpose_cascade + Tier1 (15/20, p12, dw<=12, up15)", "rtmpose_cascade", tier1_cfg, rtm_cas_ms)
        )

    variants = []
    for name, backend, cfg, ms in specs:
        rep = evaluate_variant(observations, backend, False, cfg, cal_sec)
        variants.append({
            "name": name,
            "backend": backend,
            "use_gaze": False,
            "est_ms_frame": round(ms, 2),
            "report": rep,
        })

    loso_targets = [
        ("mediapipe + Tier1 (LOSO 5-fold CV)", "mediapipe", mp_ms),
    ]
    if has_sd:
        loso_targets.append(("cascade (6DRepNet) + Tier1 (LOSO CV)", "cascade", cas_ms))
    if has_rtm:
        loso_targets.append(("rtmpose_cascade + Tier1 (LOSO 5-fold CV)", "rtmpose_cascade", rtm_cas_ms))
    for name, backend, ms in loso_targets:
        rep = loso_cv_tier1(observations, backend, base_cfg, cal_sec)
        variants.append({
            "name": name,
            "backend": backend,
            "use_gaze": False,
            "est_ms_frame": round(ms, 2),
            "report": rep,
        })

    _print_scoreboard(variants, latency, signs)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        payload = {
            "video": args.video,
            "fps": args.fps,
            "calibration_seconds": cal_sec,
            "signs": signs,
            "latency": latency,
            "variants": variants,
        }
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\n[benchmark] saved full report -> {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
