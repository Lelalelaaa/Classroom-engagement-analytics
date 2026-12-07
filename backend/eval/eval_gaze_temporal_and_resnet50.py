#!/usr/bin/env python3
"""
RTX 4050 GPU benchmark + 5-fold LOSO CV for:
  1) ResNet50 Gaze (95.4 MB) vs MobileOne-S0 Gaze (5.0 MB)
  2) Continuous 2-fps temporal EMA gaze + 3s rolling `gaze_pitch_std_3s`
     vs single-frame (annotated-only) gaze across all 767 post-cal human labels.

Reuses `eval/out/full3_scrfd_cache.pkl` for head-pose observations and extracts
2-fps MobileOne-S0 + ResNet50 gaze across IMG_6585/6586/6587.MOV on GPU (~2 min).
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import json
import os
import pickle
import statistics
import sys
import time
from typing import Optional

# Allow ONNX Runtime CUDA provider to find CUDA 12 / cuDNN 9 DLLs from knee torch\lib if present.
_TORCH_LIB = r"D:\miniconda3\envs\knee\Lib\site-packages\torch\lib"
if sys.platform == "win32" and os.path.isdir(_TORCH_LIB):
    os.add_dll_directory(_TORCH_LIB)
    os.environ["PATH"] = _TORCH_LIB + os.pathsep + os.environ.get("PATH", "")

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import eval.train_tier2 as tt2                                              # noqa: E402

RawObs = tt2.RawObs

from app.config import settings                                             # noqa: E402
from app.pipeline.attention_classifier import (                             # noqa: E402
    TIER2_COMPACT_FEATURE_NAMES,
    TIER2_COMPACT7_GAZE_FEATURE_NAMES,
)
from app.pipeline.engagement_engine import (                                # noqa: E402
    AttentionConfig,
    AttentionEngine,
    StudentAttention,
)
from app.pipeline.gaze_onnx import GazeEstimatorONNX                        # noqa: E402
from app.pipeline.head_pose import HeadPose                                 # noqa: E402
from app.pipeline.scrfd_detector import create_face_detector                # noqa: E402
from eval.annotations import LABEL_TO_STATE, load_annotations               # noqa: E402

CLIP_SOURCES = [
    ("clip0_IMG_6585", r"D:\Intern\IMG_6585.MOV", r"annotations\IMG_6585.csv", True),
    ("clip1_IMG_6586", r"D:\Intern\IMG_6586.MOV", r"annotations\IMG_6586.csv", False),
    ("clip2_IMG_6587", r"D:\Intern\IMG_6587.MOV", r"annotations\IMG_6587.csv", False),
]
CAL_FRAMES_CLIP0 = {0, 30, 60, 90, 120}


def extract_2fps_gaze_cache(by_clip: dict, target_fps: float, cache_path: str) -> dict:
    detector = create_face_detector(settings, backend_override="scrfd")
    gaze_m1 = GazeEstimatorONNX(
        backbone="mobileone_s0",
        margin=settings.GAZE_CROP_MARGIN,
        intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
    )
    gaze_r50 = GazeEstimatorONNX(
        backbone="resnet50",
        margin=settings.GAZE_CROP_MARGIN,
        intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
    )

    m1_prov = gaze_m1._session.get_providers()[0]
    r50_prov = gaze_r50._session.get_providers()[0]
    det_prov = detector._session.get_providers()[0] if hasattr(detector, "_session") else "unknown"
    print(f"[eval_gaze_2fps] providers: scrfd={det_prov}, mobileone_s0={m1_prov}, resnet50={r50_prov}", flush=True)

    # Collect target frame indices per clip directly from cached 2-fps observations
    # plus clip0 calibration frames (0, 30, 60, 90, 120) so both 1fr and 2fps have identical frame sets.
    gaze_by_key: dict[tuple[str, int, int], tuple[Optional[tuple[float, float]], Optional[tuple[float, float]]]] = {}
    t_all = time.perf_counter()
    det_ms: list[float] = []
    m1_ms: list[float] = []
    r50_ms: list[float] = []

    for clip_id, video_path, csv_path, has_cal in CLIP_SOURCES:
        obs_list, _ = by_clip[clip_id]
        obs_by_frame: dict[int, list[RawObs]] = {}
        for o in obs_list:
            if o.detected and o.track_id is not None:
                obs_by_frame.setdefault(o.frame_idx, []).append(o)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {video_path}")
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(video_fps / target_fps)))
        ann_frames = set(load_annotations(csv_path).keys())
        needed = set(obs_by_frame.keys()) | ann_frames
        if has_cal:
            needed |= CAL_FRAMES_CLIP0
        max_frame = max(needed)

        print(f"[eval_gaze_2fps] {clip_id}: extracting {len(needed)} frames (step={step})...", flush=True)
        frame_idx = 0
        done = 0
        while frame_idx <= max_frame:
            if not cap.grab():
                break
            if frame_idx not in needed:
                frame_idx += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                frame_idx += 1
                continue

            h_fr, w_fr = frame.shape[:2]
            t0 = time.perf_counter()
            dets = detector.detect(frame)
            det_ms.append((time.perf_counter() - t0) * 1000.0)

            frame_obs = obs_by_frame.get(frame_idx, [])
            if frame_obs and dets:
                # Optimal greedy 1-to-1 assignment by horizontal x_center proximity
                pairs = []
                for di, d in enumerate(dets):
                    d_xc = (d.x + d.w / 2.0) / max(1, w_fr)
                    for oi, o in enumerate(frame_obs):
                        pairs.append((abs(d_xc - o.x_center), di, oi))
                pairs.sort()
                used_d, used_o = set(), set()
                for dist, di, oi in pairs:
                    if di in used_d or oi in used_o or dist > 0.08:
                        continue
                    used_d.add(di)
                    used_o.add(oi)
                    d = dets[di]
                    tid = frame_obs[oi].track_id

                    tm0 = time.perf_counter()
                    gm = gaze_m1.estimate(frame, d)
                    m1_ms.append((time.perf_counter() - tm0) * 1000.0)

                    tr0 = time.perf_counter()
                    gr = gaze_r50.estimate(frame, d)
                    r50_ms.append((time.perf_counter() - tr0) * 1000.0)

                    gaze_by_key[(clip_id, frame_idx, tid)] = (
                        None if gm is None else (float(gm.yaw), float(gm.pitch)),
                        None if gr is None else (float(gr.yaw), float(gr.pitch)),
                    )
            done += 1
            if done % 150 == 0:
                print(
                    f"[eval_gaze_2fps] {clip_id}: {done}/{len(needed)} frames "
                    f"(m1={statistics.mean(m1_ms):.2f}ms, r50={statistics.mean(r50_ms):.2f}ms)",
                    flush=True,
                )
            frame_idx += 1
        cap.release()

    payload = {
        "gaze_by_key": gaze_by_key,
        "providers": {"scrfd": det_prov, "mobileone_s0": m1_prov, "resnet50": r50_prov},
        "latency_ms": {
            "scrfd_frame": round(statistics.mean(det_ms), 2) if det_ms else 0.0,
            "mobileone_s0_face": round(statistics.mean(m1_ms), 2) if m1_ms else 0.0,
            "resnet50_face": round(statistics.mean(r50_ms), 2) if r50_ms else 0.0,
        },
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"[eval_gaze_2fps] saved {len(gaze_by_key)} records in {payload['elapsed_s']}s "
        f"({payload['latency_ms']}) -> {cache_path}",
        flush=True,
    )
    return payload


def build_gaze_feature_rows(
    by_clip: dict,
    gaze_by_key: dict,
    base_cfg: AttentionConfig,
    backbone_idx: int,          # 0=mobileone_s0, 1=resnet50
    continuous_2fps: bool,      # True=feed gaze every 2fps step, False=feed at cal+annotated frames only
    annotated_frames_by_clip: dict[str, set[int]],
) -> list[tt2.FeatureRow]:
    rows: list[tt2.FeatureRow] = []
    # (seat_x, HeadPose, nose_x, nose_y, gaze_pitch_ref)
    shared_seat_refs: list[tuple[float, HeadPose, Optional[float], Optional[float], Optional[float]]] = []

    for clip_idx, (clip_id, (obs_list, cal_sec)) in enumerate(by_clip.items()):
        group_map = tt2._assign_clip_groups(obs_list, shared_students=True)
        cfg = replace(base_cfg, calibration_seconds=cal_sec)
        engine = AttentionEngine(cfg)
        first_t = obs_list[0].t if obs_list else 0.0
        cal_track_xs: dict[int, list[float]] = {}
        gaze_windows: dict[int, deque[tuple[float, float]]] = {}
        ann_set = annotated_frames_by_clip[clip_id]

        if clip_idx == 0:
            engine.start_calibration(first_t)
            cal_end: Optional[float] = first_t + cal_sec
        else:
            cal_end = None

        for idx, obs in enumerate(obs_list):
            if not obs.detected or obs.track_id is None:
                if cal_end is None and obs.truth in LABEL_TO_STATE:
                    rows.append(tt2.FeatureRow(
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
                if clip_idx == 0:
                    for tid, st in engine.students.items():
                        if st.is_calibrated and st.reference is not None and cal_track_xs.get(tid):
                            shared_seat_refs.append((
                                statistics.median(cal_track_xs[tid]),
                                st.reference,
                                st.ref_nose_x,
                                st.ref_nose_y,
                                st.ref_gaze_pitch,
                            ))

            if cal_end is None and shared_seat_refs:
                existing = engine.students.get(obs.track_id)
                if existing is None or not existing.is_calibrated:
                    _, ref_pose, ref_nx, ref_ny, ref_gp = min(
                        shared_seat_refs, key=lambda sr: abs(obs.x_center - sr[0])
                    )
                    st = engine.students.setdefault(
                        obs.track_id, StudentAttention(track_id=obs.track_id)
                    )
                    st.reference = ref_pose
                    st.ref_nose_x = ref_nx
                    st.ref_nose_y = ref_ny
                    st.ref_gaze_pitch = ref_gp

            raw_pose = obs.mp_pose if obs.mp_pose is not None else obs.rtm_pose
            pose = None if raw_pose is None else HeadPose(*raw_pose)

            gaze_pair = gaze_by_key.get((clip_id, obs.frame_idx, obs.track_id))
            raw_gaze = None if gaze_pair is None else gaze_pair[backbone_idx]
            use_gaze = raw_gaze if (continuous_2fps or cal_end is not None or obs.frame_idx in ann_set) else None

            st_att, feats = engine.extract_features(
                track_id=obs.track_id,
                now=obs.t,
                head_pose=pose,
                gaze=use_gaze,
                face_px=obs.face_px,
                yunet_geom=obs.yunet_geom,
            )

            # Rolling 3s gaze_pitch_std_3s when calibrated
            if cal_end is None and feats is not None:
                gp_win = gaze_windows.setdefault(obs.track_id, deque())
                cutoff = obs.t - 3.0
                while gp_win and gp_win[0][0] < cutoff:
                    gp_win.popleft()
                if use_gaze is not None:
                    gp_win.append((obs.t, float(feats["gaze_dev_pitch"])))
                gvals = [v for _, v in gp_win]
                feats["gaze_pitch_std_3s"] = statistics.pstdev(gvals) if len(gvals) >= 2 else 0.0

            if cal_end is not None:
                cal_track_xs.setdefault(obs.track_id, []).append(obs.x_center)
                continue

            if obs.truth in LABEL_TO_STATE:
                rows.append(tt2.FeatureRow(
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


def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier2-cache", default="eval/out/full3_scrfd_cache.pkl")
    parser.add_argument("--gaze-cache", default="eval/out/full3_gaze_2fps_cache.pkl")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--out-report", default="eval/out/gaze_temporal_resnet50_report.json")
    args = parser.parse_args()

    with open(args.tier2_cache, "rb") as fh:
        by_clip, _ = pickle.load(fh)

    if args.recompute or not os.path.exists(args.gaze_cache):
        gp = extract_2fps_gaze_cache(by_clip, 2.0, args.gaze_cache)
    else:
        with open(args.gaze_cache, "rb") as fh:
            gp = pickle.load(fh)

    ann_by_clip = {
        cid: set(load_annotations(csv_p).keys())
        for cid, _, csv_p, _ in CLIP_SOURCES
    }
    ema_alpha = tt2._ema_alpha_for_fps(2.0)

    # Important: use a dummy Compact-7 classifier so AttentionEngine._uses_separate_gaze_feature() is True
    # and gaze does not bleed into ema_yaw / ema_pitch.
    from app.pipeline.attention_classifier import TabularAttentionClassifier
    dummy_c7 = TabularAttentionClassifier(
        model_type="logreg",
        classes=["on_task", "desk_work", "off_task"],
        feature_names=list(TIER2_COMPACT7_GAZE_FEATURE_NAMES),
        mean=np.zeros(7),
        std=np.ones(7),
        weights={"W": np.zeros((7, 3)), "b": np.zeros(3)},
    )
    cfg = replace(
        AttentionConfig.from_settings(settings),
        ema_alpha=ema_alpha,
        min_face_px_for_gaze=40,
        classifier_path="",
    )

    def make_rows(b_idx: int, cont: bool):
        # Monkey-attach dummy Compact-7 classifier inside build by passing cfg and patching classifier
        # Instead, pass rows with pure head pose cleanly via dummy classifier check:
        rows = []
        shared_seat_refs = []
        for clip_idx, (clip_id, (obs_list, cal_sec)) in enumerate(by_clip.items()):
            group_map = tt2._assign_clip_groups(obs_list, shared_students=True)
            clip_cfg = replace(cfg, calibration_seconds=cal_sec)
            engine = AttentionEngine(clip_cfg, classifier=dummy_c7)
            first_t = obs_list[0].t if obs_list else 0.0
            cal_track_xs: dict[int, list[float]] = {}
            gaze_windows: dict[int, deque[tuple[float, float]]] = {}
            ann_set = ann_by_clip[clip_id]
            if clip_idx == 0:
                engine.start_calibration(first_t)
                cal_end = first_t + cal_sec
            else:
                cal_end = None
            for idx, obs in enumerate(obs_list):
                if not obs.detected or obs.track_id is None:
                    if cal_end is None and obs.truth in LABEL_TO_STATE:
                        rows.append(tt2.FeatureRow(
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
                    if clip_idx == 0:
                        for tid, st in engine.students.items():
                            if st.is_calibrated and st.reference is not None and cal_track_xs.get(tid):
                                shared_seat_refs.append((
                                    statistics.median(cal_track_xs[tid]),
                                    st.reference,
                                    st.ref_nose_x,
                                    st.ref_nose_y,
                                    st.ref_gaze_pitch,
                                ))
                if cal_end is None and shared_seat_refs:
                    existing = engine.students.get(obs.track_id)
                    if existing is None or not existing.is_calibrated:
                        _, ref_pose, ref_nx, ref_ny, ref_gp = min(
                            shared_seat_refs, key=lambda sr: abs(obs.x_center - sr[0])
                        )
                        st = engine.students.setdefault(
                            obs.track_id, StudentAttention(track_id=obs.track_id)
                        )
                        st.reference = ref_pose
                        st.ref_nose_x = ref_nx
                        st.ref_nose_y = ref_ny
                        st.ref_gaze_pitch = ref_gp
                raw_pose = obs.mp_pose if obs.mp_pose is not None else obs.rtm_pose
                pose = None if raw_pose is None else HeadPose(*raw_pose)
                gaze_pair = gp["gaze_by_key"].get((clip_id, obs.frame_idx, obs.track_id))
                raw_gaze = None if gaze_pair is None else gaze_pair[b_idx]
                use_gaze = raw_gaze if (cont or cal_end is not None or obs.frame_idx in ann_set) else None
                _, feats = engine.extract_features(
                    track_id=obs.track_id,
                    now=obs.t,
                    head_pose=pose,
                    gaze=use_gaze,
                    face_px=obs.face_px,
                    yunet_geom=obs.yunet_geom,
                )
                if cal_end is None and feats is not None:
                    gp_win = gaze_windows.setdefault(obs.track_id, deque())
                    cutoff = obs.t - 3.0
                    while gp_win and gp_win[0][0] < cutoff:
                        gp_win.popleft()
                    if use_gaze is not None:
                        gp_win.append((obs.t, float(feats["gaze_dev_pitch"])))
                    gvals = [v for _, v in gp_win]
                    feats["gaze_pitch_std_3s"] = statistics.pstdev(gvals) if len(gvals) >= 2 else 0.0
                if cal_end is not None:
                    cal_track_xs.setdefault(obs.track_id, []).append(obs.x_center)
                    continue
                if obs.truth in LABEL_TO_STATE:
                    rows.append(tt2.FeatureRow(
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

    m1_1fr = make_rows(0, False)
    m1_2fps = make_rows(0, True)
    r50_1fr = make_rows(1, False)
    r50_2fps = make_rows(1, True)

    feats_c7 = TIER2_COMPACT7_GAZE_FEATURE_NAMES
    feats_c8 = TIER2_COMPACT7_GAZE_FEATURE_NAMES + ("gaze_pitch_std_3s",)

    specs = [
        ("Compact-6 (No Gaze Baseline)", m1_2fps, TIER2_COMPACT_FEATURE_NAMES),
        ("Compact-7 (1fr MobileOne-S0)", m1_1fr, feats_c7),
        ("Compact-7 (2fps EMA MobileOne-S0)", m1_2fps, feats_c7),
        ("Compact-8 (2fps M1 + gaze_std3s)", m1_2fps, feats_c8),
        ("Compact-7 (1fr ResNet50)", r50_1fr, feats_c7),
        ("Compact-7 (2fps EMA ResNet50)", r50_2fps, feats_c7),
        ("Compact-8 (2fps R50 + gaze_std3s)", r50_2fps, feats_c8),
    ]

    results = []
    for name, rows, fnames in specs:
        rep, med_l2 = tt2.run_loso_cv(rows, "logreg", feature_names=fnames, prob_ema_alpha=ema_alpha)
        results.append({
            "name": name,
            "features": list(fnames),
            "median_l2": med_l2,
            "report": rep,
        })

    print("\n=== GPU GAZE BACKBONE & 2-FPS TEMPORAL GAZE 5-FOLD LOSO CV (767 HUMAN LABELS) ===")
    print(f"GPU Providers: {gp['providers']} | Latency (ms): {gp['latency_ms']}")
    hdr = f"{'Variant':<34} | {'AccAll':>6} {'MacF1':>6} {'MCC':>6} | {'on_task':>7} {'desk_wrk':>8} {'off_task':>8} | {'s1':>5} {'s2':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        ov = r["report"]["overall"]
        pl = ov["per_label"]
        fmap = {f["held_out"]: f["val_macro_f1_all"] for f in r["report"]["loso_folds"]}
        print(
            f"{r['name']:<34} | "
            f"{_fmt(ov['accuracy_all']):>6} {_fmt(ov['macro_f1_all']):>6} {_fmt(ov['mcc']):>6} | "
            f"{_fmt(pl['on_task']['f1_all']):>7} {_fmt(pl['desk_work']['f1_all']):>8} {_fmt(pl['off_task']['f1_all']):>8} | "
            f"{_fmt(fmap.get('s1')):>5} {_fmt(fmap.get('s2')):>5}"
        )

    best = max(results, key=lambda x: x["report"]["overall"].get("macro_f1_all") or -1.0)
    print(f"\nBest Gaze Variant: {best['name']} (MacF1={best['report']['overall']['macro_f1_all']:.3f})")
    os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "providers": gp["providers"],
                "latency_ms": gp["latency_ms"],
                "variants": results,
            },
            fh,
            indent=2,
        )
    print(f"Saved -> {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
