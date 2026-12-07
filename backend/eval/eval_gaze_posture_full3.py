#!/usr/bin/env python3
"""
Fast cached 5-fold LOSO CV benchmark of MobileOne-S0 eye gaze + RTMPose-M
upper-body posture across ALL 767 post-calibration human-annotated rows
(IMG_6585.MOV + IMG_6586.MOV + IMG_6587.MOV).

Reuses eval/out/full3_scrfd_cache.pkl for Compact-6 head-pose features and only
runs SCRFD + MobileOne-S0 Gaze + RTMPose-M on the ~162 needed calibration and
human-annotated frames (~75-120s CPU, then cached to eval/out/full3_gaze_posture_cache.pkl).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
import math
import os
import pickle
import statistics
import sys
import time
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import eval.train_tier2 as tt2                                              # noqa: E402

RawObs = tt2.RawObs  # required when unpickling cache saved from train_tier2 __main__

from app.config import settings                                             # noqa: E402
from app.pipeline.attention_classifier import (                             # noqa: E402
    TIER2_COMPACT_FEATURE_NAMES,
    TIER2_COMPACT7_GAZE_FEATURE_NAMES,
)
from app.pipeline.engagement_engine import AttentionConfig, AttentionEngine    # noqa: E402
from app.pipeline.gaze_onnx import GazeEstimatorONNX                        # noqa: E402
from app.pipeline.rtmpose_onnx import (                                     # noqa: E402
    KP_LEFT_SHOULDER,
    KP_LEFT_WRIST,
    KP_NOSE,
    KP_RIGHT_SHOULDER,
    KP_RIGHT_WRIST,
    RTMPoseONNX,
    detect_body_events,
)
from app.pipeline.scrfd_detector import create_face_detector                # noqa: E402
from eval.annotations import LABEL_TO_STATE, load_annotations               # noqa: E402
from eval.metrics import Case, Scorer, iou                                  # noqa: E402

MATCH_IOU = 0.25
CLIP_SPECS = [
    ("clip0_IMG_6585", r"D:\Intern\IMG_6585.MOV", r"annotations\IMG_6585.csv", True),
    ("clip1_IMG_6586", r"D:\Intern\IMG_6586.MOV", r"annotations\IMG_6586.csv", False),
    ("clip2_IMG_6587", r"D:\Intern\IMG_6587.MOV", r"annotations\IMG_6587.csv", False),
]
CAL_FRAMES_CLIP0 = {0, 30, 60, 90, 120}


def _match_student_id(det, truths, claimed: set[int], seat_xs: dict[str, float]) -> Optional[str]:
    if truths:
        best_i, best_iou = None, MATCH_IOU
        for i, ann in enumerate(truths):
            if i in claimed:
                continue
            score = iou((det.x, det.y, det.w, det.h), (ann.x, ann.y, ann.w, ann.h))
            if score >= best_iou:
                best_i, best_iou = i, score
        if best_i is not None:
            claimed.add(best_i)
            return truths[best_i].student_id
    return None


def _seat_from_x(x_center: float, seat_xs: dict[str, float], claimed_sids: set[str]) -> Optional[str]:
    avail = [(sid, sx) for sid, sx in seat_xs.items() if sid not in claimed_sids]
    if not avail:
        return None
    sid, _ = min(avail, key=lambda kv: abs(x_center - kv[1]))
    return sid


def _extract_posture_metrics(pose) -> dict:
    if pose is None:
        return {}
    xy, sc = pose.xy, pose.scores
    ev = detect_body_events(pose)
    if float(sc[KP_LEFT_SHOULDER]) < 0.25 or float(sc[KP_RIGHT_SHOULDER]) < 0.25:
        return {
            "shoulder_w": None,
            "head_drop": None,
            "shoulder_tilt_abs": None,
            "wrist_rel": None,
            "hand_raising": ev.hand_raising,
            "head_on_desk": ev.head_on_desk,
        }
    sh_mid = 0.5 * (xy[KP_LEFT_SHOULDER] + xy[KP_RIGHT_SHOULDER])
    sh_w = max(1.0, float(np.linalg.norm(xy[KP_RIGHT_SHOULDER] - xy[KP_LEFT_SHOULDER])))
    sh_tilt = abs(float(xy[KP_LEFT_SHOULDER, 1] - xy[KP_RIGHT_SHOULDER, 1])) / sh_w
    head_drop = (
        float((xy[KP_NOSE, 1] - sh_mid[1]) / sh_w)
        if float(sc[KP_NOSE]) >= 0.25
        else None
    )
    wrists = [
        float((xy[idx, 1] - sh_mid[1]) / sh_w)
        for idx in (KP_LEFT_WRIST, KP_RIGHT_WRIST)
        if float(sc[idx]) >= 0.25
    ]
    wrist_rel = min(wrists) if wrists else None  # smaller = higher hand
    return {
        "shoulder_w": sh_w,
        "head_drop": head_drop,
        "shoulder_tilt_abs": sh_tilt,
        "wrist_rel": wrist_rel,
        "hand_raising": ev.hand_raising,
        "head_on_desk": ev.head_on_desk,
    }


def extract_gaze_posture_cache(cache_path: str) -> dict:
    detector = create_face_detector(settings, backend_override="scrfd")
    gaze_est = GazeEstimatorONNX(
        backbone="mobileone_s0",
        margin=settings.GAZE_CROP_MARGIN,
        intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
    )
    rtm = RTMPoseONNX(
        settings.RTMPOSE_MODEL_PATH,
        intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
    )

    # Seat x-centers from clip 0 frame 0 CSV (1920px wide)
    clip0_anns = load_annotations(CLIP_SPECS[0][2])
    seat_xs: dict[str, float] = {
        ann.student_id: (ann.x + ann.w / 2.0) / 1920.0
        for ann in clip0_anns.get(0, [])
    }

    records: dict[tuple[str, int, str], dict] = {}
    t_start = time.perf_counter()
    gaze_ms_list: list[float] = []
    rtm_ms_list: list[float] = []

    for clip_id, video_path, csv_path, has_cal in CLIP_SPECS:
        by_frame = load_annotations(csv_path)
        needed_frames = set(by_frame.keys())
        if has_cal:
            needed_frames |= CAL_FRAMES_CLIP0
        max_frame = max(needed_frames)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {video_path}")
        w_fr = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920

        print(f"[eval_gp] scanning {os.path.basename(video_path)} ({len(needed_frames)} target frames)...", flush=True)
        frame_idx = 0
        while frame_idx <= max_frame:
            grabbed = cap.grab()
            if not grabbed:
                break
            if frame_idx not in needed_frames:
                frame_idx += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                frame_idx += 1
                continue

            detections = detector.detect(frame)
            truths = list(by_frame.get(frame_idx, []))
            claimed_csv: set[int] = set()
            claimed_sids: set[str] = set()

            for det in detections:
                sid = _match_student_id(det, truths, claimed_csv, seat_xs)
                if sid is None:
                    sid = _seat_from_x((det.x + det.w / 2.0) / w_fr, seat_xs, claimed_sids)
                if sid is None:
                    continue
                claimed_sids.add(sid)

                tg0 = time.perf_counter()
                g = gaze_est.estimate(frame, det)
                gaze_ms_list.append((time.perf_counter() - tg0) * 1000.0)

                tr0 = time.perf_counter()
                pose = rtm.predict_upper_body(frame, (det.x, det.y, det.w, det.h))
                rtm_ms_list.append((time.perf_counter() - tr0) * 1000.0)
                pm = _extract_posture_metrics(pose)

                gaze_yaw = None if g is None else float(g.yaw * settings.GAZE_YAW_SIGN)
                gaze_pitch = None if g is None else float(g.pitch * settings.GAZE_PITCH_SIGN)
                records[(clip_id, frame_idx, sid)] = {
                    "gaze_yaw": gaze_yaw,
                    "gaze_pitch": gaze_pitch,
                    "face_px": det.size_px,
                    **pm,
                }
            frame_idx += 1
        cap.release()

    payload = {
        "records": records,
        "gaze_ms_face": statistics.mean(gaze_ms_list) if gaze_ms_list else 0.0,
        "rtm_ms_face": statistics.mean(rtm_ms_list) if rtm_ms_list else 0.0,
        "elapsed_s": time.perf_counter() - t_start,
    }
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"[eval_gp] saved {len(records)} records in {payload['elapsed_s']:.1f}s "
        f"(MobileOne-S0={payload['gaze_ms_face']:.1f} ms/face, RTMPose={payload['rtm_ms_face']:.1f} ms/face) -> {cache_path}",
        flush=True,
    )
    return payload


def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:.3f}"


def _run_loso_with_overrides(
    rows: list[tt2.FeatureRow],
    feature_names: tuple[str, ...],
    prob_ema_alpha: float,
    override_map: dict[tuple[str, str, int], str],
    use_overrides: bool = False,
) -> tuple[dict, float]:
    if not use_overrides:
        return tt2.run_loso_cv(rows, "logreg", feature_names=feature_names, prob_ema_alpha=prob_ema_alpha)

    folds = sorted({r.group_id for r in rows})
    pooled = Scorer()
    chosen_l2s = []
    fold_summaries = []

    for held_out in folds:
        train_rows = [r for r in rows if r.group_id != held_out]
        val_rows = [r for r in rows if r.group_id == held_out]
        train_trainable = [r for r in train_rows if r.detected and r.features is not None]
        inner_groups = sorted({r.group_id for r in train_rows})
        best_l2 = tt2.L2_GRID[2]
        best_inner = -1.0
        for l2 in tt2.L2_GRID:
            inner_cases: list[Case] = []
            for inner_val in inner_groups:
                in_tr = [r for r in train_trainable if r.group_id != inner_val]
                in_va = [r for r in train_rows if r.group_id == inner_val]
                X_tr, y_tr = tt2._to_matrix(in_tr, feature_names)
                clf = tt2.fit_logreg(X_tr, y_tr, feature_names=feature_names, classes=tt2.DEFAULT_CLASSES, l2=l2)
                for r, pred in zip(in_va, tt2._predict_rows_with_ema(in_va, clf, prob_ema_alpha)):
                    ov = override_map.get((r.clip_id, r.group_id, round(r.t, 4)))
                    inner_cases.append(Case(r.truth_state, ov or pred, r.face_px, r.row, r.detected))
            mac = Scorer._classification(inner_cases).get("macro_f1_all") or -1.0
            if mac > best_inner:
                best_inner = mac
                best_l2 = l2
        chosen_l2s.append(best_l2)
        X_tr, y_tr = tt2._to_matrix(train_trainable, feature_names)
        fold_clf = tt2.fit_logreg(X_tr, y_tr, feature_names=feature_names, classes=tt2.DEFAULT_CLASSES, l2=best_l2)
        vs = Scorer()
        for r, pred in zip(val_rows, tt2._predict_rows_with_ema(val_rows, fold_clf, prob_ema_alpha)):
            ov = override_map.get((r.clip_id, r.group_id, round(r.t, 4)))
            final_pred = ov or pred
            vs.add(r.truth_state, final_pred, r.face_px, r.row, r.detected)
            pooled.add(r.truth_state, final_pred, r.face_px, r.row, r.detected)
        vov = vs.report()["overall"]
        fold_summaries.append({
            "held_out": held_out,
            "n": vov["n_total"],
            "l2": best_l2,
            "val_macro_f1_all": vov.get("macro_f1_all"),
            "val_accuracy_all": vov.get("accuracy_all"),
        })
    rep = pooled.report()
    rep["loso_folds"] = fold_summaries
    return rep, float(statistics.median(chosen_l2s))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier2-cache", default="eval/out/full3_scrfd_cache.pkl")
    parser.add_argument("--gp-cache", default="eval/out/full3_gaze_posture_cache.pkl")
    parser.add_argument("--recompute-gp", action="store_true")
    parser.add_argument("--out-report", default="eval/out/gaze_posture_full3_report.json")
    parser.add_argument("--export-model", default=None, help="optional output path for Compact-7 gaze model JSON")
    args = parser.parse_args()

    with open(args.tier2_cache, "rb") as fh:
        by_clip, latency = pickle.load(fh)

    if args.recompute_gp or not os.path.exists(args.gp_cache):
        gp_payload = extract_gaze_posture_cache(args.gp_cache)
    else:
        with open(args.gp_cache, "rb") as fh:
            gp_payload = pickle.load(fh)
    gp_records: dict[tuple[str, int, str], dict] = gp_payload["records"]

    # Map (clip_id, round(t, 4), student_id) -> frame_idx from RawObs
    key_to_frame: dict[tuple[str, float, str], int] = {}
    for clip_id, (obs_list, _) in by_clip.items():
        for o in obs_list:
            if o.student_id:
                key_to_frame[(clip_id, round(o.t, 4), o.student_id)] = o.frame_idx

    # Seat calibration baselines from clip0_IMG_6585 frames 0, 30, 60, 90, 120
    cal_by_sid: dict[str, list[dict]] = defaultdict(list)
    for fidx in sorted(CAL_FRAMES_CLIP0):
        for sid in ("s1", "s2", "s3", "s4", "s5"):
            rec = gp_records.get(("clip0_IMG_6585", fidx, sid))
            if rec:
                cal_by_sid[sid].append(rec)

    baselines: dict[str, dict] = {}
    for sid, recs in cal_by_sid.items():
        gy = [r["gaze_yaw"] for r in recs if r.get("gaze_yaw") is not None]
        gp = [r["gaze_pitch"] for r in recs if r.get("gaze_pitch") is not None]
        hd = [r["head_drop"] for r in recs if r.get("head_drop") is not None]
        sw = [r["shoulder_w"] for r in recs if r.get("shoulder_w") is not None]
        wr = [r["wrist_rel"] for r in recs if r.get("wrist_rel") is not None]
        baselines[sid] = {
            "gaze_yaw": statistics.median(gy) if gy else 0.0,
            "gaze_pitch": statistics.median(gp) if gp else 0.0,
            "head_drop": statistics.median(hd) if hd else -0.45,
            "shoulder_w": max(1.0, statistics.median(sw) if sw else 180.0),
            "wrist_rel": statistics.median(wr) if wr else None,
        }

    ema_alpha = tt2._ema_alpha_for_fps(2.0)
    base_cfg = replace(
        AttentionConfig.from_settings(settings),
        ema_alpha=ema_alpha,
        classifier_path="",
    )
    base_rows = tt2.build_feature_rows(
        by_clip, "rtmpose_cascade", base_cfg, shared_calibration=True
    )

    matched = 0
    event_counts: dict[str, Counter] = defaultdict(Counter)
    diag_gp: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    override_map: dict[tuple[str, str, int], str] = {}
    enriched_rows_all: list[tt2.FeatureRow] = []
    enriched_rows_blend: list[tt2.FeatureRow] = []

    for r in base_rows:
        sid = r.group_id
        fidx = key_to_frame.get((r.clip_id, round(r.t, 4), sid))
        rec = gp_records.get((r.clip_id, fidx, sid)) if fidx is not None else None
        feats = dict(r.features or {})
        feats_blend = dict(r.features or {})

        if rec is not None:
            matched += 1
            base = baselines.get(sid, {"gaze_yaw": 0.0, "gaze_pitch": 0.0, "head_drop": -0.45, "shoulder_w": 180.0})
            if rec.get("gaze_yaw") is not None and rec.get("gaze_pitch") is not None:
                g_dyaw = float(rec["gaze_yaw"] - base["gaze_yaw"])
                g_dpitch = float(rec["gaze_pitch"] - base["gaze_pitch"])
            else:
                g_dyaw = 0.0
                g_dpitch = 0.0

            head_pitch = float(feats.get("dev_pitch", 0.0))
            head_abs_yaw = float(feats.get("abs_dev_yaw", 0.0))
            feats["gaze_abs_dev_yaw"] = abs(g_dyaw)
            feats["gaze_dev_pitch"] = g_dpitch
            feats["gaze_minus_head_pitch"] = g_dpitch - head_pitch

            # Blended head+gaze version of Compact-6 instantaneous terms
            b_pitch = 0.7 * head_pitch + 0.3 * g_dpitch
            b_abs_yaw = 0.7 * head_abs_yaw + 0.3 * abs(g_dyaw)
            feats_blend["abs_dev_yaw"] = b_abs_yaw
            feats_blend["dev_pitch"] = b_pitch
            feats_blend["yaw_x_pitch"] = b_abs_yaw * max(0.0, b_pitch)

            hd_dev = (
                float(rec["head_drop"] - base["head_drop"])
                if rec.get("head_drop") is not None
                else 0.0
            )
            sw_ratio = (
                float(rec["shoulder_w"] / base["shoulder_w"])
                if rec.get("shoulder_w") is not None
                else 1.0
            )
            sh_tilt = (
                float(rec["shoulder_tilt_abs"])
                if rec.get("shoulder_tilt_abs") is not None
                else 0.0
            )
            wrist_rel = (
                float(rec["wrist_rel"])
                if rec.get("wrist_rel") is not None
                else 0.0
            )
            wrist_vis = 1.0 if rec.get("wrist_rel") is not None else 0.0

            feats["head_drop_dev"] = hd_dev
            feats["shoulder_w_ratio"] = sw_ratio
            feats["shoulder_tilt_abs"] = sh_tilt
            feats["wrist_y_rel"] = wrist_rel
            feats["wrist_visible"] = wrist_vis

            if rec.get("hand_raising"):
                event_counts[r.truth_state]["hand_raising"] += 1
                override_map[(r.clip_id, sid, round(r.t, 4))] = "on_task"
            if rec.get("head_on_desk"):
                event_counts[r.truth_state]["head_on_desk"] += 1
                override_map[(r.clip_id, sid, round(r.t, 4))] = "off_task"

            diag_gp[(r.clip_id, sid, r.truth_state)].append({
                "gaze_abs_yaw": abs(g_dyaw),
                "gaze_pitch": g_dpitch,
                "head_drop_dev": hd_dev,
                "shoulder_w_ratio": sw_ratio,
                "wrist_rel": rec.get("wrist_rel"),
            })

        enriched_rows_all.append(replace(r, features=feats))
        enriched_rows_blend.append(replace(r, features=feats_blend))

    print(f"\n[eval_gp] matched {matched}/{len(base_rows)} ({100.0 * matched / max(1, len(base_rows)):.1f}%) post-cal annotated rows")
    print(f"[eval_gp] BodyEvent triggers by truth state: { {k: dict(v) for k, v in event_counts.items()} }")

    print("\n=== DIAGNOSTIC: Clip 2 (IMG_6587) & Clip 1 (IMG_6586) Gaze & Posture Medians ===")
    for (cid, sid, lbl), items in sorted(diag_gp.items()):
        if cid == "clip0_IMG_6585" or len(items) < 5:
            continue
        wr_vals = [x["wrist_rel"] for x in items if x["wrist_rel"] is not None]
        wr_str = f"{statistics.median(wr_vals):+.3f}" if wr_vals else "   n/a"
        print(
            f"  {cid:<14} {sid} {lbl:<10} n={len(items):<2} | "
            f"g_abs_yaw={statistics.median([x['gaze_abs_yaw'] for x in items]):5.1f} "
            f"g_pitch={statistics.median([x['gaze_pitch'] for x in items]):+6.1f} | "
            f"hd_drop={statistics.median([x['head_drop_dev'] for x in items]):+.3f} "
            f"sw_rat={statistics.median([x['shoulder_w_ratio'] for x in items]):.3f} "
            f"wrist_y={wr_str}"
        )

    variants_spec = [
        ("Baseline: Compact-6+EMA", enriched_rows_all, TIER2_COMPACT_FEATURE_NAMES, False),
        ("+ Gaze (yaw, pitch)", enriched_rows_all, TIER2_COMPACT_FEATURE_NAMES + ("gaze_abs_dev_yaw", "gaze_dev_pitch"), False),
        ("+ Gaze (pitch diff only)", enriched_rows_all, TIER2_COMPACT7_GAZE_FEATURE_NAMES, False),
        ("+ Gaze Blended (0.3g+0.7h)", enriched_rows_blend, TIER2_COMPACT_FEATURE_NAMES, False),
        ("+ Posture (drop, sh_w, tilt)", enriched_rows_all, TIER2_COMPACT_FEATURE_NAMES + ("head_drop_dev", "shoulder_w_ratio", "shoulder_tilt_abs"), False),
        ("+ Posture + Wrists", enriched_rows_all, TIER2_COMPACT_FEATURE_NAMES + ("head_drop_dev", "shoulder_w_ratio", "shoulder_tilt_abs", "wrist_y_rel", "wrist_visible"), False),
        ("+ BodyEvent Overrides", enriched_rows_all, TIER2_COMPACT_FEATURE_NAMES, True),
        ("+ Gaze + Posture Combined", enriched_rows_all, TIER2_COMPACT_FEATURE_NAMES + ("gaze_abs_dev_yaw", "gaze_dev_pitch", "head_drop_dev", "shoulder_w_ratio", "shoulder_tilt_abs"), False),
    ]

    results = []
    for vname, vrows, vfeats, use_ov in variants_spec:
        rep, med_l2 = _run_loso_with_overrides(
            vrows, vfeats, ema_alpha, override_map, use_overrides=use_ov
        )
        results.append({
            "name": vname,
            "features": list(vfeats),
            "median_l2": med_l2,
            "report": rep,
        })

    print("\n=== GAZE & BODY POSTURE 5-FOLD LOSO CV (767 HUMAN LABELS, SCRFD + RTMPose) ===")
    hdr = f"{'Variant':<32} | {'AccAll':>6} {'MacF1':>6} {'MCC':>6} | {'on_task F1':>10} {'desk_work F1':>12} {'off_task F1':>11} | {'s1 F1':>5} {'s2 F1':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        ov = r["report"]["overall"]
        pl = ov["per_label"]
        fmap = {f["held_out"]: f["val_macro_f1_all"] for f in r["report"]["loso_folds"]}
        print(
            f"{r['name']:<32} | "
            f"{_fmt(ov['accuracy_all']):>6} {_fmt(ov['macro_f1_all']):>6} {_fmt(ov['mcc']):>6} | "
            f"{_fmt(pl['on_task']['f1_all']):>10} {_fmt(pl['desk_work']['f1_all']):>12} {_fmt(pl['off_task']['f1_all']):>11} | "
            f"{_fmt(fmap.get('s1')):>5} {_fmt(fmap.get('s2')):>5}"
        )

    best = max(results, key=lambda x: x["report"]["overall"].get("macro_f1_all") or -1.0)
    print(f"\nBest variant: {best['name']} (MacF1={best['report']['overall']['macro_f1_all']:.3f})")
    for f in best["report"]["loso_folds"]:
        print(f"  {f['held_out']}: val_Acc={f['val_accuracy_all']:.3f}, val_MacF1={f['val_macro_f1_all']:.3f}, l2={f['l2']}")

    os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "matched_rows": matched,
                "total_rows": len(base_rows),
                "gaze_ms_face": gp_payload["gaze_ms_face"],
                "rtmpose_ms_face": gp_payload["rtm_ms_face"],
                "event_counts": {k: dict(v) for k, v in event_counts.items()},
                "variants": results,
            },
            fh,
            indent=2,
        )
    print(f"Saved -> {args.out_report}")

    if args.export_model:
        gaze_variant = next(r for r in results if r["name"] == "+ Gaze (pitch diff only)")
        gaze_ov = gaze_variant["report"]["overall"]
        train_rows = [r for r in enriched_rows_all if r.detected and r.features is not None]
        X_all, y_all = tt2._to_matrix(train_rows, TIER2_COMPACT7_GAZE_FEATURE_NAMES)
        final_clf = tt2.fit_logreg(
            X_all,
            y_all,
            feature_names=TIER2_COMPACT7_GAZE_FEATURE_NAMES,
            classes=tt2.DEFAULT_CLASSES,
            l2=gaze_variant["median_l2"],
        )
        final_clf.metadata.update({
            "selected_variant": gaze_variant["name"],
            "backend": "rtmpose_cascade",
            "gaze_backbone": "mobileone_s0",
            "prob_ema_alpha": ema_alpha,
            "loso_macro_f1_all": gaze_ov.get("macro_f1_all"),
            "loso_accuracy_all": gaze_ov.get("accuracy_all"),
            "loso_mcc": gaze_ov.get("mcc"),
            "train_samples": len(train_rows),
            "n_clips": len(by_clip),
            "shared_calibration": True,
        })
        final_clf.save(args.export_model)
        verify_engine = AttentionEngine(replace(base_cfg, classifier_path=args.export_model))
        assert verify_engine.classifier is not None
        sample_state = verify_engine.classifier.predict(train_rows[0].features)
        print(
            f"[eval_gp] exported {gaze_variant['name']} -> {args.export_model} "
            f"(reload OK, sample={sample_state.value})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
