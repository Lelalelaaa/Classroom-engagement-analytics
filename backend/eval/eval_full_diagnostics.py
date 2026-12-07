#!/usr/bin/env python3
"""
Comprehensive probabilistic + classification diagnostic scoreboard across all cached
pipeline generations (5-fold Student LOSO CV on 767 post-calibration human labels),
plus highest-log-loss error inspection and visual contact-sheet rendering.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
import math
import os
import pickle
import statistics
import sys
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import eval.train_tier2 as tt2                                              # noqa: E402

RawObs = tt2.RawObs

from app.config import settings                                             # noqa: E402
from app.pipeline.attention_classifier import (                             # noqa: E402
    DEFAULT_CLASSES,
    TIER2_COMPACT_FEATURE_NAMES,
    TIER2_COMPACT7_GAZE_FEATURE_NAMES,
    TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
    TabularAttentionClassifier,
    fit_logreg,
    smooth_class_probs,
)
from app.pipeline.desk_context_onnx import desk_crop_from_face              # noqa: E402
from app.pipeline.engagement_engine import (                                # noqa: E402
    AttentionConfig,
    AttentionEngine,
    StudentAttention,
)
from app.pipeline.head_pose import HeadPose                                 # noqa: E402
from eval.annotations import LABEL_TO_STATE, load_annotations               # noqa: E402
from eval.metrics import Scorer                                             # noqa: E402

CLIP_SOURCES = [
    ("clip0_IMG_6585", r"D:\Intern\IMG_6585.MOV", r"annotations\IMG_6585.csv"),
    ("clip1_IMG_6586", r"D:\Intern\IMG_6586.MOV", r"annotations\IMG_6586.csv"),
    ("clip2_IMG_6587", r"D:\Intern\IMG_6587.MOV", r"annotations\IMG_6587.csv"),
]


@dataclass
class RowMeta:
    clip_id: str
    frame_idx: int
    t: float
    student_id: Optional[str]
    track_id: Optional[int]
    face_px: int


def tight_hand_crop_from_face(
    frame_bgr: np.ndarray, face_box: tuple[int, int, int, int]
) -> Optional[np.ndarray]:
    """Tighter lower-desk / hand zone crop excluding most of upper torso/face."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    fx, fy, fw, fh = face_box
    fw = max(2, int(fw))
    fh = max(2, int(fh))
    x1 = max(0, int(fx - 1.2 * fw))
    x2 = min(w, int(fx + 2.2 * fw))
    y1 = max(0, int(fy + 0.8 * fh))
    y2 = min(h, int(fy + 4.5 * fh))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    return crop if crop.size else None


def build_rows_for_mode(
    by_clip: dict,
    gp_2fps: dict,
    vlm_bb: dict,
    vlm_l14_2fps: dict,
    ann_by_clip: dict,
    ema_alpha: float,
    vlm_mode: str = "l14_2fps",
    b_idx: int = 0,
) -> tuple[list[tt2.FeatureRow], list[RowMeta]]:
    dummy_c8 = TabularAttentionClassifier(
        model_type="logreg",
        classes=list(DEFAULT_CLASSES),
        feature_names=list(TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES),
        mean=np.zeros(8),
        std=np.ones(8),
        weights={"W": np.zeros((8, 3)), "b": np.zeros(3)},
    )
    cfg = replace(
        AttentionConfig.from_settings(settings),
        ema_alpha=ema_alpha,
        min_face_px_for_gaze=40,
        classifier_path="",
    )
    rows: list[tt2.FeatureRow] = []
    metas: list[RowMeta] = []
    shared_refs = []

    for clip_idx, (clip_id, (obs_list, cal_sec)) in enumerate(by_clip.items()):
        group_map = tt2._assign_clip_groups(obs_list, shared_students=True)
        engine = AttentionEngine(replace(cfg, calibration_seconds=cal_sec), classifier=dummy_c8)
        first_t = obs_list[0].t if obs_list else 0.0
        cal_xs: dict[int, list[float]] = {}
        ann_set = set(ann_by_clip[clip_id].keys())
        cal_end = (first_t + cal_sec) if clip_idx == 0 else None
        if clip_idx == 0:
            engine.start_calibration(first_t)

        for idx, obs in enumerate(obs_list):
            if not obs.detected or obs.track_id is None:
                continue
            if cal_end is not None and obs.t >= cal_end:
                engine.finish_calibration()
                cal_end = None
                if clip_idx == 0:
                    for tid, st in engine.students.items():
                        if st.is_calibrated and st.reference is not None and cal_xs.get(tid):
                            shared_refs.append((
                                statistics.median(cal_xs[tid]),
                                st.reference,
                                st.ref_nose_x,
                                st.ref_nose_y,
                                st.ref_gaze_pitch,
                            ))
            if cal_end is None and shared_refs:
                ex = engine.students.get(obs.track_id)
                if ex is None or not ex.is_calibrated:
                    _, rp, rnx, rny, rgp = min(shared_refs, key=lambda sr: abs(obs.x_center - sr[0]))
                    st = engine.students.setdefault(obs.track_id, StudentAttention(track_id=obs.track_id))
                    st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch = rp, rnx, rny, rgp

            rp_raw = obs.mp_pose if obs.mp_pose is not None else obs.rtm_pose
            pose = None if rp_raw is None else HeadPose(*rp_raw)
            gpair = gp_2fps.get((clip_id, obs.frame_idx, obs.track_id))
            use_g = None if gpair is None else gpair[b_idx]
            use_g_step = (
                None
                if (vlm_mode.endswith("_1fr") and cal_end is None and obs.frame_idx not in ann_set)
                else use_g
            )

            desk_sc = None
            if cal_end is None:
                if vlm_mode == "l14_2fps":
                    desk_sc = vlm_l14_2fps.get((clip_id, obs.frame_idx, obs.track_id))
                elif vlm_mode == "l14_1fr":
                    if obs.frame_idx in ann_set and obs.student_id:
                        rec = vlm_bb["clip_l14"].get((clip_id, obs.frame_idx, obs.student_id))
                        if rec is not None:
                            desk_sc = float(rec["desk_max_2"] - rec["off_max_2"])
                elif vlm_mode == "siglip_1fr":
                    if obs.frame_idx in ann_set and obs.student_id:
                        rec = vlm_bb["siglip_b16"].get((clip_id, obs.frame_idx, obs.student_id))
                        if rec is not None:
                            desk_sc = float(rec["desk_max_4"] - rec["off_max_4"])

            _, feats = engine.extract_features(
                obs.track_id,
                obs.t,
                pose,
                use_g_step,
                obs.face_px,
                obs.yunet_geom,
                desk_context_logit=desk_sc,
            )
            if cal_end is not None:
                cal_xs.setdefault(obs.track_id, []).append(obs.x_center)
                continue
            if obs.truth in LABEL_TO_STATE:
                rows.append(tt2.FeatureRow(
                    group_map[idx],
                    LABEL_TO_STATE[obs.truth],
                    obs.face_px,
                    obs.row,
                    True,
                    feats,
                    obs.track_id,
                    obs.t,
                    clip_id,
                ))
                metas.append(RowMeta(
                    clip_id=clip_id,
                    frame_idx=obs.frame_idx,
                    t=obs.t,
                    student_id=obs.student_id,
                    track_id=obs.track_id,
                    face_px=obs.face_px,
                ))
    return rows, metas


def eval_loso_with_scorer(
    rows: list[tt2.FeatureRow],
    feature_names: tuple[str, ...],
    prob_alpha: float,
    class_weight: Optional[str] = "balanced",
) -> tuple[dict, list[dict[str, float]]]:
    folds = sorted({r.group_id for r in rows})
    out_probs: list[Optional[dict[str, float]]] = [None] * len(rows)

    for held_out in folds:
        tr_idx = [i for i, r in enumerate(rows) if r.group_id != held_out and r.features is not None]
        va_idx = [i for i, r in enumerate(rows) if r.group_id == held_out]
        inner_groups = sorted({rows[i].group_id for i in tr_idx})
        best_l2, best_score = 1.0, -1.0

        for l2 in tt2.L2_GRID:
            sc_in = Scorer()
            for ig in inner_groups:
                itr = [rows[i] for i in tr_idx if rows[i].group_id != ig]
                iva = [rows[i] for i in tr_idx if rows[i].group_id == ig]
                X_tr, y_tr = tt2._to_matrix(itr, feature_names)
                clf = fit_logreg(
                    X_tr, y_tr, feature_names=feature_names,
                    classes=DEFAULT_CLASSES, l2=l2, class_weight=class_weight,
                )
                ema_st: dict[tuple, dict[str, float]] = {}
                for r in iva:
                    key = (r.clip_id, r.group_id, r.track_id)
                    p = clf.predict_proba(r.features)
                    p = smooth_class_probs(ema_st.get(key), p, prob_alpha)
                    ema_st[key] = p
                    pred = max(p.items(), key=lambda kv: kv[1])[0]
                    sc_in.add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
            mac = sc_in.report()["overall"].get("macro_f1_all") or -1.0
            if mac > best_score:
                best_score = mac
                best_l2 = l2

        X_tr, y_tr = tt2._to_matrix([rows[i] for i in tr_idx], feature_names)
        fold_clf = fit_logreg(
            X_tr, y_tr, feature_names=feature_names,
            classes=DEFAULT_CLASSES, l2=best_l2, class_weight=class_weight,
        )
        ema_st = {}
        for i in va_idx:
            r = rows[i]
            key = (r.clip_id, r.group_id, r.track_id)
            p = fold_clf.predict_proba(r.features)
            p = smooth_class_probs(ema_st.get(key), p, prob_alpha)
            ema_st[key] = p
            out_probs[i] = p

    scorer = Scorer()
    by_student: dict[str, Scorer] = {}
    for r, p in zip(rows, out_probs):
        assert p is not None
        pred = max(p.items(), key=lambda kv: kv[1])[0]
        scorer.add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
        by_student.setdefault(r.group_id, Scorer()).add(
            r.truth_state, pred, r.face_px, r.row, r.detected, probs=p
        )
    rep = scorer.report()
    rep["per_student_macro_f1"] = {
        sid: sc.report()["overall"].get("macro_f1_all")
        for sid, sc in sorted(by_student.items())
    }
    return rep, out_probs  # type: ignore[return-value]


def render_error_contact_sheet(
    errs: list[tuple[float, int, tt2.FeatureRow, dict[str, float], str, RowMeta]],
    ann_by_clip: dict,
    out_path: str,
    max_tiles: int = 12,
) -> None:
    selected = errs[:max_tiles]
    by_clip_frames: dict[str, list[tuple[int, dict, tuple]]] = {}
    video_map = {cid: vpath for cid, vpath, _ in CLIP_SOURCES}
    for nll, i, row, probs, pred, meta in selected:
        by_clip_frames.setdefault(meta.clip_id, []).append((meta.frame_idx, probs, (nll, row, pred, meta)))

    crops_info: list[tuple[float, np.ndarray, list[str]]] = []
    for clip_id, items in by_clip_frames.items():
        cap = cv2.VideoCapture(video_map[clip_id])
        if not cap.isOpened():
            continue
        frame_map: dict[int, list[tuple[dict, tuple]]] = {}
        for fidx, probs, extra in items:
            frame_map.setdefault(fidx, []).append((probs, extra))
        needed = set(frame_map.keys())
        max_f = max(needed)
        cur = 0
        while cur <= max_f:
            if not cap.grab():
                break
            if cur not in needed:
                cur += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                cur += 1
                continue
            truths = ann_by_clip[clip_id].get(cur, [])
            for probs, (nll, row, pred, meta) in frame_map[cur]:
                match = next((a for a in truths if a.student_id == meta.student_id), None)
                if match is None:
                    continue
                box = (match.x, match.y, match.w, match.h)
                std_c = desk_crop_from_face(frame, box)
                tight_c = tight_hand_crop_from_face(frame, box)
                if std_c is None or tight_c is None:
                    continue
                std_r = cv2.resize(std_c, (240, 240))
                tight_r = cv2.resize(tight_c, (240, 240))
                # Draw face box inside std_r approx center-ish? Keep crisp side-by-side
                pair = np.hstack([std_r, tight_r])
                f = row.features or {}
                lines = [
                    f"#{meta.student_id} {clip_id.split('_')[1]} f={cur} NLL={nll:.2f}",
                    f"{row.truth_state} -> {pred} (pOn={probs['on_task']:.2f} pDk={probs['desk_work']:.2f} pOf={probs['off_task']:.2f})",
                    f"yaw={f.get('abs_dev_yaw', 0):.1f} pit={f.get('dev_pitch', 0):+.1f} g-h={f.get('gaze_minus_head_pitch', 0):+.1f} vlm={f.get('vlm_desk_minus_off', 0):+.2f}",
                ]
                crops_info.append((nll, pair, lines))
            cur += 1
        cap.release()

    crops_info.sort(key=lambda x: x[0], reverse=True)
    if not crops_info:
        print("[render_errors] no matching crops extracted")
        return

    cols = 3
    rows_n = math.ceil(len(crops_info) / cols)
    tile_w, tile_h = 490, 315
    canvas = np.full((rows_n * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
    for idx, (_, pair_img, lines) in enumerate(crops_info):
        r = idx // cols
        c = idx % cols
        x0, y0 = c * tile_w + 5, r * tile_h + 5
        canvas[y0:y0 + 240, x0:x0 + 480] = pair_img
        for li, text in enumerate(lines):
            color = (120, 220, 255) if li == 0 else (100, 120, 255) if li == 1 else (200, 230, 200)
            cv2.putText(
                canvas, text, (x0 + 2, y0 + 258 + li * 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA,
            )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, canvas)
    print(f"[eval_full_diagnostics] saved top-{len(crops_info)} error contact sheet -> {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-report", default="eval/out/full_diagnostics_report.json")
    parser.add_argument("--render-errors", default=None, help="Optional PNG path for top-12 NLL error crops")
    args = parser.parse_args()

    with open(r"eval\out\full3_scrfd_cache.pkl", "rb") as fh:
        by_clip, _ = pickle.load(fh)
    with open(r"eval\out\full3_gaze_2fps_cache.pkl", "rb") as fh:
        gp_2fps = pickle.load(fh)["gaze_by_key"]
    with open(r"eval\out\full3_vlm_backbones_cache.pkl", "rb") as fh:
        vlm_bb = pickle.load(fh)["by_model"]
    with open(r"eval\out\full3_vlm_l14_2fps_cache.pkl", "rb") as fh:
        vlm_l14_2fps = pickle.load(fh)["vlm_by_key"]

    ann_by_clip = {cid: load_annotations(csv_p) for cid, _, csv_p in CLIP_SOURCES}
    ema_alpha = tt2._ema_alpha_for_fps(2.0)

    r_2fps_m1, m_2fps = build_rows_for_mode(by_clip, gp_2fps, vlm_bb, vlm_l14_2fps, ann_by_clip, ema_alpha, "l14_2fps", 0)
    r_2fps_r50, _ = build_rows_for_mode(by_clip, gp_2fps, vlm_bb, vlm_l14_2fps, ann_by_clip, ema_alpha, "l14_2fps", 1)
    r_1fr_m1, _ = build_rows_for_mode(by_clip, gp_2fps, vlm_bb, vlm_l14_2fps, ann_by_clip, ema_alpha, "l14_1fr", 0)
    r_sig_m1, _ = build_rows_for_mode(by_clip, gp_2fps, vlm_bb, vlm_l14_2fps, ann_by_clip, ema_alpha, "siglip_1fr", 0)

    c6 = TIER2_COMPACT_FEATURE_NAMES
    c7 = TIER2_COMPACT7_GAZE_FEATURE_NAMES
    c8 = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES

    specs = [
        ("Compact-6 Pose only",           r_2fps_m1, c6, "balanced"),
        ("Compact-7 + M1 Gaze",           r_2fps_m1, c7, "balanced"),
        ("Compact-8 L/14 2fps M1 (live)", r_2fps_m1, c8, "balanced"),
        ("Compact-8 L/14 2fps M1 (unw)",  r_2fps_m1, c8, None),
        ("Compact-8 L/14 2fps R50",       r_2fps_r50, c8, "balanced"),
        ("Compact-8 L/14 1fr M1",         r_1fr_m1, c8, "balanced"),
        ("Compact-8 SigLIP4 1fr M1",      r_sig_m1, c8, "balanced"),
    ]

    print(f"{'Model':<30} | {'Acc':>6} {'MacF1':>6} {'MCC':>6} {'Kappa':>6} | {'LogLos':>6} {'Brier':>6} {'ECE':>6} | {'mROC':>6} {'mPR':>6} {'bROC':>6} | {'s1':>5} {'s2':>5} {'s3':>5} {'s4':>5} {'s5':>5}")
    print("-" * 145)
    report_variants = []
    live_probs = None
    for name, rows, fnames, cw in specs:
        rep, probs = eval_loso_with_scorer(rows, fnames, ema_alpha, cw)
        if name == "Compact-8 L/14 2fps M1 (live)":
            live_probs = probs
        ov = rep["overall"]
        pr = ov["probabilistic"]
        ps = rep["per_student_macro_f1"]
        print(
            f"{name:<30} | {ov['accuracy_all']:.4f} {ov['macro_f1_all']:.4f} {ov['mcc']:.4f} {ov['cohen_kappa']:.4f} | "
            f"{pr['log_loss']:.4f} {pr['brier_score']:.4f} {pr['ece']:.4f} | "
            f"{pr['macro_roc_auc']:.4f} {pr['macro_pr_auc']:.4f} {pr['binary_roc_auc']:.4f} | "
            f"{ps['s1']:.3f} {ps['s2']:.3f} {ps['s3']:.3f} {ps['s4']:.3f} {ps['s5']:.3f}"
        )
        report_variants.append({"name": name, "report": rep})

    assert live_probs is not None
    errs = []
    for i, (r, p, mt) in enumerate(zip(r_2fps_m1, live_probs, m_2fps)):
        pred = max(p.items(), key=lambda kv: kv[1])[0]
        if pred != r.truth_state:
            nll = -math.log(max(1e-12, p[r.truth_state]))
            errs.append((nll, i, r, p, pred, mt))
    errs.sort(key=lambda x: x[0], reverse=True)

    print(f"\n=== ERROR CLUSTERS: Compact-8 L/14 2fps M1 ({len(errs)}/{len(r_2fps_m1)} errors) ===")
    clusters = Counter((r.group_id, mt.clip_id, r.truth_state, pred) for _, _, r, _, pred, mt in errs)
    for (sid, cid, tr, pr), cnt in clusters.most_common():
        print(f"  {sid} {cid:<14} {tr:<9} -> {pr:<9}: {cnt}")

    print("\n=== TOP 25 HIGHEST LOG-LOSS ERRORS (2fps M1) ===")
    print(f"{'NLL':>5} {'sid':>3} {'clip':<14} {'frame':>5} {'t':>6} {'truth->pred':<19} | {'pOn':>5} {'pDsk':>5} {'pOff':>5} | {'yaw':>5} {'pit':>5} {'g-h':>6} {'vlm':>6}")
    for nll, i, r, p, pred, mt in errs[:25]:
        f = r.features or {}
        print(
            f"{nll:5.2f} {r.group_id:>3} {mt.clip_id:<14} {mt.frame_idx:5d} {mt.t:6.1f} {r.truth_state+'->'+pred:<19} | "
            f"{p['on_task']:5.2f} {p['desk_work']:5.2f} {p['off_task']:5.2f} | "
            f"{f.get('abs_dev_yaw',0):5.1f} {f.get('dev_pitch',0):+5.1f} {f.get('gaze_minus_head_pitch',0):+6.1f} {f.get('vlm_desk_minus_off',0):+6.2f}"
        )

    if args.render_errors:
        render_error_contact_sheet(errs, ann_by_clip, args.render_errors, max_tiles=12)

    os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "variants": report_variants,
                "error_clusters": [
                    {"student": sid, "clip": cid, "truth": tr, "pred": pr, "count": cnt}
                    for (sid, cid, tr, pr), cnt in clusters.most_common()
                ],
                "top_errors": [
                    {
                        "nll": round(nll, 4),
                        "student": r.group_id,
                        "clip": mt.clip_id,
                        "frame_idx": mt.frame_idx,
                        "t": mt.t,
                        "truth": r.truth_state,
                        "pred": pred,
                        "probs": {k: round(v, 4) for k, v in p.items()},
                        "features": {k: round(v, 4) for k, v in (r.features or {}).items()},
                    }
                    for nll, _, r, p, pred, mt in errs[:25]
                ],
            },
            fh,
            indent=2,
        )
    print(f"Saved -> {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
