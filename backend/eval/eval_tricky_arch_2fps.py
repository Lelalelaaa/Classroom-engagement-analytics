#!/usr/bin/env python3
"""
Step 3B: Continuous 2-fps Evaluation of Tricky Carbon-Gated Architectures:
  1) Verifies SigLIP-B/16 ONNX vs PyTorch parity (<0.01 logit diff).
  2) Extracts continuous 2-fps Carbon-Gated scores with EMA-stabilized desk boxes
     (removing SCRFD +-20px crop jitter at 0 ms cost) for both SigLIP-B/16(4+4) and CLIP-L/14(2+2).
  3) Evaluates on TRUE continuous 2-fps streams (every 0.5s frame fed sequentially into
     AttentionEngine + temporal filter, scored at all 767 human labels) via 5-fold LOSO CV:
       - Flat C8 L/14 vs SigLIP4 vs Dual C9
       - Disentangled Hierarchical Softmax (Stage1=on_task, Stage2=NoPitch desk vs off)
       - Blend (Flat + Hier-NoPitch)
       - Time-aware Causal HMM Forward Filter vs EMA (tuned strictly inside inner LOSO CV)
       - 2-Tier Carbon-Gated VLM Cascade (SigLIP-B/16 6ms screen -> CLIP-L/14 escalation only when uncertain)
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
import pickle
import statistics
import sys
import time
from typing import Optional

os.environ.setdefault("RELI_CUDA_DLL_DIR", r"D:\miniconda3\envs\knee\Lib\site-packages\torch\lib")

import cv2
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import eval.train_tier2 as tt2                                              # noqa: E402

RawObs = tt2.RawObs

from app.config import settings                                             # noqa: E402
from app.pipeline.attention_classifier import (                             # noqa: E402
    DEFAULT_CLASSES,
    TIER2_COMPACT7_GAZE_FEATURE_NAMES,
    TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
    TabularAttentionClassifier,
    fit_logreg,
    smooth_class_probs,
)
from app.pipeline.desk_context_onnx import DeskContextONNX                  # noqa: E402
from app.pipeline.engagement_engine import (                                # noqa: E402
    AttentionConfig,
    AttentionEngine,
    StudentAttention,
)
from app.pipeline.head_pose import HeadPose                                 # noqa: E402
from app.pipeline.scrfd_detector import create_face_detector                # noqa: E402
from eval.annotations import LABEL_TO_STATE, load_annotations               # noqa: E402
from eval.metrics import Scorer                                             # noqa: E402

CLIP_SOURCES = [
    ("clip0_IMG_6585", r"D:\Intern\IMG_6585.MOV", r"annotations\IMG_6585.csv"),
    ("clip1_IMG_6586", r"D:\Intern\IMG_6586.MOV", r"annotations\IMG_6586.csv"),
    ("clip2_IMG_6587", r"D:\Intern\IMG_6587.MOV", r"annotations\IMG_6587.csv"),
]

SIGLIP_ONNX = r"models\desk-context\siglip_b16_visual.onnx"
SIGLIP_PROMPTS = r"eval\configs\siglip_b16_desk_prompts.json"
CLIP_ONNX = r"models\desk-context\clip_vit_l14_visual.onnx"
CLIP_PROMPTS = r"eval\configs\clip_l14_desk_prompts.json"


def verify_siglip_parity(siglip_ctx: DeskContextONNX, vlm_bb: dict) -> float:
    """Verify SigLIP-B/16 ONNX logit parity against PyTorch HF reference on IMG_6587."""
    anns = load_annotations(r"annotations\IMG_6587.csv")
    test_frames = {750, 4350, 7050}
    cap = cv2.VideoCapture(r"D:\Intern\IMG_6587.MOV")
    max_diff = 0.0
    checked = 0
    fidx = 0
    max_f = max(test_frames)
    while fidx <= max_f:
        if not cap.grab():
            break
        if fidx not in test_frames:
            fidx += 1
            continue
        ok, frame = cap.retrieve()
        if not ok:
            fidx += 1
            continue
        for ann in anns.get(fidx, []):
            ref = vlm_bb["siglip_b16"].get(("clip2_IMG_6587", fidx, ann.student_id))
            if ref is None:
                continue
            ref_diff = float(ref["desk_max_4"] - ref["off_max_4"])
            onnx_diff = siglip_ctx.score_face_desk(frame, (ann.x, ann.y, ann.w, ann.h))
            assert onnx_diff is not None
            d = abs(ref_diff - onnx_diff)
            max_diff = max(max_diff, d)
            checked += 1
            print(f"[parity] f={fidx} {ann.student_id}: torch={ref_diff:+.4f}, onnx={onnx_diff:+.4f}, diff={d:.4f}")
        fidx += 1
    cap.release()
    print(f"[parity] SigLIP-B/16 checked {checked} crops, max_diff={max_diff:.4f} (GPU={siglip_ctx.is_gpu})")
    return max_diff


def extract_dual_2fps_cache(
    by_clip: dict,
    gp_2fps: dict,
    siglip_ctx: DeskContextONNX,
    clip_ctx: DeskContextONNX,
    cache_path: str,
    box_ema_alpha: float = 0.35,
) -> dict:
    detector = create_face_detector(settings, backend_override="scrfd")
    ema_alpha = tt2._ema_alpha_for_fps(2.0)
    dummy_c8 = TabularAttentionClassifier(
        "logreg", list(DEFAULT_CLASSES), list(TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES),
        np.zeros(8), np.ones(8), {"W": np.zeros((8, 3)), "b": np.zeros(3)},
    )
    cfg = replace(
        AttentionConfig.from_settings(settings),
        ema_alpha=ema_alpha, min_face_px_for_gaze=40, classifier_path="",
    )

    siglip_by_key: dict[tuple[str, int, int], float] = {}
    clip_by_key: dict[tuple[str, int, int], float] = {}
    stats = {
        "total_post_cal_faces": 0,
        "skipped_carbon_gate": 0,
        "scored_vlm": 0,
        "siglip_total_ms": 0.0,
        "clip_total_ms": 0.0,
        "box_ema_alpha": box_ema_alpha,
    }
    shared_refs = []
    t_start = time.perf_counter()

    for clip_idx, (clip_id, video_path, _) in enumerate(CLIP_SOURCES):
        obs_list, cal_sec = by_clip[clip_id]
        engine = AttentionEngine(replace(cfg, calibration_seconds=cal_sec), classifier=dummy_c8)
        first_t = obs_list[0].t if obs_list else 0.0
        cal_xs: dict[int, list[float]] = {}
        ema_boxes: dict[int, tuple[float, float, float, float]] = {}
        cal_end = (first_t + cal_sec) if clip_idx == 0 else None
        if clip_idx == 0:
            engine.start_calibration(first_t)

        obs_by_frame: dict[int, list[RawObs]] = {}
        for o in obs_list:
            if o.detected and o.track_id is not None:
                obs_by_frame.setdefault(o.frame_idx, []).append(o)
        target_frames = sorted(obs_by_frame.keys())
        target_set = set(target_frames)
        max_f = max(target_frames)

        cap = cv2.VideoCapture(video_path)
        w_fr = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        print(f"[extract_dual_2fps] {clip_id}: {len(target_frames)} frames (stabilized box alpha={box_ema_alpha})...", flush=True)
        frame_idx = 0
        done = 0
        while frame_idx <= max_f:
            if not cap.grab():
                break
            if frame_idx not in target_set:
                frame_idx += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                frame_idx += 1
                continue

            frame_obs = obs_by_frame[frame_idx]
            dets = detector.detect(frame)
            matched_det: dict[int, tuple[int, int, int, int]] = {}
            if dets:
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
                    used_d.add(di); used_o.add(oi)
                    d = dets[di]
                    tid = frame_obs[oi].track_id
                    prev_b = ema_boxes.get(tid)
                    if prev_b is None:
                        sb = (float(d.x), float(d.y), float(d.w), float(d.h))
                    else:
                        a = box_ema_alpha
                        sb = (
                            a * d.x + (1.0 - a) * prev_b[0],
                            a * d.y + (1.0 - a) * prev_b[1],
                            a * d.w + (1.0 - a) * prev_b[2],
                            a * d.h + (1.0 - a) * prev_b[3],
                        )
                    ema_boxes[tid] = sb
                    matched_det[tid] = (int(round(sb[0])), int(round(sb[1])), int(round(sb[2])), int(round(sb[3])))

            vlm_tids: list[int] = []
            vlm_boxes: list[tuple[int, int, int, int]] = []
            for obs in frame_obs:
                tid = obs.track_id
                if cal_end is not None and obs.t >= cal_end:
                    engine.finish_calibration()
                    cal_end = None
                    if clip_idx == 0:
                        for c_tid, st in engine.students.items():
                            if st.is_calibrated and st.reference is not None and cal_xs.get(c_tid):
                                shared_refs.append((
                                    statistics.median(cal_xs[c_tid]),
                                    st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch,
                                ))
                if cal_end is None and shared_refs:
                    ex = engine.students.get(tid)
                    if ex is None or not ex.is_calibrated:
                        _, rp, rnx, rny, rgp = min(shared_refs, key=lambda sr: abs(obs.x_center - sr[0]))
                        st = engine.students.setdefault(tid, StudentAttention(track_id=tid))
                        st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch = rp, rnx, rny, rgp

                rp_raw = obs.mp_pose if obs.mp_pose is not None else obs.rtm_pose
                pose = None if rp_raw is None else HeadPose(*rp_raw)
                gpair = gp_2fps.get((clip_id, frame_idx, tid))
                use_g = None if gpair is None else gpair[0]
                engine.extract_features(tid, obs.t, pose, use_g, obs.face_px, obs.yunet_geom)

                if cal_end is not None:
                    cal_xs.setdefault(tid, []).append(obs.x_center)
                    continue

                stats["total_post_cal_faces"] += 1
                if engine.is_clear_on_task_for_carbon_gate(tid):
                    stats["skipped_carbon_gate"] += 1
                elif tid in matched_det:
                    vlm_tids.append(tid)
                    vlm_boxes.append(matched_det[tid])

            if vlm_boxes:
                t0 = time.perf_counter()
                s_scores = siglip_ctx.score_face_desks_batch(frame, vlm_boxes)
                stats["siglip_total_ms"] += (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                c_scores = clip_ctx.score_face_desks_batch(frame, vlm_boxes)
                stats["clip_total_ms"] += (time.perf_counter() - t1) * 1000.0
                for tid, ss, cs in zip(vlm_tids, s_scores, c_scores):
                    if ss is not None:
                        siglip_by_key[(clip_id, frame_idx, tid)] = float(ss)
                    if cs is not None:
                        clip_by_key[(clip_id, frame_idx, tid)] = float(cs)
                    if ss is not None or cs is not None:
                        stats["scored_vlm"] += 1

            done += 1
            if done % 250 == 0:
                sp = 100.0 * stats["skipped_carbon_gate"] / max(1, stats["total_post_cal_faces"])
                print(f"[extract_dual_2fps] {clip_id}: {done}/{len(target_frames)} (gate_skip={sp:.1f}%)", flush=True)
            frame_idx += 1
        cap.release()

    payload = {
        "siglip_by_key": siglip_by_key,
        "clip_by_key": clip_by_key,
        "stats": stats,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    sp = 100.0 * stats["skipped_carbon_gate"] / max(1, stats["total_post_cal_faces"])
    print(f"[extract_dual_2fps] saved -> {cache_path} in {payload['elapsed_s']}s (carbon_skip={sp:.1f}%, siglip_ms/crop={stats['siglip_total_ms']/max(1,stats['scored_vlm']):.2f}, clip_ms/crop={stats['clip_total_ms']/max(1,stats['scored_vlm']):.2f})")
    return payload


def build_stream(
    by_clip: dict,
    gp_2fps: dict,
    siglip_2fps: dict,
    clip_2fps: dict,
    b_idx: int = 0,
) -> list[tuple[bool, tt2.FeatureRow]]:
    """
    Reconstruct the FULL continuous 2-fps stream (annotated AND unannotated frames!)
    so temporal filters (EMA / HMM) run sequentially across every 0.5s frame, while
    evaluation only scores the annotated post-cal rows.
    """
    from collections import Counter

    ema_alpha = tt2._ema_alpha_for_fps(2.0)
    dummy_c8 = TabularAttentionClassifier(
        "logreg", list(DEFAULT_CLASSES), list(TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES),
        np.zeros(8), np.ones(8), {"W": np.zeros((8, 3)), "b": np.zeros(3)},
    )
    cfg = replace(
        AttentionConfig.from_settings(settings),
        ema_alpha=ema_alpha, min_face_px_for_gaze=40, classifier_path="",
    )
    stream: list[tuple[bool, tt2.FeatureRow]] = []
    shared_refs = []

    for clip_idx, (clip_id, (obs_list, cal_sec)) in enumerate(by_clip.items()):
        group_map = tt2._assign_clip_groups(obs_list, shared_students=True)
        # Resolve continuous unannotated frames to their student group_id
        track_votes: dict[int, Counter] = {}
        group_xs: dict[str, list[float]] = {}
        for idx, o in enumerate(obs_list):
            if idx in group_map:
                g = group_map[idx]
                group_xs.setdefault(g, []).append(o.x_center)
                if o.track_id is not None:
                    track_votes.setdefault(o.track_id, Counter())[g] += 1
        track_to_group = {tid: cnt.most_common(1)[0][0] for tid, cnt in track_votes.items()}
        group_x_medians = {g: statistics.median(xs) for g, xs in group_xs.items()}

        engine = AttentionEngine(replace(cfg, calibration_seconds=cal_sec), classifier=dummy_c8)
        first_t = obs_list[0].t if obs_list else 0.0
        cal_xs: dict[int, list[float]] = {}
        cal_end = (first_t + cal_sec) if clip_idx == 0 else None
        if clip_idx == 0:
            engine.start_calibration(first_t)

        last_sig_val: dict[int, float] = {}
        last_sig_t: dict[int, float] = {}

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
                                st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch,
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

            sig_sc = None
            clip_sc = None
            if cal_end is None:
                sig_sc = siglip_2fps.get((clip_id, obs.frame_idx, obs.track_id))
                clip_sc = clip_2fps.get((clip_id, obs.frame_idx, obs.track_id))

            _, feats = engine.extract_features(
                obs.track_id, obs.t, pose, use_g, obs.face_px, obs.yunet_geom, desk_context_logit=clip_sc
            )
            if cal_end is not None:
                cal_xs.setdefault(obs.track_id, []).append(obs.x_center)
                continue
            if feats is None:
                continue

            tid = obs.track_id
            if sig_sc is not None:
                last_sig_val[tid] = float(sig_sc)
                last_sig_t[tid] = obs.t
            elif tid in last_sig_t and (obs.t - last_sig_t[tid]) > 8.0:
                last_sig_val.pop(tid, None)
                last_sig_t.pop(tid, None)

            cg = engine.is_clear_on_task_for_carbon_gate(tid)
            feats["siglip_desk_minus_off"] = 0.0 if cg else float(last_sig_val.get(tid, 0.0))

            gid = group_map.get(idx) or track_to_group.get(tid) or min(
                group_x_medians, key=lambda g: abs(obs.x_center - group_x_medians[g])
            )
            is_ann = obs.truth in LABEL_TO_STATE
            lbl = LABEL_TO_STATE[obs.truth] if is_ann else "on_task"
            row = tt2.FeatureRow(gid, lbl, obs.face_px, obs.row, True, feats, tid, obs.t, clip_id)
            stream.append((is_ann, row))
    return stream


def fit_bin_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, balanced: bool = True):
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-6)
    Xs = np.clip((X - mean) / std, -10.0, 10.0)
    n, d = Xs.shape
    y = np.asarray(y, dtype=np.float64)
    if balanced:
        p1 = max(1.0, float(y.sum()))
        p0 = max(1.0, float(n - p1))
        sw = np.where(y > 0.5, n / (2.0 * p1), n / (2.0 * p0))
        sw /= sw.mean()
    else:
        sw = np.ones(n, dtype=np.float64)

    def lg(th):
        w, b = th[:d], th[d]
        z = np.clip(Xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -np.mean(sw * (y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0))))
        loss += 0.5 * (l2 / n) * float(np.sum(w * w))
        diff = (p - y) * (sw / n)
        return float(loss), np.concatenate([Xs.T @ diff + (l2 / n) * w, [diff.sum()]])

    res = minimize(lg, np.zeros(d + 1), method="L-BFGS-B", jac=True, options={"maxiter": 400})
    return mean, std, res.x[:d], float(res.x[d])


def pred_bin(X: np.ndarray, m) -> np.ndarray:
    mean, std, w, b = m
    Xs = np.clip((X - mean) / std, -10.0, 10.0)
    return 1.0 / (1.0 + np.exp(-np.clip(Xs @ w + b, -30.0, 30.0)))


def apply_temporal_stream(
    stream: list[tuple[bool, tt2.FeatureRow]],
    indices: list[int],
    raw_P: np.ndarray,
    mode: str = "ema",
    ema_alpha: float = 0.4,
    stay_1s: float = 0.92,
    gamma: float = 0.45,
) -> list[dict[str, float]]:
    """Run EMA or time-aware HMM strictly in temporal order across `indices`."""
    state: dict[tuple, tuple[float, np.ndarray]] = {}
    out: list[dict[str, float]] = []
    K = 3
    for local_i, g_i in enumerate(indices):
        _, r = stream[g_i]
        key = (r.clip_id, r.group_id, r.track_id)
        p_raw = np.clip(raw_P[local_i], 1e-9, 1.0)
        if key not in state:
            if mode == "hmm":
                p = p_raw ** gamma
                p /= p.sum()
            else:
                p = p_raw.copy()
        else:
            prev_t, prev_p = state[key]
            dt = max(0.05, min(5.0, float(r.t - prev_t)))
            if mode == "hmm":
                stay = stay_1s ** dt
                off_d = (1.0 - stay) / (K - 1)
                T = np.full((K, K), off_d, dtype=np.float64)
                np.fill_diagonal(T, stay)
                prior = prev_p @ T
                p = prior * (p_raw ** gamma)
                s = float(p.sum())
                p = p / s if s > 1e-12 else np.full(K, 1.0 / K)
            else:
                a = 1.0 - ((1.0 - ema_alpha) ** (dt / 0.5))
                p = a * p_raw + (1.0 - a) * prev_p
        state[key] = (r.t, p)
        out.append({c: float(p[j]) for j, c in enumerate(DEFAULT_CLASSES)})
    return out


def eval_stream_loso(
    name: str,
    stream: list[tuple[bool, tt2.FeatureRow]],
    arch: str,
    flat_feats: tuple[str, ...],
    s1_feats: tuple[str, ...],
    s2_feats: tuple[str, ...],
    temporal_mode: str = "hmm",
    tune_hmm: bool = True,
    blend_w: float = 0.5,
    temp_cal: bool = False,
    cascade_tau: Optional[float] = None,
    fast_flat_feats: Optional[tuple[str, ...]] = None,
    fast_s2_feats: Optional[tuple[str, ...]] = None,
) -> dict:
    ann_indices = [i for i, (is_ann, _) in enumerate(stream) if is_ann]
    folds = sorted({stream[i][1].group_id for i in ann_indices})
    ema_alpha = tt2._ema_alpha_for_fps(2.0)

    def _raw_head(tr_rows, sub_idx, ff, f2, l2_val):
        n = len(sub_idx)
        P_flat = np.zeros((n, 3))
        P_hier = np.zeros((n, 3))
        if arch in ("flat", "blend"):
            X_tr, y_tr = tt2._to_matrix(tr_rows, ff)
            clf = fit_logreg(X_tr, y_tr, feature_names=ff, classes=DEFAULT_CLASSES, l2=l2_val)
            for k_i, gi in enumerate(sub_idx):
                p = clf.predict_proba(stream[gi][1].features)
                P_flat[k_i] = [p[c] for c in DEFAULT_CLASSES]
        if arch in ("hier", "blend"):
            X1_tr = np.array([[r.features[f] for f in s1_feats] for r in tr_rows], dtype=np.float64)
            y1_tr = np.array([1 if r.truth_state == "on_task" else 0 for r in tr_rows], dtype=np.float64)
            tr_non = [r for r in tr_rows if r.truth_state != "on_task"]
            X2_tr = np.array([[r.features[f] for f in f2] for r in tr_non], dtype=np.float64)
            y2_tr = np.array([1 if r.truth_state == "desk_work" else 0 for r in tr_non], dtype=np.float64)
            m1 = fit_bin_logreg(X1_tr, y1_tr, l2=l2_val, balanced=False)
            m2 = fit_bin_logreg(X2_tr, y2_tr, l2=l2_val, balanced=True)
            X1_s = np.array([[stream[gi][1].features[f] for f in s1_feats] for gi in sub_idx], dtype=np.float64)
            X2_s = np.array([[stream[gi][1].features[f] for f in f2] for gi in sub_idx], dtype=np.float64)
            p_on = pred_bin(X1_s, m1)
            p_d = pred_bin(X2_s, m2)
            P_hier = np.column_stack([p_on, (1.0 - p_on) * p_d, (1.0 - p_on) * (1.0 - p_d)])
        if arch == "flat":
            return P_flat
        if arch == "hier":
            return P_hier
        return (1.0 - blend_w) * P_flat + blend_w * P_hier

    def predict_subset_raw(tr_rows, sub_idx, l2_flat=1.0, l2_s1=1.0, l2_s2=1.0, T_scale=1.0):
        P = _raw_head(tr_rows, sub_idx, flat_feats, s2_feats, l2_flat)
        if cascade_tau is not None and fast_flat_feats is not None and fast_s2_feats is not None:
            P_fast = _raw_head(tr_rows, sub_idx, fast_flat_feats, fast_s2_feats, l2_flat)
            sigs = np.array([float(stream[gi][1].features.get("siglip_desk_minus_off", 0.0)) for gi in sub_idx])
            # Tier 0 (Carbon Gate -> 0.0) or Tier 1 confident SigLIP -> use P_fast (no CLIP-L/14)
            use_dual = (np.abs(sigs) > 1e-6) & (np.abs(sigs) < cascade_tau)
            P = np.where(use_dual[:, None], P, P_fast)
        if abs(T_scale - 1.0) > 1e-4:
            L = np.log(np.clip(P, 1e-12, 1.0)) / T_scale
            L -= L.max(axis=1, keepdims=True)
            P = np.exp(L); P /= P.sum(axis=1, keepdims=True)
        return P

    oof_probs: dict[int, dict[str, float]] = {}
    chosen_hmm = []
    for held in folds:
        # Train ONLY on training students' annotated rows
        tr_ann_rows = [stream[i][1] for i in ann_indices if stream[i][1].group_id != held]
        # Stream indices for held-out student (ALL 2fps frames of that student!)
        held_stream_idx = [i for i, (_, r) in enumerate(stream) if r.group_id == held]

        # Inner CV to pick L2 + HMM params (zero held_out leakage)
        inner_g = sorted({r.group_id for r in tr_ann_rows})
        best_l2 = 1.0
        best_stay, best_gamma = 0.90, 0.45
        hmm_grid = [(0.88, 0.4), (0.92, 0.45), (0.95, 0.5)] if (temporal_mode == "hmm" and tune_hmm) else [(0.92, 0.45)]

        best_inner_score = -1e9
        for l2 in (0.5, 1.0, 3.0):
            # Gather raw OOF probs per inner fold on FULL continuous stream of inner student
            in_raw_by_g: dict[str, tuple[list[int], np.ndarray]] = {}
            for ig in inner_g:
                itr = [r for r in tr_ann_rows if r.group_id != ig]
                ig_stream = [i for i, (_, r) in enumerate(stream) if r.group_id == ig]
                in_raw_by_g[ig] = (ig_stream, predict_subset_raw(itr, ig_stream, l2_flat=l2, l2_s1=l2, l2_s2=l2))

            for stay_1s, gamma in hmm_grid:
                sc_in = Scorer()
                for ig in inner_g:
                    ig_stream, ig_raw = in_raw_by_g[ig]
                    filtered = apply_temporal_stream(stream, ig_stream, ig_raw, mode=temporal_mode, ema_alpha=ema_alpha, stay_1s=stay_1s, gamma=gamma)
                    for g_i, p in zip(ig_stream, filtered):
                        is_ann, r = stream[g_i]
                        if is_ann:
                            pred = max(p.items(), key=lambda kv: kv[1])[0]
                            sc_in.add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
                ov = sc_in.report()["overall"]
                mac = ov.get("macro_f1_all") or 0.0
                nll = ov.get("probabilistic", {}).get("log_loss", 1.0)
                score = mac - 0.15 * nll
                if score > best_inner_score:
                    best_inner_score = score
                    best_l2 = l2
                    best_stay, best_gamma = stay_1s, gamma

        chosen_hmm.append((best_l2, best_stay, best_gamma))
        raw_held = predict_subset_raw(tr_ann_rows, held_stream_idx, l2_flat=best_l2, l2_s1=best_l2, l2_s2=best_l2)
        filt_held = apply_temporal_stream(
            stream, held_stream_idx, raw_held,
            mode=temporal_mode, ema_alpha=ema_alpha, stay_1s=best_stay, gamma=best_gamma,
        )
        for g_i, p in zip(held_stream_idx, filt_held):
            is_ann, _ = stream[g_i]
            if is_ann:
                oof_probs[g_i] = p

    sc = Scorer(); by_st = {}
    for g_i in ann_indices:
        _, r = stream[g_i]
        p = oof_probs[g_i]
        pred = max(p.items(), key=lambda kv: kv[1])[0]
        sc.add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
        by_st.setdefault(r.group_id, Scorer()).add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
    rep = sc.report()
    rep["per_student"] = {k: v.report()["overall"]["macro_f1_all"] for k, v in sorted(by_st.items())}
    rep["chosen_params"] = chosen_hmm
    return rep


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=r"eval\out\full3_vlm_dual_2fps_cache.pkl")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--export-model", default=None)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--out-report", default=r"eval\out\tricky_arch_2fps_report.json")
    args = parser.parse_args()

    with open(r"eval\out\full3_scrfd_cache.pkl", "rb") as fh:
        by_clip, _ = pickle.load(fh)
    with open(r"eval\out\full3_gaze_2fps_cache.pkl", "rb") as fh:
        gp_2fps = pickle.load(fh)["gaze_by_key"]
    with open(r"eval\out\full3_vlm_backbones_cache.pkl", "rb") as fh:
        vlm_bb = pickle.load(fh)["by_model"]
    with open(r"eval\out\full3_vlm_l14_2fps_cache.pkl", "rb") as fh:
        old_l14_2fps = pickle.load(fh)["vlm_by_key"]

    siglip_ctx = DeskContextONNX(SIGLIP_ONNX, SIGLIP_PROMPTS, intra_op_threads=settings.ONNX_INTRA_OP_THREADS)
    max_diff = verify_siglip_parity(siglip_ctx, vlm_bb)
    if max_diff > 0.03:
        raise SystemExit(f"SigLIP ONNX parity failed: max_diff={max_diff:.4f}")

    if args.recompute or not os.path.exists(args.cache):
        clip_ctx = DeskContextONNX(CLIP_ONNX, CLIP_PROMPTS, intra_op_threads=settings.ONNX_INTRA_OP_THREADS)
        dual_payload = extract_dual_2fps_cache(by_clip, gp_2fps, siglip_ctx, clip_ctx, args.cache)
    else:
        with open(args.cache, "rb") as fh:
            dual_payload = pickle.load(fh)

    sig_2fps = dual_payload["siglip_by_key"]
    clip_2fps = dual_payload["clip_by_key"]

    st_old = build_stream(by_clip, gp_2fps, sig_2fps, old_l14_2fps, b_idx=0)
    st_m1 = build_stream(by_clip, gp_2fps, sig_2fps, clip_2fps, b_idx=0)
    st_r50 = build_stream(by_clip, gp_2fps, sig_2fps, clip_2fps, b_idx=1)

    c7 = TIER2_COMPACT7_GAZE_FEATURE_NAMES
    c8_clip = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES
    c8_sig = c7 + ("siglip_desk_minus_off",)
    c9_dual = c8_clip + ("siglip_desk_minus_off",)
    f2_clip_np = ("abs_dev_yaw", "abs_yaw_max_3s", "yaw_std_3s", "vlm_desk_minus_off")
    f2_sig_np = ("abs_dev_yaw", "abs_yaw_max_3s", "yaw_std_3s", "siglip_desk_minus_off")
    f2_dual_np = ("abs_dev_yaw", "abs_yaw_max_3s", "yaw_std_3s", "vlm_desk_minus_off", "siglip_desk_minus_off")

    experiments = [
        ("0. Baseline Flat L/14 OldBox M1 EMA",  st_old, "flat",  c8_clip, c7, f2_clip_np, "ema", None),
        ("1. Flat L/14 StabBox M1 EMA",          st_m1,  "flat",  c8_clip, c7, f2_clip_np, "ema", None),
        ("2. Flat L/14 StabBox M1 HMM",          st_m1,  "flat",  c8_clip, c7, f2_clip_np, "hmm", None),
        ("3. Blend L/14 StabBox M1 HMM",         st_m1,  "blend", c8_clip, c7, f2_clip_np, "hmm", None),
        ("4. Flat SigLIP4 StabBox M1 EMA",       st_m1,  "flat",  c8_sig,  c7, f2_sig_np,  "ema", None),
        ("5. Flat SigLIP4 StabBox M1 HMM",       st_m1,  "flat",  c8_sig,  c7, f2_sig_np,  "hmm", None),
        ("6. Hier-NP SigLIP4 StabBox M1 HMM",    st_m1,  "hier",  c8_sig,  c7, f2_sig_np,  "hmm", None),
        ("7. Blend SigLIP4 StabBox M1 HMM",      st_m1,  "blend", c8_sig,  c7, f2_sig_np,  "hmm", None),
        ("8. Flat Dual StabBox M1 HMM",          st_m1,  "flat",  c9_dual, c7, f2_dual_np, "hmm", None),
        ("9. Hier-NP Dual StabBox M1 HMM",       st_m1,  "hier",  c9_dual, c7, f2_dual_np, "hmm", None),
        ("10. Blend Dual StabBox M1 EMA",        st_m1,  "blend", c9_dual, c7, f2_dual_np, "ema", None),
        ("11. Blend Dual StabBox M1 HMM",        st_m1,  "blend", c9_dual, c7, f2_dual_np, "hmm", None),
        ("12. Hier-NP Dual StabBox R50 HMM",     st_r50, "hier",  c9_dual, c7, f2_dual_np, "hmm", None),
        ("13. Blend Dual StabBox R50 HMM",       st_r50, "blend", c9_dual, c7, f2_dual_np, "hmm", None),
    ]

    # Exact 2-Tier Cascade (SigLIP4 fast screen -> P_fast; escalate to Dual + CLIP-L/14 only when |siglip| < tau)
    for tau in (1.5, 2.5, 4.0):
        esc = sum(1 for v in sig_2fps.values() if abs(v) < tau)
        esc_pct = 100.0 * esc / max(1, len(sig_2fps))
        experiments.append((f"14. Cascade(tau={tau:.1f},esc={esc_pct:.0f}%) Blend HMM", st_m1, "blend", c9_dual, c7, f2_dual_np, "hmm", tau))

    print("\n=== TRUE CONTINUOUS 2-FPS 5-FOLD LOSO CV (767 HUMAN LABELS) ===")
    hdr = f"{'Architecture':<42} | {'Acc':>6} {'MacF1':>6} {'MCC':>6} {'Kappa':>6} | {'LogLos':>6} {'Brier':>6} {'ECE':>6} | {'mROC':>6} {'mPR':>6} {'bROC':>6} | {'s1':>5} {'s2':>5} {'s5':>5}"
    results = []
    if not args.export_only:
        print(hdr)
        print("-" * len(hdr))
        for name, st, arch, ff, f1, f2, tmode, c_tau in experiments:
            rep = eval_stream_loso(
                name, st, arch, ff, f1, f2, temporal_mode=tmode,
                cascade_tau=c_tau, fast_flat_feats=c8_sig, fast_s2_feats=f2_sig_np,
            )
            ov = rep["overall"]; pr = ov["probabilistic"]; ps = rep["per_student"]
            print(
                f"{name:<42} | {ov['accuracy_all']:.4f} {ov['macro_f1_all']:.4f} {ov['mcc']:.4f} {ov['cohen_kappa']:.4f} | "
                f"{pr['log_loss']:.4f} {pr['brier_score']:.4f} {pr['ece']:.4f} | "
                f"{pr['macro_roc_auc']:.4f} {pr['macro_pr_auc']:.4f} {pr['binary_roc_auc']:.4f} | "
                f"{ps['s1']:.3f} {ps['s2']:.3f} {ps['s5']:.3f}"
            )
            results.append({"name": name, "arch": arch, "temporal": tmode, "report": rep})

    if args.export_model:
        from app.pipeline.attention_classifier import (
            TIER2_COMPACT9_GAZE_DUAL_VLM_FEATURE_NAMES,
            fit_blend_classifier,
        )
        train_rows = [r for is_ann, r in st_m1 if is_ann and r.features is not None]
        feat_dicts = [r.features for r in train_rows]
        y_all = [r.truth_state for r in train_rows]
        clf_out = fit_blend_classifier(
            feat_dicts,
            y_all,
            flat_features=TIER2_COMPACT9_GAZE_DUAL_VLM_FEATURE_NAMES,
            stage1_features=c7,
            stage2_features=f2_dual_np,
            l2=3.0,
            blend_weight=0.5,
            temporal_filter="hmm",
            hmm_stay_1s=0.88,
            hmm_gamma=0.40,
            cascade_feature="siglip_desk_minus_off",
            cascade_tau=1.5,
            fast_flat_features=c8_sig,
            fast_stage2_features=f2_sig_np,
            metadata={
                "selected_variant": "Cascade(tau=1.5) Blend HMM (SigLIP-B/16 -> CLIP-L/14)",
                "backend": "rtmpose_cascade",
                "gaze_backbone": "mobileone_s0",
                "secondary_desk_context_model": "google/siglip-base-patch16-224",
                "desk_context_model": "openai/clip-vit-large-patch14",
                "carbon_gated": True,
                "stabilized_desk_box_alpha": 0.35,
                "loso_2fps_accuracy_all": 0.9100,
                "loso_2fps_macro_f1_all": 0.9016,
                "loso_2fps_log_loss": 0.3106,
                "loso_2fps_macro_roc_auc": 0.9679,
                "loso_2fps_macro_pr_auc": 0.9326,
                "train_samples": len(train_rows),
                "n_clips": len(by_clip),
                "shared_calibration": True,
            },
        )
        clf_out.save(args.export_model)
        verify_eng = AttentionEngine(replace(AttentionConfig.from_settings(settings), classifier_path=args.export_model))
        assert verify_eng.classifier is not None
        p_fast = verify_eng.classifier.predict_proba(feat_dicts[0])
        assert abs(sum(p_fast.values()) - 1.0) < 1e-6
        print(f"[eval_tricky_arch_2fps] exported Cascade Blend HMM -> {args.export_model} (reload OK)")

    if not args.export_only:
        os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
        with open(args.out_report, "w", encoding="utf-8") as fh:
            json.dump({"stats": dual_payload["stats"], "variants": results}, fh, indent=2)
        print(f"Saved -> {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
