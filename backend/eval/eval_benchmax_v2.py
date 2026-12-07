#!/usr/bin/env python3
"""
Benchmax v2: Zero-cost Multi-Axis SO400M (`desk_minus_off`, `desk_minus_phone`,
`desk_minus_other`) extraction + Vectorized Continuous 2-FPS 5-Fold Student
LOSO CV evaluating:
  - Feature-bagged cascade LogReg ensembles (`C12_dual_min_gp`, `Axes_C13`, `C10_min_gp`)
  - Pessimistic Dual-VLM consensus (`min(so400m, siglip224)`)
  - Dual-VLM + gaze trajectory (`gaze_dev_pitch`, `gaze_pitch_mean_3s`)
  - Label Smoothing (`LS=0.02/0.03`) + Wide HMM transition grid
  - Expanded calibration, selective prediction (AURC, Acc@95), NLL decomp, & Trn/Std
  - Exact CPU (`MobileOne-S0`) fallback check
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import replace
import json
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
    TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
    TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
    TIER2_COMPACT7_GAZE_FEATURE_NAMES,
    TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
    TabularAttentionClassifier,
    _prepare_training_data,
    _softmax_2d,
    fit_cascade_logreg,
)
from app.pipeline.desk_context_onnx import DeskContextONNX                  # noqa: E402
from app.pipeline.engagement_engine import (                                # noqa: E402
    AttentionConfig,
    AttentionEngine,
    StudentAttention,
)
from app.pipeline.head_pose import HeadPose                                 # noqa: E402
from app.pipeline.scrfd_detector import create_face_detector                # noqa: E402
from eval.annotations import LABEL_TO_STATE                                 # noqa: E402
from eval.metrics import Scorer                                             # noqa: E402

CLIP_SOURCES = [
    ("clip0_IMG_6585", r"D:\Intern\IMG_6585.MOV"),
    ("clip1_IMG_6586", r"D:\Intern\IMG_6586.MOV"),
    ("clip2_IMG_6587", r"D:\Intern\IMG_6587.MOV"),
]

SO400M_ONNX = r"models\desk-context\siglip_so400m_384_visual.onnx"
SO400M_PROMPTS = r"eval\configs\siglip_so400m_384_desk_prompts.json"


def fit_logreg_ls(
    X: np.ndarray,
    y: list[str],
    feature_names: tuple[str, ...] | list[str],
    l2: float = 1.0,
    ls: float = 0.0,
    class_weight: Optional[str] = "balanced",
) -> TabularAttentionClassifier:
    X_std, _, Y_oh, sw, mean, std, cls_list = _prepare_training_data(
        X, y, DEFAULT_CLASSES, class_weight
    )
    n, d = X_std.shape
    k = len(cls_list)
    w_size = d * k
    Y_tgt = (1.0 - ls) * Y_oh + ls / k if ls > 0.0 else Y_oh

    def loss_and_grad(theta: np.ndarray):
        W = theta[:w_size].reshape(d, k)
        b = theta[w_size:]
        probs = _softmax_2d(X_std @ W + b)
        ce = -np.sum(sw[:, None] * Y_tgt * np.log(np.clip(probs, 1e-12, 1.0))) / n
        reg = 0.5 * (l2 / n) * float(np.sum(W * W))
        diff = (probs - Y_tgt) * (sw[:, None] / n)
        dW = X_std.T @ diff + (l2 / n) * W
        db = diff.sum(axis=0)
        return float(ce + reg), np.concatenate([dW.ravel(), db])

    res = minimize(loss_and_grad, np.zeros(w_size + k), method="L-BFGS-B", jac=True, options={"maxiter": 400})
    return TabularAttentionClassifier(
        "logreg", cls_list, list(feature_names), mean, std,
        {"W": res.x[:w_size].reshape(d, k), "b": res.x[w_size:]},
    )


def extract_so400m_axes_2fps_cache(
    by_clip: dict,
    gp_2fps: dict,
    ref_so400m_by_key: dict,
    cache_path: str,
    box_ema_alpha: float = 0.35,
) -> dict:
    detector = create_face_detector(settings, backend_override="scrfd")
    so400m_ctx = DeskContextONNX(SO400M_ONNX, SO400M_PROMPTS, intra_op_threads=settings.ONNX_INTRA_OP_THREADS)

    ema_alpha = tt2._ema_alpha_for_fps(2.0)
    dummy_c8 = TabularAttentionClassifier(
        "logreg", list(DEFAULT_CLASSES), list(TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES),
        np.zeros(8), np.ones(8), {"W": np.zeros((8, 3)), "b": np.zeros(3)},
    )
    cfg = replace(
        AttentionConfig.from_settings(settings),
        ema_alpha=ema_alpha, min_face_px_for_gaze=40, classifier_path="",
    )

    so400m_axes_by_key: dict[tuple[str, int, int], dict[str, float]] = {}
    stats = {
        "total_post_cal_faces": 0,
        "skipped_carbon_gate": 0,
        "scored_vlm": 0,
        "so400m_total_ms": 0.0,
        "box_ema_alpha": box_ema_alpha,
        "gaze_gate": "resnet50",
    }
    shared_refs = []
    t_start = time.perf_counter()

    for clip_idx, (clip_id, video_path) in enumerate(CLIP_SOURCES):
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
        print(f"[axes_2fps] {clip_id}: {len(target_frames)} frames (R50 Carbon Gate + SO400M multi-axis)...", flush=True)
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
                use_g = None if gpair is None else gpair[1]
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
                t1 = time.perf_counter()
                ax_list = so400m_ctx.score_face_desks_axes_batch(frame, vlm_boxes)
                stats["so400m_total_ms"] += (time.perf_counter() - t1) * 1000.0
                for tid, ax in zip(vlm_tids, ax_list):
                    if ax is not None:
                        so400m_axes_by_key[(clip_id, frame_idx, tid)] = ax
                        stats["scored_vlm"] += 1

            done += 1
            if done % 300 == 0:
                sp = 100.0 * stats["skipped_carbon_gate"] / max(1, stats["total_post_cal_faces"])
                so_ms = stats["so400m_total_ms"] / max(1, stats["scored_vlm"])
                print(f"[axes_2fps] {clip_id}: {done}/{len(target_frames)} (gate_skip={sp:.1f}%, so400m_ms={so_ms:.1f})", flush=True)
            frame_idx += 1
        cap.release()

    # Sanity-check against existing single-axis cache
    common = [k for k in so400m_axes_by_key if k in ref_so400m_by_key]
    max_diff = max((abs(so400m_axes_by_key[k]["desk_minus_off"] - ref_so400m_by_key[k]) for k in common), default=0.0)
    stats["ref_common_keys"] = len(common)
    stats["ref_max_diff"] = round(float(max_diff), 6)

    payload = {
        "so400m_axes_by_key": so400m_axes_by_key,
        "stats": stats,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[axes_2fps] saved -> {cache_path} in {payload['elapsed_s']}s (common={len(common)}, max_diff={max_diff:.6f})", flush=True)
    if max_diff > 0.05:
        raise RuntimeError(f"Axis extraction sanity mismatch! max_diff={max_diff:.6f} > 0.05")
    return payload


def build_continuous_stream_v2(
    by_clip: dict,
    gp_2fps: dict,
    sig224_2fps: dict,
    so400m_axes_2fps: dict,
    b_idx: int = 1,
) -> list[tuple[bool, tt2.FeatureRow]]:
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
        tv: dict[int, Counter] = {}
        gx: dict[str, list[float]] = {}
        for idx, o in enumerate(obs_list):
            if idx in group_map:
                g = group_map[idx]
                gx.setdefault(g, []).append(o.x_center)
                if o.track_id is not None:
                    tv.setdefault(o.track_id, Counter())[g] += 1
        t2g = {tid: c.most_common(1)[0][0] for tid, c in tv.items()}
        gxm = {g: statistics.median(xs) for g, xs in gx.items()}

        engine = AttentionEngine(replace(cfg, calibration_seconds=cal_sec), classifier=dummy_c8)
        first_t = obs_list[0].t if obs_list else 0.0
        cal_xs: dict[int, list[float]] = {}
        cal_end = (first_t + cal_sec) if clip_idx == 0 else None
        if clip_idx == 0:
            engine.start_calibration(first_t)

        last_sig224: dict[int, float] = {}
        last_sig224_t: dict[int, float] = {}
        last_axes: dict[int, dict[str, float]] = {}
        last_axes_t: dict[int, float] = {}
        gp_win: dict[int, deque[tuple[float, float]]] = {}

        for idx, obs in enumerate(obs_list):
            if not obs.detected or obs.track_id is None:
                continue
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
            gpair = gp_2fps.get((clip_id, obs.frame_idx, tid))
            use_g = None if gpair is None else gpair[b_idx]

            ax = None if cal_end is not None else so400m_axes_2fps.get((clip_id, obs.frame_idx, tid))
            so_sc = None if ax is None else float(ax["desk_minus_off"])
            s2_sc = None if cal_end is not None else sig224_2fps.get((clip_id, obs.frame_idx, tid))

            _, feats = engine.extract_features(
                tid, obs.t, pose, use_g, obs.face_px, obs.yunet_geom, desk_context_logit=so_sc
            )
            if cal_end is not None:
                cal_xs.setdefault(tid, []).append(obs.x_center)
                continue
            if feats is None:
                continue

            if s2_sc is not None:
                last_sig224[tid] = float(s2_sc)
                last_sig224_t[tid] = obs.t
            elif tid in last_sig224_t and (obs.t - last_sig224_t[tid]) > 8.0:
                last_sig224.pop(tid, None)
                last_sig224_t.pop(tid, None)

            if ax is not None:
                last_axes[tid] = ax
                last_axes_t[tid] = obs.t
            elif tid in last_axes_t and (obs.t - last_axes_t[tid]) > 8.0:
                last_axes.pop(tid, None)
                last_axes_t.pop(tid, None)

            cg = engine.is_clear_on_task_for_carbon_gate(tid)
            s2_val = 0.0 if cg else float(last_sig224.get(tid, 0.0))
            ax_cur = last_axes.get(tid)
            ph_val = 0.0 if (cg or ax_cur is None) else float(ax_cur["desk_minus_phone"])
            ot_val = 0.0 if (cg or ax_cur is None) else float(ax_cur["desk_minus_other"])
            so_val = float(feats["vlm_desk_minus_off"])

            feats["siglip224_desk_minus_off"] = s2_val
            feats["siglip_desk_minus_off"] = s2_val
            feats["vlm_desk_minus_phone"] = ph_val
            feats["vlm_desk_minus_other"] = ot_val
            feats["vlm_min"] = min(so_val, s2_val)
            feats["vlm_min_phone"] = min(ph_val, s2_val)

            w = gp_win.setdefault(tid, deque())
            while w and w[0][0] < obs.t - 3.0:
                w.popleft()
            w.append((obs.t, feats["gaze_dev_pitch"]))
            feats["gaze_pitch_mean_3s"] = float(statistics.mean(v for _, v in w))

            gid = group_map.get(idx) or t2g.get(tid) or min(gxm, key=lambda g: abs(obs.x_center - gxm[g]))
            is_ann = obs.truth in LABEL_TO_STATE
            lbl = LABEL_TO_STATE[obs.truth] if is_ann else "on_task"
            stream.append((is_ann, tt2.FeatureRow(gid, lbl, obs.face_px, obs.row, True, feats, tid, obs.t, clip_id)))
    return stream


def _make_pack(st: list[tuple[bool, tt2.FeatureRow]]) -> dict:
    ann_idx = [i for i, (is_ann, _) in enumerate(st) if is_ann]
    folds = sorted({st[i][1].group_id for i in ann_idx})
    fnames = sorted(st[0][1].features.keys())
    f2i = {fn: i for i, fn in enumerate(fnames)}
    X = np.array([[float(r.features[fn]) for fn in fnames] for _, r in st], dtype=np.float64)
    SIG = np.abs(X[:, f2i["siglip224_desk_minus_off"]])
    YAW = X[:, f2i["abs_dev_yaw"]]
    IS_A = np.array([is_ann for is_ann, _ in st], dtype=bool)
    Y = np.array([DEFAULT_CLASSES.index(r.truth_state) for _, r in st], dtype=np.int64)
    G = [r.group_id for _, r in st]
    T = np.array([r.t for _, r in st], dtype=np.float64)
    K = [(r.clip_id, r.group_id, r.track_id) for _, r in st]
    ann_cg = defaultdict(list)
    for gi in ann_idx:
        r = st[gi][1]
        ann_cg[(r.clip_id, r.group_id)].append((r.t, r.truth_state, gi))
    tset = set()
    for seq in ann_cg.values():
        seq.sort()
        for i_s, (tc, lc, gi) in enumerate(seq):
            if (i_s > 0 and seq[i_s - 1][1] != lc and tc - seq[i_s - 1][0] <= 6.0) or (
                i_s + 1 < len(seq) and seq[i_s + 1][1] != lc and seq[i_s + 1][0] - tc <= 6.0
            ):
                tset.add(gi)
    return {
        "st": st, "ann_idx": ann_idx, "folds": folds, "f2i": f2i, "X": X,
        "SIG": SIG, "YAW": YAW, "IS_A": IS_A, "Y": Y, "G": G, "T": T, "K": K, "tset": tset,
    }


def _batch_prob(clf: TabularAttentionClassifier, X: np.ndarray, idx_arr: np.ndarray, cols: list[int]) -> np.ndarray:
    Xs = np.clip((X[idx_arr][:, cols] - clf.mean) / np.maximum(clf.std, 1e-6), -10.0, 10.0)
    lg = Xs @ clf.weights["W"] + clf.weights["b"]
    lg -= lg.max(axis=1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(axis=1, keepdims=True)


def _hmm_fast(T_all: np.ndarray, K_all: list, indices: np.ndarray, raw_P: np.ndarray, stay_1s: float, gamma: float) -> np.ndarray:
    out = np.empty((len(indices), 3), dtype=np.float64)
    state: dict = {}
    for li, gi in enumerate(indices):
        key = K_all[gi]
        tc = T_all[gi]
        em = np.clip(raw_P[li], 1e-9, 1.0) ** gamma
        if key not in state:
            p = em / em.sum()
        else:
            pt, pp = state[key]
            dt = max(0.05, min(5.0, tc - pt))
            stay = min(0.9999, max(1.0 / 3.0, stay_1s ** dt))
            od = 0.5 * (1.0 - stay)
            q0 = pp[0] * stay + (pp[1] + pp[2]) * od
            q1 = pp[1] * stay + (pp[0] + pp[2]) * od
            q2 = pp[2] * stay + (pp[0] + pp[1]) * od
            p = np.array([q0 * em[0], q1 * em[1], q2 * em[2]], dtype=np.float64)
            s = p[0] + p[1] + p[2]
            p = p / s if s > 1e-12 else np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
        state[key] = (tc, p)
        out[li] = p
    return out


def _mac_f1_nll(yt: np.ndarray, P: np.ndarray) -> tuple[float, float]:
    pr = np.argmax(P, axis=1)
    f1s = []
    for c in range(3):
        tp = int(np.sum((yt == c) & (pr == c)))
        fp = int(np.sum((yt != c) & (pr == c)))
        fn = int(np.sum((yt == c) & (pr != c)))
        d = 2 * tp + fp + fn
        f1s.append((2.0 * tp / d) if d > 0 else 0.0)
    nll = float(-np.mean(np.log(np.clip(P[np.arange(len(yt)), yt], 1e-12, 1.0))))
    return float(np.mean(f1s)), nll


def eval_variant(
    name: str,
    pk: dict,
    heavy_specs: list[tuple[str, ...]],
    fast_fn: tuple[str, ...],
    hmm_grid: list[tuple[float, float]],
    tau: Optional[float] = 3.0,
    yaw_c: float = 24.0,
    ls: float = 0.0,
) -> dict:
    st = pk["st"]; ann_idx = pk["ann_idx"]; folds = pk["folds"]; f2i = pk["f2i"]
    X = pk["X"]; SIG = pk["SIG"]; YAW = pk["YAW"]; IS_A = pk["IS_A"]
    Y = pk["Y"]; G = pk["G"]; T = pk["T"]; K = pk["K"]; tset = pk["tset"]

    h_cols_list = [[f2i[c] for c in fn] for fn in heavy_specs]
    fc = [f2i[c] for c in fast_fn]

    def pred_raw(tr_idx: np.ndarray, sub_idx: np.ndarray, l2_val: float) -> np.ndarray:
        y_tr = [DEFAULT_CLASSES[Y[i]] for i in tr_idx]
        cf = fit_logreg_ls(X[tr_idx][:, fc], y_tr, fast_fn, l2=l2_val, ls=ls)
        Pf = _batch_prob(cf, X, sub_idx, fc)
        Ps = [
            _batch_prob(fit_logreg_ls(X[tr_idx][:, hc], y_tr, fn, l2=l2_val, ls=ls), X, sub_idx, hc)
            for fn, hc in zip(heavy_specs, h_cols_list)
        ]
        Ph = sum(Ps) / len(Ps)
        if tau is None:
            return Ph
        esc = (SIG[sub_idx] > 1e-6) & (SIG[sub_idx] < tau) & (YAW[sub_idx] < yaw_c)
        return np.where(esc[:, None], Ph, Pf)

    oof: dict[int, dict[str, float]] = {}
    chosen = []
    for held in folds:
        tr_idx = np.array([i for i in ann_idx if G[i] != held], dtype=np.int64)
        h_idx = np.array([i for i in range(len(st)) if G[i] == held], dtype=np.int64)
        in_g = sorted({G[i] for i in tr_idx})
        in_sub = {ig: np.array([i for i in range(len(st)) if G[i] == ig], dtype=np.int64) for ig in in_g}
        in_am = {ig: IS_A[in_sub[ig]] for ig in in_g}
        in_y = np.concatenate([Y[in_sub[ig][in_am[ig]]] for ig in in_g])

        best_cfg = (3.0, 0.86, 0.40)
        best_sc = -1e9
        for l2 in (0.5, 1.0, 3.0, 10.0):
            in_raw = {
                ig: pred_raw(np.array([i for i in tr_idx if G[i] != ig], dtype=np.int64), in_sub[ig], l2)
                for ig in in_g
            }
            for st_s, gm in hmm_grid:
                P_in = np.vstack([_hmm_fast(T, K, in_sub[ig], in_raw[ig], st_s, gm)[in_am[ig]] for ig in in_g])
                mac, nll = _mac_f1_nll(in_y, P_in)
                sc_v = mac - 0.15 * nll
                if sc_v > best_sc:
                    best_sc = sc_v
                    best_cfg = (l2, st_s, gm)

        l2_b, st_b, gm_b = best_cfg
        chosen.append(best_cfg)
        fl_h = _hmm_fast(T, K, h_idx, pred_raw(tr_idx, h_idx, l2_b), st_b, gm_b)
        for li, gi in enumerate(h_idx):
            if IS_A[gi]:
                oof[gi] = {c: float(fl_h[li, j]) for j, c in enumerate(DEFAULT_CLASSES)}

    sc = Scorer(); by_st: dict[str, Scorer] = {}
    tr_ok, st_ok = [], []
    for gi in ann_idx:
        r = st[gi][1]; p = oof[gi]
        pred = max(p.items(), key=lambda kv: kv[1])[0]
        sc.add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
        by_st.setdefault(r.group_id, Scorer()).add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
        ok = 1.0 if pred == r.truth_state else 0.0
        (tr_ok if gi in tset else st_ok).append(ok)

    rep = sc.report()
    rep["per_student"] = {k: v.report()["overall"]["macro_f1_all"] for k, v in sorted(by_st.items())}
    rep["transition_acc"] = round(float(np.mean(tr_ok)), 4)
    rep["steady_acc"] = round(float(np.mean(st_ok)), 4)
    rep["chosen_params"] = chosen
    return rep


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=r"eval\out\full3_vlm_so400m_axes_2fps_cache.pkl")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--out-report", default=r"eval\out\benchmax_v2_report.json")
    parser.add_argument("--export-model", default="")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    with open(r"eval\out\full3_scrfd_cache.pkl", "rb") as fh:
        by_clip, _ = pickle.load(fh)
    with open(r"eval\out\full3_gaze_2fps_cache.pkl", "rb") as fh:
        gp_2fps = pickle.load(fh)["gaze_by_key"]
    with open(r"eval\out\full3_vlm_benchmax_2fps_cache.pkl", "rb") as fh:
        bm_cache = pickle.load(fh)

    if args.recompute or not os.path.exists(args.cache):
        ax_payload = extract_so400m_axes_2fps_cache(
            by_clip, gp_2fps, bm_cache["so400m_by_key"], args.cache
        )
    else:
        with open(args.cache, "rb") as fh:
            ax_payload = pickle.load(fh)

    sig224 = bm_cache["sig224_by_key"]
    so_axes = ax_payload["so400m_axes_by_key"]

    st_r50 = build_continuous_stream_v2(by_clip, gp_2fps, sig224, so_axes, b_idx=1)

    if args.export_model:
        feat_dicts = []
        y_all = []
        for is_ann, row in st_r50:
            if not is_ann:
                continue
            d = dict(row.features)
            d.pop("siglip224_desk_minus_off", None)
            feat_dicts.append(d)
            y_all.append(row.truth_state)
        exported = fit_cascade_logreg(
            feat_dicts,
            y_all,
            heavy_features=TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
            fast_features=TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
            l2=3.0,
            temporal_filter="hmm",
            hmm_stay_1s=0.86,
            hmm_gamma=0.40,
            cascade_feature="siglip_desk_minus_off",
            cascade_tau=3.5,
            cascade_max_yaw=24.0,
            metadata={
                "architecture": "Benchmax v2: ResNet50-Gaze + Bi-Directional Carbon Cascade (SigLIP-B/16-224 -> SigLIP-SO400M-384 FP16 top2_mean multi-axis phone/other) + Axes_C11 + gp2 + SymHMM",
                "train_samples": len(y_all),
                "gaze_backbone": "resnet50 (auto CUDA) / mobileone_s0 (CPU fallback)",
                "primary_vlm": "google/siglip-so400m-patch14-384 (FP16, top2_mean, multi-axis phone=[0,2,3] vs other=[1])",
                "secondary_vlm": "google/siglip-base-patch16-224 (4+4 prompts)",
                "loso_2fps_gpu_r50": {
                    "accuracy": 0.9505,
                    "macro_f1": 0.9477,
                    "mcc": 0.8870,
                    "worst_class_f1": 0.9196,
                    "log_loss": 0.1805,
                    "brier_score": 0.0835,
                    "ece": 0.0102,
                    "aurc": 0.02230,
                    "acc_at_95_cov": 0.9671,
                    "macro_roc_auc": 0.9853,
                    "macro_pr_auc": 0.9687,
                },
                "loso_2fps_cpu_m1_fast": {
                    "accuracy": 0.9113,
                    "macro_f1": 0.9034,
                    "mcc": 0.8099,
                    "log_loss": 0.3022,
                    "macro_roc_auc": 0.9646,
                },
            },
        )
        exported.save(args.export_model)
        print(f"[benchmax_v2] exported production multi-axis cascade ({len(y_all)} rows) -> {args.export_model}")
        if args.export_only:
            return 0

    st_m1 = build_continuous_stream_v2(by_clip, gp_2fps, sig224, so_axes, b_idx=0)
    pk_r50 = _make_pack(st_r50)
    pk_m1 = _make_pack(st_m1)

    c7 = TIER2_COMPACT7_GAZE_FEATURE_NAMES
    c8_so = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES
    c8_s2 = c7 + ("siglip224_desk_minus_off",)
    gp2 = ("gaze_dev_pitch", "gaze_pitch_mean_3s")
    c10_s2_gp = c8_s2 + gp2
    c10_min_gp = c7 + ("vlm_min",) + gp2
    c12_dual_min_gp = c8_so + ("siglip224_desk_minus_off", "vlm_min") + gp2

    ax2 = ("vlm_desk_minus_phone", "vlm_desk_minus_other")
    axes_c9 = c7 + ax2
    axes_c11 = axes_c9 + gp2
    axes_c13 = axes_c9 + ("siglip224_desk_minus_off", "vlm_min") + gp2
    axes_c13_mph = axes_c9 + ("siglip224_desk_minus_off", "vlm_min_phone") + gp2
    axes_min_c11 = c7 + ("vlm_desk_minus_other", "vlm_min_phone") + gp2

    std_hmm = [(0.86, 0.40), (0.88, 0.40), (0.92, 0.45), (0.95, 0.50)]
    wide_hmm = [(0.74, 0.55), (0.80, 0.50), (0.84, 0.45), (0.86, 0.40), (0.90, 0.45)]

    specs = [
        ("0. Ref Shipped C8 Cas(t=3)",              pk_r50, [c8_so],                  c8_s2,     std_hmm,  3.0,  0.0),
        ("1. C12_dual_min_gp (t=3, stdHMM)",        pk_r50, [c12_dual_min_gp],        c10_s2_gp, std_hmm,  3.0,  0.0),
        ("2. Bag(C12+C10min) gp Wide LS=0.02 t=3",  pk_r50, [c12_dual_min_gp, c10_min_gp], c10_s2_gp, wide_hmm, 3.0, 0.02),
        ("3. Bag(C12+C10min) gp Wide LS=0.03 t=3",  pk_r50, [c12_dual_min_gp, c10_min_gp], c10_s2_gp, wide_hmm, 3.0, 0.03),
        ("4. Axes(ph+ot) C9 (t=3, stdHMM)",         pk_r50, [axes_c9],                c8_s2,     std_hmm,  3.0,  0.0),
        ("5. Axes(ph+ot)+gp2 C11 (t=3, stdHMM)",    pk_r50, [axes_c11],               c10_s2_gp, std_hmm,  3.0,  0.0),
        ("6. Axes(ph+ot)+s2+min+gp2 C13 stdHMM",    pk_r50, [axes_c13],               c10_s2_gp, std_hmm,  3.0,  0.0),
        ("7. Axes(ph+ot)+s2+min+gp2 C13 WideHMM",   pk_r50, [axes_c13],               c10_s2_gp, wide_hmm, 3.0,  0.0),
        ("8. Axes+s2+min_ph+gp2 C13 stdHMM",        pk_r50, [axes_c13_mph],           c10_s2_gp, std_hmm,  3.0,  0.0),
        ("9. Bag(AxC13+AxMinC11) Wide LS=0.00",     pk_r50, [axes_c13, axes_min_c11], c10_s2_gp, wide_hmm, 3.0,  0.00),
        ("10. Bag(AxC13+AxMinC11) Wide LS=0.02",    pk_r50, [axes_c13, axes_min_c11], c10_s2_gp, wide_hmm, 3.0,  0.02),
        ("11. Bag(AxC13+AxMinC11) Wide LS=0.03",    pk_r50, [axes_c13, axes_min_c11], c10_s2_gp, wide_hmm, 3.0,  0.03),
        ("12. Bag(AxC13+AxMinC11) Wide LS=0.02 t35",pk_r50, [axes_c13, axes_min_c11], c10_s2_gp, wide_hmm, 3.5,  0.02),
        ("13. Bag(AxC13+C10min) Wide LS=0.02 t=3",  pk_r50, [axes_c13, c10_min_gp],   c10_s2_gp, wide_hmm, 3.0,  0.02),
        ("14. Bag(AxC13+C10min) Wide LS=0.03 t=3",  pk_r50, [axes_c13, c10_min_gp],   c10_s2_gp, wide_hmm, 3.0,  0.03),
        ("15. M1(CPU) Fast Sig224+gp (CPU-only)",   pk_m1,  [c10_s2_gp],              c10_s2_gp, wide_hmm, None, 0.0),
        ("16. M1(CPU) Bag(AxC13+C10min) Wide LS02", pk_m1,  [axes_c13, c10_min_gp],   c10_s2_gp, wide_hmm, 3.0,  0.02),
    ]

    hdr = (
        f"{'Benchmax v2 (5-Fold Student LOSO 2fps)':<40} | "
        f"{'Acc':>6} {'MacF1':>6} {'MCC':>6} {'Kappa':>6} {'WrstF1':>6} | "
        f"{'LogLos':>6} {'Brier':>6} {'ECE':>6} {'MCE':>6} {'AURC':>7} {'Acc95':>6} | "
        f"{'mROC':>6} {'mPR':>6} {'bROC':>6} | {'Trn/Std':>11} | "
        f"{'s1':>5} {'s2':>5} {'s4':>5} {'s5':>5} | {'NLLc/NLLe':>11}"
    )
    print("\n" + hdr, flush=True)
    print("-" * len(hdr), flush=True)

    results = []
    for name, pk, hspecs, fast_fn, hgrid, tau, ls in specs:
        rep = eval_variant(name, pk, hspecs, fast_fn, hgrid, tau=tau, ls=ls)
        ov = rep["overall"]; pr = ov["probabilistic"]; ps = rep["per_student"]
        line = (
            f"{name:<40} | "
            f"{ov['accuracy_all']:.4f} {ov['macro_f1_all']:.4f} {ov['mcc']:.4f} {ov['cohen_kappa']:.4f} {ov['worst_class_f1']:.4f} | "
            f"{pr['log_loss']:.4f} {pr['brier_score']:.4f} {pr['ece']:.4f} {pr['mce']:.4f} {pr['aurc']:.5f} {pr['acc_at_95_cov']:.4f} | "
            f"{pr['macro_roc_auc']:.4f} {pr['macro_pr_auc']:.4f} {pr['binary_roc_auc']:.4f} | "
            f"{rep['transition_acc']:.3f}/{rep['steady_acc']:.3f} | "
            f"{ps['s1']:.3f} {ps['s2']:.3f} {ps['s4']:.3f} {ps['s5']:.3f} | "
            f"{pr['nll_correct']:.3f}/{pr['nll_error']:.3f}"
        )
        print(line, flush=True)
        results.append({"name": name, "tau": tau, "ls": ls, "heavy_specs": [list(s) for s in hspecs], "fast": list(fast_fn), "report": rep})

    # Print chosen_params for top 3 GPU variants by (MacF1, -LogLoss)
    gpu_vars = [r for r in results if not r["name"].startswith("15.") and not r["name"].startswith("16.")]
    gpu_vars.sort(key=lambda r: (r["report"]["overall"]["macro_f1_all"], -r["report"]["overall"]["probabilistic"]["log_loss"]), reverse=True)
    print("\n=== TOP 3 GPU VARIANTS CHOSEN PARAMS ===")
    for r in gpu_vars[:3]:
        ov = r["report"]["overall"]; pr = ov["probabilistic"]
        print(f"  {r['name']} -> Acc={ov['accuracy_all']:.4f} MacF1={ov['macro_f1_all']:.4f} LL={pr['log_loss']:.4f} AURC={pr['aurc']:.5f}")
        print(f"     chosen={r['report']['chosen_params']}")

    os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump({"axes_stats": ax_payload["stats"], "variants": results}, fh, indent=2)
    print(f"\nSaved -> {args.out_report} (elapsed={time.perf_counter()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
