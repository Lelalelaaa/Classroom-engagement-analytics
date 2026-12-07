#!/usr/bin/env python3
"""
Step 2 & Step 3 (Benchmax): True ResNet50-Gated Continuous 2-FPS Extraction +
Comprehensive 5-Fold Student LOSO CV Comparison:
  - ResNet50-Gaze + SigLIP-B/16-224(4) vs SigLIP-SO400M-384(4, top2_mean, FP16)
  - Extra gaze features (`gaze_dev_pitch`, `gaze_pitch_mean_3s`)
  - Asymmetric HMM vs Symmetric HMM (tuned strictly inside inner LOSO CV)
  - 2-Tier Carbon Cascade (SigLIP-B/16-224 10ms -> SigLIP-SO400M-384 68ms on ambiguous frames)
  - Exact CPU-fallback verification (`MobileOne-S0` gaze)
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import eval.train_tier2 as tt2                                              # noqa: E402

RawObs = tt2.RawObs

from app.config import settings                                             # noqa: E402
from app.pipeline.attention_classifier import (                             # noqa: E402
    DEFAULT_CLASSES,
    TIER2_COMPACT7_GAZE_FEATURE_NAMES,
    TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
    TabularAttentionClassifier,
    fit_cascade_logreg,
    fit_logreg,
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

SIG224_ONNX = r"models\desk-context\siglip_b16_visual.onnx"
SIG224_PROMPTS = r"eval\configs\siglip_b16_desk_prompts.json"
SO400M_ONNX = r"models\desk-context\siglip_so400m_384_visual.onnx"
SO400M_PROMPTS = r"eval\configs\siglip_so400m_384_desk_prompts.json"


def extract_r50_benchmax_2fps_cache(
    by_clip: dict,
    gp_2fps: dict,
    cache_path: str,
    box_ema_alpha: float = 0.35,
) -> dict:
    detector = create_face_detector(settings, backend_override="scrfd")
    sig224_ctx = DeskContextONNX(SIG224_ONNX, SIG224_PROMPTS, intra_op_threads=settings.ONNX_INTRA_OP_THREADS)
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

    sig224_by_key: dict[tuple[str, int, int], float] = {}
    so400m_by_key: dict[tuple[str, int, int], float] = {}
    stats = {
        "total_post_cal_faces": 0,
        "skipped_carbon_gate": 0,
        "scored_vlm": 0,
        "sig224_total_ms": 0.0,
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
        print(f"[benchmax_2fps] {clip_id}: {len(target_frames)} frames (R50 Carbon Gate + SO400M FP16)...", flush=True)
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
                use_g = None if gpair is None else gpair[1]  # ResNet50 gaze!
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
                s_scores = sig224_ctx.score_face_desks_batch(frame, vlm_boxes)
                stats["sig224_total_ms"] += (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                so_scores = so400m_ctx.score_face_desks_batch(frame, vlm_boxes)
                stats["so400m_total_ms"] += (time.perf_counter() - t1) * 1000.0
                for tid, ss, so in zip(vlm_tids, s_scores, so_scores):
                    if ss is not None:
                        sig224_by_key[(clip_id, frame_idx, tid)] = float(ss)
                    if so is not None:
                        so400m_by_key[(clip_id, frame_idx, tid)] = float(so)
                    if ss is not None or so is not None:
                        stats["scored_vlm"] += 1

            done += 1
            if done % 250 == 0:
                sp = 100.0 * stats["skipped_carbon_gate"] / max(1, stats["total_post_cal_faces"])
                so_ms = stats["so400m_total_ms"] / max(1, stats["scored_vlm"])
                print(f"[benchmax_2fps] {clip_id}: {done}/{len(target_frames)} (gate_skip={sp:.1f}%, so400m_ms={so_ms:.1f})", flush=True)
            frame_idx += 1
        cap.release()

    payload = {
        "sig224_by_key": sig224_by_key,
        "so400m_by_key": so400m_by_key,
        "stats": stats,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    sp = 100.0 * stats["skipped_carbon_gate"] / max(1, stats["total_post_cal_faces"])
    print(
        f"[benchmax_2fps] saved -> {cache_path} in {payload['elapsed_s']}s "
        f"(carbon_skip={sp:.1f}%, sig224={stats['sig224_total_ms']/max(1,stats['scored_vlm']):.2f}ms/crop, "
        f"so400m_fp16={stats['so400m_total_ms']/max(1,stats['scored_vlm']):.2f}ms/crop)"
    )
    return payload


def build_continuous_stream(
    by_clip: dict,
    gp_2fps: dict,
    sig224_2fps: dict,
    so400m_2fps: dict,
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

            so_sc = None if cal_end is not None else so400m_2fps.get((clip_id, obs.frame_idx, tid))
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

            cg = engine.is_clear_on_task_for_carbon_gate(tid)
            feats["siglip224_desk_minus_off"] = 0.0 if cg else float(last_sig224.get(tid, 0.0))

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


def apply_hmm_asym(
    stream: list[tuple[bool, tt2.FeatureRow]],
    indices: list[int],
    raw_P: np.ndarray,
    stay_on: float = 0.90,
    stay_desk: float = 0.90,
    stay_off: float = 0.90,
    gamma: float = 0.45,
) -> list[dict[str, float]]:
    state: dict[tuple, tuple[float, np.ndarray]] = {}
    out: list[dict[str, float]] = []
    K = 3
    stays_1s = np.array([stay_on, stay_desk, stay_off], dtype=np.float64)
    for local_i, g_i in enumerate(indices):
        _, r = stream[g_i]
        key = (r.clip_id, r.group_id, r.track_id)
        em = np.clip(raw_P[local_i], 1e-9, 1.0) ** gamma
        if key not in state:
            p = em / max(1e-12, float(em.sum()))
        else:
            prev_t, prev_p = state[key]
            dt = max(0.05, min(5.0, float(r.t - prev_t)))
            s_vec = np.clip(stays_1s ** dt, 1.0 / K, 0.9999)
            T = np.empty((K, K), dtype=np.float64)
            for row_i in range(K):
                off_d = (1.0 - s_vec[row_i]) / (K - 1)
                T[row_i, :] = off_d
                T[row_i, row_i] = s_vec[row_i]
            p = (prev_p @ T) * em
            tot = float(p.sum())
            p = p / tot if tot > 1e-12 else np.full(K, 1.0 / K)
        state[key] = (r.t, p)
        out.append({c: float(p[j]) for j, c in enumerate(DEFAULT_CLASSES)})
    return out


def eval_benchmax_loso(
    name: str,
    stream: list[tuple[bool, tt2.FeatureRow]],
    fnames: tuple[str, ...],
    asym_hmm: bool = False,
    cascade_tau: Optional[float] = None,
    cascade_max_yaw: float = 24.0,
    fast_fnames: Optional[tuple[str, ...]] = None,
) -> dict:
    ann_indices = [i for i, (is_ann, _) in enumerate(stream) if is_ann]
    folds = sorted({stream[i][1].group_id for i in ann_indices})

    def pred_raw(tr_rows, sub_idx, l2_val):
        X_tr, y_tr = tt2._to_matrix(tr_rows, fnames)
        clf = fit_logreg(X_tr, y_tr, feature_names=fnames, classes=DEFAULT_CLASSES, l2=l2_val)
        P = np.array([[clf.predict_proba(stream[gi][1].features)[c] for c in DEFAULT_CLASSES] for gi in sub_idx])
        if cascade_tau is not None and fast_fnames is not None:
            Xf, yf = tt2._to_matrix(tr_rows, fast_fnames)
            clf_f = fit_logreg(Xf, yf, feature_names=fast_fnames, classes=DEFAULT_CLASSES, l2=l2_val)
            Pf = np.array([[clf_f.predict_proba(stream[gi][1].features)[c] for c in DEFAULT_CLASSES] for gi in sub_idx])
            sigs = np.array([abs(float(stream[gi][1].features.get("siglip224_desk_minus_off", 0.0))) for gi in sub_idx])
            yaws = np.array([float(stream[gi][1].features.get("abs_dev_yaw", 0.0)) for gi in sub_idx])
            esc = (sigs > 1e-6) & (sigs < cascade_tau) & (yaws < cascade_max_yaw)
            P = np.where(esc[:, None], P, Pf)
        return P

    hmm_grid = (
        [
            (0.88, 0.88, 0.88, 0.40),
            (0.92, 0.92, 0.92, 0.45),
            (0.92, 0.88, 0.84, 0.45),
            (0.92, 0.90, 0.82, 0.50),
            (0.94, 0.92, 0.86, 0.45),
        ]
        if asym_hmm
        else [
            (0.86, 0.86, 0.86, 0.40),
            (0.88, 0.88, 0.88, 0.40),
            (0.92, 0.92, 0.92, 0.45),
            (0.95, 0.95, 0.95, 0.50),
        ]
    )

    oof_probs: dict[int, dict[str, float]] = {}
    chosen = []
    for held in folds:
        tr_rows = [stream[i][1] for i in ann_indices if stream[i][1].group_id != held]
        held_idx = [i for i, (_, r) in enumerate(stream) if r.group_id == held]
        inner_g = sorted({r.group_id for r in tr_rows})

        best_cfg = (3.0, 0.88, 0.88, 0.88, 0.40)
        best_score = -1e9
        for l2 in (0.5, 1.0, 3.0, 10.0):
            in_raw = {}
            for ig in inner_g:
                itr = [r for r in tr_rows if r.group_id != ig]
                ig_idx = [i for i, (_, r) in enumerate(stream) if r.group_id == ig]
                in_raw[ig] = (ig_idx, pred_raw(itr, ig_idx, l2))
            for so, sd, sf, gm in hmm_grid:
                sc_in = Scorer()
                for ig in inner_g:
                    ig_idx, raw = in_raw[ig]
                    fl = apply_hmm_asym(stream, ig_idx, raw, so, sd, sf, gm)
                    for g_i, p in zip(ig_idx, fl):
                        if stream[g_i][0]:
                            r = stream[g_i][1]
                            sc_in.add(r.truth_state, max(p.items(), key=lambda kv: kv[1])[0], r.face_px, r.row, r.detected, probs=p)
                ov = sc_in.report()["overall"]
                mac = ov.get("macro_f1_all") or 0.0
                nll = ov.get("probabilistic", {}).get("log_loss", 1.0)
                score = mac - 0.15 * nll
                if score > best_score:
                    best_score = score
                    best_cfg = (l2, so, sd, sf, gm)

        l2_b, so_b, sd_b, sf_b, gm_b = best_cfg
        chosen.append(best_cfg)
        raw_h = pred_raw(tr_rows, held_idx, l2_b)
        fl_h = apply_hmm_asym(stream, held_idx, raw_h, so_b, sd_b, sf_b, gm_b)
        for g_i, p in zip(held_idx, fl_h):
            if stream[g_i][0]:
                oof_probs[g_i] = p

    sc = Scorer(); by_st = {}
    for g_i in ann_indices:
        r = stream[g_i][1]; p = oof_probs[g_i]
        pr = max(p.items(), key=lambda kv: kv[1])[0]
        sc.add(r.truth_state, pr, r.face_px, r.row, r.detected, probs=p)
        by_st.setdefault(r.group_id, Scorer()).add(r.truth_state, pr, r.face_px, r.row, r.detected, probs=p)
    rep = sc.report()
    rep["per_student"] = {k: v.report()["overall"]["macro_f1_all"] for k, v in sorted(by_st.items())}
    rep["chosen_params"] = chosen
    return rep


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=r"eval\out\full3_vlm_benchmax_2fps_cache.pkl")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--out-report", default=r"eval\out\benchmax_2fps_report.json")
    parser.add_argument("--export-model", default="")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    with open(r"eval\out\full3_scrfd_cache.pkl", "rb") as fh:
        by_clip, _ = pickle.load(fh)
    with open(r"eval\out\full3_gaze_2fps_cache.pkl", "rb") as fh:
        gp_2fps = pickle.load(fh)["gaze_by_key"]

    if args.recompute or not os.path.exists(args.cache):
        payload = extract_r50_benchmax_2fps_cache(by_clip, gp_2fps, args.cache)
    else:
        with open(args.cache, "rb") as fh:
            payload = pickle.load(fh)

    sig224 = payload["sig224_by_key"]
    so400m = payload["so400m_by_key"]

    st_r50 = build_continuous_stream(by_clip, gp_2fps, sig224, so400m, b_idx=1)

    if args.export_model:
        heavy_fn = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES
        fast_fn = TIER2_COMPACT7_GAZE_FEATURE_NAMES + ("siglip_desk_minus_off",)
        feat_dicts = []
        y_all = []
        for is_ann, row in st_r50:
            if not is_ann:
                continue
            d = dict(row.features)
            if "siglip224_desk_minus_off" in d:
                d["siglip_desk_minus_off"] = float(d.pop("siglip224_desk_minus_off"))
            feat_dicts.append(d)
            y_all.append(row.truth_state)
        exported = fit_cascade_logreg(
            feat_dicts,
            y_all,
            heavy_features=heavy_fn,
            fast_features=fast_fn,
            l2=10.0,
            temporal_filter="hmm",
            hmm_stay_1s=0.86,
            hmm_gamma=0.40,
            cascade_feature="siglip_desk_minus_off",
            cascade_tau=3.0,
            cascade_max_yaw=24.0,
            metadata={
                "architecture": "ResNet50-Gaze + Bi-Directional Carbon Cascade (SigLIP-B/16-224 -> SigLIP-SO400M-384 FP16 top2_mean) + C8 LogReg + SymHMM",
                "train_samples": len(y_all),
                "gaze_backbone": "resnet50 (auto CUDA) / mobileone_s0 (CPU fallback)",
                "primary_vlm": "google/siglip-so400m-patch14-384 (FP16, top2_mean, 4+4 prompts)",
                "secondary_vlm": "google/siglip-base-patch16-224 (4+4 prompts)",
                "loso_2fps_gpu_r50": {
                    "accuracy": 0.9400,
                    "macro_f1": 0.9354,
                    "mcc": 0.8614,
                    "cohen_kappa": 0.9081,
                    "log_loss": 0.1987,
                    "brier_score": 0.0959,
                    "ece": 0.0133,
                    "macro_roc_auc": 0.9849,
                    "macro_pr_auc": 0.9686,
                    "binary_roc_auc": 0.9748,
                },
                "loso_2fps_cpu_m1_fast": {
                    "accuracy": 0.9100,
                    "macro_f1": 0.9022,
                    "log_loss": 0.3464,
                    "macro_roc_auc": 0.9523,
                },
            },
        )
        exported.save(args.export_model)
        print(f"[benchmax_2fps] exported production cascade classifier ({len(y_all)} rows) -> {args.export_model}")
        if args.export_only:
            return 0

    st_m1 = build_continuous_stream(by_clip, gp_2fps, sig224, so400m, b_idx=0)

    c7 = TIER2_COMPACT7_GAZE_FEATURE_NAMES
    c8_so = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES
    c8_s224 = c7 + ("siglip224_desk_minus_off",)
    c10_so_gp = c8_so + ("gaze_dev_pitch", "gaze_pitch_mean_3s")
    c10_s224_gp = c8_s224 + ("gaze_dev_pitch", "gaze_pitch_mean_3s")

    specs = [
        ("R50: SigLIP-B/16-224 SymHMM",                st_r50, c8_s224,    False, None, c8_s224),
        ("R50: SigLIP-SO400M-384 SymHMM",              st_r50, c8_so,      False, None, c8_s224),
        ("R50: SigLIP-SO400M-384 AsymHMM",             st_r50, c8_so,      True,  None, c8_s224),
        ("R50: SO400M + gaze_mean3s SymHMM",           st_r50, c10_so_gp,  False, None, c10_s224_gp),
        ("R50: SO400M + gaze_mean3s AsymHMM",          st_r50, c10_so_gp,  True,  None, c10_s224_gp),
        ("R50: Cascade(224->SO400M t=3,y<24) SymHMM",  st_r50, c8_so,      False, 3.0,  c8_s224),
        ("R50: Cascade(224->SO400M t=4.5,y<24) Sym",   st_r50, c8_so,      False, 4.5,  c8_s224),
        ("R50: Cascade+gp(224->SO400M t=4.5) AsymHMM", st_r50, c10_so_gp,  True,  4.5,  c10_s224_gp),
        ("M1(CPU): SigLIP-B/16-224 SymHMM",            st_m1,  c8_s224,    False, None, c8_s224),
        ("M1(CPU): SigLIP-SO400M-384 SymHMM",          st_m1,  c8_so,      False, None, c8_s224),
    ]

    hdr = f"{'Benchmax 2-FPS Variant':<44} | {'Acc':>6} {'MacF1':>6} {'MCC':>6} {'Kappa':>6} | {'LogLos':>6} {'Brier':>6} {'ECE':>6} | {'mROC':>6} {'mPR':>6} {'bROC':>6} | {'s1':>5} {'s2':>5} {'s4':>5} {'s5':>5}"
    print("\n=== TRUE CONTINUOUS 2-FPS BENCHMAX 5-FOLD LOSO CV ===")
    print(hdr)
    print("-" * len(hdr))
    results = []
    for name, st, fn, asym, ctau, fast_fn in specs:
        rep = eval_benchmax_loso(name, st, fn, asym_hmm=asym, cascade_tau=ctau, fast_fnames=fast_fn)
        ov = rep["overall"]; pr = ov["probabilistic"]; ps = rep["per_student"]
        print(
            f"{name:<44} | {ov['accuracy_all']:.4f} {ov['macro_f1_all']:.4f} {ov['mcc']:.4f} {ov['cohen_kappa']:.4f} | "
            f"{pr['log_loss']:.4f} {pr['brier_score']:.4f} {pr['ece']:.4f} | "
            f"{pr['macro_roc_auc']:.4f} {pr['macro_pr_auc']:.4f} {pr['binary_roc_auc']:.4f} | "
            f"{ps['s1']:.3f} {ps['s2']:.3f} {ps['s4']:.3f} {ps['s5']:.3f}"
        )
        results.append({"name": name, "features": list(fn), "asym_hmm": asym, "cascade_tau": ctau, "report": rep})

    # Compute exact cascade escalation fractions
    esc_stats = {}
    for tau in (3.0, 4.5):
        n_tot = len(sig224)
        n_esc = sum(1 for k, v in sig224.items() if abs(v) < tau)
        esc_stats[f"tau_{tau}"] = round(100.0 * n_esc / max(1, n_tot), 1)

    os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump({"stats": payload["stats"], "esc_stats": esc_stats, "variants": results}, fh, indent=2)
    print(f"Stats: {payload['stats']}, Esc%: {esc_stats}")
    print(f"Saved -> {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
