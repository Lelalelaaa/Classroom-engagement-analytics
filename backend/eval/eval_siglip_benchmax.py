#!/usr/bin/env python3
"""
Step 1 (Benchmax): High-res SigLIP (224/256/384px) + Rich Prompt Bank + Soft
Aggregation (max / top2_mean / mean / LSE) + Flip-TTA sweep on all 767 labels.

Usage:
  1) Extract raw logits in PyTorch CUDA env (`D:\\miniconda3\\envs\\knee\\python.exe`):
       python eval/eval_siglip_benchmax.py --extract
  2) Evaluate 5-fold Student LOSO CV (`D:\\Intern\\ReLi_Demo\\.venv\\Scripts\\python.exe`):
       python eval/eval_siglip_benchmax.py --eval
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
import pickle
import statistics
import sys
import time
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from eval.annotations import LABEL_TO_STATE, load_annotations               # noqa: E402

CLIP_SOURCES = [
    ("clip0_IMG_6585", r"D:\Intern\IMG_6585.MOV", r"annotations\IMG_6585.csv", True),
    ("clip1_IMG_6586", r"D:\Intern\IMG_6586.MOV", r"annotations\IMG_6586.csv", False),
    ("clip2_IMG_6587", r"D:\Intern\IMG_6587.MOV", r"annotations\IMG_6587.csv", False),
]
CAL_FRAMES_CLIP0 = (0, 30, 60, 90, 120)

DESK_PROMPTS_8 = [
    "a student typing on an open laptop or writing in a notebook at a desk",
    "a student reading a textbook or working on a laptop in class",
    "a student focused on their laptop screen with hands on the keyboard",
    "a student taking notes or reading study materials on a classroom desk",
    "a student working intently on a silver or black open laptop at a desk",
    "a student looking down at an open notebook and writing with a pen",
    "hands typing on a laptop keyboard on a university desk",
    "an open laptop or textbook on a desk with a student studying",
]
OFF_PROMPTS_8 = [
    "a student holding or looking at a smartphone in class",
    "a student distracted, holding a drink cup, or turning away in class",
    "a student holding a phone behind or in front of a laptop",
    "a student checking a mobile phone in class instead of working",
    "a student texting on a cell phone held near a laptop screen",
    "a student leaning back idle, resting, or daydreaming instead of studying",
    "a student talking to a classmate or turning away from the desk and board",
    "a student holding a smartphone in one hand during a lecture",
]
ON_PROMPTS_3 = [
    "a student looking up toward the whiteboard and teacher in class",
    "an attentive student listening upright at a desk facing forward",
    "a student watching the front lecture screen attentively with head up",
]

SIGLIP_SPECS = [
    ("siglip_b16_224",    "google/siglip-base-patch16-224",       32),
    ("siglip_b16_384",    "google/siglip-base-patch16-384",       16),
    ("siglip_so400m_384", "google/siglip-so400m-patch14-384",      8),
]


def _extract_crops() -> list[dict]:
    from PIL import Image, ImageOps

    samples: list[dict] = []
    for clip_id, video_path, csv_path, has_cal in CLIP_SOURCES:
        by_frame = load_annotations(csv_path)
        frame_boxes: dict[int, list[tuple[str, int, int, int, int, str]]] = {}
        for fidx, anns in by_frame.items():
            for ann in anns:
                if ann.label in LABEL_TO_STATE:
                    frame_boxes.setdefault(fidx, []).append(
                        (ann.student_id, ann.x, ann.y, ann.w, ann.h, LABEL_TO_STATE[ann.label])
                    )
        if has_cal and 0 in by_frame:
            cal0 = [
                (ann.student_id, ann.x, ann.y, ann.w, ann.h, "calibration")
                for ann in by_frame[0]
            ]
            for cf in CAL_FRAMES_CLIP0:
                if cf != 0:
                    frame_boxes[cf] = cal0

        target_set = set(frame_boxes.keys())
        max_frame = max(target_set)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open {video_path}")
        print(f"[siglip_benchmax] reading {os.path.basename(video_path)} ({len(target_set)} frames)...", flush=True)
        frame_idx = 0
        while frame_idx <= max_frame:
            if not cap.grab():
                break
            if frame_idx not in target_set:
                frame_idx += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                frame_idx += 1
                continue
            h_fr, w_fr = frame.shape[:2]
            for sid, ax, ay, aw, ah, st_lbl in frame_boxes[frame_idx]:
                x1, x2 = max(0, int(ax - 1.5 * aw)), min(w_fr, int(ax + 2.5 * aw))
                y1, y2 = max(0, int(ay - 0.3 * ah)), min(h_fr, int(ay + 4.5 * ah))
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                samples.append({
                    "clip_id": clip_id,
                    "frame_idx": frame_idx,
                    "student_id": sid,
                    "tag": st_lbl,
                    "orig_pil": pil,
                    "flip_pil": ImageOps.mirror(pil),
                })
            frame_idx += 1
        cap.release()
    return samples


def _forward_batched(model, proc, pils: list, txt_feat, scale: float, bias: float, device: str, dtype, bs: int) -> np.ndarray:
    import torch

    rows = []
    with torch.no_grad():
        for i in range(0, len(pils), bs):
            batch = pils[i:i + bs]
            img_in = proc(images=batch, return_tensors="pt")
            img_in = {k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype) for k, v in img_in.items()}
            img_feat = model.get_image_features(**img_in).float()
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            logits = (img_feat @ txt_feat.T) * scale + bias
            rows.append(logits.detach().cpu().numpy().astype(np.float32))
    return np.vstack(rows)


def extract_benchmax_cache(cache_path: str) -> dict:
    import torch
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    samples = _extract_crops()
    orig_pils = [s["orig_pil"] for s in samples]
    flip_pils = [s["flip_pil"] for s in samples]
    all_prompts = DESK_PROMPTS_8 + OFF_PROMPTS_8 + ON_PROMPTS_3
    n_d, n_o = len(DESK_PROMPTS_8), len(OFF_PROMPTS_8)
    print(f"[siglip_benchmax] extracted {len(samples)} crops; device={device}", flush=True)

    by_model: dict[str, dict[tuple[str, int, str], dict]] = {}
    latency_ms: dict[str, dict[str, float]] = {}

    for key, model_id, bs in SIGLIP_SPECS:
        try:
            print(f"[siglip_benchmax] loading {key} ({model_id}, bs={bs})...", flush=True)
            proc = AutoProcessor.from_pretrained(model_id)
            model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
            with torch.no_grad():
                txt_in = proc(text=all_prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
                txt_feat = model.get_text_features(**txt_in).float()
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 10.0
                bias = float(model.logit_bias.item()) if hasattr(model, "logit_bias") else 0.0

                # Warmup + measure single vs B=2 (orig+flip) single-item latency
                _ = _forward_batched(model, proc, orig_pils[:bs], txt_feat, scale, bias, device, dtype, bs)
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                orig_arr = _forward_batched(model, proc, orig_pils, txt_feat, scale, bias, device, dtype, bs)
                if device == "cuda":
                    torch.cuda.synchronize()
                batch_ms = 1000.0 * (time.perf_counter() - t0) / len(orig_pils)

                flip_arr = _forward_batched(model, proc, flip_pils, txt_feat, scale, bias, device, dtype, bs)

                # Micro-bench B=1 vs B=2 interactive latency
                t_b1 = time.perf_counter()
                for k in range(10):
                    _ = _forward_batched(model, proc, [orig_pils[k]], txt_feat, scale, bias, device, dtype, 1)
                if device == "cuda":
                    torch.cuda.synchronize()
                b1_ms = 1000.0 * (time.perf_counter() - t_b1) / 10.0

                t_b2 = time.perf_counter()
                for k in range(10):
                    _ = _forward_batched(model, proc, [orig_pils[k], flip_pils[k]], txt_feat, scale, bias, device, dtype, 2)
                if device == "cuda":
                    torch.cuda.synchronize()
                b2_ms = 1000.0 * (time.perf_counter() - t_b2) / 10.0

            latency_ms[key] = {"batched_ms": round(batch_ms, 2), "b1_ms": round(b1_ms, 2), "b2_tta_ms": round(b2_ms, 2)}
            by_model[key] = {
                (s["clip_id"], s["frame_idx"], s["student_id"]): {
                    "orig_desk": orig_arr[i, :n_d],
                    "orig_off":  orig_arr[i, n_d:n_d + n_o],
                    "orig_on":   orig_arr[i, n_d + n_o:],
                    "flip_desk": flip_arr[i, :n_d],
                    "flip_off":  flip_arr[i, n_d:n_d + n_o],
                    "flip_on":   flip_arr[i, n_d + n_o:],
                }
                for i, s in enumerate(samples)
            }
            print(f"[siglip_benchmax] {key}: batched={batch_ms:.2f}ms/crop, B=1={b1_ms:.2f}ms, B=2(TTA)={b2_ms:.2f}ms", flush=True)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[siglip_benchmax] SKIPPED {key} ({model_id}): {exc}", flush=True)

    payload = {"by_model": by_model, "latency_ms": latency_ms, "device": device}
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[siglip_benchmax] saved -> {cache_path} ({list(by_model.keys())})", flush=True)
    return payload


def _agg(vec: np.ndarray, mode: str) -> float:
    if mode == "max":
        return float(np.max(vec))
    if mode == "top2_mean":
        s = np.sort(vec)
        return float(np.mean(s[-min(2, len(s)):]))
    if mode == "mean":
        return float(np.mean(vec))
    if mode == "lse":
        m = float(np.max(vec))
        return m + float(np.log(np.mean(np.exp(vec - m))))
    raise ValueError(mode)


def _score_rec(rec: dict, n_prompts: int, agg: str, tta: bool) -> tuple[float, float]:
    def pair_vals(d_vec, o_vec, on_vec):
        d = _agg(d_vec[:n_prompts], agg)
        o = _agg(o_vec[:n_prompts], agg)
        on = _agg(on_vec, agg)
        return d - o, on - o

    d1, o1 = pair_vals(rec["orig_desk"], rec["orig_off"], rec["orig_on"])
    if not tta:
        return d1, o1
    d2, o2 = pair_vals(rec["flip_desk"], rec["flip_off"], rec["flip_on"])
    return 0.5 * (d1 + d2), 0.5 * (o1 + o2)


def run_eval(cache_path: str, out_report: str) -> int:
    import eval.train_tier2 as tt2
    globals()["RawObs"] = tt2.RawObs
    from app.config import settings
    from app.pipeline.attention_classifier import (
        DEFAULT_CLASSES,
        TIER2_COMPACT7_GAZE_FEATURE_NAMES,
        TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
        TabularAttentionClassifier,
        fit_logreg,
        smooth_class_probs,
    )
    from app.pipeline.engagement_engine import AttentionConfig, AttentionEngine, StudentAttention
    from app.pipeline.head_pose import HeadPose
    from eval.metrics import Scorer

    with open(r"eval\out\full3_scrfd_cache.pkl", "rb") as fh:
        by_clip, _ = pickle.load(fh)
    with open(r"eval\out\full3_gaze_2fps_cache.pkl", "rb") as fh:
        gp_2fps = pickle.load(fh)["gaze_by_key"]

    class _CompatUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if module.startswith("numpy._core"):
                module = "numpy.core" + module[len("numpy._core"):]
            return super().find_class(module, name)

    with open(cache_path, "rb") as fh:
        bm = _CompatUnpickler(fh).load()

    by_model = bm["by_model"]
    ann_by_clip = {cid: set(load_annotations(csv_p).keys()) for cid, _, csv_p, _ in CLIP_SOURCES}
    ema_alpha = tt2._ema_alpha_for_fps(2.0)

    # Precompute Compact-7 base rows once (shared across all VLM specs!) with 2fps ResNet50 gaze
    dummy_c8 = TabularAttentionClassifier(
        "logreg", list(DEFAULT_CLASSES), list(TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES),
        np.zeros(8), np.ones(8), {"W": np.zeros((8, 3)), "b": np.zeros(3)},
    )
    cfg = replace(AttentionConfig.from_settings(settings), ema_alpha=ema_alpha, min_face_px_for_gaze=40, classifier_path="")
    base_rows: list[tuple[tt2.FeatureRow, str, int, Optional[str], bool]] = []
    shared_refs = []
    for clip_idx, (clip_id, (obs_list, cal_sec)) in enumerate(by_clip.items()):
        group_map = tt2._assign_clip_groups(obs_list, shared_students=True)
        engine = AttentionEngine(replace(cfg, calibration_seconds=cal_sec), classifier=dummy_c8)
        first_t = obs_list[0].t if obs_list else 0.0
        cal_xs: dict[int, list[float]] = {}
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
                            shared_refs.append((statistics.median(cal_xs[tid]), st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch))
            if cal_end is None and shared_refs:
                ex = engine.students.get(obs.track_id)
                if ex is None or not ex.is_calibrated:
                    _, rp, rnx, rny, rgp = min(shared_refs, key=lambda sr: abs(obs.x_center - sr[0]))
                    st = engine.students.setdefault(obs.track_id, StudentAttention(track_id=obs.track_id))
                    st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch = rp, rnx, rny, rgp
            rp_raw = obs.mp_pose if obs.mp_pose is not None else obs.rtm_pose
            pose = None if rp_raw is None else HeadPose(*rp_raw)
            gpair = gp_2fps.get((clip_id, obs.frame_idx, obs.track_id))
            use_g = None if gpair is None else gpair[1]  # ResNet50 2-fps gaze
            _, feats = engine.extract_features(obs.track_id, obs.t, pose, use_g, obs.face_px, obs.yunet_geom)
            if cal_end is not None:
                cal_xs.setdefault(obs.track_id, []).append(obs.x_center)
                continue
            if obs.truth in LABEL_TO_STATE and feats is not None:
                cg = engine.is_clear_on_task_for_carbon_gate(obs.track_id)
                fr = tt2.FeatureRow(group_map[idx], LABEL_TO_STATE[obs.truth], obs.face_px, obs.row, True, feats, obs.track_id, obs.t, clip_id)
                base_rows.append((fr, clip_id, obs.frame_idx, obs.student_id, cg))

    c7 = TIER2_COMPACT7_GAZE_FEATURE_NAMES
    c8 = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES

    def eval_vlm_spec(model_key: str, n_p: int, agg: str, tta: bool, two_margin: bool) -> dict:
        md = by_model[model_key]
        rows: list[tt2.FeatureRow] = []
        for fr, cid, fidx, sid, cg in base_rows:
            f = dict(fr.features)
            rec = md.get((cid, fidx, sid)) if sid else None
            if rec is not None and not cg:
                d_m_o, on_m_o = _score_rec(rec, n_p, agg, tta)
            else:
                d_m_o, on_m_o = 0.0, 0.0
            f["vlm_desk_minus_off"] = d_m_o
            f["vlm_on_minus_off"] = on_m_o
            rows.append(replace(fr, features=f))

        fnames = c8 + ("vlm_on_minus_off",) if two_margin else c8
        folds = sorted({r.group_id for r in rows})
        out_probs: list[Optional[dict[str, float]]] = [None] * len(rows)
        for held in folds:
            tr_idx = [i for i, r in enumerate(rows) if r.group_id != held]
            va_idx = [i for i, r in enumerate(rows) if r.group_id == held]
            inner_g = sorted({rows[i].group_id for i in tr_idx})
            best_l2, best_sc = 3.0, -1e9
            for l2 in (0.5, 1.0, 3.0, 10.0):
                sc_in = Scorer()
                for ig in inner_g:
                    itr = [rows[i] for i in tr_idx if rows[i].group_id != ig]
                    iva = [rows[i] for i in tr_idx if rows[i].group_id == ig]
                    X_tr, y_tr = tt2._to_matrix(itr, fnames)
                    clf = fit_logreg(X_tr, y_tr, feature_names=fnames, classes=DEFAULT_CLASSES, l2=l2)
                    ema_st = {}
                    for r in iva:
                        k = (r.clip_id, r.group_id, r.track_id)
                        p = smooth_class_probs(ema_st.get(k), clf.predict_proba(r.features), ema_alpha)
                        ema_st[k] = p
                        sc_in.add(r.truth_state, max(p.items(), key=lambda kv: kv[1])[0], r.face_px, r.row, r.detected, probs=p)
                ov = sc_in.report()["overall"]
                sc_v = (ov["macro_f1_all"] or 0.0) - 0.15 * ov["probabilistic"]["log_loss"]
                if sc_v > best_sc:
                    best_sc, best_l2 = sc_v, l2
            X_tr, y_tr = tt2._to_matrix([rows[i] for i in tr_idx], fnames)
            clf = fit_logreg(X_tr, y_tr, feature_names=fnames, classes=DEFAULT_CLASSES, l2=best_l2)
            ema_st = {}
            for i in va_idx:
                r = rows[i]; k = (r.clip_id, r.group_id, r.track_id)
                p = smooth_class_probs(ema_st.get(k), clf.predict_proba(r.features), ema_alpha)
                ema_st[k] = p; out_probs[i] = p

        sc = Scorer(); by_st = {}
        for r, p in zip(rows, out_probs):
            assert p is not None
            pr = max(p.items(), key=lambda kv: kv[1])[0]
            sc.add(r.truth_state, pr, r.face_px, r.row, r.detected, probs=p)
            by_st.setdefault(r.group_id, Scorer()).add(r.truth_state, pr, r.face_px, r.row, r.detected, probs=p)
        rep = sc.report()
        rep["per_student"] = {k: v.report()["overall"]["macro_f1_all"] for k, v in sorted(by_st.items())}
        return rep

    print(f"[siglip_benchmax] GPU latencies: {bm['latency_ms']}")
    hdr = f"{'Model/Prompts/Agg/TTA':<42} | {'Acc':>6} {'MacF1':>6} {'MCC':>6} | {'LogLos':>6} {'Brier':>6} {'ECE':>6} | {'mROC':>6} {'mPR':>6} {'bROC':>6} | {'s1':>5} {'s2':>5} {'s4':>5} {'s5':>5}"
    print(hdr)
    print("-" * len(hdr))
    results = []
    for mk in by_model:
        configs = [
            (2, "max", False, False),
            (4, "max", False, False),
            (8, "max", False, False),
            (4, "top2_mean", False, False),
            (8, "top2_mean", False, False),
            (4, "lse", False, False),
            (8, "lse", False, False),
            (4, "max", True, False),
            (8, "top2_mean", True, False),
            (4, "max", False, True),
        ]
        for np_, agg, tta, twom in configs:
            tag = f"{mk} p={np_} {agg}" + (" +TTA" if tta else "") + (" +2M" if twom else "")
            rep = eval_vlm_spec(mk, np_, agg, tta, twom)
            ov = rep["overall"]; pr = ov["probabilistic"]; ps = rep["per_student"]
            print(
                f"{tag:<42} | {ov['accuracy_all']:.4f} {ov['macro_f1_all']:.4f} {ov['mcc']:.4f} | "
                f"{pr['log_loss']:.4f} {pr['brier_score']:.4f} {pr['ece']:.4f} | "
                f"{pr['macro_roc_auc']:.4f} {pr['macro_pr_auc']:.4f} {pr['binary_roc_auc']:.4f} | "
                f"{ps['s1']:.3f} {ps['s2']:.3f} {ps['s4']:.3f} {ps['s5']:.3f}"
            )
            results.append({"name": tag, "model_key": mk, "n_prompts": np_, "agg": agg, "tta": tta, "two_margin": twom, "report": rep})

    os.makedirs(os.path.dirname(out_report) or ".", exist_ok=True)
    with open(out_report, "w", encoding="utf-8") as fh:
        json.dump({"latency_ms": bm["latency_ms"], "variants": results}, fh, indent=2)
    print(f"Saved -> {out_report}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--cache", default=r"eval\out\full3_siglip_benchmax_cache.pkl")
    parser.add_argument("--out-report", default=r"eval\out\siglip_benchmax_report.json")
    args = parser.parse_args()
    if args.extract:
        extract_benchmax_cache(args.cache)
    if args.eval or not args.extract:
        return run_eval(args.cache, args.out_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
