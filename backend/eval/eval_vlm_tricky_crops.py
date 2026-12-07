#!/usr/bin/env python3
"""
Step 3A: Tricky Multi-Crop & Higher-Res VLM Sweep on RTX 4050.

Two-step CLI so PyTorch/HF extraction and Scorer LOSO CV run cleanly in their
respective environments:
  1) GPU extraction (`D:\\miniconda3\\envs\\knee\\python.exe`):
       python eval/eval_vlm_tricky_crops.py --extract
  2) Probabilistic + Classification 5-fold LOSO CV (`D:\\Intern\\ReLi_Demo\\.venv\\Scripts\\python.exe`):
       python eval/eval_vlm_tricky_crops.py --eval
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

DESK_PROMPTS_2 = [
    "a student typing on an open laptop or writing in a notebook at a desk",
    "a student reading a textbook or working on a laptop in class",
]
OFF_PROMPTS_2 = [
    "a student holding or looking at a smartphone in class",
    "a student distracted, holding a drink cup, or turning away in class",
]
DESK_PROMPTS_4 = DESK_PROMPTS_2 + [
    "a student focused on their laptop screen with hands on the keyboard",
    "a student taking notes or reading study materials on a classroom desk",
]
OFF_PROMPTS_4 = OFF_PROMPTS_2 + [
    "a student holding a phone behind or in front of a laptop",
    "a student checking a mobile phone in class instead of working",
]


def _extract_crops() -> list[dict]:
    from PIL import Image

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
            raise SystemExit(f"Cannot open video: {video_path}")
        print(f"[vlm_tricky] reading {os.path.basename(video_path)} ({len(target_set)} frames)...", flush=True)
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
                # Standard crop
                sx1, sx2 = max(0, int(ax - 1.5 * aw)), min(w_fr, int(ax + 2.5 * aw))
                sy1, sy2 = max(0, int(ay - 0.3 * ah)), min(h_fr, int(ay + 4.5 * ah))
                sc = frame[sy1:sy2, sx1:sx2]
                # Tight lower-desk / hands crop
                tx1, tx2 = max(0, int(ax - 1.2 * aw)), min(w_fr, int(ax + 2.2 * aw))
                ty1, ty2 = max(0, int(ay + 0.8 * ah)), min(h_fr, int(ay + 4.5 * ah))
                tc = frame[ty1:ty2, tx1:tx2]
                if sc.size == 0 or tc.size == 0:
                    continue
                samples.append({
                    "clip_id": clip_id,
                    "frame_idx": frame_idx,
                    "student_id": sid,
                    "tag": st_lbl,
                    "std_pil": Image.fromarray(cv2.cvtColor(sc, cv2.COLOR_BGR2RGB)),
                    "tight_pil": Image.fromarray(cv2.cvtColor(tc, cv2.COLOR_BGR2RGB)),
                })
            frame_idx += 1
        cap.release()
    return samples


def _score_model_on_pils(
    key: str,
    model_id: str,
    pils: list,
    device: str,
    dtype,
    batch_size: int = 16,
) -> tuple[list[dict[str, float]], float]:
    import torch
    from transformers import AutoModel, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    pad_arg = "max_length" if "siglip" in model_id.lower() else True
    all_prompts = DESK_PROMPTS_4 + OFF_PROMPTS_4
    n_d4 = len(DESK_PROMPTS_4)
    scores: list[dict[str, float]] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        txt_in = proc(text=all_prompts, padding=pad_arg, truncation=True, return_tensors="pt").to(device)
        txt_feat = model.get_text_features(**txt_in).float()
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
        scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 10.0
        bias = float(model.logit_bias.item()) if hasattr(model, "logit_bias") else 0.0

        for i in range(0, len(pils), batch_size):
            batch = pils[i:i + batch_size]
            img_in = proc(images=batch, return_tensors="pt")
            img_in = {k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype) for k, v in img_in.items()}
            img_feat = model.get_image_features(**img_in).float()
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            logits = (img_feat @ txt_feat.T) * scale + bias
            arr = logits.detach().cpu().numpy()
            for row in arr:
                d4 = row[:n_d4]
                o4 = row[n_d4:]
                scores.append({
                    "desk_max_2": float(np.max(d4[:2])),
                    "off_max_2": float(np.max(o4[:2])),
                    "desk_max_4": float(np.max(d4)),
                    "off_max_4": float(np.max(o4)),
                })
    ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(pils))
    del model
    if device == "cuda":
        import torch
        torch.cuda.empty_cache()
    return scores, round(ms, 2)


def extract_tricky_cache(cache_path: str) -> dict:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    samples = _extract_crops()
    std_pils = [s["std_pil"] for s in samples]
    tight_pils = [s["tight_pil"] for s in samples]
    print(f"[vlm_tricky] {len(samples)} crops ready (device={device})", flush=True)

    specs = [
        ("clip_l14_tight",  "openai/clip-vit-large-patch14",      tight_pils, 24),
        ("siglip_b16_tight","google/siglip-base-patch16-224",      tight_pils, 32),
        ("clip_l14_336_std","openai/clip-vit-large-patch14-336",  std_pils,   12),
        ("siglip2_b16_std", "google/siglip2-base-patch16-224",     std_pils,   32),
        ("siglip_so400m_std","google/siglip-so400m-patch14-384",   std_pils,    8),
    ]
    by_model: dict[str, dict[tuple[str, int, str], dict[str, float]]] = {}
    latency_ms: dict[str, float] = {}

    for key, model_id, pils, bs in specs:
        try:
            print(f"[vlm_tricky] scoring {key} ({model_id})...", flush=True)
            sc_list, ms = _score_model_on_pils(key, model_id, pils, device, dtype, batch_size=bs)
            latency_ms[key] = ms
            by_model[key] = {
                (s["clip_id"], s["frame_idx"], s["student_id"]): sc
                for s, sc in zip(samples, sc_list)
            }
            print(f"[vlm_tricky] {key}: {ms:.2f} ms/crop", flush=True)
        except Exception as exc:
            print(f"[vlm_tricky] SKIPPED {key} ({model_id}): {exc}", flush=True)

    payload = {"by_model": by_model, "latency_ms": latency_ms, "device": device}
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[vlm_tricky] saved -> {cache_path} ({list(by_model.keys())})", flush=True)
    return payload


def run_eval(cache_path: str, out_report: str) -> int:
    import eval.train_tier2 as tt2
    globals()["RawObs"] = tt2.RawObs
    from app.config import settings
    from app.pipeline.attention_classifier import (
        DEFAULT_CLASSES,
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
    with open(r"eval\out\full3_vlm_backbones_cache.pkl", "rb") as fh:
        vlm_bb = pickle.load(fh)["by_model"]
    with open(cache_path, "rb") as fh:
        tricky = pickle.load(fh)

    t_models = tricky["by_model"]
    ann_by_clip = {cid: set(load_annotations(csv_p).keys()) for cid, _, csv_p, _ in CLIP_SOURCES}
    ema_alpha = tt2._ema_alpha_for_fps(2.0)

    def build_rows() -> list[tt2.FeatureRow]:
        dummy_c8 = TabularAttentionClassifier(
            "logreg", list(DEFAULT_CLASSES), list(TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES),
            np.zeros(8), np.ones(8), {"W": np.zeros((8, 3)), "b": np.zeros(3)},
        )
        cfg = replace(AttentionConfig.from_settings(settings), ema_alpha=ema_alpha, min_face_px_for_gaze=40, classifier_path="")
        rows: list[tt2.FeatureRow] = []
        shared_refs = []
        for clip_idx, (clip_id, (obs_list, cal_sec)) in enumerate(by_clip.items()):
            group_map = tt2._assign_clip_groups(obs_list, shared_students=True)
            engine = AttentionEngine(replace(cfg, calibration_seconds=cal_sec), classifier=dummy_c8)
            first_t = obs_list[0].t if obs_list else 0.0
            cal_xs: dict[int, list[float]] = {}
            ann_set = ann_by_clip[clip_id]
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
                use_g = None if gpair is None else gpair[0]
                use_g_step = None if (cal_end is None and obs.frame_idx not in ann_set) else use_g
                desk_sc = None
                if cal_end is None and obs.frame_idx in ann_set and obs.student_id:
                    r1 = vlm_bb["clip_l14"].get((clip_id, obs.frame_idx, obs.student_id))
                    if r1 is not None:
                        desk_sc = float(r1["desk_max_2"] - r1["off_max_2"])
                _, feats = engine.extract_features(obs.track_id, obs.t, pose, use_g_step, obs.face_px, obs.yunet_geom, desk_context_logit=desk_sc)
                if cal_end is not None:
                    cal_xs.setdefault(obs.track_id, []).append(obs.x_center)
                    continue
                if feats is not None and obs.frame_idx in ann_set and obs.student_id:
                    cg = engine.is_clear_on_task_for_carbon_gate(obs.track_id)
                    def _score(d, tag, n=2):
                        rec = d.get((clip_id, obs.frame_idx, obs.student_id))
                        if rec is None or cg:
                            return 0.0
                        return float(rec[f"desk_max_{n}"] - rec[f"off_max_{n}"])
                    feats["siglip4"] = _score(vlm_bb["siglip_b16"], "siglip_b16", 4)
                    for mk, mdict in t_models.items():
                        feats[f"{mk}_2"] = _score(mdict, mk, 2)
                        feats[f"{mk}_4"] = _score(mdict, mk, 4)
                if obs.truth in LABEL_TO_STATE:
                    rows.append(tt2.FeatureRow(group_map[idx], LABEL_TO_STATE[obs.truth], obs.face_px, obs.row, True, feats, obs.track_id, obs.t, clip_id))
        return rows

    rows = build_rows()
    c8 = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES
    c7 = c8[:-1]
    candidates: list[tuple[str, tuple[str, ...]]] = [
        ("CLIP-L/14 (2+2) std [ref]", c8),
        ("CLIP-L/14 (2+2) std + SigLIP-B/16(4) std", c8 + ("siglip4",)),
    ]
    for mk in sorted(t_models.keys()):
        if "tight" in mk:
            n_tag = "2" if "clip" in mk else "4"
            candidates.append((f"{mk}({n_tag}) only", c7 + (f"{mk}_{n_tag}",)))
            candidates.append((f"CLIP-L/14 std + {mk}({n_tag})", c8 + (f"{mk}_{n_tag}",)))
        else:
            candidates.append((f"{mk} (2+2) only", c7 + (f"{mk}_2",)))
            candidates.append((f"{mk} (4+4) only", c7 + (f"{mk}_4",)))
            if "siglip" in mk:
                candidates.append((f"CLIP-L/14 std + {mk}(4)", c8 + (f"{mk}_4",)))

    def eval_fn(fnames):
        folds = sorted({r.group_id for r in rows})
        out_probs: list[Optional[dict[str, float]]] = [None] * len(rows)
        for held in folds:
            tr_idx = [i for i, r in enumerate(rows) if r.group_id != held]
            va_idx = [i for i, r in enumerate(rows) if r.group_id == held]
            inner_g = sorted({rows[i].group_id for i in tr_idx})
            best_l2, best_sc = 1.0, -1.0
            for l2 in tt2.L2_GRID:
                sc_in = Scorer()
                for ig in inner_g:
                    itr = [rows[i] for i in tr_idx if rows[i].group_id != ig]
                    iva = [rows[i] for i in tr_idx if rows[i].group_id == ig]
                    X_tr, y_tr = tt2._to_matrix(itr, fnames)
                    clf = fit_logreg(X_tr, y_tr, feature_names=fnames, classes=DEFAULT_CLASSES, l2=l2)
                    ema_st = {}
                    for r in iva:
                        key = (r.clip_id, r.group_id, r.track_id)
                        p = smooth_class_probs(ema_st.get(key), clf.predict_proba(r.features), ema_alpha)
                        ema_st[key] = p
                        sc_in.add(r.truth_state, max(p.items(), key=lambda kv: kv[1])[0], r.face_px, r.row, r.detected, probs=p)
                mac = sc_in.report()["overall"].get("macro_f1_all") or -1.0
                if mac > best_sc:
                    best_sc, best_l2 = mac, l2
            X_tr, y_tr = tt2._to_matrix([rows[i] for i in tr_idx], fnames)
            clf = fit_logreg(X_tr, y_tr, feature_names=fnames, classes=DEFAULT_CLASSES, l2=best_l2)
            ema_st = {}
            for i in va_idx:
                r = rows[i]
                key = (r.clip_id, r.group_id, r.track_id)
                p = smooth_class_probs(ema_st.get(key), clf.predict_proba(r.features), ema_alpha)
                ema_st[key] = p
                out_probs[i] = p
        sc = Scorer(); by_st = {}
        for r, p in zip(rows, out_probs):
            assert p is not None
            pred = max(p.items(), key=lambda kv: kv[1])[0]
            sc.add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
            by_st.setdefault(r.group_id, Scorer()).add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
        rep = sc.report()
        rep["per_student"] = {k: v.report()["overall"]["macro_f1_all"] for k, v in sorted(by_st.items())}
        return rep

    print(f"[vlm_tricky] GPU latencies (batched HF): {tricky['latency_ms']}")
    print(f"{'Candidate':<42} | {'Acc':>6} {'MacF1':>6} {'MCC':>6} | {'LogLos':>6} {'Brier':>6} {'ECE':>6} | {'mROC':>6} {'mPR':>6} {'bROC':>6} | {'s1':>5} {'s2':>5} {'s5':>5}")
    print("-" * 128)
    out_list = []
    for name, fn in candidates:
        rep = eval_fn(fn)
        ov = rep["overall"]; pr = ov["probabilistic"]; ps = rep["per_student"]
        print(
            f"{name:<42} | {ov['accuracy_all']:.4f} {ov['macro_f1_all']:.4f} {ov['mcc']:.4f} | "
            f"{pr['log_loss']:.4f} {pr['brier_score']:.4f} {pr['ece']:.4f} | "
            f"{pr['macro_roc_auc']:.4f} {pr['macro_pr_auc']:.4f} {pr['binary_roc_auc']:.4f} | "
            f"{ps['s1']:.3f} {ps['s2']:.3f} {ps['s5']:.3f}"
        )
        out_list.append({"name": name, "features": list(fn), "report": rep})

    os.makedirs(os.path.dirname(out_report) or ".", exist_ok=True)
    with open(out_report, "w", encoding="utf-8") as fh:
        json.dump({"latency_ms": tricky["latency_ms"], "variants": out_list}, fh, indent=2)
    print(f"Saved -> {out_report}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--cache", default="eval/out/full3_vlm_tricky_cache.pkl")
    parser.add_argument("--out-report", default="eval/out/vlm_tricky_crops_report.json")
    args = parser.parse_args()
    if args.extract:
        extract_tricky_cache(args.cache)
    if args.eval or not args.extract:
        return run_eval(args.cache, args.out_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
