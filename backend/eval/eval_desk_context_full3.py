#!/usr/bin/env python3
"""
RTX 4050 GPU benchmark + 5-fold LOSO CV of Desk / Object Visual Context cues
for breaking the `desk_work <-> off_task` ceiling on all 767 human labels:
  1) COCO Object Detector (PekingU/rtdetr_r18vd): cell phone, laptop, book, cup
  2) Zero-Shot Vision-Language (openai/clip-vit-base-patch32): zero-training
     `vlm_desk_minus_off_logit` on student upper-body+desk crops
  3) Frozen DINOv2-small (vit_small_patch14_dinov2.lvd142m) linear Tier 2.5
     `desk_work vs off_task` probe strictly inside 5-fold LOSO CV

Runs GPU extraction in `knee` env (or pure CV if `--eval-only` with CPU env) and
saves cached crops/features to `eval/out/full3_desk_context_cache.pkl`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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

from eval.annotations import LABEL_TO_STATE, load_annotations               # noqa: E402
from eval.metrics import Case, Scorer                                       # noqa: E402

CLIP_SOURCES = [
    ("clip0_IMG_6585", r"D:\Intern\IMG_6585.MOV", r"annotations\IMG_6585.csv"),
    ("clip1_IMG_6586", r"D:\Intern\IMG_6586.MOV", r"annotations\IMG_6586.csv"),
    ("clip2_IMG_6587", r"D:\Intern\IMG_6587.MOV", r"annotations\IMG_6587.csv"),
]

DESK_PROMPTS = [
    "a student typing on an open laptop or writing in a notebook at a desk",
    "a student reading a textbook or working on a laptop in class",
]
OFF_PROMPTS = [
    "a student holding or looking at a smartphone in class",
    "a student distracted, holding a drink cup, or turning away in class",
]


def _fit_binary_ridge_logreg(X: np.ndarray, y_bin: np.ndarray, l2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """L2-regularized binary logistic regression on standardized features (mean, std, w, b)."""
    from scipy.optimize import minimize

    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-6)
    Xs = np.clip((X - mean) / std, -8.0, 8.0)
    d = Xs.shape[1]
    y_f = y_bin.astype(np.float64)

    def loss_grad(params: np.ndarray):
        w = params[:d]
        b = params[d]
        z = np.clip(Xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-12
        nll = -np.mean(y_f * np.log(np.clip(p, eps, 1.0)) + (1.0 - y_f) * np.log(np.clip(1.0 - p, eps, 1.0)))
        loss = float(nll + 0.5 * (l2 / len(Xs)) * np.sum(w * w))
        diff = (p - y_f) / len(Xs)
        grad_w = Xs.T @ diff + (l2 / len(Xs)) * w
        grad_b = float(np.sum(diff))
        return loss, np.concatenate([grad_w, [grad_b]])

    res = minimize(loss_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    return mean, std, res.x[:d], float(res.x[d])


def _predict_binary_prob(X: np.ndarray, model: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    mean, std, w, b = model
    Xs = np.clip((X - mean) / std, -8.0, 8.0)
    z = np.clip(Xs @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def extract_visual_context_cache(cache_path: str) -> dict:
    import torch
    import timm
    from PIL import Image
    from transformers import (
        AutoImageProcessor,
        AutoModel,
        AutoModelForObjectDetection,
        AutoProcessor,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[desk_ctx] loading visual models on device={device}...", flush=True)

    # 1) Gather all 772 scorable annotation boxes & expanded desk crops
    samples: list[dict] = []
    for clip_id, video_path, csv_path in CLIP_SOURCES:
        by_frame = load_annotations(csv_path)
        target_frames = sorted(by_frame.keys())
        max_frame = max(target_frames)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {video_path}")
        frame_idx = 0
        print(f"[desk_ctx] reading crops from {os.path.basename(video_path)} ({len(target_frames)} frames)...", flush=True)
        target_set = set(target_frames)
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
            for ann in by_frame[frame_idx]:
                if ann.label not in LABEL_TO_STATE:
                    continue
                x1 = max(0, int(ann.x - 1.5 * ann.w))
                x2 = min(w_fr, int(ann.x + 2.5 * ann.w))
                y1 = max(0, int(ann.y - 0.3 * ann.h))
                y2 = min(h_fr, int(ann.y + 4.5 * ann.h))
                crop_bgr = frame[y1:y2, x1:x2]
                if crop_bgr.size == 0:
                    continue
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                samples.append({
                    "clip_id": clip_id,
                    "frame_idx": frame_idx,
                    "student_id": ann.student_id,
                    "truth_state": LABEL_TO_STATE[ann.label],
                    "pil": Image.fromarray(crop_rgb),
                })
            frame_idx += 1
        cap.release()

    print(f"[desk_ctx] extracted {len(samples)} desk+upper-body crops", flush=True)
    pils = [s["pil"] for s in samples]

    # 2) COCO Object Detector: RT-DETR-R18VD
    det_id = "PekingU/rtdetr_r18vd"
    det_proc = AutoImageProcessor.from_pretrained(det_id)
    det_model = AutoModelForObjectDetection.from_pretrained(det_id).to(device).eval()
    id2label = det_model.config.id2label
    t0 = time.perf_counter()
    coco_feats: list[dict[str, float]] = []
    bs = 32
    with torch.no_grad():
        for i in range(0, len(pils), bs):
            batch = pils[i:i + bs]
            inputs = det_proc(images=batch, return_tensors="pt").to(device)
            outputs = det_model(**inputs)
            target_sizes = torch.tensor([(im.height, im.width) for im in batch], device=device)
            results = det_proc.post_process_object_detection(
                outputs, threshold=0.15, target_sizes=target_sizes
            )
            for res in results:
                scores = res["scores"].detach().cpu().tolist()
                labels = res["labels"].detach().cpu().tolist()
                max_by_name = {"cell phone": 0.0, "laptop": 0.0, "book": 0.0, "cup": 0.0}
                for sc, lid in zip(scores, labels):
                    name = str(id2label.get(int(lid), "")).lower()
                    if name in max_by_name and sc > max_by_name[name]:
                        max_by_name[name] = float(sc)
                coco_feats.append(max_by_name)
    rtdetr_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(pils))
    print(f"[desk_ctx] RT-DETR-R18VD finished in {rtdetr_ms:.2f} ms/crop", flush=True)
    del det_model

    # 3) Zero-shot CLIP-ViT-B/32 (pure BPE tokenizer, zero sentencepiece dependency)
    clip_id = "openai/clip-vit-base-patch32"
    clip_proc = AutoProcessor.from_pretrained(clip_id)
    clip_model = AutoModel.from_pretrained(clip_id).to(device).eval()
    all_prompts = DESK_PROMPTS + OFF_PROMPTS
    t0 = time.perf_counter()
    vlm_logits_desk_minus_off: list[float] = []
    with torch.no_grad():
        txt_inputs = clip_proc(text=all_prompts, padding=True, return_tensors="pt").to(device)
        txt_feats = clip_model.get_text_features(**txt_inputs)
        txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)
        for i in range(0, len(pils), bs):
            batch = pils[i:i + bs]
            img_inputs = clip_proc(images=batch, return_tensors="pt").to(device)
            img_feats = clip_model.get_image_features(**img_inputs)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            scale = clip_model.logit_scale.exp() if hasattr(clip_model, "logit_scale") else 100.0
            logits = (img_feats @ txt_feats.T) * scale
            arr = logits.detach().cpu().numpy()
            for row in arr:
                d_score = float(np.max(row[:len(DESK_PROMPTS)]))
                o_score = float(np.max(row[len(DESK_PROMPTS):]))
                vlm_logits_desk_minus_off.append(d_score - o_score)
    clip_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(pils))
    print(f"[desk_ctx] CLIP-ViT-B/32 zero-shot finished in {clip_ms:.2f} ms/crop", flush=True)
    del clip_model

    # 4) Frozen DINOv2-small 384-d embeddings
    dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0).to(device).eval()
    data_cfg = timm.data.resolve_model_data_config(dino)
    tf = timm.data.create_transform(**data_cfg, is_training=False)
    t0 = time.perf_counter()
    dino_embs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(pils), bs):
            ten = torch.stack([tf(im) for im in pils[i:i + bs]]).to(device)
            emb = dino(ten)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            dino_embs.append(emb.detach().cpu().numpy().astype(np.float32))
    dino_mat = np.concatenate(dino_embs, axis=0)
    dino_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(pils))
    print(f"[desk_ctx] DINOv2-small finished in {dino_ms:.2f} ms/crop (shape={dino_mat.shape})", flush=True)
    del dino

    records: dict[tuple[str, int, str], dict] = {}
    for s, cf, slog, emb in zip(samples, coco_feats, vlm_logits_desk_minus_off, dino_mat):
        records[(s["clip_id"], s["frame_idx"], s["student_id"])] = {
            "truth_state": s["truth_state"],
            "coco_phone": cf["cell phone"],
            "coco_laptop": cf["laptop"],
            "coco_book": cf["book"],
            "coco_cup": cf["cup"],
            "vlm_desk_minus_off": float(slog),
            "dino_emb_bytes": emb.tobytes(),
        }

    payload = {
        "records": records,
        "latency_ms": {
            "rtdetr_crop": round(rtdetr_ms, 2),
            "clip_b32_crop": round(clip_ms, 2),
            "dinov2_crop": round(dino_ms, 2),
        },
        "device": device,
    }
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[desk_ctx] saved {len(records)} records -> {cache_path}", flush=True)
    return payload


def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:.3f}"


def evaluate_loso(ctx_payload: dict, export_model: Optional[str] = None) -> dict:
    import eval.train_tier2 as tt2
    globals()["RawObs"] = tt2.RawObs

    with open(r"eval\out\full3_scrfd_cache.pkl", "rb") as fh:
        by_clip, _ = pickle.load(fh)
    with open(r"eval\out\full3_gaze_posture_cache.pkl", "rb") as fh:
        gp_payload = pickle.load(fh)
    gp_records = gp_payload["records"]
    ctx_records = ctx_payload["records"]

    # Map (clip_id, round(t, 4), student_id) -> frame_idx
    key_to_frame: dict[tuple[str, float, str], int] = {}
    for clip_id, (obs_list, _) in by_clip.items():
        for o in obs_list:
            if o.student_id:
                key_to_frame[(clip_id, round(o.t, 4), o.student_id)] = o.frame_idx

    # Seat gaze baselines from clip 0 cal frames (matching eval_gaze_posture_full3.py)
    cal_by_sid: dict[str, list[dict]] = defaultdict(list)
    for fidx in (0, 30, 60, 90, 120):
        for sid in ("s1", "s2", "s3", "s4", "s5"):
            rec = gp_records.get(("clip0_IMG_6585", fidx, sid))
            if rec:
                cal_by_sid[sid].append(rec)
    gaze_pitch_base = {
        sid: statistics.median([r["gaze_pitch"] for r in recs if r.get("gaze_pitch") is not None] or [0.0])
        for sid, recs in cal_by_sid.items()
    }

    from dataclasses import replace
    from app.config import settings
    from app.pipeline.attention_classifier import (
        TIER2_COMPACT7_GAZE_FEATURE_NAMES,
        TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
        smooth_class_probs,
    )
    from app.pipeline.engagement_engine import AttentionConfig, AttentionEngine

    ema_alpha = tt2._ema_alpha_for_fps(2.0)
    base_cfg = replace(AttentionConfig.from_settings(settings), ema_alpha=ema_alpha, classifier_path="")
    base_rows = tt2.build_feature_rows(by_clip, "rtmpose_cascade", base_cfg, shared_calibration=True)

    # Enrich each of the 767 rows with gaze_minus_head_pitch + COCO + SigLIP + DINOv2 emb
    rows: list[tt2.FeatureRow] = []
    embs: list[Optional[np.ndarray]] = []
    matched_ctx = 0
    coco_counts: dict[str, Counter] = defaultdict(Counter)
    s2_diag: dict[str, list[dict]] = defaultdict(list)

    for r in base_rows:
        sid = r.group_id
        fidx = key_to_frame.get((r.clip_id, round(r.t, 4), sid))
        grec = gp_records.get((r.clip_id, fidx, sid)) if fidx is not None else None
        crec = ctx_records.get((r.clip_id, fidx, sid)) if fidx is not None else None
        feats = dict(r.features or {})

        if grec is not None and grec.get("gaze_pitch") is not None:
            gp_dev = float(grec["gaze_pitch"] - gaze_pitch_base.get(sid, 0.0))
            feats["gaze_minus_head_pitch"] = gp_dev - float(feats.get("dev_pitch", 0.0))
        else:
            feats["gaze_minus_head_pitch"] = 0.0

        if crec is not None:
            matched_ctx += 1
            feats["coco_phone"] = crec["coco_phone"]
            feats["coco_laptop"] = crec["coco_laptop"]
            feats["coco_book"] = crec["coco_book"]
            feats["coco_cup"] = crec["coco_cup"]
            feats["vlm_desk_minus_off"] = crec.get("vlm_desk_minus_off", crec.get("siglip_desk_minus_off", 0.0))
            raw_emb = crec.get("dino_emb_bytes")
            embs.append(
                np.frombuffer(raw_emb, dtype=np.float32).copy()
                if raw_emb is not None
                else np.asarray(crec["dino_emb"], dtype=np.float32)
            )
            for k in ("coco_phone", "coco_laptop", "coco_book", "coco_cup"):
                if crec[k] >= 0.25:
                    coco_counts[r.truth_state][k] += 1
            if sid == "s2" and r.clip_id == "clip2_IMG_6587":
                s2_diag[r.truth_state].append(crec)
        else:
            for k in ("coco_phone", "coco_laptop", "coco_book", "coco_cup", "vlm_desk_minus_off"):
                feats[k] = 0.0
            embs.append(None)

        rows.append(replace(r, features=feats))

    print(f"\n[desk_ctx] matched {matched_ctx}/{len(rows)} rows with visual context")
    print(f"[desk_ctx] COCO dets (>=0.25) by truth: { {k: dict(v) for k, v in coco_counts.items()} }")
    for lbl, items in s2_diag.items():
        print(
            f"[desk_ctx] s2 clip2 {lbl:<9} n={len(items):<2} | "
            f"phone_med={statistics.median([x['coco_phone'] for x in items]):.3f} "
            f"phone>=0.25={sum(x['coco_phone'] >= 0.25 for x in items)}/{len(items)} | "
            f"laptop_med={statistics.median([x['coco_laptop'] for x in items]):.3f} | "
            f"vlm_med={statistics.median([x.get('vlm_desk_minus_off', x.get('siglip_desk_minus_off', 0.0)) for x in items]):+.3f}"
        )

    c7 = TIER2_COMPACT7_GAZE_FEATURE_NAMES
    results = []

    for vname, fnames in [
        ("Baseline: Compact-7 + Gaze", c7),
        ("+ COCO (phone, laptop, cup)", c7 + ("coco_phone", "coco_laptop", "coco_cup")),
        ("+ CLIP-B/32 zero-shot logit", TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES),
        ("+ COCO + CLIP-B/32", c7 + ("coco_phone", "coco_laptop", "coco_cup", "vlm_desk_minus_off")),
    ]:
        rep, med_l2 = tt2.run_loso_cv(rows, "logreg", feature_names=fnames, prob_ema_alpha=ema_alpha)
        results.append({"name": vname, "features": list(fnames), "median_l2": med_l2, "report": rep})

    # Frozen DINOv2-small binary (desk_work vs off_task) Tier 2.5 refiner inside strict 5-fold LOSO CV
    folds = sorted({r.group_id for r in rows})
    for alpha_dino in (0.3, 0.5, 0.7):
        pooled = Scorer()
        fold_summaries = []
        chosen_l2s = []
        for held_out in folds:
            tr_idx = [i for i, r in enumerate(rows) if r.group_id != held_out and r.detected and r.features is not None]
            va_idx = [i for i, r in enumerate(rows) if r.group_id == held_out]
            tr_rows = [rows[i] for i in tr_idx]
            X_tr_c7, y_tr_c7 = tt2._to_matrix(tr_rows, c7)
            base_clf = tt2.fit_logreg(X_tr_c7, y_tr_c7, feature_names=c7, classes=tt2.DEFAULT_CLASSES, l2=3.0)

            # Binary DINOv2 probe trained strictly on training students' desk_work vs off_task crops
            dino_tr_i = [i for i in tr_idx if rows[i].truth_state in ("desk_work", "off_task") and embs[i] is not None]
            X_d_tr = np.stack([embs[i] for i in dino_tr_i], axis=0)
            y_d_tr = np.array([1 if rows[i].truth_state == "desk_work" else 0 for i in dino_tr_i], dtype=np.int64)

            # Inner LOSO on training students to pick ridge L2 in (30, 100, 300)
            inner_groups = sorted({rows[i].group_id for i in dino_tr_i})
            best_l2 = 100.0
            best_inner_acc = -1.0
            for l2_d in (30.0, 100.0, 300.0):
                preds_in, trues_in = [], []
                for ig in inner_groups:
                    sub_tr = [k for k, i in enumerate(dino_tr_i) if rows[i].group_id != ig]
                    sub_va = [k for k, i in enumerate(dino_tr_i) if rows[i].group_id == ig]
                    if not sub_tr or not sub_va:
                        continue
                    m = _fit_binary_ridge_logreg(X_d_tr[sub_tr], y_d_tr[sub_tr], l2_d)
                    p = _predict_binary_prob(X_d_tr[sub_va], m)
                    preds_in.extend((p >= 0.5).astype(int).tolist())
                    trues_in.extend(y_d_tr[sub_va].tolist())
                acc = sum(a == b for a, b in zip(preds_in, trues_in)) / max(1, len(trues_in))
                if acc > best_inner_acc:
                    best_inner_acc = acc
                    best_l2 = l2_d
            chosen_l2s.append(best_l2)
            dino_model = _fit_binary_ridge_logreg(X_d_tr, y_d_tr, best_l2)

            # Predict held-out student with EMA smoothing + gated binary DINOv2 desk_work/off_task split
            ema_state = {}
            vs = Scorer()
            for i in va_idx:
                r = rows[i]
                if not r.detected or r.features is None:
                    pred = None
                else:
                    raw_p = dict(base_clf.predict_proba(r.features))
                    p_non_on = raw_p["desk_work"] + raw_p["off_task"]
                    if raw_p["on_task"] < 0.5 and embs[i] is not None and p_non_on > 1e-6:
                        p_desk_bin = float(_predict_binary_prob(embs[i][None, :], dino_model)[0])
                        t2_desk_cond = raw_p["desk_work"] / p_non_on
                        blended_desk = (1.0 - alpha_dino) * t2_desk_cond + alpha_dino * p_desk_bin
                        raw_p["desk_work"] = p_non_on * blended_desk
                        raw_p["off_task"] = p_non_on * (1.0 - blended_desk)
                    key = (r.clip_id, r.group_id, r.track_id)
                    sm = smooth_class_probs(ema_state.get(key), raw_p, ema_alpha)
                    ema_state[key] = sm
                    pred = max(sm.items(), key=lambda kv: kv[1])[0]
                vs.add(r.truth_state, pred, r.face_px, r.row, r.detected)
                pooled.add(r.truth_state, pred, r.face_px, r.row, r.detected)
            vov = vs.report()["overall"]
            fold_summaries.append({
                "held_out": held_out,
                "n": vov["n_total"],
                "l2": best_l2,
                "val_macro_f1_all": vov.get("macro_f1_all"),
                "val_accuracy_all": vov.get("accuracy_all"),
            })
        rep_d = pooled.report()
        rep_d["loso_folds"] = fold_summaries
        results.append({
            "name": f"+ DINOv2 Refiner (a={alpha_dino})",
            "features": list(c7) + [f"dinov2_desk_prob_a{alpha_dino}"],
            "median_l2": float(statistics.median(chosen_l2s)),
            "report": rep_d,
        })

    print("\n=== DESK / OBJECT CONTEXT 5-FOLD LOSO CV (767 HUMAN LABELS) ===")
    print(f"GPU Crop Latency (ms/crop): {ctx_payload['latency_ms']}")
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
    print(f"\nBest Context Variant: {best['name']} (MacF1={best['report']['overall']['macro_f1_all']:.3f})")
    for f in best["report"]["loso_folds"]:
        print(f"  {f['held_out']}: val_Acc={f['val_accuracy_all']:.3f}, val_MacF1={f['val_macro_f1_all']:.3f}")

    if export_model:
        clip_var = next(r for r in results if r["name"] == "+ CLIP-B/32 zero-shot logit")
        clip_ov = clip_var["report"]["overall"]
        train_rows = [r for r in rows if r.detected and r.features is not None]
        X_all, y_all = tt2._to_matrix(train_rows, TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES)
        clf_out = tt2.fit_logreg(
            X_all,
            y_all,
            feature_names=TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
            classes=tt2.DEFAULT_CLASSES,
            l2=clip_var["median_l2"],
        )
        clf_out.metadata.update({
            "selected_variant": clip_var["name"],
            "backend": "rtmpose_cascade",
            "gaze_backbone": "mobileone_s0",
            "desk_context_model": "openai/clip-vit-base-patch32",
            "prob_ema_alpha": ema_alpha,
            "loso_macro_f1_all": clip_ov.get("macro_f1_all"),
            "loso_accuracy_all": clip_ov.get("accuracy_all"),
            "loso_mcc": clip_ov.get("mcc"),
            "train_samples": len(train_rows),
            "n_clips": len(by_clip),
            "shared_calibration": True,
        })
        clf_out.save(export_model)
        verify_eng = AttentionEngine(replace(base_cfg, classifier_path=export_model))
        assert verify_eng.classifier is not None
        sample_st = verify_eng.classifier.predict(train_rows[0].features)
        print(f"[desk_ctx] exported Compact-8 model -> {export_model} (reload OK, sample={sample_st.value})")

    return {"latency_ms": ctx_payload["latency_ms"], "variants": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="eval/out/full3_desk_context_cache.pkl")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--export-model", default=None, help="optional output path for Compact-8 JSON")
    parser.add_argument("--out-report", default="eval/out/desk_context_full3_report.json")
    args = parser.parse_args()

    if not args.eval_only and not os.path.exists(args.cache):
        ctx_payload = extract_visual_context_cache(args.cache)
    elif args.extract_only:
        ctx_payload = extract_visual_context_cache(args.cache)
        return 0
    else:
        with open(args.cache, "rb") as fh:
            ctx_payload = pickle.load(fh)

    if args.extract_only:
        return 0

    out = evaluate_loso(ctx_payload, export_model=args.export_model)
    os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved -> {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
