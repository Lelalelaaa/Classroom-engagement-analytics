#!/usr/bin/env python3
"""
RTX 4050 GPU benchmark + strict 5-fold LOSO CV across upgraded zero-shot VLM
backbones (CLIP-ViT-B/16, SigLIP-B/16-224, CLIP-ViT-L/14), comparing:
  - Raw vs 5-frame per-student calibrated `vlm_rel = vlm_raw - ref_vlm`
  - 2+2 prompts vs enriched 4+4 classroom prompts
  - MobileOne-S0 vs 2fps ResNet50 gaze across all 767 post-cal human labels.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
ON_PROMPTS_2 = [
    "a student looking up toward the whiteboard and teacher in class",
    "an attentive student listening upright at a desk facing forward",
]

VLM_SPECS = [
    ("clip_b16", "openai/clip-vit-base-patch16"),
    ("siglip_b16", "google/siglip-base-patch16-224"),
    ("clip_l14", "openai/clip-vit-large-patch14"),
]


def _extract_crops() -> list[dict]:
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
        print(f"[eval_vlm] reading {os.path.basename(video_path)} ({len(target_set)} frames)...", flush=True)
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
            from PIL import Image
            for sid, ax, ay, aw, ah, st_lbl in frame_boxes[frame_idx]:
                x1 = max(0, int(ax - 1.5 * aw))
                x2 = min(w_fr, int(ax + 2.5 * aw))
                y1 = max(0, int(ay - 0.3 * ah))
                y2 = min(h_fr, int(ay + 4.5 * ah))
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                samples.append({
                    "clip_id": clip_id,
                    "frame_idx": frame_idx,
                    "student_id": sid,
                    "tag": st_lbl,
                    "pil": Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)),
                })
            frame_idx += 1
        cap.release()
    return samples


def extract_vlm_cache(cache_path: str) -> dict:
    import torch
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    samples = _extract_crops()
    pils = [s["pil"] for s in samples]
    print(f"[eval_vlm] extracted {len(samples)} crops (cal + annotated); device={device}", flush=True)

    all_prompts = DESK_PROMPTS_4 + OFF_PROMPTS_4 + ON_PROMPTS_2
    n_d4 = len(DESK_PROMPTS_4)
    n_o4 = len(OFF_PROMPTS_4)

    by_model: dict[str, dict[tuple[str, int, str], dict[str, float]]] = {}
    latency_ms: dict[str, float] = {}
    bs = 32

    for key, model_id in VLM_SPECS:
        try:
            print(f"[eval_vlm] loading {key} ({model_id})...", flush=True)
            proc = AutoProcessor.from_pretrained(model_id)
            model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
            pad_arg = "max_length" if "siglip" in key else True
            t0 = time.perf_counter()
            model_scores: list[dict[str, float]] = []
            with torch.no_grad():
                txt_in = proc(text=all_prompts, padding=pad_arg, truncation=True, return_tensors="pt").to(device)
                txt_feat = model.get_text_features(**txt_in).float()
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 10.0
                bias = float(model.logit_bias.item()) if hasattr(model, "logit_bias") else 0.0

                for i in range(0, len(pils), bs):
                    batch = pils[i:i + bs]
                    img_in = proc(images=batch, return_tensors="pt")
                    img_in = {k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype) for k, v in img_in.items()}
                    img_feat = model.get_image_features(**img_in).float()
                    img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                    logits = (img_feat @ txt_feat.T) * scale + bias
                    arr = logits.detach().cpu().numpy()
                    for row in arr:
                        d4 = row[:n_d4]
                        o4 = row[n_d4:n_d4 + n_o4]
                        on2 = row[n_d4 + n_o4:]
                        model_scores.append({
                            "desk_max_2": float(np.max(d4[:2])),
                            "off_max_2": float(np.max(o4[:2])),
                            "desk_max_4": float(np.max(d4)),
                            "off_max_4": float(np.max(o4)),
                            "on_max_2": float(np.max(on2)),
                        })
            ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(pils))
            latency_ms[key] = round(ms, 2)
            by_model[key] = {
                (s["clip_id"], s["frame_idx"], s["student_id"]): sc
                for s, sc in zip(samples, model_scores)
            }
            print(f"[eval_vlm] {key} finished in {ms:.2f} ms/crop", flush=True)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[eval_vlm] SKIPPED {key} ({model_id}): {exc}", flush=True)

    payload = {"by_model": by_model, "latency_ms": latency_ms, "device": device}
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[eval_vlm] saved cache ({list(by_model.keys())}) -> {cache_path}", flush=True)
    return payload


def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:.3f}"


def evaluate_loso(vlm_payload: dict, export_model: Optional[str] = None) -> dict:
    import eval.train_tier2 as tt2
    globals()["RawObs"] = tt2.RawObs

    from app.config import settings
    from app.pipeline.attention_classifier import (
        TIER2_COMPACT7_GAZE_FEATURE_NAMES,
        TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
        TabularAttentionClassifier,
    )
    from app.pipeline.engagement_engine import AttentionConfig, AttentionEngine, StudentAttention
    from app.pipeline.head_pose import HeadPose

    with open(r"eval\out\full3_scrfd_cache.pkl", "rb") as fh:
        by_clip, _ = pickle.load(fh)
    with open(r"eval\out\full3_gaze_posture_cache.pkl", "rb") as fh:
        gp_1fr = pickle.load(fh)["records"]
    with open(r"eval\out\full3_gaze_2fps_cache.pkl", "rb") as fh:
        gp_2fps = pickle.load(fh)["gaze_by_key"]
    with open(r"eval\out\full3_desk_context_cache.pkl", "rb") as fh:
        ctx_b32 = pickle.load(fh)["records"]

    ema_alpha = tt2._ema_alpha_for_fps(2.0)
    base_cfg = replace(
        AttentionConfig.from_settings(settings),
        ema_alpha=ema_alpha,
        min_face_px_for_gaze=40,
        classifier_path="",
    )

    # 1) Build M1 (1fr) FeatureRows + R50 (2fps) FeatureRows
    key_to_frame: dict[tuple[str, float, str], int] = {}
    for cid, (obs_list, _) in by_clip.items():
        for o in obs_list:
            if o.student_id:
                key_to_frame[(cid, round(o.t, 4), o.student_id)] = o.frame_idx

    gaze_base_m1 = {
        sid: statistics.median([
            gp_1fr[("clip0_IMG_6585", f, sid)]["gaze_pitch"]
            for f in CAL_FRAMES_CLIP0
            if ("clip0_IMG_6585", f, sid) in gp_1fr and gp_1fr[("clip0_IMG_6585", f, sid)].get("gaze_pitch") is not None
        ] or [0.0])
        for sid in ("s1", "s2", "s3", "s4", "s5")
    }
    raw_rows_m1 = tt2.build_feature_rows(by_clip, "rtmpose_cascade", base_cfg, shared_calibration=True)
    for r in raw_rows_m1:
        fidx = key_to_frame.get((r.clip_id, round(r.t, 4), r.group_id))
        grec = gp_1fr.get((r.clip_id, fidx, r.group_id)) if fidx is not None else None
        feats = dict(r.features or {})
        feats["gaze_minus_head_pitch"] = (
            float(grec["gaze_pitch"] - gaze_base_m1[r.group_id]) - float(feats.get("dev_pitch", 0.0))
            if grec and grec.get("gaze_pitch") is not None else 0.0
        )
        r.features = feats

    dummy_c7 = TabularAttentionClassifier(
        model_type="logreg", classes=["on_task", "desk_work", "off_task"],
        feature_names=list(TIER2_COMPACT7_GAZE_FEATURE_NAMES),
        mean=np.zeros(7), std=np.ones(7), weights={"W": np.zeros((7, 3)), "b": np.zeros(3)},
    )
    raw_rows_r50: list[tt2.FeatureRow] = []
    shared_refs = []
    for clip_idx, (clip_id, (obs_list, cal_sec)) in enumerate(by_clip.items()):
        group_map = tt2._assign_clip_groups(obs_list, shared_students=True)
        engine = AttentionEngine(replace(base_cfg, calibration_seconds=cal_sec), classifier=dummy_c7)
        first_t = obs_list[0].t if obs_list else 0.0
        cal_xs: dict[int, list[float]] = {}
        cal_end = (first_t + cal_sec) if clip_idx == 0 else None
        if clip_idx == 0:
            engine.start_calibration(first_t)
        for idx, obs in enumerate(obs_list):
            if not obs.detected or obs.track_id is None:
                if cal_end is None and obs.truth in LABEL_TO_STATE:
                    raw_rows_r50.append(tt2.FeatureRow(group_map[idx], LABEL_TO_STATE[obs.truth], obs.face_px, obs.row, False, None, None, obs.t, clip_id))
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
            gp = gp_2fps.get((clip_id, obs.frame_idx, obs.track_id))
            use_g = None if gp is None else gp[1]
            _, feats = engine.extract_features(obs.track_id, obs.t, pose, use_g, obs.face_px, obs.yunet_geom)
            if cal_end is not None:
                cal_xs.setdefault(obs.track_id, []).append(obs.x_center)
                continue
            if obs.truth in LABEL_TO_STATE:
                raw_rows_r50.append(tt2.FeatureRow(group_map[idx], LABEL_TO_STATE[obs.truth], obs.face_px, obs.row, True, feats, obs.track_id, obs.t, clip_id))

    # Baseline CLIP-B/32 row enrichment (frame 0 baseline only available in old cache)
    b32_base = {sid: ctx_b32[("clip0_IMG_6585", 0, sid)]["vlm_desk_minus_off"] for sid in ("s1", "s2", "s3", "s4", "s5")}
    b32_rows = []
    for r in raw_rows_m1:
        fidx = key_to_frame.get((r.clip_id, round(r.t, 4), r.group_id))
        crec = ctx_b32.get((r.clip_id, fidx, r.group_id)) if fidx is not None else None
        nf = dict(r.features or {})
        raw_v = crec["vlm_desk_minus_off"] if crec else 0.0
        nf["vlm_raw"] = raw_v
        nf["vlm_rel"] = raw_v - b32_base[r.group_id]
        b32_rows.append(replace(r, features=nf))

    c7 = TIER2_COMPACT7_GAZE_FEATURE_NAMES
    results: list[dict] = []

    def add_cv(name: str, eval_rows: list[tt2.FeatureRow], fnames: tuple[str, ...], ms_crop: float):
        rep, l2 = tt2.run_loso_cv(eval_rows, "logreg", feature_names=fnames, prob_ema_alpha=ema_alpha)
        results.append({"name": name, "features": list(fnames), "median_l2": l2, "ms_crop": ms_crop, "report": rep})

    add_cv("Live: C7(M1) + CLIP-B/32 raw", b32_rows, c7 + ("vlm_raw",), 6.17)
    add_cv("C7(M1) + CLIP-B/32 raw+rel(1fr)", b32_rows, c7 + ("vlm_raw", "vlm_rel"), 6.17)

    by_model = vlm_payload["by_model"]
    lat_map = vlm_payload["latency_ms"]

    for mkey in by_model:
        recs = by_model[mkey]
        ms_c = float(lat_map.get(mkey, 0.0))
        for ptag, d_k, o_k in [("2+2", "desk_max_2", "off_max_2"), ("4+4", "desk_max_4", "off_max_4")]:
            # Compute 5-frame calibration baseline per student
            ref_vlm = {}
            for sid in ("s1", "s2", "s3", "s4", "s5"):
                vals = [
                    recs[("clip0_IMG_6585", cf, sid)][d_k] - recs[("clip0_IMG_6585", cf, sid)][o_k]
                    for cf in CAL_FRAMES_CLIP0
                    if ("clip0_IMG_6585", cf, sid) in recs
                ]
                ref_vlm[sid] = statistics.median(vals) if vals else 0.0

            def enrich(base_list):
                out = []
                for r in base_list:
                    fidx = key_to_frame.get((r.clip_id, round(r.t, 4), r.group_id))
                    mrec = recs.get((r.clip_id, fidx, r.group_id)) if fidx is not None else None
                    nf = dict(r.features or {})
                    if mrec is not None:
                        vraw = mrec[d_k] - mrec[o_k]
                        vrel = vraw - ref_vlm[r.group_id]
                        von = mrec["on_max_2"] - mrec[o_k]
                    else:
                        vraw, vrel, von = 0.0, 0.0, 0.0
                    nf["vlm_raw"] = vraw
                    nf["vlm_desk_minus_off"] = vraw
                    nf["vlm_rel"] = vrel
                    nf["vlm_on_minus_off"] = von
                    out.append(replace(r, features=nf))
                return out

            m1_en = enrich(raw_rows_m1)
            r50_en = enrich(raw_rows_r50)
            if mkey == "clip_l14" and ptag == "2+2":
                l14_2plus2_m1_rows = m1_en
            add_cv(f"{mkey}({ptag}) M1 raw", m1_en, c7 + ("vlm_raw",), ms_c)
            add_cv(f"{mkey}({ptag}) M1 rel", m1_en, c7 + ("vlm_rel",), ms_c)
            add_cv(f"{mkey}({ptag}) M1 raw+rel", m1_en, c7 + ("vlm_raw", "vlm_rel"), ms_c)
            add_cv(f"{mkey}({ptag}) M1 raw+rel+on", m1_en, c7 + ("vlm_raw", "vlm_rel", "vlm_on_minus_off"), ms_c)
            add_cv(f"{mkey}({ptag}) R50 raw", r50_en, c7 + ("vlm_raw",), ms_c)
            add_cv(f"{mkey}({ptag}) R50 raw+rel", r50_en, c7 + ("vlm_raw", "vlm_rel"), ms_c)

    print("\n=== VLM BACKBONES + CALIBRATION + PROMPTS 5-FOLD LOSO CV (767 HUMAN LABELS) ===")
    hdr = f"{'Variant':<32} | {'ms':>5} | {'Acc':>5} {'MacF1':>5} {'MCC':>5} {'BinF1':>5} | {'on':>5} {'desk':>5} {'off':>5} | {'s1':>5} {'s2':>5} {'s3':>5} {'s4':>5} {'s5':>5}"
    print(hdr)
    print("-" * len(hdr))
    for res in results:
        ov = res["report"]["overall"]
        pl = ov["per_label"]
        fm = {f["held_out"]: f["val_macro_f1_all"] for f in res["report"]["loso_folds"]}
        print(
            f"{res['name']:<32} | {res['ms_crop']:>5.1f} | "
            f"{_fmt(ov['accuracy_all']):>5} {_fmt(ov['macro_f1_all']):>5} {_fmt(ov['mcc']):>5} {_fmt(ov['binary_f1']):>5} | "
            f"{_fmt(pl['on_task']['f1_all']):>5} {_fmt(pl['desk_work']['f1_all']):>5} {_fmt(pl['off_task']['f1_all']):>5} | "
            f"{_fmt(fm['s1']):>5} {_fmt(fm['s2']):>5} {_fmt(fm['s3']):>5} {_fmt(fm['s4']):>5} {_fmt(fm['s5']):>5}"
        )

    best = max(results, key=lambda x: x["report"]["overall"].get("macro_f1_all") or -1.0)
    print(f"\nBest Overall: {best['name']} -> Acc={best['report']['overall']['accuracy_all']:.4f}, MacF1={best['report']['overall']['macro_f1_all']:.4f}, MCC={best['report']['overall']['mcc']:.4f}")

    if export_model:
        l14_var = next(r for r in results if r["name"] == "clip_l14(2+2) M1 raw")
        l14_ov = l14_var["report"]["overall"]
        train_rows = [r for r in l14_2plus2_m1_rows if r.detected and r.features is not None]
        X_all, y_all = tt2._to_matrix(train_rows, TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES)
        clf_out = tt2.fit_logreg(
            X_all,
            y_all,
            feature_names=TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
            classes=tt2.DEFAULT_CLASSES,
            l2=l14_var["median_l2"],
        )
        clf_out.metadata.update({
            "selected_variant": l14_var["name"],
            "backend": "rtmpose_cascade",
            "gaze_backbone": "mobileone_s0",
            "desk_context_model": "openai/clip-vit-large-patch14",
            "prob_ema_alpha": ema_alpha,
            "loso_macro_f1_all": l14_ov.get("macro_f1_all"),
            "loso_accuracy_all": l14_ov.get("accuracy_all"),
            "loso_mcc": l14_ov.get("mcc"),
            "loso_binary_f1": l14_ov.get("binary_f1"),
            "train_samples": len(train_rows),
            "n_clips": len(by_clip),
            "shared_calibration": True,
        })
        clf_out.save(export_model)
        verify_eng = AttentionEngine(replace(base_cfg, classifier_path=export_model))
        assert verify_eng.classifier is not None
        sample_st = verify_eng.classifier.predict(train_rows[0].features)
        print(f"[eval_vlm] exported Compact-8 (CLIP-L/14) -> {export_model} (reload OK, sample={sample_st.value})")

    return {"latency_ms": lat_map, "variants": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="eval/out/full3_vlm_backbones_cache.pkl")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--export-model", default=None, help="optional output path for Compact-8 CLIP-L/14 JSON")
    parser.add_argument("--out-report", default="eval/out/vlm_backbones_full3_report.json")
    args = parser.parse_args()

    if not args.eval_only and (args.extract_only or not os.path.exists(args.cache)):
        payload = extract_vlm_cache(args.cache)
    else:
        with open(args.cache, "rb") as fh:
            payload = pickle.load(fh)

    if args.extract_only:
        return 0

    out = evaluate_loso(payload, export_model=args.export_model)
    os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved -> {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
