#!/usr/bin/env python3
"""
RTX 4050 benchmark + 5-fold LOSO CV for:
  1) Batched B=4 vs 4x sequential B=1 GPU throughput of CLIP-ViT-L/14 ONNX
  2) Continuous 2-fps Carbon-Gated CLIP-ViT-L/14 extraction across all 13.2 min
     (IMG_6585/6586/6587.MOV), skipping calibration and clearly on_task frames
  3) 5-fold LOSO CV on 767 human labels comparing:
     - 1fr Carbon-Gated Compact-8
     - 2fps EMA Carbon-Gated Compact-8
     - 2fps EMA + rolling 5s `vlm_min_5s` / `vlm_mean_5s` (for occluded phone checks)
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

os.environ.setdefault("RELI_CUDA_DLL_DIR", r"D:\miniconda3\envs\knee\Lib\site-packages\torch\lib")

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import eval.train_tier2 as tt2                                              # noqa: E402

RawObs = tt2.RawObs

from app.config import settings                                             # noqa: E402
from app.pipeline.attention_classifier import (                             # noqa: E402
    TIER2_COMPACT7_GAZE_FEATURE_NAMES,
    TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
    TabularAttentionClassifier,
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

CLIP_SOURCES = [
    ("clip0_IMG_6585", r"D:\Intern\IMG_6585.MOV", r"annotations\IMG_6585.csv", True),
    ("clip1_IMG_6586", r"D:\Intern\IMG_6586.MOV", r"annotations\IMG_6586.csv", False),
    ("clip2_IMG_6587", r"D:\Intern\IMG_6587.MOV", r"annotations\IMG_6587.csv", False),
]


def bench_batch_vs_single(desk_ctx: DeskContextONNX) -> dict:
    frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
    boxes = [(100 + i * 320, 620, 75, 95) for i in range(4)]
    # Warmup
    desk_ctx.score_face_desks_batch(frame, boxes)
    for b in boxes:
        desk_ctx.score_face_desk(frame, b)

    n_iters = 8
    t0 = time.perf_counter()
    for _ in range(n_iters):
        for b in boxes:
            desk_ctx.score_face_desk(frame, b)
    seq_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    t1 = time.perf_counter()
    for _ in range(n_iters):
        desk_ctx.score_face_desks_batch(frame, boxes)
    batch_ms = (time.perf_counter() - t1) * 1000.0 / n_iters

    return {
        "sequential_4x_ms": round(seq_ms, 2),
        "batched_4_ms": round(batch_ms, 2),
        "speedup_x": round(seq_ms / max(0.01, batch_ms), 2),
    }


def extract_gated_2fps_vlm(
    by_clip: dict,
    gp_2fps: dict,
    desk_ctx: DeskContextONNX,
    cache_path: str,
) -> dict:
    detector = create_face_detector(settings, backend_override="scrfd")
    ema_alpha = tt2._ema_alpha_for_fps(2.0)
    dummy_c8 = TabularAttentionClassifier(
        model_type="logreg",
        classes=["on_task", "desk_work", "off_task"],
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

    vlm_by_key: dict[tuple[str, int, int], float] = {}
    gated_skipped_by_key: set[tuple[str, int, int]] = set()
    shared_seat_refs: list[tuple[float, HeadPose, Optional[float], Optional[float], Optional[float]]] = []
    stats = {"total_post_cal_faces": 0, "skipped_carbon_gate": 0, "scored_vlm": 0}
    t_start = time.perf_counter()

    for clip_idx, (clip_id, video_path, csv_path, has_cal) in enumerate(CLIP_SOURCES):
        obs_list, cal_sec = by_clip[clip_id]
        engine = AttentionEngine(replace(cfg, calibration_seconds=cal_sec), classifier=dummy_c8)
        first_t = obs_list[0].t if obs_list else 0.0
        cal_xs: dict[int, list[float]] = {}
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
        if not cap.isOpened():
            raise SystemExit(f"Cannot open {video_path}")
        w_fr = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920

        print(f"[eval_vlm_2fps] {clip_id}: scanning {len(target_frames)} 2-fps frames (Carbon-Gated ONNX)...", flush=True)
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

            # Match det -> RawObs by horizontal x_center proximity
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
                    used_d.add(di)
                    used_o.add(oi)
                    d = dets[di]
                    matched_det[frame_obs[oi].track_id] = (d.x, d.y, d.w, d.h)

            # First advance engine pose+gaze so Carbon Gate knows who is clear on_task this frame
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
                                shared_seat_refs.append((
                                    statistics.median(cal_xs[c_tid]),
                                    st.reference,
                                    st.ref_nose_x,
                                    st.ref_nose_y,
                                    st.ref_gaze_pitch,
                                ))
                if cal_end is None and shared_seat_refs:
                    ex = engine.students.get(tid)
                    if ex is None or not ex.is_calibrated:
                        _, rp, rnx, rny, rgp = min(shared_seat_refs, key=lambda sr: abs(obs.x_center - sr[0]))
                        st = engine.students.setdefault(tid, StudentAttention(track_id=tid))
                        st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch = rp, rnx, rny, rgp

                rp_raw = obs.mp_pose if obs.mp_pose is not None else obs.rtm_pose
                pose = None if rp_raw is None else HeadPose(*rp_raw)
                gpair = gp_2fps.get((clip_id, frame_idx, tid))
                use_g = None if gpair is None else gpair[0]  # MobileOne-S0 gaze
                engine.extract_features(tid, obs.t, pose, use_g, obs.face_px, obs.yunet_geom)

                if cal_end is not None:
                    cal_xs.setdefault(tid, []).append(obs.x_center)
                    continue

                stats["total_post_cal_faces"] += 1
                if engine.is_clear_on_task_for_carbon_gate(tid):
                    stats["skipped_carbon_gate"] += 1
                    gated_skipped_by_key.add((clip_id, frame_idx, tid))
                elif tid in matched_det:
                    vlm_tids.append(tid)
                    vlm_boxes.append(matched_det[tid])

            if vlm_boxes:
                scores = desk_ctx.score_face_desks_batch(frame, vlm_boxes)
                for tid, sc in zip(vlm_tids, scores):
                    if sc is not None:
                        vlm_by_key[(clip_id, frame_idx, tid)] = float(sc)
                        stats["scored_vlm"] += 1

            done += 1
            if done % 200 == 0:
                skip_p = 100.0 * stats["skipped_carbon_gate"] / max(1, stats["total_post_cal_faces"])
                print(f"[eval_vlm_2fps] {clip_id}: {done}/{len(target_frames)} frames (gate_skip={skip_p:.1f}%)", flush=True)
            frame_idx += 1
        cap.release()

    payload = {
        "vlm_by_key": vlm_by_key,
        "gated_skipped_by_key": gated_skipped_by_key,
        "stats": stats,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    skip_p = 100.0 * stats["skipped_carbon_gate"] / max(1, stats["total_post_cal_faces"])
    print(f"[eval_vlm_2fps] finished in {payload['elapsed_s']}s (total_faces={stats['total_post_cal_faces']}, carbon_skip={skip_p:.1f}%, vlm_scored={stats['scored_vlm']})", flush=True)
    return payload


def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:.4f}" if isinstance(v, float) else "  n/a"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="eval/out/full3_vlm_l14_2fps_cache.pkl")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--export-model", default=None)
    parser.add_argument("--out-report", default="eval/out/vlm_temporal_l14_report.json")
    args = parser.parse_args()

    desk_ctx = DeskContextONNX(
        r"models\desk-context\clip_vit_l14_visual.onnx",
        r"eval\configs\clip_l14_desk_prompts.json",
        intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
    )
    batch_bench = bench_batch_vs_single(desk_ctx)
    print(f"[bench] CLIP-L/14 ONNX (provider GPU={desk_ctx.is_gpu}): 4x sequential={batch_bench['sequential_4x_ms']}ms vs batched={batch_bench['batched_4_ms']}ms ({batch_bench['speedup_x']}x faster)", flush=True)

    with open(r"eval\out\full3_scrfd_cache.pkl", "rb") as fh:
        by_clip, _ = pickle.load(fh)
    with open(r"eval\out\full3_gaze_2fps_cache.pkl", "rb") as fh:
        gp_2fps = pickle.load(fh)["gaze_by_key"]
    with open(r"eval\out\full3_vlm_backbones_cache.pkl", "rb") as fh:
        vlm_1fr = pickle.load(fh)["by_model"]["clip_l14"]

    if args.recompute or not os.path.exists(args.cache):
        vlm_2fps_payload = extract_gated_2fps_vlm(by_clip, gp_2fps, desk_ctx, args.cache)
    else:
        with open(args.cache, "rb") as fh:
            vlm_2fps_payload = pickle.load(fh)

    vlm_2fps = vlm_2fps_payload["vlm_by_key"]
    ema_alpha = tt2._ema_alpha_for_fps(2.0)
    dummy_c8 = TabularAttentionClassifier(
        model_type="logreg",
        classes=["on_task", "desk_work", "off_task"],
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
    ann_by_clip = {
        cid: set(load_annotations(csv_p).keys())
        for cid, _, csv_p, _ in CLIP_SOURCES
    }

    def build_rows(mode: str, b_idx: int = 0) -> list[tt2.FeatureRow]:
        rows: list[tt2.FeatureRow] = []
        shared_refs = []
        for clip_idx, (clip_id, (obs_list, cal_sec)) in enumerate(by_clip.items()):
            group_map = tt2._assign_clip_groups(obs_list, shared_students=True)
            engine = AttentionEngine(replace(cfg, calibration_seconds=cal_sec), classifier=dummy_c8)
            first_t = obs_list[0].t if obs_list else 0.0
            cal_xs: dict[int, list[float]] = {}
            vlm_win: dict[int, deque[tuple[float, float]]] = {}
            ann_set = ann_by_clip[clip_id]
            cal_end = (first_t + cal_sec) if clip_idx == 0 else None
            if clip_idx == 0:
                engine.start_calibration(first_t)
            for idx, obs in enumerate(obs_list):
                if not obs.detected or obs.track_id is None:
                    if cal_end is None and obs.truth in LABEL_TO_STATE:
                        rows.append(tt2.FeatureRow(group_map[idx], LABEL_TO_STATE[obs.truth], obs.face_px, obs.row, False, None, None, obs.t, clip_id))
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
                use_g = None if gpair is None else gpair[b_idx]
                if mode == "1fr" and cal_end is None and obs.frame_idx not in ann_set:
                    use_g_step = None
                else:
                    use_g_step = use_g

                desk_sc = None
                if cal_end is None:
                    if mode == "1fr":
                        if obs.frame_idx in ann_set and obs.student_id:
                            rec = vlm_1fr.get((clip_id, obs.frame_idx, obs.student_id))
                            if rec is not None:
                                desk_sc = float(rec["desk_max_2"] - rec["off_max_2"])
                    else:
                        desk_sc = vlm_2fps.get((clip_id, obs.frame_idx, obs.track_id))

                st_att, feats = engine.extract_features(
                    obs.track_id, obs.t, pose, use_g_step, obs.face_px, obs.yunet_geom, desk_context_logit=desk_sc
                )
                if cal_end is not None:
                    cal_xs.setdefault(obs.track_id, []).append(obs.x_center)
                    continue

                if feats is not None:
                    vw = vlm_win.setdefault(obs.track_id, deque())
                    while vw and vw[0][0] < obs.t - 5.0:
                        vw.popleft()
                    cur_v = float(feats["vlm_desk_minus_off"])
                    if desk_sc is not None:
                        vw.append((obs.t, float(desk_sc)))
                    vals5 = [v for _, v in vw]
                    feats["vlm_min_5s"] = min(vals5) if vals5 else cur_v
                    feats["vlm_mean_5s"] = statistics.mean(vals5) if vals5 else cur_v

                if obs.truth in LABEL_TO_STATE:
                    rows.append(tt2.FeatureRow(group_map[idx], LABEL_TO_STATE[obs.truth], obs.face_px, obs.row, True, feats, obs.track_id, obs.t, clip_id))
        return rows

    rows_1fr_m1 = build_rows("1fr", 0)
    rows_2fps_m1 = build_rows("2fps", 0)
    rows_2fps_r50 = build_rows("2fps", 1)

    c8 = TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES
    specs = [
        ("Carbon-Gated 1fr M1 (C8 L/14)", rows_1fr_m1, c8),
        ("Carbon-Gated 2fps M1 (C8 L/14)", rows_2fps_m1, c8),
        ("Carbon-Gated 2fps M1 + vlm_min_5s", rows_2fps_m1, c8 + ("vlm_min_5s",)),
        ("Carbon-Gated 2fps M1 + vlm_mean_5s", rows_2fps_m1, c8 + ("vlm_mean_5s",)),
        ("Carbon-Gated 2fps R50 (C8 L/14)", rows_2fps_r50, c8),
        ("Carbon-Gated 2fps R50 + vlm_min_5s", rows_2fps_r50, c8 + ("vlm_min_5s",)),
    ]

    results = []
    for name, vrows, fnames in specs:
        rep, l2 = tt2.run_loso_cv(vrows, "logreg", feature_names=fnames, prob_ema_alpha=ema_alpha)
        results.append({"name": name, "features": list(fnames), "median_l2": l2, "report": rep})

    print("\n=== CARBON-GATED 2-FPS CLIP-L/14 TEMPORAL 5-FOLD LOSO CV (767 HUMAN LABELS) ===")
    hdr = f"{'Variant':<34} | {'Acc':>6} {'MacF1':>6} {'MCC':>6} {'BinF1':>6} | {'on':>6} {'desk':>6} {'off':>6} | {'s1':>5} {'s2':>5} {'s3':>5} {'s4':>5} {'s5':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        ov = r["report"]["overall"]
        pl = ov["per_label"]
        fm = {f["held_out"]: f["val_macro_f1_all"] for f in r["report"]["loso_folds"]}
        print(
            f"{r['name']:<34} | "
            f"{_fmt(ov['accuracy_all'])} {_fmt(ov['macro_f1_all'])} {_fmt(ov['mcc'])} {_fmt(ov['binary_f1'])} | "
            f"{_fmt(pl['on_task']['f1_all'])} {_fmt(pl['desk_work']['f1_all'])} {_fmt(pl['off_task']['f1_all'])} | "
            f"{fm['s1']:5.3f} {fm['s2']:5.3f} {fm['s3']:5.3f} {fm['s4']:5.3f} {fm['s5']:5.3f}"
        )

    if args.export_model:
        c8_var = next(r for r in results if r["name"] == "Carbon-Gated 2fps M1 (C8 L/14)")
        c8_ov = c8_var["report"]["overall"]
        train_rows = [r for r in rows_2fps_m1 if r.detected and r.features is not None]
        X_all, y_all = tt2._to_matrix(train_rows, c8)
        clf_out = tt2.fit_logreg(X_all, y_all, feature_names=c8, classes=tt2.DEFAULT_CLASSES, l2=c8_var["median_l2"])
        clf_out.metadata.update({
            "selected_variant": c8_var["name"],
            "backend": "rtmpose_cascade",
            "gaze_backbone": "mobileone_s0",
            "desk_context_model": "openai/clip-vit-large-patch14",
            "carbon_gated": True,
            "prob_ema_alpha": ema_alpha,
            "loso_macro_f1_all": c8_ov.get("macro_f1_all"),
            "loso_accuracy_all": c8_ov.get("accuracy_all"),
            "loso_mcc": c8_ov.get("mcc"),
            "loso_binary_f1": c8_ov.get("binary_f1"),
            "train_samples": len(train_rows),
            "n_clips": len(by_clip),
            "shared_calibration": True,
        })
        clf_out.save(args.export_model)
        verify_eng = AttentionEngine(replace(cfg, classifier_path=args.export_model))
        assert verify_eng.classifier is not None
        print(f"\n[eval_vlm_2fps] exported Carbon-Gated Compact-8 -> {args.export_model} (reload OK)")

    os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "batch_bench": batch_bench,
                "stats": vlm_2fps_payload["stats"],
                "variants": results,
            },
            fh,
            indent=2,
        )
    print(f"Saved -> {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
