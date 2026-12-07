#!/usr/bin/env python3
"""
Unified 2-Room (10-Student) Continuous 2-FPS Extraction, Zero-Shot OOD Audit,
and Multi-Room Benchmark Suite:
  - Room 1: IMG_6585 / IMG_6586 / IMG_6587 (5 students: r1_s1..r1_s5, 767 labels)
  - Room 2: D:\Intern\IMG_1821.MOV + annotations/IMG_1821.csv (5 students across
    3 depth rows: r2_s1..r2_s5, ~419 scorable labels >= 24px)

Usage (from backend/):
  python eval/eval_2room_benchmax.py
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import csv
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

import eval.eval_benchmax_v2 as eb2                                        # noqa: E402
import eval.train_tier2 as tt2                                              # noqa: E402

RawObs = tt2.RawObs

from app.config import settings                                             # noqa: E402
from app.pipeline.attention_classifier import (                             # noqa: E402
    DEFAULT_CLASSES,
    TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
    TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
    TIER2_BENCHMAX_V2_UNION_FEATURE_NAMES,
    TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES,
    TIER2_BENCHMAX_V5_FAST_FEATURE_NAMES,
    TIER2_BENCHMAX_V5_HEAVY_FEATURE_NAMES,
    TIER2_BENCHMAX_V5_POSE_ONLY_FEATURE_NAMES,
    TIER2_BENCHMAX_V5_UNION_FEATURE_NAMES,
    TIER2_COMPACT7_GAZE_FEATURE_NAMES,
    TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES,
    TabularAttentionClassifier,
    _prepare_training_data,
    _softmax_2d,
    compute_yunet_geometry,
    hmm_filter_probs,
)
from app.pipeline.desk_context_onnx import (                               # noqa: E402
    DeskContextONNX,
    desk_crop_visibility,
)
from app.pipeline.engagement_engine import (                                # noqa: E402
    AttentionConfig,
    AttentionEngine,
    StudentAttention,
)
from app.pipeline.frame_distributor import _crop_with_margin                # noqa: E402
from app.pipeline.gaze_onnx import GazeEstimatorONNX                        # noqa: E402
from app.pipeline.head_pose import HeadPose, pose_from_matrix               # noqa: E402
from app.pipeline.mediapipe_init import FacePipelineConfig                  # noqa: E402
from app.pipeline.rtmpose_onnx import RTMPoseONNX                           # noqa: E402
from app.pipeline.scrfd_detector import create_face_detector                # noqa: E402
from app.pipeline.tracker import FaceTracker                                # noqa: E402
from eval.annotations import LABEL_TO_STATE                                 # noqa: E402
from eval.metrics import Scorer, iou                                        # noqa: E402

IMG1821_VIDEO = r"D:\Intern\IMG_1821.MOV"
IMG1821_CSV = r"annotations\IMG_1821.csv"
IMG1821_CACHE = r"eval\out\img1821_2fps_full_cache.pkl"

SIGLIP224_ONNX = r"models\desk-context\siglip_b16_visual.onnx"
SIGLIP224_PROMPTS = r"eval\configs\siglip_b16_desk_prompts.json"
SO400M_ONNX = r"models\desk-context\siglip_so400m_384_visual.onnx"
SO400M_PROMPTS = r"eval\configs\siglip_so400m_384_desk_prompts.json"

CAL_START_FRAME = 300
CAL_END_FRAME = 450
STRIDE_FRAMES = 15  # 2.0 Hz at 30.0 fps


def _load_img1821_annotations(csv_path: str) -> dict[int, list[dict]]:
    by_frame: dict[int, list[dict]] = defaultdict(list)
    with open(csv_path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            lbl = str(r["label"]).strip()
            if lbl not in LABEL_TO_STATE:
                continue
            w = float(r["w"])
            h = float(r["h"])
            if w < 24.0:  # ignore tiny background non-student (< MIN_FACE_PX=24)
                continue
            by_frame[int(r["frame_idx"])].append({
                "x": float(r["x"]),
                "y": float(r["y"]),
                "w": w,
                "h": h,
                "cx": (float(r["x"]) + 0.5 * w) / 1920.0,
                "cy": (float(r["y"]) + 0.5 * h) / 1080.0,
                "label": lbl,
                "row": None if not r.get("row") else int(r["row"]),
            })
    return by_frame


def extract_img1821_2fps_cache(cache_path: str = IMG1821_CACHE) -> dict:
    t0 = time.perf_counter()
    print(f"[img1821_extract] Extracting 2-FPS full cache from {IMG1821_VIDEO}...", flush=True)

    detector = create_face_detector(settings, backend_override="scrfd")
    mp_pipe = FacePipelineConfig(max_faces=40)
    rtm_model = RTMPoseONNX(settings.RTMPOSE_MODEL_PATH, intra_op_threads=settings.ONNX_INTRA_OP_THREADS)
    m1_gaze = GazeEstimatorONNX(backbone="mobileone_s0", intra_op_threads=settings.ONNX_INTRA_OP_THREADS)
    r50_gaze = GazeEstimatorONNX(backbone="resnet50", intra_op_threads=settings.ONNX_INTRA_OP_THREADS)
    sig_ctx = DeskContextONNX(SIGLIP224_ONNX, SIGLIP224_PROMPTS, intra_op_threads=settings.ONNX_INTRA_OP_THREADS)
    so_ctx = DeskContextONNX(SO400M_ONNX, SO400M_PROMPTS, intra_op_threads=settings.ONNX_INTRA_OP_THREADS)

    anns_by_frame = _load_img1821_annotations(IMG1821_CSV)
    total_post_anns = sum(len(v) for f, v in anns_by_frame.items() if f > CAL_END_FRAME)
    print(f"[img1821_extract] Post-cal (>{CAL_END_FRAME}) scorable CSV boxes: {total_post_anns}", flush=True)

    cap = cv2.VideoCapture(IMG1821_VIDEO)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {IMG1821_VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_fr = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    h_fr = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080

    tracker = FaceTracker(iou_threshold=0.3, max_lost_frames=15)
    ema_boxes: dict[int, tuple[float, float, float, float]] = {}
    box_alpha = 0.35

    obs_list: list[RawObs] = []
    y_by_key: dict[tuple[int, int], float] = {}
    gp_2fps: dict[tuple[str, int, int], tuple[Optional[tuple[float, float]], Optional[tuple[float, float]]]] = {}
    sig224_2fps: dict[tuple[str, int, int], float] = {}
    so400m_axes_2fps: dict[tuple[str, int, int], dict[str, float]] = {}

    cal_track_pts: dict[int, list[tuple[float, float]]] = defaultdict(list)
    seat_anchors: list[tuple[str, float, float]] = []
    matched_anns = 0

    cap.set(cv2.CAP_PROP_POS_FRAMES, CAL_START_FRAME)
    for fi in range(CAL_START_FRAME, total_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if (fi - CAL_START_FRAME) % STRIDE_FRAMES != 0:
            continue

        t_now = (fi - CAL_START_FRAME) / fps
        dets = detector.detect(frame)
        dets = sorted(dets, key=lambda d: d.score, reverse=True)[: settings.MAX_FACES_PER_CAMERA]
        tracked = tracker.update(dets)

        # Finalize physical 2D seat anchors right after calibration window ends
        if fi > CAL_END_FRAME and not seat_anchors:
            pts = [
                (statistics.median(p[0] for p in xy), statistics.median(p[1] for p in xy))
                for xy in cal_track_pts.values()
                if xy
            ]
            pts.sort(key=lambda p: p[0])
            seat_anchors = [(f"r2_s{i+1}", px, py) for i, (px, py) in enumerate(pts)]
            print(f"[img1821_extract] Physical seat anchors: {[(s, round(x,3), round(y,3)) for s, x, y in seat_anchors]}", flush=True)

        # Match annotations on annotated post-calibration frames to tracked detections
        det_truth: dict[int, tuple[str, str, Optional[int]]] = {}
        if fi > CAL_END_FRAME and fi in anns_by_frame and tracked:
            used_tids: set[int] = set()
            for ann in anns_by_frame[fi]:
                ax, ay, aw, ah = ann["x"], ann["y"], ann["w"], ann["h"]
                ann_box = (ax, ay, ax + aw, ay + ah)
                best_tid, best_sc = None, -1.0
                for tid, det in tracked:
                    if tid in used_tids:
                        continue
                    ov = iou(ann_box, (det.x, det.y, det.x + det.w, det.y + det.h))
                    cx_d = (det.x + 0.5 * det.w) / w_fr
                    cy_d = (det.y + 0.5 * det.h) / h_fr
                    cdist = math.hypot(cx_d - ann["cx"], cy_d - ann["cy"])
                    sc = ov + max(0.0, 0.25 - cdist) if (ov >= 0.20 or cdist <= 0.08) else -1.0
                    if sc > best_sc:
                        best_sc, best_tid = sc, tid
                if best_tid is not None:
                    used_tids.add(best_tid)
                    phys_sid = min(
                        seat_anchors,
                        key=lambda sa: math.hypot(ann["cx"] - sa[1], ann["cy"] - sa[2]),
                    )[0]
                    det_truth[best_tid] = (ann["label"], phys_sid, ann["row"])
                    matched_anns += 1

        stab_boxes: list[tuple[int, int, int, int]] = []
        vlm_tids: list[int] = []
        for tid, det in tracked:
            x_norm = (det.x + 0.5 * det.w) / w_fr
            y_norm = (det.y + 0.5 * det.h) / h_fr
            y_by_key[(fi, tid)] = y_norm
            if fi <= CAL_END_FRAME:
                cal_track_pts[tid].append((x_norm, y_norm))

            prev_b = ema_boxes.get(tid)
            if prev_b is None:
                sb = (float(det.x), float(det.y), float(det.w), float(det.h))
            else:
                sb = (
                    box_alpha * det.x + (1.0 - box_alpha) * prev_b[0],
                    box_alpha * det.y + (1.0 - box_alpha) * prev_b[1],
                    box_alpha * det.w + (1.0 - box_alpha) * prev_b[2],
                    box_alpha * det.h + (1.0 - box_alpha) * prev_b[3],
                )
            ema_boxes[tid] = sb
            sbox = (int(round(sb[0])), int(round(sb[1])), int(round(sb[2])), int(round(sb[3])))

            mp_pose_t: Optional[tuple[float, float, float]] = None
            crop = _crop_with_margin(frame, det, margin=0.15)
            if crop is not None:
                res_mp = mp_pipe.process_crop(crop)
                if res_mp.facial_transformation_matrixes:
                    hp = pose_from_matrix(res_mp.facial_transformation_matrixes[0])
                    mp_pose_t = (float(hp.yaw), float(hp.pitch), float(hp.roll))

            rtm_hp = rtm_model.estimate_head_pose(frame, (det.x, det.y, det.w, det.h))
            rtm_pose_t = None if rtm_hp is None else (float(rtm_hp.yaw), float(rtm_hp.pitch), float(rtm_hp.roll))

            g1 = m1_gaze.estimate(frame, det)
            g2 = r50_gaze.estimate(frame, det)
            gp_2fps[("room2_IMG_1821", fi, tid)] = (
                None if g1 is None else (float(g1.yaw), float(g1.pitch)),
                None if g2 is None else (float(g2.yaw), float(g2.pitch)),
            )

            tr_info = det_truth.get(tid)
            phys_sid = tr_info[1] if tr_info else (
                min(seat_anchors, key=lambda sa: math.hypot(x_norm - sa[1], y_norm - sa[2]))[0]
                if seat_anchors else None
            )
            obs_list.append(RawObs(
                clip_id="room2_IMG_1821",
                frame_idx=fi,
                t=t_now,
                track_id=tid,
                x_center=x_norm,
                face_px=det.size_px,
                mp_pose=mp_pose_t,
                sd_pose=None,
                yunet_geom=compute_yunet_geometry(det.landmarks),
                truth=tr_info[0] if tr_info else None,
                student_id=phys_sid,
                row=tr_info[2] if tr_info else None,
                detected=True,
                rtm_pose=rtm_pose_t,
            ))
            if fi > CAL_END_FRAME:
                vlm_tids.append(tid)
                stab_boxes.append(sbox)

        if stab_boxes:
            s2_vals = sig_ctx.score_face_desks_batch(frame, stab_boxes)
            ax_vals = so_ctx.score_face_desks_axes_batch(frame, stab_boxes)
            for tid, s2v, axv in zip(vlm_tids, s2_vals, ax_vals):
                if s2v is not None:
                    sig224_2fps[("room2_IMG_1821", fi, tid)] = float(s2v)
                if axv is not None:
                    so400m_axes_2fps[("room2_IMG_1821", fi, tid)] = axv

        if (fi - CAL_START_FRAME) % 1500 == 0:
            print(
                f"[img1821_extract] f={fi}/{total_frames} ({fi/fps:.1f}s) | matched_anns={matched_anns}/{total_post_anns} | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    cap.release()
    seat_cnt = Counter(o.student_id for o in obs_list if o.truth is not None)
    print(
        f"[img1821_extract] DONE in {time.perf_counter()-t0:.1f}s | matched={matched_anns}/{total_post_anns} | by_seat={dict(sorted(seat_cnt.items()))}",
        flush=True,
    )
    payload = {
        "obs_list": obs_list,
        "cal_sec": 5.0,
        "y_by_key": y_by_key,
        "seat_anchors": seat_anchors,
        "gp_2fps": gp_2fps,
        "sig224_2fps": sig224_2fps,
        "so400m_axes_2fps": so400m_axes_2fps,
        "matched_anns": matched_anns,
        "total_post_anns": total_post_anns,
    }
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[img1821_extract] Saved -> {cache_path}", flush=True)
    return payload


def build_room2_stream(
    r2_cache: dict,
    b_idx: int = 1,
    min_face_px_for_gaze: int = 40,
    rtm_under_px: int = 40,
) -> list[tuple[bool, tt2.FeatureRow]]:
    obs_list: list[RawObs] = r2_cache["obs_list"]
    y_by_key: dict[tuple[int, int], float] = r2_cache["y_by_key"]
    gp_2fps = r2_cache["gp_2fps"]
    sig224_2fps = r2_cache["sig224_2fps"]
    so_axes_2fps = r2_cache["so400m_axes_2fps"]
    cal_sec = float(r2_cache["cal_sec"])

    ema_alpha = tt2._ema_alpha_for_fps(2.0)
    dummy_c8 = TabularAttentionClassifier(
        "logreg", list(DEFAULT_CLASSES), list(TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES),
        np.zeros(8), np.ones(8), {"W": np.zeros((8, 3)), "b": np.zeros(3)},
    )
    cfg = replace(
        AttentionConfig.from_settings(settings),
        ema_alpha=ema_alpha,
        min_face_px=24,
        min_face_px_for_gaze=min_face_px_for_gaze,
        calibration_seconds=cal_sec,
        classifier_path="",
    )
    engine = AttentionEngine(cfg, classifier=dummy_c8)
    first_t = obs_list[0].t if obs_list else 0.0
    cal_xy: dict[int, list[tuple[float, float]]] = {}
    seat_refs: list[tuple[float, float, HeadPose, Optional[float], Optional[float], Optional[float]]] = []
    cal_end: Optional[float] = first_t + cal_sec
    engine.start_calibration(first_t)

    last_sig224: dict[int, float] = {}
    last_sig224_t: dict[int, float] = {}
    last_axes: dict[int, dict[str, float]] = {}
    last_axes_t: dict[int, float] = {}
    gp_win: dict[int, deque[tuple[float, float]]] = {}

    stream: list[tuple[bool, tt2.FeatureRow]] = []
    for obs in obs_list:
        if not obs.detected or obs.track_id is None:
            continue
        tid = obs.track_id
        yc = y_by_key.get((obs.frame_idx, tid), 0.5)

        if cal_end is not None and obs.t >= cal_end:
            engine.finish_calibration()
            cal_end = None
            for c_tid, st in engine.students.items():
                pts = cal_xy.get(c_tid)
                if st.is_calibrated and st.reference is not None and pts:
                    seat_refs.append((
                        statistics.median(p[0] for p in pts),
                        statistics.median(p[1] for p in pts),
                        st.reference,
                        st.ref_nose_x,
                        st.ref_nose_y,
                        st.ref_gaze_pitch,
                    ))

        if cal_end is None and seat_refs:
            ex = engine.students.get(tid)
            if ex is None or not ex.is_calibrated:
                sx, sy, rp, rnx, rny, rgp = min(
                    seat_refs, key=lambda sr: math.hypot(obs.x_center - sr[0], yc - sr[1])
                )
                if math.hypot(obs.x_center - sx, yc - sy) <= 0.12:
                    st = engine.students.setdefault(tid, StudentAttention(track_id=tid))
                    st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch = rp, rnx, rny, rgp

        if obs.face_px < rtm_under_px and obs.rtm_pose is not None:
            rp_raw = obs.rtm_pose
        else:
            rp_raw = obs.mp_pose if obs.mp_pose is not None else obs.rtm_pose
        pose = None if rp_raw is None else HeadPose(*rp_raw)
        gpair = gp_2fps.get((obs.clip_id, obs.frame_idx, tid))
        use_g = None if gpair is None else gpair[b_idx]

        ax = None if cal_end is not None else so_axes_2fps.get((obs.clip_id, obs.frame_idx, tid))
        so_sc = None if ax is None else float(ax["desk_minus_off"])
        s2_sc = None if cal_end is not None else sig224_2fps.get((obs.clip_id, obs.frame_idx, tid))

        _, feats = engine.extract_features(
            tid, obs.t, pose, use_g, obs.face_px, obs.yunet_geom, desk_context_logit=so_sc
        )
        if cal_end is not None:
            cal_xy.setdefault(tid, []).append((obs.x_center, yc))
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
        fy_px = int(round(yc * 1080.0 - 0.5 * obs.face_px))
        feats["desk_vis"] = desk_crop_visibility((1080, 1920), (0, fy_px, obs.face_px, obs.face_px))

        w = gp_win.setdefault(tid, deque())
        while w and w[0][0] < obs.t - 3.0:
            w.popleft()
        w.append((obs.t, feats["gaze_dev_pitch"]))
        feats["gaze_pitch_mean_3s"] = float(statistics.mean(v for _, v in w))

        gid = obs.student_id or min(
            r2_cache["seat_anchors"],
            key=lambda sa: math.hypot(obs.x_center - sa[1], yc - sa[2]),
        )[0]
        is_ann = obs.truth in LABEL_TO_STATE
        lbl = LABEL_TO_STATE[obs.truth] if is_ann else "on_task"
        stream.append((is_ann, tt2.FeatureRow(gid, lbl, obs.face_px, obs.row, True, feats, tid, obs.t, obs.clip_id)))
    return stream


def _tag_room1(st: list[tuple[bool, tt2.FeatureRow]]) -> list[tuple[bool, tt2.FeatureRow]]:
    out = []
    for is_ann, r in st:
        gid = r.group_id if str(r.group_id).startswith("r1_") else f"r1_{r.group_id}"
        feats = dict(r.features)
        feats.setdefault("desk_vis", 1.0)
        out.append((is_ann, replace(r, group_id=gid, features=feats)))
    return out


def _flat_ov(rep: dict) -> dict:
    ov = dict(rep["overall"])
    prob = ov.pop("probabilistic", {})
    ov.update(prob)
    return ov


def eval_zero_shot_room2(
    clf: TabularAttentionClassifier,
    st_r2: list[tuple[bool, tt2.FeatureRow]],
    force_fast: bool = False,
) -> dict:
    sc = Scorer()
    by_st: dict[str, Scorer] = {}
    hmm_state: dict = {}
    err_clusters: dict[tuple[str, str, str], list[dict]] = defaultdict(list)

    for is_ann, r in st_r2:
        fd = dict(r.features)
        if force_fast:
            fd["_force_fast"] = 1.0
        raw_p = clf.predict_proba(fd)
        key = (r.clip_id, r.group_id, r.track_id)
        if key not in hmm_state:
            pt, prev_p = r.t, None
        else:
            pt, prev_p = hmm_state[key]
        dt = max(0.05, min(5.0, float(r.t - pt)))
        post = hmm_filter_probs(prev_p, raw_p, dt=dt, stay_1s=clf.hmm_stay_1s, gamma=clf.hmm_gamma)
        hmm_state[key] = (r.t, post)
        if is_ann:
            pred = max(post.items(), key=lambda kv: kv[1])[0]
            sc.add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=post)
            by_st.setdefault(r.group_id, Scorer()).add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=post)
            if pred != r.truth_state:
                err_clusters[(r.group_id, r.truth_state, pred)].append({
                    "px": r.face_px,
                    "yaw": fd["abs_dev_yaw"],
                    "pitch": fd["dev_pitch"],
                    "g_pitch": fd["gaze_dev_pitch"],
                    "sig224": fd["siglip_desk_minus_off"],
                    "v_ph": fd["vlm_desk_minus_phone"],
                    "v_ot": fd["vlm_desk_minus_other"],
                })

    rep = sc.report()
    rep["overall"] = _flat_ov(rep)
    rep["per_student"] = {}
    for k, v in sorted(by_st.items()):
        v_ov = _flat_ov(v.report())
        rep["per_student"][k] = {
            "n": v_ov["n_total"],
            "acc": v_ov["accuracy_all"],
            "mac_f1": v_ov["macro_f1_all"],
        }
    rep["top_error_clusters"] = [
        {
            "student": sid,
            "true": tr,
            "pred": pr,
            "count": len(items),
            "mean_px": round(float(np.mean([x["px"] for x in items])), 1),
            "mean_yaw": round(float(np.mean([x["yaw"] for x in items])), 1),
            "mean_pitch": round(float(np.mean([x["pitch"] for x in items])), 1),
            "mean_g_pitch": round(float(np.mean([x["g_pitch"] for x in items])), 1),
            "mean_sig224": round(float(np.mean([x["sig224"] for x in items])), 2),
            "mean_v_ph": round(float(np.mean([x["v_ph"] for x in items])), 2),
            "mean_v_ot": round(float(np.mean([x["v_ot"] for x in items])), 2),
        }
        for (sid, tr, pr), items in sorted(err_clusters.items(), key=lambda kv: -len(kv[1]))
    ]
    return rep


def fit_weighted_logreg_ls(
    X: np.ndarray,
    y: list[str],
    feature_names: tuple[str, ...] | list[str],
    sample_mult: Optional[np.ndarray] = None,
    l2: float = 3.0,
    ls: float = 0.0,
) -> TabularAttentionClassifier:
    X_std, _, Y_oh, sw, mean, std, cls_list = _prepare_training_data(
        X, y, DEFAULT_CLASSES, "balanced"
    )
    if sample_mult is not None:
        sw = sw * np.asarray(sample_mult, dtype=np.float64)
        sw = sw / max(1e-12, float(sw.mean()))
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


def eval_2room_variant(
    name: str,
    pk: dict,
    heavy_fn: tuple[str, ...],
    fast_fn: tuple[str, ...],
    l2: float = 3.0,
    stay_1s: float = 0.86,
    gamma: float = 0.40,
    tau: Optional[float] = 3.5,
    yaw_c: float = 24.0,
    ls: float = 0.0,
    room_balanced: bool = False,
) -> dict:
    st = pk["st"]; ann_idx = pk["ann_idx"]; folds = pk["folds"]; f2i = pk["f2i"]
    X = pk["X"]; SIG = pk["SIG"]; YAW = pk["YAW"]; IS_A = pk["IS_A"]
    Y = pk["Y"]; G = pk["G"]; T = pk["T"]; K = pk["K"]
    is_r2 = np.array([str(g).startswith("r2_") for g in G], dtype=bool)
    hc = [f2i[c] for c in heavy_fn]
    fc = [f2i[c] for c in fast_fn]

    def pred_raw(tr_idx: np.ndarray, sub_idx: np.ndarray) -> np.ndarray:
        y_tr = [DEFAULT_CLASSES[Y[i]] for i in tr_idx]
        mult = None
        if room_balanced:
            r2_tr = is_r2[tr_idx]
            n1, n2 = int(np.sum(~r2_tr)), int(np.sum(r2_tr))
            if n1 > 0 and n2 > 0:
                mult = np.where(r2_tr, float(n1) / float(n2), 1.0)
        cf = fit_weighted_logreg_ls(X[tr_idx][:, fc], y_tr, fast_fn, sample_mult=mult, l2=l2, ls=ls)
        ch = fit_weighted_logreg_ls(X[tr_idx][:, hc], y_tr, heavy_fn, sample_mult=mult, l2=l2, ls=ls)
        Pf = eb2._batch_prob(cf, X, sub_idx, fc)
        if tau is None:
            return Pf
        Ph = eb2._batch_prob(ch, X, sub_idx, hc)
        esc = (SIG[sub_idx] > 1e-6) & (SIG[sub_idx] < tau) & (YAW[sub_idx] < yaw_c)
        return np.where(esc[:, None], Ph, Pf)

    # 1. 10-Fold Student LOSO CV
    oof: dict[int, dict[str, float]] = {}
    for held in folds:
        tr_idx = np.array([i for i in ann_idx if G[i] != held], dtype=np.int64)
        h_idx = np.array([i for i in range(len(st)) if G[i] == held], dtype=np.int64)
        fl = eb2._hmm_fast(T, K, h_idx, pred_raw(tr_idx, h_idx), stay_1s, gamma)
        for li, gi in enumerate(h_idx):
            if IS_A[gi]:
                oof[gi] = {c: float(fl[li, j]) for j, c in enumerate(DEFAULT_CLASSES)}

    sc_all, sc_r1, sc_r2 = Scorer(), Scorer(), Scorer()
    by_st: dict[str, Scorer] = {}
    for gi in ann_idx:
        r = st[gi][1]; p = oof[gi]
        pred = max(p.items(), key=lambda kv: kv[1])[0]
        sc_all.add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
        by_st.setdefault(r.group_id, Scorer()).add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
        (sc_r2 if str(r.group_id).startswith("r2_") else sc_r1).add(
            r.truth_state, pred, r.face_px, r.row, r.detected, probs=p
        )

    # 2. 2-Fold Leave-One-Room-Out (LORO: R1->R2 and R2->R1)
    loro_reps = {}
    for target_r2, lbl_r in ((True, "R1_to_R2"), (False, "R2_to_R1")):
        tr_idx = np.array([i for i in ann_idx if bool(is_r2[i]) != target_r2], dtype=np.int64)
        h_idx = np.array([i for i in range(len(st)) if bool(is_r2[i]) == target_r2], dtype=np.int64)
        fl = eb2._hmm_fast(T, K, h_idx, pred_raw(tr_idx, h_idx), stay_1s, gamma)
        sc_l = Scorer()
        for li, gi in enumerate(h_idx):
            if IS_A[gi]:
                r = st[gi][1]
                p = {c: float(fl[li, j]) for j, c in enumerate(DEFAULT_CLASSES)}
                pred = max(p.items(), key=lambda kv: kv[1])[0]
                sc_l.add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
        l_ov = _flat_ov(sc_l.report())
        loro_reps[lbl_r] = {
            "acc": l_ov["accuracy_all"],
            "mac_f1": l_ov["macro_f1_all"],
            "log_loss": l_ov["log_loss"],
        }

    rep_all_ov = _flat_ov(sc_all.report())
    rep_r1 = _flat_ov(sc_r1.report())
    rep_r2 = _flat_ov(sc_r2.report())
    per_st = {k: _flat_ov(v.report()) for k, v in sorted(by_st.items())}
    return {
        "name": name,
        "overall": rep_all_ov,
        "room1": {"acc": rep_r1["accuracy_all"], "mac_f1": rep_r1["macro_f1_all"], "ll": rep_r1["log_loss"]},
        "room2": {"acc": rep_r2["accuracy_all"], "mac_f1": rep_r2["macro_f1_all"], "ll": rep_r2["log_loss"]},
        "r2_s3": {"acc": per_st["r2_s3"]["accuracy_all"], "mac_f1": per_st["r2_s3"]["macro_f1_all"]},
        "loro": loro_reps,
        "per_student_f1": {k: v["macro_f1_all"] for k, v in per_st.items()},
    }


def _room_balanced_mult(is_r2_arr: np.ndarray) -> Optional[np.ndarray]:
    n1 = int(np.sum(~is_r2_arr))
    n2 = int(np.sum(is_r2_arr))
    if n1 > 0 and n2 > 0:
        return np.where(is_r2_arr, float(n1) / float(n2), 1.0)
    return None


def eval_benchmax_v3_variant(
    name: str,
    pk: dict,
    heavy_fn: tuple[str, ...],
    fast_fn: tuple[str, ...],
    pose_only_fn: tuple[str, ...],
    dvis_thr: float = 0.70,
    l2: float = 5.0,
    stay_1s: float = 0.35,
    gamma: float = 1.00,
    tau: Optional[float] = 5.0,
    yaw_c: float = 35.0,
    ls: float = 0.0,
    room_balanced: bool = True,
    pose_only_no_frontal_off: bool = True,
    l2_pose: Optional[float] = None,
) -> dict:
    st = pk["st"]; ann_idx = pk["ann_idx"]; folds = pk["folds"]; f2i = pk["f2i"]
    X = pk["X"]; SIG = pk["SIG"]; YAW = pk["YAW"]; IS_A = pk["IS_A"]
    Y = pk["Y"]; G = pk["G"]; T = pk["T"]; K = pk["K"]
    DVIS = X[:, f2i["desk_vis"]]
    is_r2 = np.array([str(g).startswith("r2_") for g in G], dtype=bool)
    hc = [f2i[c] for c in heavy_fn]
    fc = [f2i[c] for c in fast_fn]
    pc = [f2i[c] for c in pose_only_fn]

    def pred_raw(tr_idx: np.ndarray, sub_idx: np.ndarray) -> np.ndarray:
        v_mask = DVIS[tr_idx] >= dvis_thr
        tr_v = tr_idx[v_mask] if int(np.sum(v_mask)) > 50 else tr_idx
        y_v = [DEFAULT_CLASSES[Y[i]] for i in tr_v]
        m_v = _room_balanced_mult(is_r2[tr_v]) if room_balanced else None

        if pose_only_no_frontal_off:
            off_idx = DEFAULT_CLASSES.index("off_task")
            po_mask = ~((Y[tr_idx] == off_idx) & (YAW[tr_idx] < 25.0))
            tr_p = tr_idx[po_mask]
        else:
            tr_p = tr_idx
        y_p = [DEFAULT_CLASSES[Y[i]] for i in tr_p]
        m_p = _room_balanced_mult(is_r2[tr_p]) if room_balanced else None

        cf = fit_weighted_logreg_ls(X[tr_v][:, fc], y_v, fast_fn, sample_mult=m_v, l2=l2, ls=ls)
        ch = fit_weighted_logreg_ls(X[tr_v][:, hc], y_v, heavy_fn, sample_mult=m_v, l2=l2, ls=ls)
        l2_p = l2 if l2_pose is None else float(l2_pose)
        cp = fit_weighted_logreg_ls(X[tr_p][:, pc], y_p, pose_only_fn, sample_mult=m_p, l2=l2_p, ls=ls)

        Pf = eb2._batch_prob(cf, X, sub_idx, fc)
        Pp = eb2._batch_prob(cp, X, sub_idx, pc)
        if tau is None:
            Pv = Pf
        else:
            Ph = eb2._batch_prob(ch, X, sub_idx, hc)
            esc = (SIG[sub_idx] > 1e-6) & (SIG[sub_idx] < tau) & (YAW[sub_idx] < yaw_c)
            Pv = np.where(esc[:, None], Ph, Pf)
        clip_mask = DVIS[sub_idx] < dvis_thr
        return np.where(clip_mask[:, None], Pp, Pv)

    oof: dict[int, dict[str, float]] = {}
    for held in folds:
        tr_idx = np.array([i for i in ann_idx if G[i] != held], dtype=np.int64)
        h_idx = np.array([i for i in range(len(st)) if G[i] == held], dtype=np.int64)
        fl = eb2._hmm_fast(T, K, h_idx, pred_raw(tr_idx, h_idx), stay_1s, gamma)
        for li, gi in enumerate(h_idx):
            if IS_A[gi]:
                oof[gi] = {c: float(fl[li, j]) for j, c in enumerate(DEFAULT_CLASSES)}

    sc_all, sc_r1, sc_r2 = Scorer(), Scorer(), Scorer()
    by_st: dict[str, Scorer] = {}
    for gi in ann_idx:
        r = st[gi][1]; p = oof[gi]
        pred = max(p.items(), key=lambda kv: kv[1])[0]
        sc_all.add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
        by_st.setdefault(r.group_id, Scorer()).add(r.truth_state, pred, r.face_px, r.row, r.detected, probs=p)
        (sc_r2 if str(r.group_id).startswith("r2_") else sc_r1).add(
            r.truth_state, pred, r.face_px, r.row, r.detected, probs=p
        )

    loro_reps = {}
    for target_r2, lbl_r in ((True, "R1_to_R2"), (False, "R2_to_R1")):
        tr_idx = np.array([i for i in ann_idx if bool(is_r2[i]) != target_r2], dtype=np.int64)
        h_idx = np.array([i for i in range(len(st)) if bool(is_r2[i]) == target_r2], dtype=np.int64)
        fl = eb2._hmm_fast(T, K, h_idx, pred_raw(tr_idx, h_idx), stay_1s, gamma)
        sc_l = Scorer()
        for li, gi in enumerate(h_idx):
            if IS_A[gi]:
                r = st[gi][1]
                p = {c: float(fl[li, j]) for j, c in enumerate(DEFAULT_CLASSES)}
                sc_l.add(r.truth_state, max(p.items(), key=lambda kv: kv[1])[0], r.face_px, r.row, r.detected, probs=p)
        l_ov = _flat_ov(sc_l.report())
        loro_reps[lbl_r] = {"acc": l_ov["accuracy_all"], "mac_f1": l_ov["macro_f1_all"], "log_loss": l_ov["log_loss"]}

    per_st = {k: _flat_ov(v.report()) for k, v in sorted(by_st.items())}
    rep_all_ov = _flat_ov(sc_all.report())
    rep_r1 = _flat_ov(sc_r1.report())
    rep_r2 = _flat_ov(sc_r2.report())
    return {
        "name": name,
        "overall": rep_all_ov,
        "room1": {"acc": rep_r1["accuracy_all"], "mac_f1": rep_r1["macro_f1_all"], "ll": rep_r1["log_loss"]},
        "room2": {"acc": rep_r2["accuracy_all"], "mac_f1": rep_r2["macro_f1_all"], "ll": rep_r2["log_loss"]},
        "r2_s2": {"acc": per_st["r2_s2"]["accuracy_all"], "mac_f1": per_st["r2_s2"]["macro_f1_all"]},
        "r2_s3": {"acc": per_st["r2_s3"]["accuracy_all"], "mac_f1": per_st["r2_s3"]["macro_f1_all"]},
        "loro": loro_reps,
        "per_student_acc": {k: v["accuracy_all"] for k, v in per_st.items()},
        "per_student_f1": {k: v["macro_f1_all"] for k, v in per_st.items()},
    }


def build_benchmax_v4_streams(
    r1_by_clip: dict,
    r1_gp: dict,
    r1_sig224: dict,
    r1_so_axes: dict,
    r2_cache: dict,
    b_idx: int = 1,
    min_face_px_for_gaze: int = 40,
    rtm_under_px: int = 40,
    rtm_yaw_mult: float = 1.65,
    dvis_thr: float = 0.70,
) -> list[tuple[bool, tt2.FeatureRow]]:
    """
    Build combined Room 1 + Room 2 continuous 2-FPS Benchmax v4 feature streams
    through AttentionEngine with causal seat-balanced room VLM calibration,
    responsive EMA (EMA_SMOOTHING_SECONDS=0.26) & window (1.5s), and calibrated
    1.65x RTMPose yaw scaling on <40 px / fallback frames.
    """
    ema_alpha = 1.0 - math.exp(-1.0 / (float(settings.EMA_SMOOTHING_SECONDS) * 2.0))
    dummy_c8 = TabularAttentionClassifier(
        "logreg", list(DEFAULT_CLASSES), list(TIER2_COMPACT8_GAZE_VLM_FEATURE_NAMES),
        np.zeros(8), np.ones(8), {"W": np.zeros((8, 3)), "b": np.zeros(3)},
    )
    base_cfg = replace(
        AttentionConfig.from_settings(settings),
        ema_alpha=ema_alpha,
        feature_window_seconds=float(settings.FEATURE_WINDOW_SECONDS),
        enable_room_vlm_calibration=True,
        min_face_px=24,
        min_face_px_for_gaze=min_face_px_for_gaze,
        classifier_path="",
    )
    out: list[tuple[bool, tt2.FeatureRow]] = []

    def _scaled_rtm_pose(rp_raw: Optional[tuple[float, float, float]], used_rtm: bool) -> Optional[HeadPose]:
        if rp_raw is None:
            return None
        if used_rtm:
            return HeadPose(
                float(np.clip(rp_raw[0] * rtm_yaw_mult, -90.0, 90.0)),
                float(rp_raw[1]),
                float(rp_raw[2]),
            )
        return HeadPose(*rp_raw)

    # ── Room 1 (one continuous classroom session across IMG_6585/6586/6587) ────
    r1_shared_refs: list[tuple[float, HeadPose, Optional[float], Optional[float], Optional[float], Optional[float]]] = []
    r1_room_state: Optional[tuple] = None
    for clip_idx, (clip_id, (obs_list, cal_sec)) in enumerate(r1_by_clip.items()):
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

        engine = AttentionEngine(replace(base_cfg, calibration_seconds=float(cal_sec)), classifier=dummy_c8)
        if r1_room_state is not None:
            (
                engine._room_vlm_other_flat,
                engine._room_vlm_phone_flat,
                engine._room_siglip_flat,
                engine._room_vlm_other_by_seat,
                engine._room_vlm_phone_by_seat,
                engine._room_siglip_by_seat,
            ) = r1_room_state
        first_t = obs_list[0].t if obs_list else 0.0
        cal_xs: dict[int, list[float]] = {}
        cal_end = (first_t + float(cal_sec)) if clip_idx == 0 else None
        if clip_idx == 0:
            engine.start_calibration(first_t)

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
                            r1_shared_refs.append((
                                statistics.median(cal_xs[c_tid]),
                                st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch, st.ref_gaze_yaw,
                            ))
            seat_idx: Optional[int] = None
            if cal_end is None and r1_shared_refs:
                seat_idx = min(range(len(r1_shared_refs)), key=lambda si: abs(obs.x_center - r1_shared_refs[si][0]))
                ex = engine.students.get(tid)
                if ex is None or not ex.is_calibrated:
                    _, rp, rnx, rny, rgp, rgy = r1_shared_refs[seat_idx]
                    st = engine.students.setdefault(tid, StudentAttention(track_id=tid))
                    st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch, st.ref_gaze_yaw = rp, rnx, rny, rgp, rgy

            used_rtm = obs.mp_pose is None and obs.rtm_pose is not None
            pose = _scaled_rtm_pose(obs.mp_pose if obs.mp_pose is not None else obs.rtm_pose, used_rtm)
            gpair = r1_gp.get((clip_id, obs.frame_idx, tid))
            use_g = None if gpair is None else gpair[b_idx]
            ax = None if cal_end is not None else r1_so_axes.get((clip_id, obs.frame_idx, tid))
            so_sc = None if ax is None else float(ax["desk_minus_off"])
            s2_sc = None if cal_end is not None else r1_sig224.get((clip_id, obs.frame_idx, tid))

            _, feats = engine.extract_features(
                tid, obs.t, pose, use_g, obs.face_px, obs.yunet_geom,
                desk_context_logit=so_sc,
                secondary_desk_context_logit=s2_sc,
                desk_context_axes=ax,
                seat_id=seat_idx,
            )
            if cal_end is not None:
                cal_xs.setdefault(tid, []).append(obs.x_center)
                continue
            if feats is None:
                continue

            feats["siglip224_desk_minus_off"] = float(feats["siglip_desk_minus_off"])
            feats["desk_vis"] = 1.0
            gid = group_map.get(idx) or t2g.get(tid) or min(gxm, key=lambda g: abs(obs.x_center - gxm[g]))
            gid = gid if str(gid).startswith("r1_") else f"r1_{gid}"
            is_ann = obs.truth in LABEL_TO_STATE
            lbl = LABEL_TO_STATE[obs.truth] if is_ann else "on_task"
            out.append((is_ann, tt2.FeatureRow(gid, lbl, obs.face_px, obs.row, True, feats, tid, obs.t, clip_id)))

        r1_room_state = (
            engine._room_vlm_other_flat,
            engine._room_vlm_phone_flat,
            engine._room_siglip_flat,
            engine._room_vlm_other_by_seat,
            engine._room_vlm_phone_by_seat,
            engine._room_siglip_by_seat,
        )

    # ── Room 2 (IMG_1821.MOV — completely fresh room session engine) ──────────
    r2_obs: list[RawObs] = r2_cache["obs_list"]
    y_by_key: dict[tuple[int, int], float] = r2_cache["y_by_key"]
    gp_2fps = r2_cache["gp_2fps"]
    sig224_2fps = r2_cache["sig224_2fps"]
    so_axes_2fps = r2_cache["so400m_axes_2fps"]
    cal_sec = float(r2_cache["cal_sec"])

    engine = AttentionEngine(replace(base_cfg, calibration_seconds=cal_sec), classifier=dummy_c8)
    first_t = r2_obs[0].t if r2_obs else 0.0
    cal_xy: dict[int, list[tuple[float, float]]] = {}
    seat_refs: list[tuple[float, float, HeadPose, Optional[float], Optional[float], Optional[float], Optional[float]]] = []
    cal_end = first_t + cal_sec
    engine.start_calibration(first_t)

    for obs in r2_obs:
        if not obs.detected or obs.track_id is None:
            continue
        tid = obs.track_id
        yc = y_by_key.get((obs.frame_idx, tid), 0.5)
        if cal_end is not None and obs.t >= cal_end:
            engine.finish_calibration()
            cal_end = None
            for c_tid, st in engine.students.items():
                pts = cal_xy.get(c_tid)
                if st.is_calibrated and st.reference is not None and pts:
                    seat_refs.append((
                        statistics.median(p[0] for p in pts),
                        statistics.median(p[1] for p in pts),
                        st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch, st.ref_gaze_yaw,
                    ))
        seat_idx = None
        if cal_end is None and seat_refs:
            near_idx = min(range(len(seat_refs)), key=lambda si: math.hypot(obs.x_center - seat_refs[si][0], yc - seat_refs[si][1]))
            sx, sy, rp, rnx, rny, rgp, rgy = seat_refs[near_idx]
            if math.hypot(obs.x_center - sx, yc - sy) <= 0.12:
                seat_idx = near_idx
                ex = engine.students.get(tid)
                if ex is None or not ex.is_calibrated:
                    st = engine.students.setdefault(tid, StudentAttention(track_id=tid))
                    st.reference, st.ref_nose_x, st.ref_nose_y, st.ref_gaze_pitch, st.ref_gaze_yaw = rp, rnx, rny, rgp, rgy

        used_rtm = False
        if obs.face_px < rtm_under_px and obs.rtm_pose is not None:
            rp_raw = obs.rtm_pose
            used_rtm = True
        elif obs.mp_pose is not None:
            rp_raw = obs.mp_pose
        elif obs.rtm_pose is not None:
            rp_raw = obs.rtm_pose
            used_rtm = True
        else:
            rp_raw = None
        pose = _scaled_rtm_pose(rp_raw, used_rtm)
        gpair = gp_2fps.get((obs.clip_id, obs.frame_idx, tid))
        use_g = None if gpair is None else gpair[b_idx]
        ax = None if cal_end is not None else so_axes_2fps.get((obs.clip_id, obs.frame_idx, tid))
        so_sc = None if ax is None else float(ax["desk_minus_off"])
        s2_sc = None if cal_end is not None else sig224_2fps.get((obs.clip_id, obs.frame_idx, tid))

        fy_px = int(round(yc * 1080.0 - 0.5 * obs.face_px))
        dvis = desk_crop_visibility((1080, 1920), (0, fy_px, obs.face_px, obs.face_px))
        extra = {"_desk_clipped": 1.0} if dvis < dvis_thr else None

        _, feats = engine.extract_features(
            tid, obs.t, pose, use_g, obs.face_px, obs.yunet_geom,
            extra_features=extra,
            desk_context_logit=so_sc,
            secondary_desk_context_logit=s2_sc,
            desk_context_axes=ax,
            seat_id=seat_idx,
        )
        if cal_end is not None:
            cal_xy.setdefault(tid, []).append((obs.x_center, yc))
            continue
        if feats is None:
            continue

        feats["siglip224_desk_minus_off"] = float(feats["siglip_desk_minus_off"])
        feats["desk_vis"] = dvis
        gid = obs.student_id or min(
            r2_cache["seat_anchors"],
            key=lambda sa: math.hypot(obs.x_center - sa[1], yc - sa[2]),
        )[0]
        is_ann = obs.truth in LABEL_TO_STATE
        lbl = LABEL_TO_STATE[obs.truth] if is_ann else "on_task"
        out.append((is_ann, tt2.FeatureRow(gid, lbl, obs.face_px, obs.row, True, feats, tid, obs.t, obs.clip_id)))
    return out


def export_benchmax_v3_model(
    pk_r50_g40: dict,
    out_path: str,
    gpu_rep: dict,
    cpu_rep: dict,
    dvis_thr: float = 0.70,
    l2: float = 5.0,
    l2_pose: Optional[float] = None,
    tau: float = 6.0,
    yaw_c: float = 40.0,
    stay_1s: float = 0.35,
    gamma: float = 1.00,
    pose_only_no_frontal_off: bool = True,
    version_tag: str = "Benchmax v5",
    heavy_fn: Optional[tuple[str, ...]] = None,
    fast_fn: Optional[tuple[str, ...]] = None,
    pose_only_fn: Optional[tuple[str, ...]] = None,
) -> TabularAttentionClassifier:
    ann_idx = np.array(pk_r50_g40["ann_idx"], dtype=np.int64)
    f2i = pk_r50_g40["f2i"]
    X = pk_r50_g40["X"]; Y = pk_r50_g40["Y"]; G = pk_r50_g40["G"]
    YAW = pk_r50_g40["YAW"]
    DVIS = X[:, f2i["desk_vis"]]
    is_r2 = np.array([str(g).startswith("r2_") for g in G], dtype=bool)

    heavy_fn = heavy_fn or TIER2_BENCHMAX_V5_HEAVY_FEATURE_NAMES
    fast_fn = fast_fn or TIER2_BENCHMAX_V5_FAST_FEATURE_NAMES
    pose_only_fn = pose_only_fn or TIER2_BENCHMAX_V5_POSE_ONLY_FEATURE_NAMES
    l2_p = l2 if l2_pose is None else float(l2_pose)

    vis_idx = ann_idx[DVIS[ann_idx] >= dvis_thr]
    y_vis = [DEFAULT_CLASSES[Y[i]] for i in vis_idx]
    m_vis = _room_balanced_mult(is_r2[vis_idx])
    if pose_only_no_frontal_off:
        off_idx = DEFAULT_CLASSES.index("off_task")
        po_idx = ann_idx[~((Y[ann_idx] == off_idx) & (YAW[ann_idx] < 25.0))]
    else:
        po_idx = ann_idx
    y_po = [DEFAULT_CLASSES[Y[i]] for i in po_idx]
    m_po = _room_balanced_mult(is_r2[po_idx])

    hc = [f2i[c] for c in heavy_fn]
    fc = [f2i[c] for c in fast_fn]
    pc = [f2i[c] for c in pose_only_fn]

    ch = fit_weighted_logreg_ls(X[vis_idx][:, hc], y_vis, heavy_fn, sample_mult=m_vis, l2=l2)
    cf = fit_weighted_logreg_ls(X[vis_idx][:, fc], y_vis, fast_fn, sample_mult=m_vis, l2=l2)
    cp = fit_weighted_logreg_ls(X[po_idx][:, pc], y_po, pose_only_fn, sample_mult=m_po, l2=l2_p)

    union_feats = list(dict.fromkeys([*heavy_fn, *fast_fn, *pose_only_fn]))
    ov_gpu = gpu_rep["overall"]
    ov_cpu = cpu_rep["overall"]
    clf = TabularAttentionClassifier(
        model_type="cascade_logreg",
        classes=list(DEFAULT_CLASSES),
        feature_names=union_feats,
        mean=np.zeros(len(union_feats), dtype=np.float64),
        std=np.ones(len(union_feats), dtype=np.float64),
        weights={},
        min_confidence=0.0,
        temporal_filter="hmm",
        hmm_stay_1s=stay_1s,
        hmm_gamma=gamma,
        cascade_feature="siglip_desk_minus_off",
        cascade_tau=tau,
        cascade_max_yaw=yaw_c,
        submodels={"heavy": ch, "fast": cf, "pose_only": cp},
        metadata={
            "architecture": (
                f"{version_tag}: 2-Room (10-Student) Room-Calibrated Multi-Depth Cascade + Off-Screen Desk pose_only Routing "
                f"(room_vlm_cal=True, ema_s={settings.EMA_SMOOTHING_SECONDS}, win_s={settings.FEATURE_WINDOW_SECONDS}, "
                f"rtm_yaw=1.65x, dvis<0.70->pose_only, stay_1s={stay_1s}, gamma={gamma}, rmBal, l2={l2}, tau={tau}, yaw<{yaw_c})"
            ),
            "train_samples": int(len(ann_idx)),
            "visible_desk_samples": int(len(vis_idx)),
            "pose_only_train_samples": int(len(po_idx)),
            "gaze_backbone": "resnet50 (auto CUDA) / mobileone_s0 (CPU fallback)",
            "min_desk_crop_visibility": dvis_thr,
            "min_face_px_for_mediapipe": 40,
            "scrfd_score_threshold": 0.40,
            "ema_smoothing_seconds": float(settings.EMA_SMOOTHING_SECONDS),
            "feature_window_seconds": float(settings.FEATURE_WINDOW_SECONDS),
            "enable_room_vlm_calibration": True,
            "rtmpose_yaw_scale_calibrated": True,
            "loso_10student_gpu_r50": {
                "accuracy": ov_gpu["accuracy_all"],
                "macro_f1": ov_gpu["macro_f1_all"],
                "mcc": ov_gpu["mcc"],
                "worst_class_f1": ov_gpu["worst_class_f1"],
                "log_loss": ov_gpu["log_loss"],
                "brier_score": ov_gpu["brier_score"],
                "ece": ov_gpu["ece"],
                "macro_roc_auc": ov_gpu["macro_roc_auc"],
                "macro_pr_auc": ov_gpu["macro_pr_auc"],
                "room1_acc": gpu_rep["room1"]["acc"],
                "room1_mac_f1": gpu_rep["room1"]["mac_f1"],
                "room2_acc": gpu_rep["room2"]["acc"],
                "room2_mac_f1": gpu_rep["room2"]["mac_f1"],
                "r2_s2_acc": gpu_rep["r2_s2"]["acc"],
                "r2_s3_acc": gpu_rep["r2_s3"]["acc"],
                "loro_r1_to_r2_acc": gpu_rep["loro"]["R1_to_R2"]["acc"],
                "loro_r2_to_r1_acc": gpu_rep["loro"]["R2_to_R1"]["acc"],
            },
            "loso_10student_cpu_m1_fast": {
                "accuracy": ov_cpu["accuracy_all"],
                "macro_f1": ov_cpu["macro_f1_all"],
                "mcc": ov_cpu["mcc"],
                "log_loss": ov_cpu["log_loss"],
                "macro_roc_auc": ov_cpu["macro_roc_auc"],
                "room1_acc": cpu_rep["room1"]["acc"],
                "room2_acc": cpu_rep["room2"]["acc"],
            },
        },
    )
    clf.save(out_path)
    return clf


def _print_zero_shot(tag: str, rep: dict) -> None:
    ov = rep["overall"]
    print(
        f"  {tag:32s} | Acc={ov['accuracy_all']:.4f} MacF1={ov['macro_f1_all']:.4f} "
        f"MCC={ov['mcc']:.4f} Wrst={ov['worst_class_f1']:.4f} LL={ov['log_loss']:.4f} "
        f"ECE={ov['ece']:.4f} mROC={ov['macro_roc_auc']:.4f}",
        flush=True,
    )
    st_str = " | ".join(f"{k}:{v['acc']:.3f}/{v['mac_f1']:.3f}" for k, v in rep["per_student"].items())
    print(f"    Per-seat (Acc/F1): {st_str}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--out-report", default=r"eval\out\benchmax_2room_report.json")
    parser.add_argument("--export-model", default="")
    args = parser.parse_args()

    if args.force_extract or not os.path.exists(IMG1821_CACHE):
        r2_cache = extract_img1821_2fps_cache(IMG1821_CACHE)
    else:
        with open(IMG1821_CACHE, "rb") as fh:
            r2_cache = pickle.load(fh)
        print(f"[img1821_extract] Loaded cache {IMG1821_CACHE} (matched={r2_cache['matched_anns']}/{r2_cache['total_post_anns']})", flush=True)

    with open(r"eval\out\full3_scrfd_cache.pkl", "rb") as fh:
        r1_by_clip, _ = pickle.load(fh)
    with open(r"eval\out\full3_gaze_2fps_cache.pkl", "rb") as fh:
        r1_gp = pickle.load(fh)["gaze_by_key"]
    with open(r"eval\out\full3_vlm_benchmax_2fps_cache.pkl", "rb") as fh:
        r1_sig224 = pickle.load(fh)["sig224_by_key"]
    with open(r"eval\out\full3_vlm_so400m_axes_2fps_cache.pkl", "rb") as fh:
        r1_so_axes = pickle.load(fh)["so400m_axes_by_key"]

    r1_r50 = _tag_room1(eb2.build_continuous_stream_v2(r1_by_clip, r1_gp, r1_sig224, r1_so_axes, b_idx=1))
    r1_m1 = _tag_room1(eb2.build_continuous_stream_v2(r1_by_clip, r1_gp, r1_sig224, r1_so_axes, b_idx=0))

    r2_r50_g40 = build_room2_stream(r2_cache, b_idx=1, min_face_px_for_gaze=40)
    r2_r50_g28 = build_room2_stream(r2_cache, b_idx=1, min_face_px_for_gaze=28)
    r2_r50_g24 = build_room2_stream(r2_cache, b_idx=1, min_face_px_for_gaze=24)
    r2_m1_g40 = build_room2_stream(r2_cache, b_idx=0, min_face_px_for_gaze=40)
    r2_m1_g28 = build_room2_stream(r2_cache, b_idx=0, min_face_px_for_gaze=28)

    # ── SECTION A: Zero-Shot Room-1-only Shipped Model -> Room 2 ──────────────
    shipped_clf = TabularAttentionClassifier.load(r"eval\configs\tier2_benchmax_v2_axes_cascade_hmm.json")
    print("\n================ SECTION A: ZERO-SHOT ROOM 1 -> ROOM 2 OOD ================", flush=True)
    zs_r50_g40 = eval_zero_shot_room2(shipped_clf, r2_r50_g40, force_fast=False)
    zs_r50_g28 = eval_zero_shot_room2(shipped_clf, r2_r50_g28, force_fast=False)
    zs_r50_g24 = eval_zero_shot_room2(shipped_clf, r2_r50_g24, force_fast=False)
    zs_m1_g40 = eval_zero_shot_room2(shipped_clf, r2_m1_g40, force_fast=True)
    zs_m1_g28 = eval_zero_shot_room2(shipped_clf, r2_m1_g28, force_fast=True)

    _print_zero_shot("GPU R50 Shipped (gate=40px)", zs_r50_g40)
    _print_zero_shot("GPU R50 Shipped (gate=28px)", zs_r50_g28)
    _print_zero_shot("GPU R50 Shipped (gate=24px)", zs_r50_g24)
    _print_zero_shot("CPU M1  Shipped (gate=40px)", zs_m1_g40)
    _print_zero_shot("CPU M1  Shipped (gate=28px)", zs_m1_g28)

    print("\n--- Room 2 Confusion (GPU R50 gate=40px) ---", flush=True)
    print(json.dumps(zs_r50_g40["overall"]["confusion"]), flush=True)
    print("--- Top Error Clusters (GPU R50 gate=40px) ---", flush=True)
    for cl in zs_r50_g40["top_error_clusters"][:8]:
        print(" ", cl, flush=True)
    print("--- Room 2 Confusion (GPU R50 gate=28px) ---", flush=True)
    print(json.dumps(zs_r50_g28["overall"]["confusion"]), flush=True)

    # ── SECTION B: 10-Student LOSO CV + 2-Room LORO ──────────────────────────
    pk_r50_g40 = eb2._make_pack(r1_r50 + r2_r50_g40)
    pk_r50_g28 = eb2._make_pack(r1_r50 + r2_r50_g28)
    pk_m1_g40 = eb2._make_pack(r1_m1 + r2_m1_g40)
    pk_m1_g28 = eb2._make_pack(r1_m1 + r2_m1_g28)

    heavy_c12 = (*TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, "siglip_desk_minus_off")
    candidates = [
        ("V1: Axes_C11 (g=40, l2=3)", pk_r50_g40, TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 3.0, 3.5, 0.0, False),
        ("V2: Axes_C11 (g=28, l2=3)", pk_r50_g28, TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 3.0, 3.5, 0.0, False),
        ("V3a: Axes_C11 (g=40, rmBal, l2=3)", pk_r50_g40, TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 3.0, 3.5, 0.0, True),
        ("V3b: Axes_C11 (g=40, rmBal, l2=10)", pk_r50_g40, TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 10.0, 3.5, 0.0, True),
        ("V4a: Axes_C11 (g=28, rmBal, l2=3)", pk_r50_g28, TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 3.0, 3.5, 0.0, True),
        ("V4b: Axes_C11 (g=28, rmBal, l2=10)", pk_r50_g28, TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 10.0, 3.5, 0.0, True),
        ("V5a: Axes_C12 +sig224 (g=40, rmBal)", pk_r50_g40, heavy_c12, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 3.0, 3.5, 0.0, True),
        ("V5b: Axes_C12 +sig224 (g=28, rmBal)", pk_r50_g28, heavy_c12, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 3.0, 3.5, 0.0, True),
        ("V6a: Axes_C11 LS=0.02 (g=40, rmBal)", pk_r50_g40, TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 3.0, 3.5, 0.02, True),
        ("V6b: Axes_C11 LS=0.02 (g=28, rmBal)", pk_r50_g28, TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 3.0, 3.5, 0.02, True),
        ("V7a: CPU M1 Fast (g=40, rmBal)", pk_m1_g40, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 3.0, None, 0.0, True),
        ("V7b: CPU M1 Fast (g=28, rmBal)", pk_m1_g28, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES, 3.0, None, 0.0, True),
    ]

    print("\n================ SECTION B: 10-STUDENT LOSO CV & 2-ROOM LORO ================", flush=True)
    cand_results = []
    for cname, pk, hfn, ffn, l2_v, tau_v, ls_v, rm_b in candidates:
        res = eval_2room_variant(
            cname, pk, hfn, ffn, l2=l2_v, stay_1s=0.86, gamma=0.40,
            tau=tau_v, yaw_c=24.0, ls=ls_v, room_balanced=rm_b,
        )
        cand_results.append(res)
        ov = res["overall"]
        r1 = res["room1"]; r2 = res["room2"]; s3 = res["r2_s3"]
        lr12 = res["loro"]["R1_to_R2"]; lr21 = res["loro"]["R2_to_R1"]
        print(
            f"{cname:35s} | All Acc={ov['accuracy_all']:.4f} F1={ov['macro_f1_all']:.4f} "
            f"MCC={ov['mcc']:.4f} LL={ov['log_loss']:.4f} ECE={ov['ece']:.4f} mROC={ov['macro_roc_auc']:.4f} | "
            f"R1={r1['acc']:.3f}/{r1['mac_f1']:.3f} R2={r2['acc']:.3f}/{r2['mac_f1']:.3f} "
            f"r2s3={s3['acc']:.3f}/{s3['mac_f1']:.3f} | "
            f"LORO(1->2={lr12['acc']:.3f}, 2->1={lr21['acc']:.3f})",
            flush=True,
        )

    print("\n================ SECTION C: BENCHMAX V3 (POSE_ONLY + RM_BAL + WIDER CASCADE) ================", flush=True)
    v3_gpu = eval_benchmax_v3_variant(
        "Benchmax v3 GPU (dvis>=0.70, l2=5, t=5, y=35)",
        pk_r50_g40,
        TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
        TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES,
        dvis_thr=0.70, l2=5.0, stay_1s=0.35, gamma=1.00, tau=5.0, yaw_c=35.0,
        room_balanced=True, pose_only_no_frontal_off=True,
    )
    v3_gpu_t45 = eval_benchmax_v3_variant(
        "Benchmax v3 GPU (dvis>=0.70, l2=3, t=4.5, y=30)",
        pk_r50_g40,
        TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
        TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES,
        dvis_thr=0.70, l2=3.0, stay_1s=0.35, gamma=1.00, tau=4.5, yaw_c=30.0,
        room_balanced=True, pose_only_no_frontal_off=True,
    )
    v3_cpu = eval_benchmax_v3_variant(
        "Benchmax v3 CPU Fallback (M1 Fast + pose_only, l2=5)",
        pk_m1_g40,
        TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES,
        dvis_thr=0.70, l2=5.0, stay_1s=0.35, gamma=1.00, tau=None,
        room_balanced=True, pose_only_no_frontal_off=True,
    )
    for vr in (v3_gpu, v3_gpu_t45, v3_cpu):
        ov = vr["overall"]; r1 = vr["room1"]; r2 = vr["room2"]
        lr12 = vr["loro"]["R1_to_R2"]; lr21 = vr["loro"]["R2_to_R1"]
        print(
            f"  {vr['name']:52s} | All={ov['accuracy_all']:.4f}/{ov['macro_f1_all']:.4f} MCC={ov['mcc']:.4f} "
            f"LL={ov['log_loss']:.4f} ECE={ov['ece']:.4f} mROC={ov['macro_roc_auc']:.4f} | "
            f"R1={r1['acc']:.3f} R2={r2['acc']:.3f}/{r2['mac_f1']:.3f} "
            f"(s2={vr['r2_s2']['acc']:.3f} s3={vr['r2_s3']['acc']:.3f}) | "
            f"LORO({lr12['acc']:.3f},{lr21['acc']:.3f})",
            flush=True,
        )

    print("\n================ SECTION D: BENCHMAX V4 (ROOM VLM CAL + 1.5s WIN + 1.65x RTM YAW) ================", flush=True)
    v4_gpu_stream = build_benchmax_v4_streams(r1_by_clip, r1_gp, r1_sig224, r1_so_axes, r2_cache, b_idx=1)
    v4_cpu_stream = build_benchmax_v4_streams(r1_by_clip, r1_gp, r1_sig224, r1_so_axes, r2_cache, b_idx=0)
    pk_v4_gpu = eb2._make_pack(v4_gpu_stream)
    pk_v4_cpu = eb2._make_pack(v4_cpu_stream)
    v4_gpu = eval_benchmax_v3_variant(
        "Benchmax v4 GPU (RoomCal + 1.5s + 1.65x RTM yaw)",
        pk_v4_gpu,
        TIER2_BENCHMAX_V2_HEAVY_FEATURE_NAMES,
        TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES,
        dvis_thr=0.70, l2=5.0, stay_1s=0.35, gamma=1.00, tau=5.0, yaw_c=35.0,
        room_balanced=True, pose_only_no_frontal_off=True,
    )
    v4_cpu = eval_benchmax_v3_variant(
        "Benchmax v4 CPU Fallback (M1 Fast + pose_only)",
        pk_v4_cpu,
        TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V2_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V3_POSE_ONLY_FEATURE_NAMES,
        dvis_thr=0.70, l2=5.0, stay_1s=0.35, gamma=1.00, tau=None,
        room_balanced=True, pose_only_no_frontal_off=True,
    )
    for vr in (v4_gpu, v4_cpu):
        ov = vr["overall"]; r1 = vr["room1"]; r2 = vr["room2"]
        lr12 = vr["loro"]["R1_to_R2"]; lr21 = vr["loro"]["R2_to_R1"]
        print(
            f"  {vr['name']:52s} | All={ov['accuracy_all']:.4f}/{ov['macro_f1_all']:.4f} MCC={ov['mcc']:.4f} "
            f"LL={ov['log_loss']:.4f} ECE={ov['ece']:.4f} mROC={ov['macro_roc_auc']:.4f} | "
            f"R1={r1['acc']:.3f} R2={r2['acc']:.3f}/{r2['mac_f1']:.3f} "
            f"(s2={vr['r2_s2']['acc']:.3f} s3={vr['r2_s3']['acc']:.3f}) | "
            f"LORO({lr12['acc']:.3f},{lr21['acc']:.3f})",
            flush=True,
        )

    print("\n================ SECTION E: BENCHMAX V5 (ROOMCAL + GAZE_YAW + SCRFD GEOM + CASCADE t=6/y=40 + POSE L2=10) ================", flush=True)
    v5_gpu = eval_benchmax_v3_variant(
        "Benchmax v5 GPU (RoomCal+GazeYaw+Geom t=6, y=40)",
        pk_v4_gpu,
        TIER2_BENCHMAX_V5_HEAVY_FEATURE_NAMES,
        TIER2_BENCHMAX_V5_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V5_POSE_ONLY_FEATURE_NAMES,
        dvis_thr=0.70, l2=5.0, l2_pose=10.0, stay_1s=0.35, gamma=1.00, tau=6.0, yaw_c=40.0,
        room_balanced=True, pose_only_no_frontal_off=True,
    )
    v5_cpu = eval_benchmax_v3_variant(
        "Benchmax v5 CPU Fallback (M1 Fast + pose_only)",
        pk_v4_cpu,
        TIER2_BENCHMAX_V5_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V5_FAST_FEATURE_NAMES,
        TIER2_BENCHMAX_V5_POSE_ONLY_FEATURE_NAMES,
        dvis_thr=0.70, l2=5.0, l2_pose=10.0, stay_1s=0.35, gamma=1.00, tau=None,
        room_balanced=True, pose_only_no_frontal_off=True,
    )
    for vr in (v5_gpu, v5_cpu):
        ov = vr["overall"]; r1 = vr["room1"]; r2 = vr["room2"]
        lr12 = vr["loro"]["R1_to_R2"]; lr21 = vr["loro"]["R2_to_R1"]
        print(
            f"  {vr['name']:52s} | All={ov['accuracy_all']:.4f}/{ov['macro_f1_all']:.4f} MCC={ov['mcc']:.4f} "
            f"LL={ov['log_loss']:.4f} ECE={ov['ece']:.4f} mROC={ov['macro_roc_auc']:.4f} | "
            f"R1={r1['acc']:.3f} R2={r2['acc']:.3f}/{r2['mac_f1']:.3f} "
            f"(s2={vr['r2_s2']['acc']:.3f} s3={vr['r2_s3']['acc']:.3f}) | "
            f"LORO({lr12['acc']:.3f},{lr21['acc']:.3f})",
            flush=True,
        )

    out_payload = {
        "zero_shot_room1_to_room2": {
            "gpu_r50_g40": zs_r50_g40,
            "gpu_r50_g28": zs_r50_g28,
            "gpu_r50_g24": zs_r50_g24,
            "cpu_m1_g40": zs_m1_g40,
            "cpu_m1_g28": zs_m1_g28,
        },
        "two_room_loso_and_loro": cand_results,
        "benchmax_v3": {
            "gpu_t5_l5": v3_gpu,
            "gpu_t45_l3": v3_gpu_t45,
            "cpu_m1_l5": v3_cpu,
        },
        "benchmax_v4": {
            "gpu_t5_l5": v4_gpu,
            "cpu_m1_l5": v4_cpu,
        },
        "benchmax_v5": {
            "gpu_t6_y40_lp10": v5_gpu,
            "cpu_m1_lp10": v5_cpu,
        },
    }
    os.makedirs(os.path.dirname(args.out_report) or ".", exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump(out_payload, fh, indent=2)
    print(f"\n[benchmax_2room] Full report saved -> {args.out_report}", flush=True)

    if args.export_model:
        export_benchmax_v3_model(
            pk_v4_gpu,
            args.export_model,
            v5_gpu,
            v5_cpu,
            l2=5.0,
            l2_pose=10.0,
            tau=6.0,
            yaw_c=40.0,
            stay_1s=0.35,
            gamma=1.00,
            version_tag="Benchmax v5",
            heavy_fn=TIER2_BENCHMAX_V5_HEAVY_FEATURE_NAMES,
            fast_fn=TIER2_BENCHMAX_V5_FAST_FEATURE_NAMES,
            pose_only_fn=TIER2_BENCHMAX_V5_POSE_ONLY_FEATURE_NAMES,
        )
        print(f"[benchmax_2room] Exported Benchmax v5 checkpoint -> {args.export_model}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
