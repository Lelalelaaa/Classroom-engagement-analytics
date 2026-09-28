#!/usr/bin/env python3
"""
Render a demo reel with the live pipeline's own overlay burned in.

    python eval/render_demo.py --out eval/out/reli-demo.mp4

Takes the single-condition clips in ../testing (one per engagement state, named
for the state they show) and replays them through the real pipeline — YuNet,
the tracker, MediaPipe head pose, the eye-gaze budget and AttentionEngine — then
draws what the dashboard would be showing and encodes it to a single file.

Two properties make it a demo rather than a video edit:

  * One session, one calibration. The engine is created once and the "look at
    the board" window runs only at the start of the first segment; the
    references frozen there are what the later segments are scored against, as
    in a real lesson. Students keep their seats between clips, so each
    track_id is re-bound to its own chair across a cut (see
    _rebind_tracks_to_seats) and nobody is re-calibrated or double-counted.
  * Production cadence. Inference runs at PROCESS_FPS (the live path's 2 FPS)
    and the overlay is held between passes, so what is on screen is what a
    teacher's monitor would show — not a smoother per-frame result we do not
    actually compute.

The rolling on-task window is deliberately not reset at a cut, so the class
figure decays across the boundary at its real smoothing rate instead of
snapping to the new segment.
"""
import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import settings                                    # noqa: E402
from app.pipeline.engagement_engine import (                       # noqa: E402
    AttentionConfig, AttentionEngine, AttentionState, StudentAttention,
)
from app.pipeline.head_pose import HeadPose, angular_deviation, pose_from_matrix  # noqa: E402
from app.pipeline.mediapipe_init import FacePipelineConfig         # noqa: E402
from app.pipeline.tracker import FaceTracker                       # noqa: E402
from app.pipeline.yunet_detector import YuNetDetector              # noqa: E402

PROCESS_FPS = 2.0
CLIPS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "testing"))

# BGR. Deliberately also distinguished by the text label on every box, so the
# reel does not depend on colour alone to be readable on a projector.
COLOURS = {
    AttentionState.ON_TASK:   (105, 190,  80),
    AttentionState.DESK_WORK: (215, 165,  60),
    AttentionState.OFF_TASK:  ( 70,  70, 225),
    AttentionState.UNKNOWN:   (150, 150, 150),
}
CAPTIONS = {
    AttentionState.ON_TASK:   "on task",
    AttentionState.DESK_WORK: "desk work",
    AttentionState.OFF_TASK:  "off task",
    AttentionState.UNKNOWN:   "unknown",
}
INK        = (248, 248, 248)
INK_DIM    = (168, 168, 168)
PANEL      = (26, 24, 22)
FONT       = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class Segment:
    """One source clip and the slice of it that goes into the reel."""
    filename: str
    title: str
    subtitle: str
    start_s: float
    duration_s: float
    calibrate: bool = False


@dataclass
class Overlay:
    """The last computed pipeline result, held between inference passes."""
    faces: list
    metrics: dict


# ── pipeline ──────────────────────────────────────────────────────────────────

class DemoPipeline:
    """The live pipeline's stages, driven frame by frame instead of over a WS."""

    def __init__(self, config: AttentionConfig):
        self.config = config
        self.detector = YuNetDetector(
            settings.YUNET_MODEL_PATH,
            score_threshold=settings.YUNET_SCORE_THRESHOLD,
            nms_threshold=settings.YUNET_NMS_THRESHOLD,
            tiling=settings.DETECT_TILING,
            tile_overlap=settings.DETECT_TILE_OVERLAP,
        )
        self.mp_pipeline = FacePipelineConfig(
            max_faces=settings.MAX_FACES_PER_CAMERA, crop_pool_size=1
        )
        self.tracker = FaceTracker(
            iou_threshold=settings.TRACK_IOU_THRESHOLD,
            max_lost_frames=settings.TRACK_MAX_LOST_FRAMES,
        )
        self.engine = AttentionEngine(config)
        self.gaze_model = self._load_gaze_model()
        self._gaze_cache: dict[int, tuple[float, float]] = {}
        self._gaze_seen_at: dict[int, int] = {}
        self._pass_idx = 0
        # Calibrated references pinned to where the student was sitting, as
        # (centre_x, centre_y, face_w, reference). See _ensure_reference.
        self._seat_refs: list[tuple[float, float, float, HeadPose]] = []
        self._rebind_next = False

    @staticmethod
    def _load_gaze_model():
        try:
            from app.pipeline.gaze_onnx import GazeEstimatorONNX
            return GazeEstimatorONNX(
                backbone=settings.GAZE_BACKBONE,
                margin=settings.GAZE_CROP_MARGIN,
                intra_op_threads=settings.ONNX_INTRA_OP_THREADS,
            )
        except Exception as exc:
            print(f"[demo] eye gaze unavailable ({exc}) — head pose only")
            return None

    def process(self, frame: np.ndarray, now: float) -> Overlay:
        self._pass_idx += 1
        h, w = frame.shape[:2]
        detections = self.detector.detect(frame)
        if self._rebind_next:
            self._rebind_next = False
            moved = self._rebind_tracks_to_seats(detections)
            if moved:
                print(f"[demo] re-bound {moved} tracks across the cut")
        tracked = self.tracker.update(detections)

        # First pass after calibration: pin the fresh references to their seats.
        if not self._seat_refs and any(
            s.reference is not None for s in self.engine.students.values()
        ):
            print(f"[demo] pinned {self.pin_references_to_seats(tracked)} "
                  f"references to seats")

        want_gaze = self._select_gaze_targets(tracked)

        faces = []
        for track_id, det in tracked:
            self._ensure_reference(track_id, det)
            pose = self._head_pose(frame, det)

            gaze = None
            if track_id in want_gaze:
                try:
                    result = self.gaze_model.estimate(frame, det)
                    if result is not None:
                        gaze = (result.yaw, result.pitch)
                        self._gaze_cache[track_id] = gaze
                        self._gaze_seen_at[track_id] = self._pass_idx
                except Exception:
                    gaze = None
            if gaze is None:
                gaze = self._gaze_cache.get(track_id)

            student = self.engine.observe(
                track_id=track_id, now=now, head_pose=pose,
                gaze=gaze, face_px=det.size_px,
            )
            yaw_dev, pitch_dev = self._deviation(student, pose)
            faces.append({
                "bbox": (det.x, det.y, det.w, det.h),
                "bbox_norm": det.bbox_norm(w, h),
                "face_px": det.size_px,
                "state": student.state,
                "yaw": yaw_dev,
                "pitch": pitch_dev,
                "ratio": student.on_task_ratio(
                    now, self.config.window_seconds, self.config.desk_work_weight
                ),
                "has_gaze": gaze is not None and det.size_px >= self.config.min_face_px_for_gaze,
                "calibrated": student.is_calibrated,
            })

        self._forget_dropped_tracks()
        return Overlay(faces=faces, metrics=self.engine.class_metrics(now))

    def request_rebind(self) -> None:
        """Tell the next pass that a splice just happened."""
        self._rebind_next = True

    def _rebind_tracks_to_seats(self, detections) -> int:
        """
        Carry the existing track_ids over a cut instead of respawning them.

        At a splice the students are mid-lean over their notebooks, so their
        boxes jump far enough that IoU matching fails and the tracker opens a
        second set of ids. The originals then sit in `_tracks` for
        TRACK_MAX_LOST_FRAMES before ageing out, and for those ~7s the engine
        holds ten students for a five-student room — which the dashboard
        faithfully reports as "10".

        Re-attaching each id to the nearest detection keeps every student's
        rolling history intact, so engagement still decays across the cut at
        its real smoothing rate rather than restarting.
        """
        if not self.tracker._tracks or not detections:
            return 0

        pairs = sorted(
            (
                ((t.centroid[0] - (d.x + d.w / 2.0)) ** 2
                 + (t.centroid[1] - (d.y + d.h / 2.0)) ** 2) ** 0.5,
                tid, di,
            )
            for tid, t in self.tracker._tracks.items()
            for di, d in enumerate(detections)
        )

        taken_tracks: set[int] = set()
        taken_dets: set[int] = set()
        for dist, tid, di in pairs:
            if tid in taken_tracks or di in taken_dets:
                continue
            # Same chair, allowing for the lean; beyond this it is a different
            # student and a fresh id is the honest answer.
            if dist > 2.5 * max(detections[di].w, self.tracker._tracks[tid].detection.w):
                continue
            track = self.tracker._tracks[tid]
            track.detection = detections[di]
            track.lost_frames = 0
            taken_tracks.add(tid)
            taken_dets.add(di)

        # Anything that found no seat is gone for good — drop it now rather
        # than letting it linger and inflate the count.
        for tid in list(self.tracker._tracks):
            if tid not in taken_tracks:
                del self.tracker._tracks[tid]
                self.engine.drop(tid)
                self._gaze_cache.pop(tid, None)
                self._gaze_seen_at.pop(tid, None)

        return len(taken_tracks)

    def pin_references_to_seats(self, tracked) -> int:
        """
        Remember each calibrated student's reference against their seat.

        Called once, right after calibration. Needed only because the reel
        splices three clips: the students lean forward over their notebooks
        between takes, so at a cut the boxes move far enough that IoU matching
        spawns fresh track_ids, and a fresh track carries no reference. Left
        alone, every calibrated student is eventually dropped, the class-median
        fallback has nothing left to average, and the engine — correctly —
        reports the whole room as `unknown`.

        That is an artefact of the splice, not of the pipeline: a real lesson
        is one continuous stream in which nobody teleports. Pinning the
        reference to the seat encodes the thing that is actually true of this
        footage — same five students, same five chairs, all three clips.
        """
        self._seat_refs = [
            (det.x + det.w / 2.0, det.y + det.h / 2.0, float(det.w), student.reference)
            for track_id, det in tracked
            if (student := self.engine.students.get(track_id)) is not None
            and student.reference is not None
        ]
        return len(self._seat_refs)

    def _ensure_reference(self, track_id: int, det) -> None:
        """Give a newly spawned track the reference calibrated for its seat."""
        if not self._seat_refs:
            return
        student = self.engine.students.setdefault(
            track_id, StudentAttention(track_id=track_id)
        )
        if student.reference is not None:
            return
        cx, cy = det.x + det.w / 2.0, det.y + det.h / 2.0
        best, best_dist = None, None
        for sx, sy, sw, reference in self._seat_refs:
            dist = ((cx - sx) ** 2 + (cy - sy) ** 2) ** 0.5
            # A student leaning over a desk moves roughly a face-height; two
            # face-widths is comfortably inside the gap to the next chair.
            if dist > 2.0 * max(sw, det.w):
                continue
            if best_dist is None or dist < best_dist:
                best, best_dist = reference, dist
        if best is not None:
            student.reference = best

    def _select_gaze_targets(self, tracked) -> set:
        """Round-robin the stalest eligible faces, as the live path does."""
        if self.gaze_model is None:
            return set()
        eligible = [t for t, d in tracked if d.size_px >= self.config.min_face_px_for_gaze]
        eligible.sort(key=lambda t: self._gaze_seen_at.get(t, -1))
        return set(eligible[: settings.GAZE_REFRESH_BUDGET])

    def _head_pose(self, frame: np.ndarray, det) -> Optional[HeadPose]:
        h, w = frame.shape[:2]
        mx, my = int(det.w * 0.15), int(det.h * 0.15)
        x1, y1 = max(0, det.x - mx), max(0, det.y - my)
        x2, y2 = min(w, det.x + det.w + mx), min(h, det.y + det.h + my)
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        try:
            result = self.mp_pipeline.process_crop(frame[y1:y2, x1:x2])
        except Exception:
            return None
        if not result.facial_transformation_matrixes:
            return None
        return pose_from_matrix(result.facial_transformation_matrixes[0])

    def _deviation(self, student, pose) -> tuple[float, float]:
        if pose is None:
            return 0.0, 0.0
        if student.reference is None:
            return pose.yaw, pose.pitch
        smoothed = HeadPose(
            yaw=student.ema_yaw if student.ema_yaw is not None else pose.yaw,
            pitch=student.ema_pitch if student.ema_pitch is not None else pose.pitch,
            roll=0.0,
        )
        return angular_deviation(smoothed, student.reference)

    def _forget_dropped_tracks(self) -> None:
        for track_id in list(self.engine.students):
            if track_id not in self.tracker._tracks:
                self.engine.drop(track_id)
                self._gaze_cache.pop(track_id, None)
                self._gaze_seen_at.pop(track_id, None)


# ── drawing ───────────────────────────────────────────────────────────────────

def _text(img, s, org, scale=0.6, colour=INK, weight=1):
    cv2.putText(img, s, org, FONT, scale, colour, weight, cv2.LINE_AA)


def _panel(img, x1, y1, x2, y2, alpha=0.72):
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = cv2.addWeighted(
        roi, 1.0 - alpha, np.full_like(roi, PANEL), alpha, 0
    )


def draw_faces(frame: np.ndarray, overlay: Overlay, calibrating: bool) -> None:
    for face in overlay.faces:
        x, y, w, h = face["bbox"]
        state = face["state"]
        colour = COLOURS[state]

        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2, cv2.LINE_AA)

        # Gaze direction: the student's deviation from their own reference, so a
        # centred arrow means "looking where they calibrated", not "at the lens".
        if state is not AttentionState.UNKNOWN and not calibrating:
            cx, cy = x + w // 2, y + h // 2
            reach = max(w, h) * 0.9
            dx = int(np.clip(face["yaw"] / 40.0, -1.4, 1.4) * reach)
            dy = int(np.clip(face["pitch"] / 40.0, -1.4, 1.4) * reach)
            cv2.arrowedLine(frame, (cx, cy), (cx + dx, cy + dy), colour, 2,
                            cv2.LINE_AA, tipLength=0.28)

        label = CAPTIONS[state] if not calibrating else "calibrating"
        ratio = face["ratio"]
        if ratio is not None and not calibrating:
            label += f"  {ratio * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        _panel(frame, x - 1, y - th - 11, x + tw + 11, y - 1, alpha=0.82)
        _text(frame, label, (x + 4, y - 6), 0.5, colour, 1)

        if not face["has_gaze"] and not calibrating:
            _text(frame, "pose only", (x + 2, y + h + 15), 0.4, INK_DIM, 1)


def draw_hud(frame: np.ndarray, overlay: Overlay, segment: Segment,
             calibrating: bool, elapsed: float, total: float) -> None:
    h, w = frame.shape[:2]
    m = overlay.metrics

    # ── header: what we are looking at ────────────────────────────────────
    _panel(frame, 0, 0, w, 104, alpha=0.78)
    _text(frame, "ReLi", (28, 42), 0.85, INK, 2)
    _text(frame, "classroom engagement analytics", (112, 42), 0.52, INK_DIM, 1)
    _text(frame, segment.title, (28, 78), 0.74, INK, 2)
    (tw, _), _ = cv2.getTextSize(segment.title, FONT, 0.74, 2)
    _text(frame, segment.subtitle, (28 + tw + 18, 78), 0.5, INK_DIM, 1)
    _text(frame, segment.filename, (28 + tw + 18, 96), 0.4, INK_DIM, 1)

    # ── right: the class figure ───────────────────────────────────────────
    if calibrating:
        _text(frame, "CALIBRATING", (w - 330, 46), 0.8, (215, 165, 60), 2)
        _text(frame, "freezing each student's", (w - 330, 72), 0.44, INK_DIM, 1)
        _text(frame, "own 'looking at board' pose", (w - 330, 90), 0.44, INK_DIM, 1)
    else:
        pct = m["class_engagement"]
        colour = (105, 190, 80) if pct >= 66 else (215, 165, 60) if pct >= 40 else (70, 70, 225)
        label = f"{pct:.0f}%"
        (tw2, _), _ = cv2.getTextSize(label, FONT, 1.5, 3)
        _text(frame, label, (w - 40 - tw2, 58), 1.5, colour, 3)
        _text(frame, "class engagement", (w - 330, 84), 0.46, INK_DIM, 1)
        cv2.rectangle(frame, (w - 330, 92), (w - 40, 98), (58, 56, 54), -1)
        fill = int((w - 40 - (w - 330)) * max(0.0, min(1.0, pct / 100.0)))
        cv2.rectangle(frame, (w - 330, 92), (w - 330 + fill, 98), colour, -1)

    # ── footer: the state breakdown and coverage ──────────────────────────
    fy = h - 92
    _panel(frame, 0, fy, w, h, alpha=0.78)

    # Counted from the faces actually drawn this frame, not from
    # engine.students: the tracker holds a track through a brief detector miss,
    # so class_metrics can legitimately report a student who has no box on
    # screen. Faithful, but a footer that says 6 over five visible people reads
    # as a bug to an audience.
    counts: dict[str, int] = {}
    for face in overlay.faces:
        key = face["state"].value
        counts[key] = counts.get(key, 0) + 1

    x = 28
    for state in (AttentionState.ON_TASK, AttentionState.DESK_WORK,
                  AttentionState.OFF_TASK, AttentionState.UNKNOWN):
        n = counts.get(state.value, 0)
        cv2.rectangle(frame, (x, fy + 26), (x + 13, fy + 39), COLOURS[state], -1)
        _text(frame, f"{n}", (x + 21, fy + 38), 0.6, INK, 2)
        _text(frame, CAPTIONS[state], (x + 21 + (20 if n < 10 else 28), fy + 38), 0.46, INK_DIM, 1)
        x += 186

    measured = sum(n for k, n in counts.items() if k != AttentionState.UNKNOWN.value)
    _text(frame, f"{len(overlay.faces)} detected   {measured} measured"
                 f"   {m['below_floor_count']} below the on-task floor",
          (28, fy + 66), 0.46, INK_DIM, 1)

    note = "frames held in RAM only, never written to disk - metrics leaving this process are class-level aggregates"
    (tw3, _), _ = cv2.getTextSize(note, FONT, 0.4, 1)
    _text(frame, note, (w - 40 - tw3, fy + 66), 0.4, INK_DIM, 1)

    # ── reel progress ─────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, h - 5), (int(w * elapsed / total), h), (105, 190, 80), -1)


# ── reel ──────────────────────────────────────────────────────────────────────

def timeline_entry(overlay: Overlay, segment: Segment, t: float,
                   gaze_loaded: bool) -> dict:
    """
    One tick of the reel, shaped exactly like the dashboard's LiveMetrics.

    Written so the frontend's Demo Mode can replay real pipeline output against
    the clean footage and draw the overlay itself with useGazeOverlay, rather
    than showing simulated numbers over a placeholder.
    """
    m = overlay.metrics
    return {
        "t": round(t, 3),
        "segment": segment.title,
        "segment_note": segment.subtitle,
        "source_clip": segment.filename,
        "session_id": "demo",
        "on_task_ratio": m["on_task_ratio"],
        "class_engagement": m["class_engagement"],
        "student_count": m["student_count"],
        "tracked_count": m["tracked_count"],
        "detected_count": len(overlay.faces),
        "expected_count": None,
        "engaged_count": m["engaged_count"],
        "below_floor_count": m["below_floor_count"],
        "state_counts": m["state_counts"],
        "is_calibrating": m["is_calibrating"],
        "gaze_model_loaded": gaze_loaded,
        "faces": [
            {
                "bbox": [round(v, 5) for v in f["bbox_norm"]],
                "yaw": round(f["yaw"], 1),
                "pitch": round(f["pitch"], 1),
                "state": f["state"].value,
                "on_task_ratio": (None if f["ratio"] is None else round(f["ratio"], 3)),
                "measured": f["state"] is not AttentionState.UNKNOWN,
                "has_gaze": bool(f["has_gaze"]),
            }
            for f in overlay.faces
        ],
    }


def build(segments: list[Segment], out_path: str, config: AttentionConfig,
          scale: float, crf: int, draw_overlay: bool = True,
          timeline_path: Optional[str] = None) -> None:
    pipeline = DemoPipeline(config)
    total = sum(s.duration_s for s in segments)
    timeline: list[dict] = []

    probe = cv2.VideoCapture(os.path.join(CLIPS_DIR, segments[0].filename))
    src_fps = probe.get(cv2.CAP_PROP_FPS) or 30.0
    out_w = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH) * scale) // 2 * 2
    out_h = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT) * scale) // 2 * 2
    probe.release()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{out_w}x{out_h}", "-r", f"{src_fps:.4f}",
         "-i", "-",
         "-an",
         "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         out_path],
        stdin=subprocess.PIPE,
    )

    stride = max(1, int(round(src_fps / PROCESS_FPS)))
    session_t = 0.0          # one clock across the whole reel
    elapsed = 0.0
    overlay: Optional[Overlay] = None
    calib_done = False

    try:
        for segment in segments:
            cap = cv2.VideoCapture(os.path.join(CLIPS_DIR, segment.filename))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(segment.start_s * src_fps))
            n_frames = int(segment.duration_s * src_fps)

            if segment.calibrate:
                pipeline.engine.start_calibration(session_t)
            else:
                # Not the first clip, so a splice just happened.
                pipeline.request_rebind()

            seg_states: dict[str, int] = {}
            for i in range(n_frames):
                ok, frame = cap.read()
                if not ok:
                    print(f"[demo] {segment.filename} ended early at frame {i}")
                    break

                if i % stride == 0:
                    if (segment.calibrate and not calib_done
                            and session_t >= config.calibration_seconds):
                        calibrated = pipeline.engine.finish_calibration()
                        calib_done = True
                        print(f"[demo] calibration froze {calibrated} references")
                    overlay = pipeline.process(frame, session_t)
                    for f in overlay.faces:
                        key = f["state"].value
                        seg_states[key] = seg_states.get(key, 0) + 1
                    timeline.append(timeline_entry(
                        overlay, segment, elapsed,
                        gaze_loaded=pipeline.gaze_model is not None,
                    ))

                if overlay is not None and draw_overlay:
                    draw_faces(frame, overlay, pipeline.engine.is_calibrating)
                    draw_hud(frame, overlay, segment, pipeline.engine.is_calibrating,
                             elapsed, total)

                if scale != 1.0:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                encoder.stdin.write(frame.tobytes())

                session_t += 1.0 / src_fps
                elapsed += 1.0 / src_fps
                del frame

            cap.release()
            total_obs = sum(seg_states.values()) or 1
            share = "  ".join(
                f"{k} {v * 100 // total_obs}%" for k, v in sorted(
                    seg_states.items(), key=lambda kv: -kv[1])
            )
            print(f"[demo] {segment.title:<14} {segment.filename:<26} "
                  f"engagement {overlay.metrics['class_engagement']:>5.1f}%   {share}")
    finally:
        encoder.stdin.close()
        encoder.wait()

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"[demo] {total:.0f}s at {out_w}x{out_h} -> {out_path} ({size_mb:.1f} MB)"
          f"{'' if draw_overlay else '  (clean, no burned-in overlay)'}")

    if timeline_path:
        os.makedirs(os.path.dirname(timeline_path) or ".", exist_ok=True)
        with open(timeline_path, "w", encoding="utf-8") as fh:
            json.dump({
                "duration": round(total, 3),
                "process_fps": PROCESS_FPS,
                "calibration_seconds": config.calibration_seconds,
                "segments": [
                    {"title": s.title, "note": s.subtitle, "clip": s.filename,
                     "duration": s.duration_s}
                    for s in segments
                ],
                "frames": timeline,
            }, fh, separators=(",", ":"))
        tl_kb = os.path.getsize(timeline_path) / 1024
        print(f"[demo] {len(timeline)} ticks -> {timeline_path} ({tl_kb:.0f} KB)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="eval/out/reli-demo.mp4")
    parser.add_argument("--seconds", type=float, default=30.0,
                        help="length of each segment (default 30)")
    parser.add_argument("--scale", type=float, default=1.0, help="output scale (1.0 = 1080p)")
    parser.add_argument("--crf", type=int, default=20, help="x264 quality, lower is better")
    parser.add_argument("--clips-dir", default=None)
    parser.add_argument("--clean", action="store_true",
                        help="skip the burned-in overlay — for the reel the "
                             "dashboard draws over itself")
    parser.add_argument("--timeline",
                        help="also write the per-tick pipeline output here as JSON")
    args = parser.parse_args()

    if args.clips_dir:
        global CLIPS_DIR
        CLIPS_DIR = os.path.abspath(args.clips_dir)

    # Start points picked by scanning every 10s window of each clip for head-pose
    # success rate and mean deviation, rather than guessed:
    #   calibration  0-30s   100% pose success, and calibration must run at t=0
    #   on-task      0-30s   98/99/89% pose, median pitch deviation ~+21 deg
    #   after-class  50-80s  88/91/90% pose, the widest sustained yaw deviation
    #                        in the clip (median |yaw| 22-26 deg)
    segments = [
        Segment("calibration-onboard.mov", "CALIBRATION", "then looking at the board",
                start_s=0.0, duration_s=args.seconds, calibrate=True),
        Segment("on-task.mov", "DESK WORK", "writing at their notebooks",
                start_s=0.0, duration_s=args.seconds),
        Segment("after-class.mov", "OFF TASK", "turned away, talking",
                start_s=50.0, duration_s=args.seconds),
    ]

    missing = [s.filename for s in segments
               if not os.path.exists(os.path.join(CLIPS_DIR, s.filename))]
    if missing:
        raise SystemExit(f"Clips not found in {CLIPS_DIR}: {missing}")

    build(segments, args.out, AttentionConfig.from_settings(settings),
          args.scale, args.crf, draw_overlay=not args.clean,
          timeline_path=args.timeline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
