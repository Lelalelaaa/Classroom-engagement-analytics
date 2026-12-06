# Offline evaluation & threshold tuning

Every threshold in the attention model (`app/config.py`, "Attention model" block)
is an assumption until it has been fitted against real footage. This directory is
how that fitting happens. Nothing here runs in the live server or touches the
live privacy boundary — it operates on lessons that were recorded out of band,
with consent, and are never committed.

## The two feedback sources

| Source | Who produces it | Granularity | Fitter |
|---|---|---|---|
| `annotations.csv` | a research annotator (plus a second for agreement) | per student, per sampled frame | `sweep.py` |
| `segment_ratings.csv` | the classroom teacher | one rating per 5-minute segment | `tune_from_feedback.py` |

Per-frame labels are the finer signal but cost hours of annotator time. Teacher
segment ratings cost the teacher a single viewing of their own lesson and three
buttons every five minutes. Both refit the same handful of fields
(`eval/tuning.py:SEARCH_GRID`); use whichever you have, or both.

## End-to-end runbook

1. **Record** the lesson out of band → `backend/recordings/<lesson>.mp4`
   (fixed camera, 1920×1080, the same framing the live camera would use).

2. **Verify pose signs once per camera setup.** `desk_work` detection assumes
   "positive pitch = looking down"; if that is flipped, every fit is garbage.
   First build a cache (step 5), then:
   ```
   python eval/verify_pose_signs.py eval/out/<lesson>.jsonl
   ```
   Must print `PASS` before you trust any tuning output.

3. **Research labels** (optional but recommended):
   ```
   python eval/prepare_annotations.py recordings/<lesson>.mp4 --out annotations/<lesson>
   ```
   Label the sampled frames at `/annotate` on the frontend (both servers
   running). The page lists every job under `backend/annotations/`, serves the
   frames, and writes each change back to the pre-filled CSV, so there is no
   import step. Keyboard: `1–4` label the selected student, `A` draws a box for
   a student the detector missed, `←/→` changes frame, `⌫` clears.
   Two annotators label independently; check they agree:
   ```
   python eval/agreement.py annotations/<lesson>/a.csv annotations/<lesson>/b.csv
   ```
   A low kappa caps how far any accuracy number can be trusted.

4. **Teacher ratings.** Send the teacher the `.mp4` and the review page link
   (`/review?session=<lesson>`). They watch it back, rate each 5-minute segment
   `focused` / `mixed` / `off` with a sure/unsure flag, then either download
   `segment_ratings.csv` and send it to you, or press "Submit to team" — which
   writes `eval/ratings/<lesson>.csv` server-side in the same format.

5. **Extract** the expensive per-frame measurements once (decode, detect, track,
   pose, gaze). Requires `annotations.csv`; if you only have teacher ratings,
   pass a minimal CSV with a few labelled rows so the harness has something to
   match and `verify_pose_signs.py` has samples.
   ```
   python eval/run_eval.py recordings/<lesson>.mp4 annotations/<lesson>/<lesson>.csv \
       --out eval/out/<lesson>.json
   ```
   This writes the replay cache `eval/out/<lesson>.jsonl`.

   **Mid-lesson clips need a reference from somewhere.** `video-start`
   calibration assumes the first 5 s are students looking at the board. If a
   clip starts during desk work or group work, that would freeze the wrong
   pose as each student's reference. Score it instead against per-seat
   references taken from a clip of the same session that has an `on_board`
   stretch (same camera and seating):
   ```
   python eval/run_eval.py recordings/<clip>.mp4 annotations/<clip>/<clip>.csv \
       --reuse-cache --references-from eval/out/<clip-with-calibration>.jsonl \
       --out eval/out/<clip>.json
   ```
   The report's `calibration` field then reads `shared-references`.
   `sweep.py` accepts the same two flags (`--references-from`,
   `--reference-label`).

6. **Fit.**
   ```
   # against per-frame labels
   python eval/sweep.py eval/out/<lesson>.jsonl annotations/<lesson>/<lesson>.csv \
       --out eval/configs/tuned.yaml --report eval/out/<lesson>.sweep.json

   # against teacher segment ratings
   python eval/tune_from_feedback.py eval/out/<lesson>.jsonl eval/ratings/<lesson>.csv \
       --out eval/configs/tuned.yaml --report eval/out/<lesson>.feedback.json
   ```
   Each prints a baseline-vs-tuned comparison and writes only the fields it
   moved. If nothing beats the baseline it says so and writes the baseline
   values — that is a valid result, not a failure. `sweep.py` maximises MCC by
   default (`--metric mcc|balanced_accuracy|binary_f1`): binary F1 scores only
   the attentive class, so on a mostly-on-task clip it stays near 1.0 even for
   a model that never flags anyone. Read `mcc`, `balanced_accuracy` and
   `off_task_recall` in the report, not accuracy alone.

7. **Review the report**, commit `eval/configs/tuned.yaml`, and set
   `ATTENTION_CONFIG_PATH=eval/configs/tuned.yaml` in `backend/.env`. The server
   loads it over the `app/config.py` defaults at startup
   (`AttentionConfig.from_settings` → `from_yaml`); no code change.

## Files

| File | Purpose |
|---|---|
| `run_eval.py` | extract (decode→cache) + score (replay cache → accuracy) |
| `prepare_annotations.py` | sample frames, pre-fill detected boxes, write an annotation job |
| `agreement.py` | Cohen's kappa between two annotators |
| `verify_pose_signs.py` | pre-flight check that the head-pose sign convention holds |
| `sweep.py` | fit thresholds to per-frame ground truth (best MCC by default) |
| `tune_from_feedback.py` | fit thresholds to teacher segment ratings (smallest band distance) |
| `tuning.py` | shared search grid, rating bands, CSV loader |
| `metrics.py` / `annotations.py` | scoring and label loading |
| `posture_crossval.py` | independent posture/motion proxy on face-anonymised frames; Pearson r + MAE vs ReLi (see below) |
| `render_demo.py` | burn the live pipeline's overlay (and, optionally, body skeletons) into a demo reel |
| `pose_overlay.py` | demo-only per-student PoseLandmarker pass used by `render_demo.py` |
| `requirements-render.txt` | `imageio-ffmpeg` for the renderer; not for the server image |
| `configs/baseline.yaml` | the current assumptions, written out explicitly |
| `configs/tuned.yaml` | fitted overrides — committed, loaded via `ATTENTION_CONFIG_PATH` |
| `out/` | extraction caches and reports (gitignored) |
| `ratings/` | teacher submissions from `/api/eval/ratings` (gitignored) |

## `segment_ratings.csv`

```
session_id,segment_start_s,segment_end_s,rating,confidence,note
5b-0917,0,300,focused,sure,
5b-0917,300,600,mixed,unsure,group work started
```

`rating` ∈ `focused | mixed | off`, mapped to a target class on-task band in
`eval/tuning.py:RATING_BANDS` (`focused` ≥ 0.75, `mixed` 0.40–0.75, `off` < 0.40
— edges tunable there, not in the CSV). `confidence` = `unsure` halves that
row's weight in the fit. `note` is for humans; the fitter ignores it.

## Posture cross-validation (`posture_crossval.py`)

A second opinion from a different signal family. Faces are pixelated in place
(YuNet, tiled) before any other model sees the frame; YOLO-pose (default) or
MediaPipe PoseLandmarker then scores posture (upright / facing front / hand
raised / desk work) and Farneback flow scores stillness. Only class-level
aggregates are written.

```
pip install -r eval/requirements-crossval.txt        # ultralytics + torch; skip for --backend mediapipe

python eval/posture_crossval.py extract ../frontend/public/demo/reel.mp4 \
    --out eval/out/reel_proxy.csv --model-scores ../frontend/public/demo/timeline.json

python eval/posture_crossval.py compare eval/out/reel_proxy.csv my_scores.csv \
    --model-time-col timestamp --model-score-col score
```

Output CSV columns: `timestamp, anonymized_student_count, posture_score,
motion_score, aggregate_proxy_score` (0-100), then diagnostics
(`faces_anonymized, posture_coverage, hands_raised, desk_work_count`).

Reading the result:

* It is **convergent validity, not accuracy.** Agreement means two different
  signals tell the same story; per-student labels remain the accuracy reference.
* Report the **block-bootstrap CI and adjusted p**, not the naive p. Samples 2 s
  apart from a smoothed score are not independent; `n_eff` says how many
  effectively are.
* A **flat model series** (ReLi at 100 for a whole segment) has no variance, and
  r is reported as undefined rather than 0. Use longer, more varied footage.
* `--head-down-policy desk_work_aware` (default) matches ReLi's definition, in
  which notebook work is engaged. `penalize` is the classic slump heuristic and
  will disagree with ReLi on every desk-work stretch by design.
* Use `--roi x,y,w,h` to keep the teacher out of the student count.
* `--pose-input anonymized` (default) runs pose on the pixelated frame — no
  model ever sees a face, but pixelation also erases head keypoints, so the
  proxy loses uprightness/facing. On the demo reel: r = -0.04 (anonymized) vs
  r = +0.55 (`--pose-input raw`, which redacts straight after pose and before
  anything else, the same boundary as the live pipeline). Choose deliberately
  and report which one you used.

## Demo reel (`render_demo.py`)

```
uv pip install -r eval/requirements-render.txt

python eval/render_demo.py --out eval/out/reli-bodypose-demo.mp4
```

`--preset annotated` (default) cuts three segments out of the consented clips:
calibration from `IMG_6585` 0–10 s, desk work from `IMG_6586` 120–135 s, and
off-task from `IMG_6587` 265–285 s — the densest window where the face
landmarker loses turned-away students. `--preset testing` keeps the original
single-condition clips.

`--body-pose` (default on) draws a MediaPipe PoseLandmarker skeleton per
student and, when facial landmarks are lost, substitutes a coarse yaw from the
nose-vs-shoulder offset so the student stays measured instead of falling to
`unknown`. **This fallback exists only in the renderer.** It is not wired into
`FrameDistributor`, and the footer counter is descriptive, not an accuracy
measurement. The closing card says `PROTOTYPE` for that reason.

The head references and the body references are both frozen in the calibration
window and pinned to seats across cuts, so the same five students keep their
own baselines for the whole reel. `--no-body-pose` renders the reel with the
face-only pipeline for comparison, and `--end-card 0` drops the closing frame.
