# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

ReLi — real-time, privacy-preserving classroom engagement analytics. Monorepo: `backend/` (FastAPI + CV pipeline), `frontend/` (Next.js 14 App Router), `infra/` (Docker Compose + nginx).

**Scope: gaze only.** Emotion and yawn detection were removed. Engagement is defined by where a student is looking, measured as head pose relative to that student's own calibrated "looking at the board" reference.

**Empirically Validated (Term III):** All core design decisions are grounded in a 123-participant survey (71 students, 52 teachers):
- The desk-work state: students look at notebooks (3.74/5) as often as at the teacher during genuine engagement
- The calibration step: 78.6% found it acceptable; 75% said it builds trust
- The privacy boundary: 92.9% want instant in-memory deletion; 92.9% want occluded faces marked "unknown"
- Live dashboard priority: 57.7% of teachers want real-time monitoring (not post-class reports)
- Gaze as primary signal: 75% of students confirm teachers use head orientation to read attention

See the [end-of-term progress report](Virtubis_Internship_Term_III_Progress_Report_ReLi.pdf) for full analysis, or `ENGAGEMENT-MODEL-DECISIONS.md` for historical context.

## Commands

| Task | Command | Notes |
|---|---|---|
| Backend dev server | `uvicorn app.main:app --reload` | Run from `backend/` |
| Backend tests | `pytest tests/ -v` | Must run from `backend/` — `tests/__init__.py` makes pytest put `backend/` on `sys.path` so `from app.…` resolves. There is no pytest config file. |
| Single test | `pytest tests/test_attention_engine.py::test_calibration_cancels_seat_position -v` | |
| Fetch model weights | `python scripts/fetch_models.py` | Required once per clone; weights are gitignored |
| Offline accuracy eval | `python eval/run_eval.py <video> <annotations.csv> --out eval/out/r.json` | From `backend/`. Needs a recording + labels |
| Prepare an annotation job | `python eval/prepare_annotations.py <video> --out annotations/lesson1` | Samples frames, pre-fills detected boxes |
| Inter-annotator agreement | `python eval/agreement.py <a.csv> <b.csv>` | Cohen's kappa |
| Frontend dev | `npm run dev` | From `frontend/` |
| Frontend lint | `npm run lint` | `next lint` |
| Frontend typecheck | `npm run build` | No standalone `tsc` script; build is the typecheck |
| Full stack | `docker compose up -d` | From `infra/` |

No CI, deploy scripts, or migration tooling exist. `alembic` is in `requirements.txt` but there is no `alembic/` directory — tables are created at startup by `SQLModel.metadata.create_all` in [init_db()](backend/app/db/database.py#L36).

## Zero-dependency local dev

`backend/.env` (already present, gitignored) is set up so neither Redis nor Postgres is needed:

- `REDIS_URL=memory://` → [redis_service.init_redis()](backend/app/services/redis_service.py#L10) swaps in `InMemoryRedis` (dict + asyncio queues). It also falls back to this automatically if a real Redis is unreachable.
- `DATABASE_URL=sqlite:///reli_dev.db` → [_build_async_url()](backend/app/db/database.py#L7) rewrites drivers (`sqlite`→`aiosqlite`, `postgresql`→`asyncpg`).
- `CORS_ORIGINS` is parsed as JSON by pydantic-settings, so it must be written as `["http://localhost:3000"]`.

Frontend has a **Demo Mode** (button in [SessionSetup](frontend/src/components/ui/SessionSetup.tsx)) that simulates metrics client-side via `makeDemoMetrics()` in [teacher/page.tsx](frontend/src/app/teacher/page.tsx#L21) — full dashboard UI with no backend at all.

## Data flow

```
Camera (CameraClient, 2 FPS, full-resolution JPEG q=0.8)
  → WS /ws/video/{session_id}   [video_receiver.py]
  → FrameDistributor.process_frame()  ── PRIVACY BOUNDARY ──
  → aggregate_class_metrics()  → metrics dict only
  → Redis SETEX session:{id}:live  +  PUBLISH channel:session:{id}
  → WS /ws/dashboard/{session_id}  [dashboard_push.py]
  → Zustand useEngagementStore (rolling 60-item history)
```

The pipeline ([frame_distributor.py](backend/app/pipeline/frame_distributor.py)):

```
YuNet (full frame) → tracker → per-face crop → MediaPipe FaceLandmarker
                                             → head pose (4x4 transform matrix)
                                             → eye gaze ONNX  [only above
                                                MIN_FACE_PX_FOR_GAZE, and only
                                                GAZE_REFRESH_BUDGET faces per
                                                frame, round-robin]
                             → AttentionEngine (calibration, EMA, hysteresis,
                                                rolling on-task ratio)
```

One detector, one face list. Head pose is the primary signal because at classroom distance the iris is 2-3 px and eye gaze is not recoverable; eye gaze refines the front rows only. The gaze refresh budget keeps per-frame cost flat as the class grows — 40 students costs the same as 20.

Per-student states are `on_task` / `desk_work` / `off_task` / `unknown`. `unknown` is excluded from both numerator and denominator and surfaced as a coverage figure — never scored as engaged.

**Privacy invariant** — frames live only as numpy arrays in RAM and are `del`'d after processing; only the aggregated dict crosses to Redis/DB. Per-face data that does leave is geometry-only (normalized bbox, yaw/pitch, emotion label) for the camera overlay — no identifiers. Keep this property when touching `video_receiver.py`, `aggregate_class_metrics`, or the DB models.

## Model weights

Heavy models are lazy-loaded (`_get_gaze_model()`, `_get_emotion_model()`), so the server and the WS endpoint start even when weights are missing — the pipeline just degrades (gaze defaults to "looking", emotion to cached/0.6).

Weights are gitignored, not vendored. Run `python scripts/fetch_models.py` once per clone.

| Model | Path | Source |
|---|---|---|
| MediaPipe FaceLandmarker | `backend/app/pipeline/face_landmarker.task` | Auto-downloads (~6 MB) on first use |
| YuNet face detector | `backend/models/face-detection/face_detection_yunet_2023mar.onnx` | opencv_zoo (~230 KB). `cv2.FaceDetectorYN` ships inside OpenCV, so no extra Python dependency |
| Eye gaze ONNX | `backend/models/gaze-estimation/weights/resnet34_gaze.onnx` | [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation) releases. `resnet18_gaze.onnx` is also fetched as a faster fallback |

Both ONNX models are lazy-loaded and a load failure is cached, not retried per face. When the gaze model is missing the pipeline runs on head pose alone and says so — it does **not** fall back to scoring students as engaged.

## Known wiring gaps

Real dead ends in the current code, not things to "fix by accident" — check whether the task actually calls for wiring them up:

- **The frontend still expects the old payload.** `types.ts`, `teacher/page.tsx`, `EmotionPulse.tsx` and `useGazeOverlay.ts` read `yawn_rate`, `emotion_distribution` and `faces[].emotion`, none of which the pipeline emits any more. The live dashboard shows blanks until the gaze-only rewrite lands. The offline eval harness is unaffected.
- **`periodic_metric_writer` is never started** — nothing in `main.py`'s lifespan launches it and no `active_sessions` set exists, so nothing is persisted to `aggregated_engagement_metrics`. Its `_unpack_emotions()` also expects emotion keys the pipeline no longer emits, and `AggregatedEngagementMetric` still has emotion/yawn columns.
- **Alerts never reach the browser**: [alert_service](backend/app/services/alert_service.py) publishes to `alerts:{session_id}`, but `dashboard_push` only subscribes to `channel:session:{session_id}`. The frontend socket handler does look for `type === 'low_engagement'` on that channel.
- **Frontend Dockerfile** has the `.next/static` and `public` copies commented out, so the standalone production image serves no CSS/assets.
- **`reli_dev.db` predates the gaze-only schema.** There is no migration tooling, and `create_all` will not alter an existing table, so the DB file has to be recreated when the metric columns change.

## Frontend notes

- Path alias `@/*` → `frontend/src/*`. Tailwind + Recharts + Zustand + lucide-react. No test setup.
- API/WS base URLs come from `NEXT_PUBLIC_API_URL` / `NEXT_PUBLIC_WS_URL`, defaulting to `localhost:8000`. They are baked in as Docker build args, not runtime env.
- `useEngagementSocket` auto-reconnects every 3s on close.
- `useGazeOverlay` draws bboxes and gaze arrows on a canvas layered over the `<video>` element, using the normalized `faces[]` from the metrics payload.

## Other docs in the repo

- `AGENTS.md` — shorter agent guide covering the same ground; keep the two consistent if you change one.
- `ST-analysis-upgrade-plan.md` — proposed replacement of the old score with S-T (Student-Teacher) analysis via a YOLOv8n behavioral classifier. Design doc only, parked: it needs thousands of annotated frames and contradicts the gaze-only scope.
- `backend/eval/` — offline accuracy harness. `run_eval.py` splits into an expensive extract stage (decode, detect, pose, gaze → JSONL cache) and a cheap score stage (replay through `AttentionEngine`), so threshold sweeps do not re-decode video.
- `SKILL.MD` / `.opencode/skills/frontend-design/SKILL.md` — frontend visual-design guidance skill (duplicated content).
