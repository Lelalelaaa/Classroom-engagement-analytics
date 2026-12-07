# ReLi System Architecture

**ReLi** — Real-time, privacy-preserving classroom engagement analytics. A full-stack application that measures student engagement via gaze tracking and head pose estimation in real time.

## System Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                                ReLi System                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  Frontend (Next.js 14 - Teacher Dashboard)                      │  │
│  ├──────────────────────────────────────────────────────────────────┤  │
│  │  • SessionSetup (start/stop recording)                           │  │
│  │  • Teacher Dashboard (live metrics + engagement graph)           │  │
│  │  • Camera overlay (gaze visualization)                           │  │
│  │  • Demo Mode (offline testing)                                   │  │
│  │  Tech: React, TypeScript, Tailwind, Zustand, Recharts           │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│                                 ▲                                       │
│                         WebSocket (wss)                                 │
│                 /ws/dashboard/{session_id}                              │
│                                 │                                       │
│  ┌──────────────────────────────┼──────────────────────────────────┐   │
│  │  Backend (FastAPI + CV Pipeline)                               │   │
│  ├──────────────────────────────┼──────────────────────────────────┤   │
│  │                              ▼                                  │   │
│  │  ┌─────────────────────────────────────────────────────────┐   │   │
│  │  │  Video Receiver (video_receiver.py)                     │   │   │
│  │  │  • WebSocket endpoint: /ws/video/{session_id}          │   │   │
│  │  │  • Receives JPEG frames @ 2 FPS                        │   │   │
│  │  └─────────────────────────────────────────────────────────┘   │   │
│  │                              │                                  │   │
│  │                              ▼                                  │   │
│  │  ┌─────────────────────────────────────────────────────────┐   │   │
│  │  │  Frame Distributor (CV Pipeline)                        │   │   │
│  │  ├─────────────────────────────────────────────────────────┤   │   │
│  │  │  YuNet Face Detector (OpenCV)                           │   │   │
│  │  │           ↓                                              │   │   │
│  │  │  MediaPipe FaceLandmarker                               │   │   │
│  │  │           ↓                                              │   │   │
│  │  │  Head Pose Estimation (4x4 transform matrix)            │   │   │
│  │  │           ↓                                              │   │   │
│  │  │  Eye Gaze Estimation (ResNet34 ONNX)                    │   │   │
│  │  │  [Refresh budget: N faces per frame]                    │   │   │
│  │  └─────────────────────────────────────────────────────────┘   │   │
│  │                              │                                  │   │
│  │                              ▼                                  │   │
│  │  ┌─────────────────────────────────────────────────────────┐   │   │
│  │  │  Attention Engine (attention_engine.py)                 │   │   │
│  │  ├─────────────────────────────────────────────────────────┤   │   │
│  │  │  • Calibration (per-student reference pose)             │   │   │
│  │  │  • EMA smoothing                                         │   │   │
│  │  │  • Hysteresis (state transitions)                        │   │   │
│  │  │  • Rolling engagement ratio (on_task / total)           │   │   │
│  │  │  Output: on_task | desk_work | off_task | unknown       │   │   │
│  │  └─────────────────────────────────────────────────────────┘   │   │
│  │                              │                                  │   │
│  │                              ▼                                  │   │
│  │  ┌─────────────────────────────────────────────────────────┐   │   │
│  │  │  Aggregate Class Metrics (aggregate_class_metrics.py)   │   │   │
│  │  │  [PRIVACY BOUNDARY: frames deleted here]                │   │   │
│  │  │  Output: class-level engagement dict only               │   │   │
│  │  └─────────────────────────────────────────────────────────┘   │   │
│  │                              │                                  │   │
│  │                              ▼                                  │   │
│  │  ┌─────────────────────────────────────────────────────────┐   │   │
│  │  │  Redis Cache (redis_service.py)                         │   │   │
│  │  │  • Key: session:{id}:live (TTL-based)                   │   │   │
│  │  │  • Pub/Sub: channel:session:{id}                        │   │   │
│  │  │  • Dev fallback: InMemoryRedis (dict + asyncio)         │   │   │
│  │  └─────────────────────────────────────────────────────────┘   │   │
│  │                              │                                  │   │
│  │                              ▼                                  │   │
│  │  ┌─────────────────────────────────────────────────────────┐   │   │
│  │  │  Dashboard Push (dashboard_push.py)                     │   │   │
│  │  │  • Subscribes to Redis channel                          │   │   │
│  │  │  • Pushes metrics via WebSocket to frontend             │   │   │
│  │  │  • Broadcasts to all connected dashboard clients        │   │   │
│  │  └─────────────────────────────────────────────────────────┘   │   │
│  │                                                                  │   │
│  │  Data Storage:                                                   │   │
│  │  • SQLite (dev): reli_dev.db                                     │   │
│  │  • PostgreSQL (prod): via SQLAlchemy ORM (SQLModel)             │   │
│  │  Tables: sessions, aggregated_engagement_metrics                │   │
│  │                                                                  │   │
│  └──────────────────────────────────────────────────────────────────┘  │
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  Infrastructure (Docker Compose)                                │  │
│  ├──────────────────────────────────────────────────────────────────┤  │
│  │  • nginx (reverse proxy, HTTPS termination)                     │  │
│  │  • FastAPI backend service                                       │  │
│  │  • Next.js frontend service                                      │  │
│  │  • PostgreSQL database                                           │  │
│  │  • Redis cache                                                   │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## Tech Stack

### Frontend
- **Framework:** Next.js 14 (App Router)
- **UI:** React + TypeScript
- **Styling:** Tailwind CSS
- **State Management:** Zustand
- **Charts:** Recharts
- **Icons:** lucide-react
- **Path Alias:** `@/*` → `src/*`

### Backend
- **Framework:** FastAPI (Python)
- **Async Runtime:** asyncio + aiohttp (WebSocket)
- **ORM:** SQLAlchemy + SQLModel
- **Database Drivers:** aiosqlite (dev), asyncpg (PostgreSQL)
- **Cache:** Redis (with in-memory fallback)

### Computer Vision
- **Face Detection:** YuNet (OpenCV)
- **Facial Landmarks:** MediaPipe FaceLandmarker (~6 MB, auto-downloaded)
- **Head Pose:** Custom (4x4 transform matrix)
- **Eye Gaze:** ResNet34 ONNX (~230 KB, from opencv_zoo)
- **Fallback Gaze:** ResNet18 ONNX (faster)

### Infrastructure
- **Containerization:** Docker + Docker Compose
- **Reverse Proxy:** nginx
- **Configuration:** Environment variables (parsed by pydantic-settings)

## Data Flow

```
┌────────┐
│ Camera │  2 FPS, full-resolution JPEG (quality=0.8)
└────────┘
    │
    │ WebSocket: /ws/video/{session_id}
    ▼
┌────────────────────────────────────────────────────────┐
│ Backend: Video Receiver (video_receiver.py)            │
│ • Validates session                                    │
│ • Queues frames for processing                         │
└────────────────────────────────────────────────────────┘
    │
    │ In-memory frame queue
    ▼
┌────────────────────────────────────────────────────────┐
│ Frame Distributor (frame_distributor.py)              │
│ ┌──────────────────────────────────────────────────┐  │
│ │ 1. YuNet detector → face bboxes                  │  │
│ │ 2. Crop per-face ROI                             │  │
│ │ 3. MediaPipe FaceLandmarker → head pose          │  │
│ │ 4. Eye gaze (if face > MIN_FACE_PX_FOR_GAZE)    │  │
│ │    [Budget: only GAZE_REFRESH_BUDGET per frame] │  │
│ │ 5. Pass to AttentionEngine                       │  │
│ └──────────────────────────────────────────────────┘  │
│                                                        │
│ ◄── DELETE FRAMES HERE (privacy boundary) ──►         │
│                                                        │
│ Output: Per-face gaze/pose geometry + state           │
└────────────────────────────────────────────────────────┘
    │
    │ Per-student data
    ▼
┌────────────────────────────────────────────────────────┐
│ Attention Engine (attention_engine.py)                │
│ • Calibration: normalize head pose vs. reference      │
│ • EMA smoothing of engagement signal                  │
│ • Hysteresis: on_task ↔ desk_work ↔ off_task         │
│ • Rolling 60-item history of engagement              │
│                                                        │
│ Output: {student_id: state, timestamp, ...}          │
└────────────────────────────────────────────────────────┘
    │
    │ Per-student state
    ▼
┌────────────────────────────────────────────────────────┐
│ Aggregate Class Metrics (aggregate_class_metrics.py)  │
│ • Count: on_task, desk_work, off_task, unknown        │
│ • Engagement ratio: on_task / (total - unknown)       │
│ • Unknown coverage (diagnostic)                        │
│ • Per-face geometry (normalized bbox, yaw/pitch)      │
│                                                        │
│ Output: {class_engagement: 0.87, count_on_task: 20, ...}
└────────────────────────────────────────────────────────┘
    │
    │ Class-level metrics dict
    ▼
┌────────────────────────────────────────────────────────┐
│ Redis Cache (redis_service.py)                        │
│ Key: session:{session_id}:live                         │
│ TTL: ~5s (refreshed per frame)                         │
│ Pub/Sub: channel:session:{session_id}                 │
└────────────────────────────────────────────────────────┘
    │
    │ Redis PUBLISH
    ▼
┌────────────────────────────────────────────────────────┐
│ Dashboard Push (dashboard_push.py)                     │
│ • Subscribe to Redis channel                          │
│ • Broadcast to all connected WebSocket clients        │
└────────────────────────────────────────────────────────┘
    │
    │ WebSocket: /ws/dashboard/{session_id}
    ▼
┌────────────────────────────────────────────────────────┐
│ Frontend: Zustand useEngagementStore                  │
│ • Rolling 60-item history                             │
│ • Auto-reconnect every 3s on close                    │
│ • Render live dashboard + engagement graph            │
│ • Draw camera overlay (gaze arrows, bboxes)           │
│                                                        │
│ • Demo Mode: simulateDemoMetrics() (offline)          │
└────────────────────────────────────────────────────────┘
```

## Scope & Engagement Definition

**Scope: Gaze only.**
- Emotion and yawn detection were removed (75% of survey respondents confirmed gaze is a reliable signal).
- Engagement is defined by **where a student is looking** (head pose relative to calibrated "looking at board" reference).
- See [`ENGAGEMENT-MODEL-DECISIONS.md`](ENGAGEMENT-MODEL-DECISIONS.md) for historical context.

**Empirically Validated Design:** This architecture is grounded in a 123-participant survey (Term III end-of-term report):
- **Desk-work state is critical**: Students look at notebooks (3.74/5) exactly as often as at the teacher during engagement. Teachers misread desk-work risk at 3.23/5. A binary system would fail.
- **Calibration removes seat-position bias**: 78.6% of students found 5-second calibration acceptable; 75% said it increased trust in fairness.
- **Privacy boundaries are non-negotiable**: 92.9% want instant deletion; 92.9% want occluded faces marked "unknown", not guessed.

**Per-student state machine:**
```
  ┌──────────────┐
  │  on_task     │  (looking at board / front)
  │              │  ✅ Matches teacher observation
  └──────┬───────┘
         │ hysteresis
         ▼
  ┌──────────────┐
  │  desk_work   │  (looking down / side during note-taking)
  │              │  ✅ 3.74/5 frequency during genuine engagement
  └──────┬───────┘
         │ hysteresis
         ▼
  ┌──────────────┐
  │  off_task    │  (not looking at instruction area)
  │              │  ✅ 84.6% teachers agree context matters
  └──────┬───────┘
         │
         ▼
  ┌──────────────┐
  │  unknown     │  (face not detected)
  │              │  ✅ 92.9% want "unknown", not scored zero
  └──────────────┘
```

**Coverage:** `unknown` is excluded from both numerator and denominator in the engagement ratio. Surfaced separately as a diagnostic. This design choice was validated by 92.9% of survey respondents who wanted occluded faces reported honestly rather than guessed.

## Privacy Invariant

**Key property:** Frames live only as numpy arrays in RAM and are `del`'d immediately after processing in `FrameDistributor.process_frame()`.

Only aggregated class-level metrics cross to Redis/DB. Per-face data that does persist is **geometry only** (normalized bbox, yaw/pitch angles) for the camera overlay — **no identifiers, no pixel data**.

When editing `video_receiver.py`, `aggregate_class_metrics()`, or database models: **keep this property.**

## Model Weights

Heavy models are **lazy-loaded**, so the server starts even when weights are missing.

| Model | Path | Source | Size | Lazy? |
|---|---|---|---|---|
| MediaPipe FaceLandmarker | `backend/app/pipeline/face_landmarker.task` | Auto-download (on first use) | ~6 MB | Yes |
| YuNet face detector | `backend/models/face-detection/face_detection_yunet_2023mar.onnx` | opencv_zoo | ~230 KB | No |
| Gaze (primary) | `backend/models/gaze-estimation/weights/resnet34_gaze.onnx` | yakhyo/gaze-estimation | ~130 MB | Yes |
| Gaze (fallback) | `backend/models/gaze-estimation/weights/resnet18_gaze.onnx` | yakhyo/gaze-estimation | ~50 MB | Yes |

**Note:** When the gaze model is missing, the pipeline runs on head pose alone and **does not fall back to scoring students as engaged** — it reports accurately but with reduced fidelity.

Fetch models once per clone:
```bash
python scripts/fetch_models.py
```

## Configuration (Zero-Dependency Local Dev)

Backend [`.env`](backend/.env) (gitignored) sets up development without Redis or Postgres:

```ini
# Redis: in-memory fallback if unreachable
REDIS_URL=memory://
# → InMemoryRedis (dict + asyncio queues)

# Database: SQLite for dev
DATABASE_URL=sqlite:///reli_dev.db
# → aiosqlite driver via _build_async_url()

# CORS origins (parsed as JSON by pydantic-settings)
CORS_ORIGINS=["http://localhost:3000"]
```

Frontend: Build args (baked in, not runtime env):
```bash
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXT_PUBLIC_WS_URL=ws://localhost:8000
```

**Demo Mode:** `SessionSetup` button runs `makeDemoMetrics()` in [`teacher/page.tsx`](frontend/src/app/teacher/page.tsx) — full dashboard UI, no backend required.

## Known Wiring Gaps

Real dead ends — not things to fix by accident. Check whether the task actually calls for wiring them:

1. **Frontend payload mismatch**
   - `types.ts`, `teacher/page.tsx`, `EmotionPulse.tsx`, `useGazeOverlay.ts` still read `yawn_rate`, `emotion_distribution`, `faces[].emotion`
   - Pipeline no longer emits these (emotion removed from scope)
   - Live dashboard shows blanks until frontend schema is updated
   - Offline eval harness unaffected

2. **Metrics never persisted**
   - `periodic_metric_writer` never started in `main.py`
   - No `active_sessions` set exists
   - `aggregated_engagement_metrics` table receives no writes
   - `_unpack_emotions()` expects stale emotion keys

3. **Alerts unreachable**
   - `alert_service` publishes to `alerts:{session_id}`
   - `dashboard_push` only subscribes to `channel:session:{session_id}`
   - Frontend looks for `type === 'low_engagement'` but message never arrives

4. **Frontend assets missing in production**
   - `Dockerfile` has `.next/static` and `public` copies commented out
   - Standalone image serves no CSS/assets

5. **Database migrations**
   - No `alembic/` directory; `create_all` only creates new tables
   - Existing `reli_dev.db` predates gaze-only schema
   - Must recreate `reli_dev.db` when metric columns change

## Development Commands

| Task | Command | Location |
|---|---|---|
| Backend dev server | `uvicorn app.main:app --reload` | `backend/` |
| Backend tests | `pytest tests/ -v` | `backend/` |
| Single test | `pytest tests/test_attention_engine.py::test_calibration_cancels_seat_position -v` | `backend/` |
| Fetch model weights | `python scripts/fetch_models.py` | `backend/` |
| Offline accuracy eval | `python eval/run_eval.py <video> <annotations.csv> --out eval/out/r.json` | `backend/` |
| Prepare annotation job | `python eval/prepare_annotations.py <video> --out annotations/lesson1` | `backend/` |
| Inter-annotator agreement | `python eval/agreement.py <a.csv> <b.csv>` | `backend/` |
| Frontend dev | `npm run dev` | `frontend/` |
| Frontend lint | `npm run lint` | `frontend/` |
| Frontend typecheck | `npm run build` | `frontend/` |
| Full stack (Docker) | `docker compose up -d` | `infra/` |

## Repository Structure

```
Classroom-engagement-analytics/
├── backend/                          # FastAPI + CV pipeline
│   ├── app/
│   │   ├── main.py                  # App entry point
│   │   ├── db/
│   │   │   ├── database.py          # SQLAlchemy setup
│   │   │   ├── models.py            # SQLModel tables
│   │   ├── pipeline/
│   │   │   ├── frame_distributor.py # CV pipeline orchestration
│   │   │   ├── models.py            # YuNet, gaze models
│   │   ├── services/
│   │   │   ├── redis_service.py     # Redis + fallback
│   │   │   ├── alert_service.py     # Low engagement alerts
│   │   ├── routers/
│   │   │   ├── video_receiver.py    # /ws/video/{session_id}
│   │   │   ├── dashboard_push.py    # /ws/dashboard/{session_id}
│   ├── eval/
│   │   ├── run_eval.py              # Offline accuracy harness
│   │   ├── prepare_annotations.py   # Frame sampling
│   │   ├── agreement.py             # Cohen's kappa
│   ├── tests/
│   ├── requirements.txt
│   ├── .env                         # Dev config (gitignored)
│
├── frontend/                         # Next.js 14 app
│   ├── src/
│   │   ├── app/
│   │   │   ├── teacher/
│   │   │   │   ├── page.tsx         # Dashboard + demo
│   │   │   ├── layout.tsx
│   │   ├── components/
│   │   │   ├── ui/
│   │   │   │   ├── SessionSetup.tsx
│   │   │   │   ├── EmotionPulse.tsx (legacy)
│   │   │   ├── hooks/
│   │   │   │   ├── useEngagementSocket.ts
│   │   │   │   ├── useGazeOverlay.ts
│   │   ├── types.ts
│   ├── next.config.ts
│   ├── tailwind.config.ts
│   ├── package.json
│   ├── Dockerfile
│
├── infra/                            # Docker Compose + nginx
│   ├── docker-compose.yml
│   ├── nginx.conf
│
├── CLAUDE.md                         # This project's Claude Code guidance
├── ARCHITECTURE.md                   # This file
├── ENGAGEMENT-MODEL-DECISIONS.md     # Historical context
├── AGENTS.md                         # Shorter agent guide
└── ST-analysis-upgrade-plan.md       # (Parked) YOLOv8n behavioral classifier
```

## Key Design Decisions

1. **Gaze over emotion:** Engagement measured by where student is looking (head pose), not facial expression. Enables privacy-preserving analysis — no emotion pixels leave the frame processor.

2. **Lazy-loaded models:** Server starts even with missing weights. Pipeline degrades gracefully (head pose only if gaze unavailable).

3. **Gaze refresh budget:** Only `GAZE_REFRESH_BUDGET` faces per frame get eye gaze estimation. Keeps per-frame cost constant as class size grows.

4. **Privacy boundary at aggregation:** Frames deleted immediately after processing. Only class-level metrics and geometry (no pixels, no IDs) cross to Redis/DB.

5. **In-memory fallback for Redis:** Development works without external services. `REDIS_URL=memory://` swaps in dict + asyncio queues.

6. **WebSocket dual channels:** `/ws/video/` for upstream (camera → backend), `/ws/dashboard/` for downstream (backend → teacher UI). Clean separation of concerns.

7. **State machine with hysteresis:** Engagement state transitions require threshold crossing + dwell time to prevent flicker.

8. **No CI/deploy tooling:** This is a research project. Tables created at startup; no migrations. `reli_dev.db` must be recreated when schema changes.
