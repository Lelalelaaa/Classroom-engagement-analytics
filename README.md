# ReLi — Classroom Engagement Analytics

> Real-time, privacy-preserving classroom monitoring using computer vision and gaze tracking.
> No video stored. No faces tracked. Only anonymous, aggregated gaze-based engagement insights.

## Current Phase

**Scope: Gaze only.** Engagement is measured by where students are looking (head pose relative to a calibrated "looking at the board" reference). Emotion and yawn detection have been removed. See [`ENGAGEMENT-MODEL-DECISIONS.md`](ENGAGEMENT-MODEL-DECISIONS.md) for the rationale.

For a future upgrade path using behavioral classification (S-T analysis), see [`ST-analysis-upgrade-plan.md`](ST-analysis-upgrade-plan.md).

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 20+
- Docker + Docker Compose (optional; dev works without it)

### 1. Clone & setup

```bash
git clone <repo-url>
cd Classroom-engagement-analytics

# Backend setup (backend/.env already exists, gitignored)
cd backend
python -m venv .venv
source .venv/bin/activate         # macOS/Linux
# .venv\Scripts\activate           # Windows
pip install -r requirements.txt

# Fetch model weights (required once per clone)
python scripts/fetch_models.py

# Frontend setup
cd ../frontend
npm install
```

### 2. Run locally (without Docker)

**Terminal 1 — Backend:**
```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload
```

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```

Open http://localhost:3000 in your browser.

**Demo Mode:** Click the "Demo Mode" button in `SessionSetup` to test the dashboard without a camera or backend.

### 3. Or use Docker Compose (all-in-one)

```bash
cd infra
docker compose up -d
```

This starts:
- FastAPI backend (http://localhost:8000)
- Next.js frontend (http://localhost:3000)
- PostgreSQL database
- Redis cache
- nginx reverse proxy

No migrations needed — tables are auto-created on startup.

### Access the app
- **Teacher Dashboard:** http://localhost:3000/teacher
- **API Docs:** http://localhost:8000/docs
- **Demo Mode:** Built-in, no backend required

---

## Project Structure

```
Classroom-engagement-analytics/
├── backend/                    # FastAPI + CV Pipeline
│   ├── app/
│   │   ├── main.py            # App entry, lifespan handlers
│   │   ├── config.py          # Tunables (thresholds, timeouts)
│   │   ├── db/
│   │   │   ├── database.py    # SQLAlchemy + SQLite/PostgreSQL
│   │   │   └── models.py      # SQLModel tables
│   │   ├── pipeline/
│   │   │   ├── frame_distributor.py  # CV orchestration
│   │   │   ├── attention_engine.py   # Engagement scoring
│   │   │   └── models.py             # YuNet, gaze model loaders
│   │   ├── services/
│   │   │   ├── redis_service.py      # Redis + in-memory fallback
│   │   │   └── alert_service.py      # Low engagement alerts
│   │   └── routers/
│   │       ├── video_receiver.py     # /ws/video/{session_id}
│   │       └── dashboard_push.py     # /ws/dashboard/{session_id}
│   ├── eval/
│   │   ├── run_eval.py          # Offline accuracy vs ground truth
│   │   ├── prepare_annotations.py  # Frame sampling for annotation
│   │   └── agreement.py          # Cohen's kappa (inter-annotator)
│   ├── tests/                    # pytest (no DB/Redis required)
│   ├── scripts/
│   │   └── fetch_models.py       # Download weights
│   ├── .env                      # Config (gitignored, already present)
│   └── requirements.txt
│
├── frontend/                     # Next.js 14 App Router
│   ├── src/
│   │   ├── app/
│   │   │   ├── teacher/page.tsx  # Main dashboard + demo mode
│   │   │   └── layout.tsx
│   │   ├── components/
│   │   │   ├── ui/
│   │   │   │   ├── SessionSetup.tsx    # Record/calibrate UI
│   │   │   │   └── useGazeOverlay.tsx  # Canvas overlay for gaze viz
│   │   │   └── hooks/
│   │   │       ├── useEngagementSocket.ts  # WebSocket connection
│   │   │       └── useGazeOverlay.ts       # Gaze arrow drawing
│   │   ├── types.ts              # Payload types
│   │   └── lib/
│   │       └── cameraClient.ts   # JPEG capture + WS upload
│   ├── next.config.ts
│   ├── tailwind.config.ts
│   ├── package.json
│   └── Dockerfile
│
└── infra/                        # Docker Compose + nginx
    ├── docker-compose.yml        # Dev stack
    ├── docker-compose.prod.yml   # Production (TLS, volumes)
    └── nginx.conf
```

---

## Privacy Guarantees

- **Frames never written to disk** — processed in RAM, deleted immediately after CV processing
- **No per-student data persisted** — only anonymous class-level percentages
- **Geometry only** — bounding boxes and head pose angles (no pixels, no faces) are sent to the frontend for visualization
- **Metrics only** — `{ class_engagement: 78%, on_task_count: 22, off_task_count: 5, unknown_coverage: 8%, ... }`

**Privacy boundary:** Frames are deleted in `FrameDistributor.process_frame()` immediately after CV inference. All downstream data is aggregated.

---

## Engagement Model

### Per-student state machine

Students cycle through states based on head pose (yaw/pitch) relative to their own calibrated "looking at board" reference:

| State | Condition | Counts as |
|---|---|---|
| `on_task` | Head pose within threshold of forward gaze | Engaged |
| `desk_work` | Looking downward (reading/writing) | Neutral |
| `off_task` | Head pose beyond threshold (looking away) | Disengaged |
| `unknown` | Face not detected or too small | Excluded from ratio |

### Class-level metrics

```
Engagement Ratio = on_task_count / (on_task + desk_work + off_task)
                 = percentage of visible students focusing on instruction
```

Coverage: `unknown_count` is tracked separately as a diagnostic (may indicate occlusion, lighting, or face size issues).

---

## Computer Vision Pipeline

```
Frame (2 FPS, full resolution)
  ↓
YuNet face detector (OpenCV)
  ↓
Per-face crop → MediaPipe FaceLandmarker → head pose (4×4 matrix)
  ↓
[Optional] Eye gaze ONNX (ResNet34, budget-limited)
  ↓
AttentionEngine (calibration, EMA, hysteresis)
  ↓
Per-student state + confidence
  ↓
[DELETE FRAMES — Privacy boundary]
  ↓
Aggregate to class metrics → Redis → WebSocket → Dashboard
```

### Model Weights

| Model | Path | Size | Lazy-loaded? | Source |
|-------|------|------|-------|--------|
| YuNet face detector | `backend/models/face-detection/face_detection_yunet_2023mar.onnx` | ~230 KB | No | opencv_zoo |
| MediaPipe FaceLandmarker | `backend/app/pipeline/face_landmarker.task` | ~6 MB | Yes | Auto-downloads on first run |
| Eye gaze (ResNet34) | `backend/models/gaze-estimation/weights/resnet34_gaze.onnx` | ~130 MB | Yes | yakhyo/gaze-estimation |
| Eye gaze (ResNet18, fallback) | `backend/models/gaze-estimation/weights/resnet18_gaze.onnx` | ~50 MB | Yes | yakhyo/gaze-estimation |

**Note:** When gaze model is missing, pipeline runs on head pose alone. It **does not** fall back to scoring students as engaged — accuracy degrades gracefully.

Fetch all weights:
```bash
cd backend
python scripts/fetch_models.py
```

---

## Zero-Dependency Local Development

Backend `.env` (already present) is pre-configured for dev without external services:

```ini
# In-memory Redis (no server needed)
REDIS_URL=memory://

# SQLite database (no PostgreSQL server needed)
DATABASE_URL=sqlite:///reli_dev.db

# CORS origin for frontend
CORS_ORIGINS=["http://localhost:3000"]
```

Frontend has built-in **Demo Mode** — no backend required for UI testing.

---

## Running Tests

```bash
cd backend
pytest tests/ -v
```

Run a single test:
```bash
pytest tests/test_attention_engine.py::test_calibration_cancels_seat_position -v
```

**Note:** Tests are pure unit tests (no DB, no Redis, no model weights). Heavy CV models are stubbed.

---

## Offline Accuracy Evaluation

Evaluate the pipeline against annotated video:

```bash
cd backend

# Extract features from video (expensive, cached in JSONL)
python eval/run_eval.py lessons/lesson1.mp4 labels/lesson1_annotations.csv \
  --out eval/out/lesson1_features.json --extract

# Score thresholds against features (cheap, allows sweeps)
python eval/run_eval.py lessons/lesson1.mp4 labels/lesson1_annotations.csv \
  --out eval/out/lesson1_scores.json --score
```

Prepare annotation jobs:
```bash
python eval/prepare_annotations.py lessons/lesson1.mp4 \
  --out annotations/lesson1/
```

Measure inter-annotator agreement:
```bash
python eval/agreement.py annotations/annotator_a.csv annotations/annotator_b.csv
```

---

## Development Commands

| Task | Command | Location |
|---|---|---|
| Backend dev | `uvicorn app.main:app --reload` | `backend/` |
| Backend tests | `pytest tests/ -v` | `backend/` |
| Fetch weights | `python scripts/fetch_models.py` | `backend/` |
| Offline eval | `python eval/run_eval.py <video> <csv>` | `backend/` |
| Frontend dev | `npm run dev` | `frontend/` |
| Frontend lint | `npm run lint` | `frontend/` |
| Frontend typecheck | `npm run build` | `frontend/` |
| Full stack (Docker) | `docker compose up -d` | `infra/` |

---

## Architecture

Full system architecture diagram and data flow: see [`ARCHITECTURE.md`](ARCHITECTURE.md).

Key points:
- **Monorepo:** backend (FastAPI), frontend (Next.js 14), infra (Docker/nginx)
- **WebSocket duplex:** `/ws/video/{session_id}` (camera → backend), `/ws/dashboard/{session_id}` (metrics → frontend)
- **State:** One `FrameDistributor` and `AttentionEngine` per session; heavy models are process-wide singletons (lazy-loaded)
- **Aggregation:** Per-frame metrics → Redis pub/sub → `dashboard_push` broadcasts to all connected clients
- **No migrations:** Tables auto-created on startup via `SQLModel.metadata.create_all`

---

## Known Wiring Gaps

These are real dead ends, not TODOs. Check [`CLAUDE.md`](CLAUDE.md) if you need to wire them:

1. **Frontend payload mismatch** — `types.ts` and `useGazeOverlay` still reference removed `yawn_rate` and `emotion_distribution`
2. **Metrics never persisted** — `periodic_metric_writer` is not launched; `aggregated_engagement_metrics` table exists but is never written to
3. **Alerts unreachable** — `alert_service` publishes to wrong Redis channel; frontend never receives low-engagement alerts
4. **Production assets** — `frontend/Dockerfile` has `.next/static` copies commented out; standalone image has no CSS

See [`CLAUDE.md`](CLAUDE.md) for full context.

---

## Documentation

- [`CLAUDE.md`](CLAUDE.md) — Claude Code guidance for this project (detailed wiring, dev quirks, known gaps)
- [`AGENTS.md`](AGENTS.md) — Shorter agent guide (commands, architecture summary, testing quirks)
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — System design (high-level overview, data flow, tech stack)
- [`ENGAGEMENT-MODEL-DECISIONS.md`](ENGAGEMENT-MODEL-DECISIONS.md) — Model constants and evidence status (why we chose each threshold)
- [`ST-analysis-upgrade-plan.md`](ST-analysis-upgrade-plan.md) — Future upgrade path using behavioral classification (parked, design doc only)

---

## Deployment

No CI, no deploy scripts, or Terraform found. For production:

- Use `infra/docker-compose.prod.yml` (nginx TLS, persistent volumes)
- Pre-build and push images to a registry
- Set production env vars (DB credentials, Redis URL, CORS origins, etc.)
- Tables are auto-created on first run

See [`CLAUDE.md`](CLAUDE.md) for more context on the zero-migration approach.
