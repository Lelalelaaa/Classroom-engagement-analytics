from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from .config import settings
from .api.routes import sessions, classrooms, analytics, feedback, annotation_jobs
from .api.websocket import video_receiver, dashboard_push
from .services.redis_service import init_redis, close_redis
from .db.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle manager."""
    await init_redis()
    await init_db()
    yield
    await close_redis()


app = FastAPI(
    title="ReLi Engagement API",
    description="Real-time, privacy-preserving classroom engagement analytics.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# REST routers
app.include_router(sessions.router,   prefix="/api/sessions",   tags=["Sessions"])
app.include_router(classrooms.router, prefix="/api/classrooms", tags=["Classrooms"])
app.include_router(analytics.router,  prefix="/api/analytics",  tags=["Analytics"])
app.include_router(feedback.router,   prefix="/api/eval",       tags=["Eval"])
app.include_router(annotation_jobs.router, prefix="/api/eval",  tags=["Eval"])

# WebSocket routers
app.include_router(video_receiver.router)
app.include_router(dashboard_push.router)


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "service": "reli-backend"}
