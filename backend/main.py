"""
NIDS Dashboard — FastAPI backend entry point.
"""
from __future__ import annotations

import json
import logging
import math
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import CORS_ORIGINS
from services.model_service import model_service

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


# ── Custom JSON encoder ───────────────────────────────────────────────────────

class _SafeEncoder(json.JSONEncoder):
    """Encode numpy types and sanitise NaN / Inf → null."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            v = float(obj)
            if math.isnan(v) or math.isinf(v):
                return None
            return v
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

    def iterencode(self, obj: Any, _one_shot: bool = False):
        return super().iterencode(self._sanitize(obj), _one_shot)

    def _sanitize(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: self._sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._sanitize(v) for v in obj]
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        if isinstance(obj, np.floating):
            v = float(obj)
            return None if (math.isnan(v) or math.isinf(v)) else v
        if isinstance(obj, np.integer):
            return int(obj)
        return obj


def _safe_jsonable(obj: Any) -> Any:
    """Recursively convert to JSON-safe types."""
    if isinstance(obj, dict):
        return {k: _safe_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, np.ndarray):
        return _safe_jsonable(obj.tolist())
    return obj


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading model …")
    model_service.load()
    logger.info("Backend ready.")
    yield
    logger.info("Shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="NIDS Dashboard API",
    version="1.0.0",
    description="Explainable AI Network Intrusion Detection System backend",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global exception handler ──────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# ── Routers ───────────────────────────────────────────────────────────────────

from routers.health    import router as health_router
from routers.predict   import router as predict_router
from routers.explain   import router as explain_router
from routers.upload    import router as upload_router
from routers.analytics import router as analytics_router
from routers.replay    import router as replay_router
from routers.datasets  import router as datasets_router

app.include_router(health_router)
app.include_router(predict_router)
app.include_router(explain_router)
app.include_router(upload_router)
app.include_router(analytics_router)
app.include_router(replay_router)
app.include_router(datasets_router)


@app.get("/")
async def root() -> JSONResponse:
    return JSONResponse({"message": "NIDS Dashboard API", "docs": "/docs"})
