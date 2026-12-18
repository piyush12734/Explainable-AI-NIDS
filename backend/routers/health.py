"""
/api/health  and  /api/environment
"""
from __future__ import annotations

import sys
import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from services.model_service import model_service
from services.shap_service import shap_service

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "model_loaded": model_service.is_loaded,
        "feature_count": model_service.feature_count,
        "class_count": model_service.class_count,
        "shap_available": shap_service.is_available,
    })


@router.get("/api/environment")
async def environment() -> JSONResponse:
    packages = {}
    for pkg in ["fastapi", "uvicorn", "lightgbm", "shap", "sklearn", "numpy", "pandas", "joblib"]:
        try:
            import importlib.metadata as meta
            packages[pkg] = meta.version(pkg)
        except Exception:
            packages[pkg] = "unknown"

    return JSONResponse({
        "python": sys.version,
        "packages": packages,
    })
