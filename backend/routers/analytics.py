"""
GET  /api/analytics/overview
GET  /api/analytics/metrics
GET  /api/analytics/class-distribution
GET  /api/analytics/feature-importance
GET  /api/analytics/confusion-matrix
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from services.analytics_service import analytics_service
from services.model_service import sanitize_for_json

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/api/analytics/overview")
async def overview() -> JSONResponse:
    try:
        return JSONResponse(sanitize_for_json(analytics_service.overview()))
    except Exception as exc:
        logger.exception("analytics/overview failed")
        raise HTTPException(status_code=500, detail="Failed to compute overview")


@router.get("/api/analytics/metrics")
async def metrics() -> JSONResponse:
    try:
        return JSONResponse(analytics_service.model_metrics())
    except Exception as exc:
        logger.exception("analytics/metrics failed")
        raise HTTPException(status_code=500, detail="Failed to load metrics")


@router.get("/api/analytics/class-distribution")
async def class_distribution() -> JSONResponse:
    try:
        return JSONResponse(sanitize_for_json(analytics_service.class_distribution()))
    except Exception as exc:
        logger.exception("analytics/class-distribution failed")
        raise HTTPException(status_code=500, detail="Failed to compute class distribution")


@router.get("/api/analytics/feature-importance")
async def feature_importance() -> JSONResponse:
    try:
        return JSONResponse(sanitize_for_json(analytics_service.feature_importance()))
    except Exception as exc:
        logger.exception("analytics/feature-importance failed")
        raise HTTPException(status_code=500, detail="Failed to compute feature importance")


@router.get("/api/analytics/confusion-matrix")
async def confusion_matrix() -> JSONResponse:
    try:
        return JSONResponse(sanitize_for_json(analytics_service.confusion_matrix()))
    except Exception as exc:
        logger.exception("analytics/confusion-matrix failed")
        raise HTTPException(status_code=500, detail="Failed to compute confusion matrix")
