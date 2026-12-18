"""
POST /api/predict        — single flow
POST /api/predict/batch  — up to 500 flows
"""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from config import MAX_BATCH_SIZE
from services.model_service import model_service, sanitize_for_json

logger = logging.getLogger(__name__)
router = APIRouter()


class FlowFeatures(BaseModel):
    model_config = {"extra": "allow"}

    @field_validator("*", mode="before")
    @classmethod
    def _coerce_numeric(cls, v: Any) -> Any:
        return v


@router.post("/api/predict")
async def predict_single(payload: dict[str, Any]) -> JSONResponse:
    try:
        result = model_service.predict_single(payload)
        return JSONResponse(sanitize_for_json(result))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("predict_single failed")
        raise HTTPException(status_code=500, detail="Prediction failed")


@router.post("/api/predict/batch")
async def predict_batch(payload: list[dict[str, Any]]) -> JSONResponse:
    if not payload:
        raise HTTPException(status_code=422, detail="Empty batch")
    if len(payload) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=422,
            detail=f"Batch size {len(payload)} exceeds maximum {MAX_BATCH_SIZE}",
        )
    try:
        df = pd.DataFrame(payload)
        results = model_service.predict_batch(df)
        # Build summary distribution
        dist: dict[str, int] = {}
        for r in results:
            dist[r["class_name"]] = dist.get(r["class_name"], 0) + 1

        return JSONResponse(sanitize_for_json({
            "count": len(results),
            "predictions": results,
            "distribution": dist,
        }))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("predict_batch failed")
        raise HTTPException(status_code=500, detail="Batch prediction failed")
