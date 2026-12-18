"""
POST /api/explain — SHAP explanation for a single flow
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from services.model_service import model_service, sanitize_for_json
from services.shap_service import shap_service

logger = logging.getLogger(__name__)
router = APIRouter()


class ExplainRequest(BaseModel):
    features: dict[str, Any]
    class_id: int | None = None
    top_n: int = 10


@router.post("/api/explain")
async def explain(req: ExplainRequest) -> JSONResponse:
    if not shap_service.is_available:
        raise HTTPException(status_code=503, detail="SHAP library not available")

    try:
        # Preprocess the row
        model_service._ensure_loaded()
        missing = [f for f in model_service.feature_names if f not in req.features]
        if missing:
            raise ValueError(f"Missing {len(missing)} feature(s): {missing[:5]}")

        df = pd.DataFrame([req.features])
        X = model_service.preprocess(df)

        result = shap_service.explain(X[0], class_id=req.class_id, top_n=req.top_n)
        return JSONResponse(sanitize_for_json(result))

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("SHAP explain failed")
        raise HTTPException(status_code=500, detail="SHAP explanation failed")
