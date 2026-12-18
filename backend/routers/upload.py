"""
POST /api/upload/csv — accept multipart CSV, validate 77 features, return predictions
"""
from __future__ import annotations

import io
import logging

import pandas as pd
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse

from config import MAX_BATCH_SIZE
from services.model_service import model_service, sanitize_for_json
from services.dataset_adapter import adapt_dataframe
import json

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/api/upload/csv")
async def upload_csv(file: UploadFile = File(...), mapping: str | None = Form(None)) -> JSONResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="Only CSV files are accepted")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse CSV: {exc}")

    model_service._ensure_loaded()
    try:
        manual_mapping = json.loads(mapping) if mapping else None
        if manual_mapping is not None and not isinstance(manual_mapping, dict):
            raise ValueError("Mapping must be a JSON object of source-column to model-feature pairs")
        adapted = adapt_dataframe(df, model_service.feature_names, manual_mapping)
        if not adapted.compatible:
            raise ValueError(
                f"Dataset detected as {adapted.dataset_type}, but {len(adapted.missing_features)} model features "
                f"cannot be derived safely. Missing examples: {adapted.missing_features[:8]}. "
                "No values were fabricated. Use an equivalent CICFlowMeter export or provide valid source columns."
            )
        df = adapted.dataframe
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if len(df) == 0:
        raise HTTPException(status_code=422, detail="CSV contains no data rows")

    if len(df) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=422,
            detail=f"CSV has {len(df)} rows; maximum allowed is {MAX_BATCH_SIZE}",
        )

    try:
        predictions = model_service.predict_batch(df)
    except Exception as exc:
        logger.exception("batch prediction failed for uploaded CSV")
        raise HTTPException(status_code=500, detail="Prediction failed")

    # Distribution summary
    dist: dict[str, int] = {}
    for p in predictions:
        dist[p["class_name"]] = dist.get(p["class_name"], 0) + 1

    benign = dist.get("BENIGN", 0)
    attacks = len(predictions) - benign

    return JSONResponse(sanitize_for_json({
        "filename": file.filename,
        "dataset_type": adapted.dataset_type,
        "adapter": adapted.report(),
        "row_count": len(predictions),
        "benign": benign,
        "attacks": attacks,
        "attack_rate": round(attacks / len(predictions), 4) if predictions else 0.0,
        "distribution": [
            {"class": k, "count": v}
            for k, v in sorted(dist.items(), key=lambda x: -x[1])
        ],
        "predictions": predictions,
    }))
