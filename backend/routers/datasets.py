"""Dataset schema inspection endpoint."""
from __future__ import annotations
import io
import json
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from services.dataset_adapter import adapt_dataframe
from services.model_service import model_service

router = APIRouter()
MAX_INSPECT_BYTES = 50 * 1024 * 1024


@router.post("/api/datasets/inspect")
async def inspect_dataset(file: UploadFile = File(...), mapping: str | None = Form(None)) -> JSONResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="Only CSV files are accepted")
    content = await file.read()
    if len(content) > MAX_INSPECT_BYTES:
        raise HTTPException(status_code=413, detail="CSV exceeds the 50 MB inspection limit")
    try:
        frame = pd.read_csv(io.BytesIO(content), nrows=100_000)
        manual = json.loads(mapping) if mapping else None
        if manual is not None and not isinstance(manual, dict):
            raise ValueError("Mapping must be a JSON object of source-column to model-feature pairs")
        model_service._ensure_loaded()
        result = adapt_dataframe(frame, model_service.feature_names, manual)
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not inspect CSV: {exc}")
    return JSONResponse({"filename": file.filename, "rows_inspected": len(frame), **result.report()})
