"""
GET  /api/replay/status
POST /api/replay/start
POST /api/replay/pause
POST /api/replay/resume
POST /api/replay/stop
WS   /ws/replay
"""
from __future__ import annotations

import asyncio
import io
import json
import logging

import pandas as pd

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from services.model_service import model_service

from services.replay_service import replay_service
from services.dataset_adapter import adapt_dataframe

logger = logging.getLogger(__name__)
router = APIRouter()


class StartRequest(BaseModel):
    speed: float = 2.0
    source: str = "demo"


MAX_REPLAY_ROWS = 100_000
MAX_REPLAY_FILE_BYTES = 50 * 1024 * 1024


@router.get("/api/replay/status")
async def status() -> JSONResponse:
    return JSONResponse(replay_service.status)


@router.post("/api/replay/start")
async def start(req: StartRequest) -> JSONResponse:
    try:
        replay_service.start(speed=req.speed, source=req.source)
        return JSONResponse({"ok": True, **replay_service.status})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("replay/start failed")
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/api/replay/upload")
async def upload_replay_csv(file: UploadFile = File(...), mapping: str | None = Form(None)) -> JSONResponse:
    """Validate and keep a compatible CSV in memory for flow-by-flow replay."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="Only CSV files are accepted")
    if replay_service.status["state"] in {"running", "paused"}:
        raise HTTPException(status_code=409, detail="Stop the current replay before loading another CSV")

    contents = await file.read()
    if len(contents) > MAX_REPLAY_FILE_BYTES:
        raise HTTPException(status_code=413, detail="CSV exceeds the 50 MB replay upload limit")
    try:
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
    if df.empty:
        raise HTTPException(status_code=422, detail="CSV contains no data rows")
    if len(df) > MAX_REPLAY_ROWS:
        raise HTTPException(status_code=422, detail=f"CSV has {len(df)} rows; maximum replay size is {MAX_REPLAY_ROWS:,}")

    try:
        info = replay_service.set_uploaded_data(df, file.filename, adapted.dataset_type)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return JSONResponse({"ok": True, **info, "source": "uploaded", "dataset_type": adapted.dataset_type, "adapter": adapted.report()})


@router.post("/api/replay/pause")
async def pause() -> JSONResponse:
    replay_service.pause()
    return JSONResponse({"ok": True, **replay_service.status})


@router.post("/api/replay/resume")
async def resume() -> JSONResponse:
    replay_service.resume()
    return JSONResponse({"ok": True, **replay_service.status})


@router.post("/api/replay/stop")
async def stop() -> JSONResponse:
    replay_service.stop()
    return JSONResponse({"ok": True, **replay_service.status})


@router.websocket("/ws/replay")
async def ws_replay(websocket: WebSocket) -> None:
    await websocket.accept()
    queue = replay_service.subscribe()
    try:
        while True:
            try:
                event = queue.get_nowait()
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.05)
                continue

            try:
                await websocket.send_text(json.dumps(event))
            except Exception:
                break

            if event.get("type") == "stopped":
                break
    except WebSocketDisconnect:
        pass
    finally:
        replay_service.unsubscribe(queue)
