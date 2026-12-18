"""
ReplayService — streams a demo or uploaded feature CSV row by row over WebSocket.
Supports start / pause / resume / stop and adjustable speed.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from config import DEMO_FLOWS_PATH, DEFAULT_REPLAY_SPEED
from services.model_service import model_service, sanitize_for_json

logger = logging.getLogger(__name__)


class ReplayService:
    _instance: "ReplayService | None" = None

    def __new__(cls) -> "ReplayService":
        if cls._instance is None:
            inst = super().__new__(cls)
            inst._df: pd.DataFrame | None = None
            inst._uploaded_df: pd.DataFrame | None = None
            inst._uploaded_filename: str | None = None
            inst._uploaded_dataset_type: str | None = None
            inst._source = "demo"
            inst._task: asyncio.Task | None = None
            inst._paused = False
            inst._running = False
            inst._speed = DEFAULT_REPLAY_SPEED
            inst._flow_id = 0
            inst._total = 0
            inst._benign = 0
            inst._attacks = 0
            inst._class_counts: dict[str, int] = {}
            inst._subscribers: list[asyncio.Queue] = []
            cls._instance = inst
        return cls._instance

    # ------------------------------------------------------------------ data

    def _load_data(self) -> pd.DataFrame:
        if self._df is None:
            self._df = pd.read_csv(DEMO_FLOWS_PATH)
            logger.info("demo_flows.csv loaded: %d rows", len(self._df))
        return self._df

    # --------------------------------------------------------------- control

    def set_uploaded_data(self, df: pd.DataFrame, filename: str, dataset_type: str = "generic") -> dict:
        if self._running:
            raise RuntimeError("Stop the current replay before loading another CSV")
        self._uploaded_df = df.copy()
        self._uploaded_filename = filename
        self._uploaded_dataset_type = dataset_type
        return {"filename": filename, "row_count": len(df), "feature_count": len(df.columns), "dataset_type": dataset_type}

    def start(self, speed: float = DEFAULT_REPLAY_SPEED, source: str = "demo") -> None:
        if self._running:
            return
        if source not in {"demo", "uploaded"}:
            raise ValueError("Replay source must be 'demo' or 'uploaded'")
        if source == "uploaded" and self._uploaded_df is None:
            raise ValueError("Load a CSV dataset before starting uploaded replay")
        self._source = source
        self._speed = max(0.1, min(speed, 100.0))
        self._running = True
        self._paused = False
        self._flow_id = 0
        self._total = 0
        self._benign = 0
        self._attacks = 0
        self._class_counts = {}
        loop = asyncio.get_event_loop()
        self._task = loop.create_task(self._stream_loop())
        logger.info("Replay started at %.1f flows/s", self._speed)

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def stop(self) -> None:
        self._running = False
        self._paused = False
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = None
        logger.info("Replay stopped")

    # ---------------------------------------------------------------- status

    @property
    def status(self) -> dict:
        state = "stopped"
        if self._running:
            state = "paused" if self._paused else "running"
        return {
            "state": state,
            "speed": self._speed,
            "source": self._source,
            "dataset_filename": self._uploaded_filename if self._source == "uploaded" else "demo_flows.csv",
            "dataset_type": self._uploaded_dataset_type if self._source == "uploaded" else "built_in_demo",
            "dataset_rows": len(self._uploaded_df) if self._source == "uploaded" and self._uploaded_df is not None else len(self._load_data()),
            "flow_id": self._flow_id,
            "total": self._total,
            "benign": self._benign,
            "attacks": self._attacks,
            "attack_rate": round(self._attacks / self._total, 4) if self._total else 0.0,
            "class_counts": dict(self._class_counts),
        }

    # --------------------------------------------------- WebSocket pub/sub

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        try:
            self._subscribers.remove(q)
        except ValueError:
            pass

    async def _publish(self, event: dict) -> None:
        dead = []
        for q in self._subscribers:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self.unsubscribe(q)

    # ----------------------------------------------------------------- loop

    async def _stream_loop(self) -> None:
        model_service._ensure_loaded()
        df = self._uploaded_df if self._source == "uploaded" else self._load_data()
        if df is None or df.empty:
            raise RuntimeError("Replay dataset is empty")
        feature_names = model_service.feature_names
        n = len(df)
        idx = 0

        while self._running:
            if self._paused:
                await asyncio.sleep(0.1)
                continue

            if idx >= n:
                self._running = False
                break
            row = df.iloc[idx]
            self._flow_id += 1
            self._total += 1

            # Build feature dict (drop Label column if present)
            feat = {
                col: row[col]
                for col in feature_names
                if col in row.index
            }

            try:
                result = model_service.predict_single(feat)
                is_benign = result["class_name"] == "BENIGN"
                predicted_class = result["class_name"]
                self._class_counts[predicted_class] = self._class_counts.get(predicted_class, 0) + 1
                if is_benign:
                    self._benign += 1
                else:
                    self._attacks += 1

                event: dict[str, Any] = {
                    "type": "flow",
                    "flow_id": self._flow_id,
                    "features": sanitize_for_json(feat),
                    "prediction": result["class_name"],
                    "class_id": result["class_id"],
                    "confidence": result["confidence"],
                    "probabilities": result["probabilities"],
                    "is_benign": is_benign,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "stats": {
                        "total": self._total,
                        "benign": self._benign,
                        "attacks": self._attacks,
                        "attack_rate": round(self._attacks / self._total, 4) if self._total else 0.0,
                        "class_counts": dict(self._class_counts),
                    },
                }
            except Exception as exc:
                logger.warning("Predict error on flow %d: %s", self._flow_id, exc)
                event = {
                    "type": "error",
                    "flow_id": self._flow_id,
                    "message": str(exc),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

            await self._publish(event)
            idx += 1

            # Delay based on speed
            delay = 1.0 / self._speed
            await asyncio.sleep(delay)

        # Notify subscribers that replay ended
        await self._publish({"type": "stopped", "timestamp": datetime.now(timezone.utc).isoformat()})


replay_service = ReplayService()
