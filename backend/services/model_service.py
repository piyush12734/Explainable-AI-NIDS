"""
ModelService — loads the LightGBM model and artifact metadata, provides
predict_single / predict_batch helpers.
"""
from __future__ import annotations

import json
import warnings
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import (
    MODEL_PATH,
    FEATURE_NAMES_PATH,
    CLASS_NAMES_PATH,
    FEATURE_DESCS_PATH,
    MODEL_METRICS_PATH,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types / NaN / Inf to JSON-safe Python."""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, float):
        return None if (np.isnan(obj) or np.isinf(obj)) else obj
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    return obj


# ---------------------------------------------------------------------------
# ModelService singleton
# ---------------------------------------------------------------------------

class ModelService:
    """Singleton that owns the loaded LightGBM model and all metadata."""

    _instance: "ModelService | None" = None

    def __new__(cls) -> "ModelService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    # ------------------------------------------------------------------ load

    def load(self) -> None:
        if self._loaded:
            return

        # Suppress sklearn version-mismatch warning
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
            warnings.filterwarnings("ignore", category=UserWarning, module="joblib")
            self.model = joblib.load(MODEL_PATH)

        with open(FEATURE_NAMES_PATH) as fh:
            self.feature_names: list[str] = json.load(fh)

        with open(CLASS_NAMES_PATH) as fh:
            self.class_names: list[str] = json.load(fh)

        with open(FEATURE_DESCS_PATH) as fh:
            self.feature_descriptions: dict[str, str] = json.load(fh)

        with open(MODEL_METRICS_PATH) as fh:
            self.model_metrics: dict = json.load(fh)

        self._loaded = True
        logger.info(
            "Model loaded — features=%d  classes=%d",
            len(self.feature_names),
            len(self.class_names),
        )

    # --------------------------------------------------------- preprocessing

    def preprocess(self, df: pd.DataFrame) -> np.ndarray:
        """Replace ±inf → NaN, select/order the 77 features, return float64 array."""
        df = df.copy()
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        return df[self.feature_names].to_numpy(dtype=np.float64)

    # --------------------------------------------------------------- predict

    def predict_single(self, features_dict: dict[str, Any]) -> dict:
        self._ensure_loaded()
        missing = [f for f in self.feature_names if f not in features_dict]
        if missing:
            raise ValueError(
                f"Missing {len(missing)} feature(s): {missing[:5]}"
                f"{'…' if len(missing) > 5 else ''}"
            )

        df = pd.DataFrame([features_dict])
        X = self.preprocess(df)
        pred_id = int(self.model.predict(X)[0])
        proba = self.model.predict_proba(X)[0]

        return {
            "class_id": pred_id,
            "class_name": self.class_names[pred_id],
            "confidence": sanitize_for_json(float(proba[pred_id])),
            "probabilities": {
                self.class_names[i]: sanitize_for_json(float(proba[i]))
                for i in range(len(self.class_names))
            },
        }

    def predict_batch(self, df: pd.DataFrame) -> list[dict]:
        self._ensure_loaded()
        missing = [f for f in self.feature_names if f not in df.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing[:5]}")

        X = self.preprocess(df)
        pred_ids = self.model.predict(X)
        probas = self.model.predict_proba(X)

        results = []
        for i, (cls_id, proba) in enumerate(zip(pred_ids, probas)):
            cls_id = int(cls_id)
            results.append({
                "row": i,
                "class_id": cls_id,
                "class_name": self.class_names[cls_id],
                "confidence": sanitize_for_json(float(proba[cls_id])),
                "probabilities": {
                    self.class_names[j]: sanitize_for_json(float(proba[j]))
                    for j in range(len(self.class_names))
                },
            })
        return results

    # ---------------------------------------------------------------- helpers

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def feature_count(self) -> int:
        return len(self.feature_names) if self._loaded else 0

    @property
    def class_count(self) -> int:
        return len(self.class_names) if self._loaded else 0


# Module-level singleton
model_service = ModelService()
