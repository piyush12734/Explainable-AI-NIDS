"""
AnalyticsService — class distribution, model metrics, feature importance,
and confusion matrix computed from demo_flows.csv with ground-truth labels.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import pandas as pd

from config import DEMO_FLOWS_PATH
from services.model_service import model_service, sanitize_for_json

logger = logging.getLogger(__name__)

# Label column in demo_flows.csv maps class name strings → numeric ids via class_names list
_LABEL_COL = "Label"


def _load_demo_predictions() -> tuple[pd.DataFrame, list[dict]]:
    """Load demo_flows, run predictions, return (df_with_label, predictions)."""
    model_service._ensure_loaded()
    df = pd.read_csv(DEMO_FLOWS_PATH)
    predictions = model_service.predict_batch(df)
    return df, predictions


class AnalyticsService:
    _instance: "AnalyticsService | None" = None

    def __new__(cls) -> "AnalyticsService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._cache: dict = {}
        return cls._instance

    def _ensure_cache(self) -> None:
        if self._cache:
            return
        df, preds = _load_demo_predictions()
        self._cache["df"] = df
        self._cache["predictions"] = preds
        logger.info("Analytics cache built from %d demo flows", len(df))

    # ------------------------------------------------------ class distribution

    def class_distribution(self) -> dict:
        self._ensure_cache()
        preds = self._cache["predictions"]
        counts: dict[str, int] = {}
        for p in preds:
            name = p["class_name"]
            counts[name] = counts.get(name, 0) + 1
        total = len(preds)
        return {
            "total": total,
            "distribution": [
                {"class": k, "count": v, "percentage": round(v / total * 100, 2)}
                for k, v in sorted(counts.items(), key=lambda x: -x[1])
            ],
        }

    # --------------------------------------------------------- model metrics

    def model_metrics(self) -> dict:
        model_service._ensure_loaded()
        return model_service.model_metrics

    # ------------------------------------------------------- feature importance

    def feature_importance(self) -> list[dict]:
        model_service._ensure_loaded()
        importances: np.ndarray = model_service.model.feature_importances_
        feature_names = model_service.feature_names
        pairs = sorted(
            zip(feature_names, importances.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return [
            {
                "feature": name,
                "importance": sanitize_for_json(val),
                "description": model_service.feature_descriptions.get(name, ""),
            }
            for name, val in pairs
        ]

    # -------------------------------------------------------- confusion matrix

    def confusion_matrix(self) -> dict:
        self._ensure_cache()
        df = self._cache["df"]
        preds = self._cache["predictions"]
        model_service._ensure_loaded()
        class_names = model_service.class_names
        n = len(class_names)

        # Map ground-truth label strings → class ids
        label_to_id = {name: i for i, name in enumerate(class_names)}
        matrix = np.zeros((n, n), dtype=int)

        for i, p in enumerate(preds):
            true_label = str(df.iloc[i][_LABEL_COL]).strip()
            true_id = label_to_id.get(true_label)
            pred_id = p["class_id"]
            if true_id is not None:
                matrix[true_id, pred_id] += 1

        return {
            "class_names": class_names,
            "matrix": sanitize_for_json(matrix.tolist()),
        }

    # ---------------------------------------------------------------- overview

    def overview(self) -> dict:
        self._ensure_cache()
        preds = self._cache["predictions"]
        total = len(preds)
        benign = sum(1 for p in preds if p["class_name"] == "BENIGN")
        attacks = total - benign
        dist = self.class_distribution()

        # Recent alerts: last 20 non-benign
        recent_alerts = [
            {
                "flow_id": i,
                "class_name": p["class_name"],
                "confidence": p["confidence"],
            }
            for i, p in enumerate(preds)
            if p["class_name"] != "BENIGN"
        ][-20:]

        return {
            "total": total,
            "benign": benign,
            "attacks": attacks,
            "attack_rate": round(attacks / total, 4) if total else 0.0,
            "class_distribution": dist["distribution"],
            "recent_alerts": recent_alerts,
        }


analytics_service = AnalyticsService()
