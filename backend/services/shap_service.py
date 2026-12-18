"""
SHAPService — TreeExplainer wrapper with lazy init.
Handles 3-D shap_values ndarray (n_samples, n_features, n_classes).
"""
from __future__ import annotations

import logging
import matplotlib
matplotlib.use("Agg")  # must be set before any other matplotlib import

import numpy as np

from config import TOP_N_SHAP
from services.model_service import model_service, sanitize_for_json

logger = logging.getLogger(__name__)


class SHAPService:
    _instance: "SHAPService | None" = None

    def __new__(cls) -> "SHAPService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._explainer = None
        return cls._instance

    # ------------------------------------------------------------------ init

    def _get_explainer(self):
        if self._explainer is None:
            import shap  # noqa: PLC0415
            model_service._ensure_loaded()
            self._explainer = shap.TreeExplainer(model_service.model)
            logger.info("TreeExplainer initialised")
        return self._explainer

    @property
    def is_available(self) -> bool:
        try:
            import shap  # noqa: F401
            return True
        except ImportError:
            return False

    # ------------------------------------------------------------ per-sample

    def explain(
        self,
        X_row: np.ndarray,
        class_id: int | None = None,
        top_n: int = TOP_N_SHAP,
    ) -> dict:
        """
        Compute SHAP values for a single row (shape: (1, 77) or (77,)).
        Returns top-N positive and negative contributors for the predicted class.
        """
        model_service._ensure_loaded()
        explainer = self._get_explainer()

        X = np.atleast_2d(X_row)
        raw = explainer.shap_values(X)

        # raw can be:
        #   - ndarray of shape (n_samples, n_features, n_classes)  [new shap]
        #   - list of n_classes arrays each (n_samples, n_features) [old shap]
        if isinstance(raw, np.ndarray) and raw.ndim == 3:
            # shape (1, 77, 15)
            shap_matrix = raw[0]  # (77, 15)
        elif isinstance(raw, list):
            # list of 15 arrays, each (1, 77)
            shap_matrix = np.column_stack([arr[0] for arr in raw])  # (77, 15)
        else:
            raise ValueError(f"Unexpected shap_values shape/type: {type(raw)}")

        # Determine class to explain
        if class_id is None:
            pred_id = int(model_service.model.predict(X)[0])
        else:
            pred_id = int(class_id)

        shap_for_class = shap_matrix[:, pred_id]  # (77,)
        feature_names = model_service.feature_names
        feature_descs = model_service.feature_descriptions

        # Build sorted contributions
        pairs = sorted(
            zip(feature_names, shap_for_class.tolist()),
            key=lambda x: x[1],
        )

        negative = [
            {
                "feature": name,
                "value": sanitize_for_json(val),
                "description": feature_descs.get(name, ""),
                "raw_value": sanitize_for_json(float(X[0, feature_names.index(name)])),
            }
            for name, val in pairs[:top_n]
            if val < 0
        ]
        positive = [
            {
                "feature": name,
                "value": sanitize_for_json(val),
                "description": feature_descs.get(name, ""),
                "raw_value": sanitize_for_json(float(X[0, feature_names.index(name)])),
            }
            for name, val in reversed(pairs[-top_n:])
            if val > 0
        ]

        # expected_value: scalar or array
        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            ev = float(np.asarray(ev)[pred_id])
        else:
            ev = float(ev)

        return {
            "class_id": pred_id,
            "class_name": model_service.class_names[pred_id],
            "expected_value": sanitize_for_json(ev),
            "top_positive": positive,
            "top_negative": negative,
            "all_shap_values": sanitize_for_json(shap_for_class.tolist()),
            "feature_names": feature_names,
        }

    # -------------------------------------------------------- global importance

    def global_importance(self, X: np.ndarray) -> list[dict]:
        """
        Compute mean |SHAP| over all samples → global feature importance.
        X shape: (n_samples, 77).
        """
        model_service._ensure_loaded()
        explainer = self._get_explainer()
        raw = explainer.shap_values(X)

        if isinstance(raw, np.ndarray) and raw.ndim == 3:
            # (n, 77, 15) → mean over classes then samples
            mean_abs = np.abs(raw).mean(axis=2).mean(axis=0)  # (77,)
        elif isinstance(raw, list):
            stacked = np.stack([arr for arr in raw], axis=2)  # (n, 77, 15)
            mean_abs = np.abs(stacked).mean(axis=2).mean(axis=0)
        else:
            raise ValueError(f"Unexpected shap_values shape: {type(raw)}")

        feature_names = model_service.feature_names
        pairs = sorted(
            zip(feature_names, mean_abs.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return [
            {"feature": name, "importance": sanitize_for_json(val)}
            for name, val in pairs
        ]


shap_service = SHAPService()
