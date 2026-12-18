"""
Central configuration for the NIDS Dashboard backend.
"""
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR.parent / "artifacts"

MODEL_PATH        = ARTIFACTS_DIR / "external_augmented.joblib"
FEATURE_NAMES_PATH     = ARTIFACTS_DIR / "feature_names.json"
CLASS_NAMES_PATH       = ARTIFACTS_DIR / "class_names.json"
FEATURE_DESCS_PATH     = ARTIFACTS_DIR / "feature_descriptions.json"
DEMO_FLOWS_PATH        = ARTIFACTS_DIR / "demo_flows.csv"
MODEL_METRICS_PATH     = ARTIFACTS_DIR / "model_metrics.json"

# ── CORS ─────────────────────────────────────────────────────────────────────
CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

# ── Replay defaults ───────────────────────────────────────────────────────────
DEFAULT_REPLAY_SPEED = 2.0   # flows per second
MAX_BATCH_SIZE       = 500
TOP_N_SHAP           = 10    # top-N features for SHAP explanations
