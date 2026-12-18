"""
Integration tests for the NIDS Dashboard FastAPI backend.
Run with:  cd backend && pytest tests/ -v
"""
from __future__ import annotations

import json
import io
import pandas as pd
import pytest
from fastapi.testclient import TestClient

# ── Shared client ──────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def client():
    from main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def first_row_features():
    """Return the first row of demo_flows.csv as a feature dict (no Label)."""
    from config import DEMO_FLOWS_PATH
    from services.model_service import model_service
    model_service._ensure_loaded()
    df = pd.read_csv(DEMO_FLOWS_PATH)
    row = df.iloc[0].drop("Label", errors="ignore").to_dict()
    return row


# ── Health ─────────────────────────────────────────────────────────────────

def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["feature_count"] == 77
    assert data["class_count"] == 15
    assert data["shap_available"] is True


def test_environment(client):
    r = client.get("/api/environment")
    assert r.status_code == 200
    data = r.json()
    assert "python" in data
    assert "packages" in data


# ── Predict ────────────────────────────────────────────────────────────────

def test_predict_single(client, first_row_features):
    r = client.post("/api/predict", json=first_row_features)
    assert r.status_code == 200
    data = r.json()
    assert "class_name" in data
    assert "confidence" in data
    assert "probabilities" in data
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_single_missing_features(client):
    r = client.post("/api/predict", json={"Destination Port": 80})
    assert r.status_code == 422


def test_predict_batch(client, first_row_features):
    payload = [first_row_features, first_row_features]
    r = client.post("/api/predict/batch", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["count"] == 2
    assert len(data["predictions"]) == 2


def test_predict_batch_empty(client):
    r = client.post("/api/predict/batch", json=[])
    assert r.status_code == 422


def test_predict_batch_too_large(client, first_row_features):
    payload = [first_row_features] * 501
    r = client.post("/api/predict/batch", json=payload)
    assert r.status_code == 422


# ── Explain ────────────────────────────────────────────────────────────────

def test_explain(client, first_row_features):
    payload = {"features": first_row_features}
    r = client.post("/api/explain", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "top_positive" in data
    assert "top_negative" in data
    assert "class_name" in data
    assert isinstance(data["top_positive"], list)


def test_explain_with_class_id(client, first_row_features):
    payload = {"features": first_row_features, "class_id": 0}
    r = client.post("/api/explain", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["class_id"] == 0


# ── Analytics ──────────────────────────────────────────────────────────────

def test_analytics_overview(client):
    r = client.get("/api/analytics/overview")
    assert r.status_code == 200
    data = r.json()
    assert "total" in data
    assert data["total"] == 1000
    assert "benign" in data
    assert "attacks" in data
    assert "class_distribution" in data


def test_analytics_metrics(client):
    r = client.get("/api/analytics/metrics")
    assert r.status_code == 200
    data = r.json()
    assert "external_augmented" in data
    assert "baseline" in data


def test_analytics_class_distribution(client):
    r = client.get("/api/analytics/class-distribution")
    assert r.status_code == 200
    data = r.json()
    assert "distribution" in data
    assert len(data["distribution"]) > 0


def test_analytics_feature_importance(client):
    r = client.get("/api/analytics/feature-importance")
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)
    assert len(data) == 77
    assert "feature" in data[0]
    assert "importance" in data[0]


def test_analytics_confusion_matrix(client):
    r = client.get("/api/analytics/confusion-matrix")
    assert r.status_code == 200
    data = r.json()
    assert "matrix" in data
    assert "class_names" in data
    assert len(data["class_names"]) == 15
    assert len(data["matrix"]) == 15


# ── Replay ─────────────────────────────────────────────────────────────────

def test_replay_status(client):
    r = client.get("/api/replay/status")
    assert r.status_code == 200
    data = r.json()
    assert "state" in data
    assert "speed" in data


def test_replay_start_stop(client):
    r = client.post("/api/replay/start", json={"speed": 10.0})
    assert r.status_code == 200
    assert r.json()["state"] == "running"

    r = client.post("/api/replay/pause")
    assert r.status_code == 200
    assert r.json()["state"] == "paused"

    r = client.post("/api/replay/resume")
    assert r.status_code == 200
    assert r.json()["state"] == "running"

    r = client.post("/api/replay/stop")
    assert r.status_code == 200
    assert r.json()["state"] == "stopped"


# ── Upload ─────────────────────────────────────────────────────────────────

def test_upload_csv(client):
    from config import DEMO_FLOWS_PATH
    with open(DEMO_FLOWS_PATH, "rb") as f:
        # Upload only first 10 rows for speed
        import io
        df = pd.read_csv(f)
    df_small = df.head(10).drop(columns=["Label"], errors="ignore")
    csv_bytes = df_small.to_csv(index=False).encode()
    r = client.post(
        "/api/upload/csv",
        files={"file": ("test.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["row_count"] == 10
    assert "predictions" in data


def test_upload_csv_missing_features(client):
    import io
    csv_bytes = b"col1,col2\n1,2\n3,4\n"
    r = client.post(
        "/api/upload/csv",
        files={"file": ("bad.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert r.status_code == 422


def test_upload_non_csv(client):
    import io
    r = client.post(
        "/api/upload/csv",
        files={"file": ("data.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert r.status_code == 422


def test_replay_upload_csv_and_run(client):
    from config import DEMO_FLOWS_PATH
    from fastapi.testclient import TestClient
    with open(DEMO_FLOWS_PATH, "rb") as f:
        df = pd.read_csv(f).head(3).drop(columns=["Label"], errors="ignore")
    csv_bytes = df.to_csv(index=False).encode()
    uploaded = client.post(
        "/api/replay/upload",
        files={"file": ("replay_test.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert uploaded.status_code == 200
    assert uploaded.json()["row_count"] == 3
    assert uploaded.json()["feature_count"] == 77

    started = client.post("/api/replay/start", json={"speed": 10, "source": "uploaded"})
    assert started.status_code == 200
    assert started.json()["source"] == "uploaded"
    assert started.json()["dataset_filename"] == "replay_test.csv"
    client.post("/api/replay/stop")



def test_dataset_inspect_accepts_demo_schema(client):
    from config import DEMO_FLOWS_PATH
    frame = pd.read_csv(DEMO_FLOWS_PATH).head(2)
    response = client.post(
        "/api/datasets/inspect",
        files={"file": ("demo.csv", frame.to_csv(index=False), "text/csv")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["compatible"] is True
    assert data["mapped_feature_count"] == 77


def test_dataset_inspect_identifies_unsw_as_incompatible(client):
    frame = pd.DataFrame({
        "srcip": ["10.0.0.1"], "sport": [1234], "dstip": ["10.0.0.2"],
        "dsport": [80], "sttl": [64], "dttl": [60],
    })
    response = client.post(
        "/api/datasets/inspect",
        files={"file": ("unsw.csv", frame.to_csv(index=False), "text/csv")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["dataset_type"] == "unsw_nb15"
    assert data["compatible"] is False


def test_replay_upload_maps_cicflowmeter_aliases(client):
    from config import DEMO_FLOWS_PATH
    import io
    frame = pd.read_csv(DEMO_FLOWS_PATH).head(2).drop(columns=["Label"], errors="ignore")
    frame = frame.rename(columns={
        "Destination Port": "Dst Port",
        "Total Fwd Packets": "Tot Fwd Pkts",
        "Flow Bytes/s": "Flow Byts/s",
    })
    response = client.post(
        "/api/replay/upload",
        files={"file": ("cicflowmeter_aliases.csv", io.BytesIO(frame.to_csv(index=False).encode()), "text/csv")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["row_count"] == 2
    assert data["feature_count"] == 77
    assert data["dataset_type"] == "cicids2017_or_cicflowmeter"
    assert data["adapter"]["compatible"] is True
    client.post("/api/replay/stop")
