"""FastAPI endpoint tests for IEEE-CIS Fraud Detection Service."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from fraud import api
from fraud.train import train_pipeline


def _setup_app(tmp_path: Path, tx_path: Path, id_path: Path, api_key: str = "secret-key") -> TestClient:
    art_dir = tmp_path / "artifacts"
    train_pipeline(
        train_transaction=tx_path,
        train_identity=id_path,
        out_dir=art_dir,
        n_estimators=12,
        max_depth=3,
        log_mlflow=False,
    )
    api.ARTIFACT_DIR = art_dir
    api.API_KEY = api_key
    return TestClient(api.app)


def test_api_scoring_auth_shap_and_db(
    ieee_csv_pair: tuple[Path, Path], tmp_path: Path, monkeypatch
) -> None:
    tx_path, id_path = ieee_csv_pair
    db_url = f"sqlite:///{tmp_path / 'test_fraud.db'}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    with _setup_app(tmp_path, tx_path, id_path, api_key="test-secret") as client:
        # Health
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True
        assert h.json()["db_ok"] is True

        # Auth required on /score
        payload = {
            "TransactionID": 999001,
            "TransactionDT": 900000,
            "TransactionAmt": 245.5,
            "ProductCD": "W",
            "card1": 1001,
            "card4": "visa",
            "card6": "credit",
            "P_emaildomain": "unseen-domain.org",
            "DeviceType": "mobile",
            "V1": 0.5,
        }
        assert client.post("/score", json=payload).status_code == 401
        assert client.get("/model-info").status_code == 401

        # Valid authenticated score
        r = client.post("/score", json=payload, headers={"X-API-Key": "test-secret"})
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["risk_score"] <= 1.0
        assert isinstance(body["flagged"], bool)
        assert body["risk_level"] in {"low", "medium", "high"}
        assert "latency_ms" in body
        assert isinstance(body["top_factors"], list)
        if body["top_factors"]:
            f0 = body["top_factors"][0]
            assert {"feature", "raw_feature", "value", "shap_value"}.issubset(f0.keys())

        # DB persistence check
        rec = client.get("/transactions/recent", headers={"X-API-Key": "test-secret"})
        assert rec.status_code == 200
        assert len(rec.json()) == 1
        assert rec.json()[0]["transaction_id"] == "999001"

        # Demo endpoint is stateless (does not write to DB)
        d = client.post("/demo/score", json=payload)
        assert d.status_code == 200
        rec_after = client.get("/transactions/recent", headers={"X-API-Key": "test-secret"})
        assert len(rec_after.json()) == 1

        # Invalid payload rejected
        bad = client.post(
            "/score",
            json={"TransactionDT": 100, "TransactionAmt": -5.0},
            headers={"X-API-Key": "test-secret"},
        )
        assert bad.status_code == 422


def test_api_handles_missing_artifacts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'empty.db'}")
    api.ARTIFACT_DIR = tmp_path / "missing_artifacts"
    api.API_KEY = ""
    with TestClient(api.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is False
        r = client.post("/score", json={"TransactionDT": 100, "TransactionAmt": 10.0})
        assert r.status_code == 503
