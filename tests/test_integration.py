"""End-to-end integration test: train -> load artifacts -> serve -> score -> persist."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from fraud import api
from fraud.train import train_pipeline


def test_end_to_end_train_and_serve(ieee_csv_pair: tuple[Path, Path], tmp_path: Path, monkeypatch) -> None:
    tx_path, id_path = ieee_csv_pair
    art_dir = tmp_path / "artifacts"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'e2e.db'}")

    meta = train_pipeline(
        train_transaction=tx_path,
        train_identity=id_path,
        out_dir=art_dir,
        n_estimators=15,
        max_depth=3,
        log_mlflow=False,
    )

    api.ARTIFACT_DIR = art_dir
    api.API_KEY = ""

    with TestClient(api.app) as client:
        info = client.get("/model-info").json()
        assert info["model_version"] == meta["model_version"]

        # Score 2 sequential transactions for the same card1 to exercise online velocity
        r1 = client.post(
            "/score",
            json={"TransactionID": "e2e-1", "TransactionDT": 1000000, "TransactionAmt": 40.0, "card1": 1001},
        )
        r2 = client.post(
            "/score",
            json={"TransactionID": "e2e-2", "TransactionDT": 1000030, "TransactionAmt": 450.0, "card1": 1001},
        )
        assert r1.status_code == 200
        assert r2.status_code == 200
        recent = client.get("/transactions/recent").json()
        assert [row["transaction_id"] for row in recent] == ["e2e-2", "e2e-1"]
