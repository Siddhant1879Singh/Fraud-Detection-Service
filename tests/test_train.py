"""Training pipeline and artifact compatibility tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from fraud.artifacts import load_artifacts
from fraud.train import train_pipeline


def test_train_pipeline_creates_valid_artifacts(ieee_csv_pair: tuple[Path, Path], tmp_path: Path) -> None:
    tx_path, id_path = ieee_csv_pair
    art_dir = tmp_path / "artifacts"

    meta = train_pipeline(
        train_transaction=tx_path,
        train_identity=id_path,
        out_dir=art_dir,
        review_rate=0.05,
        n_estimators=15,
        max_depth=3,
        early_stopping_rounds=5,
        log_mlflow=False,
    )

    assert (art_dir / "metadata.json").exists()
    assert (art_dir / "preprocessor.joblib").exists()
    assert meta["selected_model_type"] in {"xgboost", "logreg"}
    assert meta["rows"]["train"] + meta["rows"]["val"] + meta["rows"]["test"] == 120

    for split in ("validation_metrics", "holdout_metrics"):
        for mname in ("logreg_baseline", "xgb_classifier"):
            m = meta[split][mname]
            for key in ("roc_auc", "pr_auc", "precision", "recall", "f1", "fpr", "fnr", "confusion_matrix"):
                assert key in m

    bundle = load_artifacts(art_dir)
    assert bundle.metadata["model_version"] == meta["model_version"]
    assert bundle.preprocessor.feature_names_ == meta["features"]


def test_load_artifacts_rejects_incompatible_schema(ieee_csv_pair: tuple[Path, Path], tmp_path: Path) -> None:
    tx_path, id_path = ieee_csv_pair
    art_dir = tmp_path / "artifacts"
    train_pipeline(
        train_transaction=tx_path,
        train_identity=id_path,
        out_dir=art_dir,
        n_estimators=10,
        log_mlflow=False,
    )

    meta_path = art_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["schema_version"] = "old-ulb-v0"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="Incompatible schema_version"):
        load_artifacts(art_dir)
