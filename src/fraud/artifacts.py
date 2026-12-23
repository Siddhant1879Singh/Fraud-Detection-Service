"""Model and preprocessing artifact persistence and compatibility-checked loading."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import xgboost as xgb

from fraud.features import SCHEMA_VERSION, IEEEPreprocessor


@dataclass
class ModelBundle:
    """Loaded model, fitted preprocessor, and metadata with compatibility guarantees."""

    model: Any
    model_type: str
    preprocessor: IEEEPreprocessor
    metadata: dict[str, Any]


def save_artifacts(
    out_dir: str | Path,
    *,
    model: Any,
    model_type: str,
    preprocessor: IEEEPreprocessor,
    metadata: dict[str, Any],
) -> Path:
    """Save trained model, fitted preprocessor, and metadata to `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if model_type == "xgboost":
        model.save_model(out / "model.json")
    else:
        joblib.dump(model, out / "model.joblib")

    joblib.dump(preprocessor, out / "preprocessor.joblib")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def load_artifacts(artifact_dir: str | Path) -> ModelBundle:
    """Load model, preprocessor, and metadata with strict compatibility checks."""
    art_dir = Path(artifact_dir)
    meta_path = art_dir / "metadata.json"
    prep_path = art_dir / "preprocessor.joblib"

    if not meta_path.exists():
        raise FileNotFoundError(f"Missing model metadata: {meta_path}")
    if not prep_path.exists():
        raise FileNotFoundError(f"Missing fitted preprocessor: {prep_path}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    preprocessor: IEEEPreprocessor = joblib.load(prep_path)

    schema_ver = metadata.get("schema_version")
    if schema_ver != SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible schema_version: artifact has {schema_ver!r}, expected {SCHEMA_VERSION!r}. "
            "Retrain the model."
        )

    if getattr(preprocessor, "schema_version", None) != SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible preprocessor schema_version: {getattr(preprocessor, 'schema_version', None)!r} "
            f"vs {SCHEMA_VERSION!r}."
        )

    expected_features = metadata.get("features")
    if expected_features != preprocessor.feature_names_:
        raise ValueError(
            "Feature list mismatch between metadata.json and preprocessor.joblib. Retrain the model."
        )

    model_type = metadata.get("selected_model_type", "xgboost")
    if model_type == "xgboost":
        model_path = art_dir / "model.json"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing XGBoost model file: {model_path}")
        model = xgb.XGBClassifier()
        model.load_model(model_path)
        n_feat = getattr(model, "n_features_in_", None)
        if n_feat is not None and int(n_feat) != len(preprocessor.feature_names_):
            raise ValueError(
                f"XGBoost expects {n_feat} features, but preprocessor outputs {len(preprocessor.feature_names_)}."
            )
    else:
        model_path = art_dir / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model file: {model_path}")
        model = joblib.load(model_path)

    return ModelBundle(
        model=model,
        model_type=model_type,
        preprocessor=preprocessor,
        metadata=metadata,
    )
