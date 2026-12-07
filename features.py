from pathlib import Path
import json
import pandas as pd


BASE_FEATURES = [
    "discharge_pressure",
    "motor_temperature",
    "vibration",
    "duty_cycle",
    "days_since_service",
    "filter_pressure_drop",
    "cooling_airflow",
    "standby_compressor",
]


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["temperature_duty_load"] = (
        result["motor_temperature"] / 105.0
    ) * (result["duty_cycle"] / 100.0)
    result["wear_cooling_index"] = (
        (result["days_since_service"] / 180.0)
        * (1.0 - (result["cooling_airflow"] - 40.0) / 60.0)
    )
    result["pressure_vibration_index"] = (
        (result["discharge_pressure"] - 5.0) / 7.0
    ) * ((result["vibration"] - 1.0) / 11.0)
    return result


DERIVED_FEATURES = [
    "temperature_duty_load",
    "wear_cooling_index",
    "pressure_vibration_index",
]

FEATURE_STORE = BASE_FEATURES + DERIVED_FEATURES


def save_feature_store(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_features": BASE_FEATURES,
        "derived_features": DERIVED_FEATURES,
        "feature_columns": FEATURE_STORE,
        "transform": "features.add_features",
        "excluded_columns": ["record_id", "unscheduled_stop"],
    }
    (root / "feature_store.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
