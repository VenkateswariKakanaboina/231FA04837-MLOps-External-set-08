from pathlib import Path
import numpy as np
import pandas as pd


RANGES = {
    "discharge_pressure": (5.0, 12.0),
    "motor_temperature": (45.0, 105.0),
    "vibration": (1.0, 12.0),
    "duty_cycle": (20.0, 100.0),
    "days_since_service": (0.0, 180.0),
    "filter_pressure_drop": (0.1, 2.0),
    "cooling_airflow": (40.0, 100.0),
    "standby_compressor": (0.0, 1.0),
}

FEATURE_COLUMNS = list(RANGES)
TARGET_COLUMN = "unscheduled_stop"


def normalize(value: pd.Series | np.ndarray, low: float, high: float) -> np.ndarray:
    return (np.asarray(value, dtype=float) - low) / (high - low)


def map_range(normalized: np.ndarray, low: float, high: float) -> np.ndarray:
    return normalized * (high - low) + low


def generate_dataset(version: str, n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if version == "v1":
        normalized = {name: rng.uniform(0.0, 1.0, n_rows) for name in FEATURE_COLUMNS}
    elif version == "v2":
        normalized = {name: rng.uniform(0.0, 1.0, n_rows) for name in FEATURE_COLUMNS}
        normalized["motor_temperature"] = rng.uniform(0.25, 1.0, n_rows)
        normalized["duty_cycle"] = rng.uniform(0.25, 1.0, n_rows)
        normalized["days_since_service"] = rng.uniform(0.25, 1.0, n_rows)
        normalized["cooling_airflow"] = rng.uniform(0.0, 0.75, n_rows)
    else:
        raise ValueError("version must be 'v1' or 'v2'")

    normalized["standby_compressor"] = rng.binomial(1, 0.5, n_rows).astype(float)

    physical = {}
    for name in FEATURE_COLUMNS:
        low, high = RANGES[name]
        values = map_range(normalized[name], low, high)
        if name == "standby_compressor":
            values = np.where(normalized[name] >= 0.5, 1.0, 0.0)
        physical[name] = values

    recomputed = {
        name: normalize(physical[name], *RANGES[name])
        for name in FEATURE_COLUMNS
        if name != "standby_compressor"
    }
    recomputed["standby_compressor"] = physical["standby_compressor"]

    a = recomputed["discharge_pressure"]
    b = recomputed["motor_temperature"]
    c = recomputed["vibration"]
    d = recomputed["duty_cycle"]
    e = recomputed["days_since_service"]
    f = recomputed["filter_pressure_drop"]
    g = recomputed["cooling_airflow"]
    h = recomputed["standby_compressor"]

    risk_score = (
        0.11 * a + 0.16 * b + 0.16 * c + 0.12 * d + 0.10 * e
        + 0.10 * f + 0.12 * (1 - g) + 0.04 * (1 - h)
        + 0.17 * b * d
    )
    noise = rng.normal(0.0, 0.09, n_rows)
    target = (risk_score + noise >= 0.55).astype(int)

    data = {"record_id": np.arange(1, n_rows + 1, dtype=int)}
    data.update(physical)
    data[TARGET_COLUMN] = target
    frame = pd.DataFrame(data)
    frame.insert(0, "record_id", frame.pop("record_id"))
    return frame


def split_dataset(frame: pd.DataFrame, seed: int = 21) -> dict[str, pd.DataFrame]:
    from sklearn.model_selection import train_test_split

    train, remainder = train_test_split(
        frame, train_size=0.60, random_state=seed, shuffle=True
    )
    validation, test = train_test_split(
        remainder, test_size=0.50, random_state=seed, shuffle=True
    )
    return {"train": train, "validation": validation, "test": test}


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    split_dir = data_dir / "splits"
    data_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "v1": generate_dataset("v1", 800, 42),
        "v2": generate_dataset("v2", 400, 43),
    }
    for version, frame in datasets.items():
        frame.to_csv(data_dir / f"{version}_raw.csv", index=False)
        splits = split_dataset(frame)
        for split_name, split_frame in splits.items():
            split_frame.to_csv(
                split_dir / f"{version}_{split_name}.csv", index=False
            )


if __name__ == "__main__":
    main()
