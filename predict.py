import argparse
from pathlib import Path
import joblib
import pandas as pd

from features import add_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    artifact = joblib.load(root / "models" / "final_pipeline.joblib")
    frame = pd.read_csv(args.input)
    if "record_id" not in frame.columns:
        raise ValueError("input CSV must contain record_id")

    predictions = artifact["pipeline"].predict(
        add_features(frame)[artifact["feature_columns"]]
    )
    output = pd.DataFrame({
        "record_id": frame["record_id"],
        "prediction": predictions.astype(int),
    })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
