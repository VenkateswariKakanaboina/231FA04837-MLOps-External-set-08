from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from features import BASE_FEATURES, DERIVED_FEATURES, add_features, save_feature_store


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def evaluate(y_true, y_pred) -> dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def load_split(version: str, split: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "splits" / f"{version}_{split}.csv")


def make_pipeline(feature_columns: list[str], estimator) -> Pipeline:
    preprocessing = ColumnTransformer(
        [("scaled_numeric", StandardScaler(), feature_columns)],
        remainder="drop",
    )
    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", estimator),
    ])


def train() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    save_feature_store(MODEL_DIR)

    train_frames = [load_split("v1", "train"), load_split("v2", "train")]
    val_frames = [load_split("v1", "validation"), load_split("v2", "validation")]
    train_df = add_features(pd.concat(train_frames, ignore_index=True))
    val_df = add_features(pd.concat(val_frames, ignore_index=True))

    candidates = {
        "logistic_baseline": (
            make_pipeline(
                BASE_FEATURES,
                LogisticRegression(max_iter=2000, random_state=21),
            ),
            BASE_FEATURES,
        ),
        "logistic_derived": (
            make_pipeline(
                BASE_FEATURES + DERIVED_FEATURES,
                LogisticRegression(max_iter=2000, random_state=21),
            ),
            BASE_FEATURES + DERIVED_FEATURES,
        ),
        "random_forest": (
            make_pipeline(
                BASE_FEATURES + DERIVED_FEATURES,
                RandomForestClassifier(
                    n_estimators=300, max_depth=10, min_samples_leaf=2,
                    random_state=21, n_jobs=-1,
                ),
            ),
            BASE_FEATURES + DERIVED_FEATURES,
        ),
        "gradient_boosting": (
            make_pipeline(
                BASE_FEATURES + DERIVED_FEATURES,
                GradientBoostingClassifier(
                    n_estimators=200, learning_rate=0.05, max_depth=3,
                    random_state=21,
                ),
            ),
            BASE_FEATURES + DERIVED_FEATURES,
        ),
    }

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("industrial_compressor_set08")
    validation_results = {}

    with mlflow.start_run(run_name="model-selection") as parent:
        mlflow.log_param("split_seed", 21)
        mlflow.log_param("v1_train_size", len(load_split("v1", "train")))
        mlflow.log_param("v2_train_size", len(load_split("v2", "train")))

        for name, (pipeline, features) in candidates.items():
            with mlflow.start_run(run_name=name, nested=True):
                pipeline.fit(train_df[features], train_df["unscheduled_stop"])
                predictions = pipeline.predict(val_df[features])
                metrics = evaluate(val_df["unscheduled_stop"], predictions)
                mlflow.log_params(pipeline.get_params(deep=False))
                mlflow.log_metrics({
                    key: value
                    for key, value in metrics.items()
                    if key != "confusion_matrix"
                })
                mlflow.sklearn.log_model(
                    pipeline,
                    artifact_path="model",
                    skops_trusted_types=["sklearn.tree._tree.Tree"],
                )
                validation_results[name] = metrics

        best_name = max(validation_results, key=lambda n: validation_results[n]["macro_f1"])
        best_pipeline = candidates[best_name][0]
        best_features = candidates[best_name][1]
        mlflow.log_param("selected_model", best_name)
        mlflow.log_metric("selected_validation_macro_f1", validation_results[best_name]["macro_f1"])

    model_path = MODEL_DIR / "final_pipeline.joblib"
    joblib.dump(
        {
            "pipeline": best_pipeline,
            "feature_columns": best_features,
            "model_name": best_name,
        },
        model_path,
    )

    baseline = candidates["logistic_baseline"][0]
    test_results = {}
    for version in ("v1", "v2"):
        test_df = add_features(load_split(version, "test"))
        test_results[version] = {
            "baseline": evaluate(
                test_df["unscheduled_stop"],
                baseline.predict(test_df[BASE_FEATURES]),
            ),
            "final": evaluate(
                test_df["unscheduled_stop"],
                best_pipeline.predict(test_df[best_features]),
            ),
        }

    pooled_test = pd.concat(
        [add_features(load_split("v1", "test")), add_features(load_split("v2", "test"))],
        ignore_index=True,
    )
    test_results["pooled"] = {
        "baseline": evaluate(
            pooled_test["unscheduled_stop"],
            baseline.predict(pooled_test[BASE_FEATURES]),
        ),
        "final": evaluate(
            pooled_test["unscheduled_stop"],
            best_pipeline.predict(pooled_test[best_features]),
        ),
    }

    (REPORT_DIR / "validation_metrics.json").write_text(
        json.dumps(validation_results, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "test_metrics.json").write_text(
        json.dumps(test_results, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "selected_model": best_name,
        "validation_metrics": validation_results,
        "test_metrics": test_results,
    }, indent=2))


if __name__ == "__main__":
    train()
