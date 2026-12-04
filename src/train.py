import argparse
import hashlib
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml
from mlflow.models import infer_signature
from skops.io import dumps, get_untrusted_types
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from evaluate import check_thresholds, compute_metrics
from preprocess import ZERO_AS_MISSING, build_preprocessor, clean_data, load_data, split_xy

CONFIG_PATH = "configs/config.yaml"


def load_config(path=CONFIG_PATH):
    return yaml.safe_load(Path(path).read_text())


def data_fingerprint(path):
    """Short content hash of the raw data file, used to track data versioning in MLflow."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:12]


def build_model(cfg, model_type=None):
    m = cfg["model"]
    model_type = model_type or m["type"]
    params = dict(m.get(model_type, {}))
    seed = m["random_state"]
    if model_type == "logistic_regression":
        clf = LogisticRegression(random_state=seed, **params)
    elif model_type == "random_forest":
        clf = RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    elif model_type == "gradient_boosting":
        clf = GradientBoostingClassifier(random_state=seed, **params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    return Pipeline([("preprocess", build_preprocessor()), ("clf", clf)]), model_type


def run_training(cfg, model_type=None):
    d = cfg["data"]
    raw_path = d["path"]
    df = clean_data(load_data(raw_path, d["target"]))
    X, y = split_xy(df, d["target"])
    X = X.astype("float64")      # lets the logged model schema accept missing values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=d["test_size"], random_state=d["random_state"], stratify=y
    )

    model, model_type = build_model(cfg, model_type)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=d["random_state"])
    cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")

    model.fit(X_train, y_train)
    metrics = compute_metrics(model, X_test, y_test)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run() as run:
        mlflow.log_params({
            "model_type": model_type,
            **{f"clf_{k}": v for k, v in cfg["model"].get(model_type, {}).items()},
            "test_size": d["test_size"],
            "split_random_state": d["random_state"],
            "model_random_state": cfg["model"]["random_state"],
            "cv_folds": cv.get_n_splits(),
            "imputer_strategy": "median",
            "n_rows": len(df),
            "n_features": X.shape[1],
        })
        mlflow.set_tags({
            "data_path": raw_path,
            "data_version": d.get("version", "unspecified"),
            "data_description": d.get("description", ""),
            "data_sha256": data_fingerprint(raw_path),
            "zero_as_missing_cols": ",".join(ZERO_AS_MISSING),
        })

        mlflow.log_metric("cv_roc_auc_mean", round(float(cv_auc.mean()), 4))
        mlflow.log_metric("cv_roc_auc_std", round(float(cv_auc.std()), 4))
        for name, value in metrics.items():
            mlflow.log_metric(name, round(value, 4))

        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="skops",
            skops_trusted_types=get_untrusted_types(data=dumps(model)),
        )
        
        run_id = run.info.run_id

    out = Path(cfg["model"]["output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)

    print(f"Model: {model_type}   CV ROC-AUC: {cv_auc.mean():.3f} +/- {cv_auc.std():.3f}")
    for name, value in metrics.items():
        print(f"  test {name:<10} {value:.4f}")
    print(f"MLflow run: {run_id}\nSaved model to {out}")
    return run_id, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", default=None,
                        help="Override model.type from the config")
    args = parser.parse_args()

    cfg = load_config()
    _, metrics = run_training(cfg, args.model_type)

    failures = check_thresholds(metrics, cfg.get("thresholds", {}))
    if failures:
        print("\nPERFORMANCE CHECK FAILED:")
        for message in failures:
            print(f"  - {message}")
        sys.exit(1)
    print("\nPerformance check passed.")
