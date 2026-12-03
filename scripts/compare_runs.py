"""Compare all MLflow runs in the experiment and surface the best one.

Run after the sweep:
    python scripts/compare_runs.py                          # F2 score (recall-weighted), default
    python scripts/compare_runs.py --method f1              # equal balance of precision and recall
    python scripts/compare_runs.py --method fbeta --beta 3  # weight recall even more
    python scripts/compare_runs.py --method constraint --min-recall 0.75
    python scripts/compare_runs.py --method roc_auc         # the original criterion
"""
import argparse
import sys
from pathlib import Path

import mlflow
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train import load_config

TIE_BREAK = "metrics.roc_auc"


def parse_args():
    p = argparse.ArgumentParser(description="Rank MLflow runs and select the best model")
    p.add_argument("--method", default="fbeta",
                   choices=["fbeta", "f1", "constraint", "roc_auc"],
                   help="How to rank runs (default: fbeta)")
    p.add_argument("--beta", type=float, default=2.0,
                   help="Recall weight for fbeta; 2 means recall counts twice as much as precision")
    p.add_argument("--min-recall", type=float, default=0.70,
                   help="Recall floor for the constraint method")
    return p.parse_args()


def add_score(runs, method, beta, min_recall):
    """Add a 'score' column (higher is better) combining precision and recall."""
    p = runs["metrics.precision"]
    r = runs["metrics.recall"]

    if method == "roc_auc":
        runs["score"] = runs["metrics.roc_auc"]
    elif method in ("fbeta", "f1"):
        b2 = (1.0 if method == "f1" else beta) ** 2
        denom = b2 * p + r
        runs["score"] = ((1 + b2) * p * r / denom).where(denom > 0, 0.0)
    elif method == "constraint":
        # Runs below the recall floor rank last; among the rest, rank by precision
        runs["score"] = p.where(r >= min_recall, -1.0)
    return runs


def describe(method, beta, min_recall):
    if method == "fbeta":
        return f"F{beta:g} score (recall weighted {beta:g}x precision)"
    if method == "f1":
        return "F1 score (equal weight on precision and recall)"
    if method == "constraint":
        return f"highest precision with recall >= {min_recall}"
    return "ROC-AUC"


def fmt(value):
    return f"{value:.4f}" if pd.notna(value) else "n/a"


def main():
    args = parse_args()
    cfg = load_config()
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    experiment = mlflow.get_experiment_by_name(cfg["mlflow"]["experiment"])
    if experiment is None:
        raise SystemExit(f"No experiment named '{cfg['mlflow']['experiment']}' found.")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
    )
    if runs.empty:
        raise SystemExit("No finished runs found. Run the training sweep first.")

    needed = ["metrics.precision", "metrics.recall", "metrics.roc_auc"]
    missing = [c for c in needed if c not in runs.columns]
    if missing:
        raise SystemExit(f"Runs do not log these metrics: {missing}")
    runs = runs.dropna(subset=needed)
    if runs.empty:
        raise SystemExit("No finished runs logged precision, recall and roc_auc.")

    runs = add_score(runs, args.method, args.beta, args.min_recall)
    runs = runs.sort_values(["score", TIE_BREAK], ascending=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)

    cols = [
        "run_id", "params.model_type", "tags.data_description", "score",
        "metrics.recall", "metrics.precision", "metrics.f1_score",
        "metrics.roc_auc", "metrics.cv_roc_auc_mean",
    ]
    present = [c for c in cols if c in runs.columns]
    table = runs[present].copy()
    table["run_id"] = table["run_id"].str[:8]
    print(f"Ranking by: {describe(args.method, args.beta, args.min_recall)}")
    print(table.round(4).to_string(index=False))

    best = runs.iloc[0]
    if args.method == "constraint" and best["score"] < 0:
        raise SystemExit(f"\nNo run reaches the minimum recall of {args.min_recall}.")

    print(f"\nBest run: {best['run_id']}")
    print(f"  criterion  : {describe(args.method, args.beta, args.min_recall)}")
    print(f"  model_type : {best.get('params.model_type')}")
    print(f"  description: {best.get('tags.data_description')}")
    print(f"  recall     : {fmt(best['metrics.recall'])}")
    print(f"  precision  : {fmt(best['metrics.precision'])}")
    print(f"  f1_score   : {fmt(best.get('metrics.f1_score'))}")
    print(f"  roc_auc    : {fmt(best['metrics.roc_auc'])}")
    if args.method != "roc_auc":
        print(f"  score      : {fmt(best['score'])}")

    model_uri = f"runs:/{best['run_id']}/model"
    print(f"\nLoad this model with:\n  mlflow.sklearn.load_model('{model_uri}')")


if __name__ == "__main__":
    main()
