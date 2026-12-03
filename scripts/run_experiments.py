"""Run a small model-family/hyperparameter sweep and log each run to MLflow.

Each entry is a meaningfully different configuration: a different model
family, or a materially different capacity/regularization setting within
the same family. Run with:  python scripts/run_experiments.py
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train import load_config, run_training

EXPERIMENTS = [
    {
        "model_type": "logistic_regression",
        "params": {"C": 1.0, "max_iter": 1000},
        "description": "Logistic regression, default regularization",
    },
    {
        "model_type": "logistic_regression",
        "params": {"C": 0.05, "max_iter": 1000},
        "description": "Logistic regression, strong L2 regularization (C=0.05)",
    },
    {
        "model_type": "random_forest",
        "params": {"n_estimators": 100, "max_depth": 4},
        "description": "Random forest, shallow trees (max_depth=4)",
    },
    {
        "model_type": "random_forest",
        "params": {"n_estimators": 400, "max_depth": None},
        "description": "Random forest, deep/unbounded trees, more estimators",
    },
    {
        "model_type": "gradient_boosting",
        "params": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3},
        "description": "Gradient boosting, conservative learning rate",
    },
    {
        "model_type": "gradient_boosting",
        "params": {"n_estimators": 300, "learning_rate": 0.2, "max_depth": 2},
        "description": "Gradient boosting, aggressive learning rate, shallower trees",
    },
]


def make_cfg(base_cfg, model_type, params, description):
    cfg = copy.deepcopy(base_cfg)
    cfg["model"]["type"] = model_type
    cfg["model"][model_type] = params
    cfg["data"]["description"] = description
    return cfg


def main():
    base_cfg = load_config()
    results = []
    for exp in EXPERIMENTS:
        cfg = make_cfg(base_cfg, exp["model_type"], exp["params"], exp["description"])
        print(f"\n=== Running: {exp['description']} ===")
        run_id, metrics = run_training(cfg, exp["model_type"])
        results.append((run_id, exp["description"], metrics))

    print("\nSummary:")
    for run_id, desc, metrics in results:
        print(f"  {run_id}  roc_auc={metrics['roc_auc']:.4f}  {desc}")


if __name__ == "__main__":
    main()

