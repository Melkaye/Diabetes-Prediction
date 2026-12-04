import copy

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from evaluate import check_thresholds, compute_metrics
from preprocess import FEATURES
from train import build_model, run_training

# Deliberately below what logistic regression typically achieves on this data
MIN_ACCURACY, MIN_RECALL, MIN_ROC_AUC = 0.68, 0.50, 0.75


def test_predictions_have_expected_type_and_shape(trained):
    preds = trained.model.predict(trained.X_test)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (len(trained.X_test),)
    assert preds.dtype.kind in "iu"
    assert set(np.unique(preds)) <= {0, 1}


def test_predicted_probabilities_are_valid(trained):
    proba = trained.model.predict_proba(trained.X_test)
    assert proba.shape == (len(trained.X_test), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_model_meets_minimum_performance_on_held_out_sample(trained):
    metrics = compute_metrics(trained.model, trained.X_test, trained.y_test)
    assert metrics["roc_auc"] >= MIN_ROC_AUC
    assert metrics["accuracy"] >= MIN_ACCURACY
    assert metrics["recall"] >= MIN_RECALL


def test_known_high_risk_profile_scores_above_low_risk_profile(trained):
    high = dict(zip(FEATURES, [6, 180, 80, 35, 200, 40.0, 1.0, 55]))
    low = dict(zip(FEATURES, [1, 85, 66, 20, 80, 22.0, 0.2, 24]))
    proba = trained.model.predict_proba(pd.DataFrame([high, low], columns=FEATURES))[:, 1]
    assert proba[0] > proba[1]


def test_model_predicts_when_values_are_missing(trained):
    X = trained.X_test.head(5).copy()
    X.iloc[0, X.columns.get_loc("Insulin")] = np.nan
    X.iloc[1, X.columns.get_loc("Glucose")] = np.nan
    proba = trained.model.predict_proba(X)
    assert proba.shape == (5, 2)
    assert not np.isnan(proba).any()


def test_training_is_reproducible(config, trained):
    again, _ = build_model(config, "logistic_regression")
    again.fit(trained.X_train, trained.y_train)
    assert np.allclose(again.predict_proba(trained.X_test),
                       trained.model.predict_proba(trained.X_test))


def test_model_is_a_preprocessing_plus_classifier_pipeline(trained):
    assert isinstance(trained.model, Pipeline)
    assert [name for name, _ in trained.model.steps] == ["preprocess", "clf"]


def test_build_model_rejects_unknown_model_type(config):
    with pytest.raises(ValueError, match="Unknown"):
        build_model(config, "svm")


def test_threshold_check_passes_when_metrics_meet_minimums():
    metrics = {"accuracy": 0.8, "recall": 0.7, "roc_auc": 0.85}
    assert check_thresholds(metrics, {"accuracy": 0.7, "roc_auc": 0.8}) == []


def test_threshold_check_reports_low_and_missing_metrics():
    failures = check_thresholds({"accuracy": 0.6}, {"accuracy": 0.7, "roc_auc": 0.8})
    assert len(failures) == 2
    assert any("accuracy" in f for f in failures)
    assert any("not computed" in f for f in failures)


def test_run_training_logs_run_and_saves_model(config, data_path, trained, tmp_path, monkeypatch):
    """End to end: train, log to a temporary MLflow store, save the model file."""
    cfg = copy.deepcopy(config)
    cfg["data"]["path"] = str(data_path)
    cfg["mlflow"]["tracking_uri"] = f"sqlite:///{tmp_path}/mlflow.db"
    cfg["mlflow"]["experiment"] = "pytest-experiment"
    cfg["model"]["output_path"] = str(tmp_path / "model.joblib")
    monkeypatch.chdir(tmp_path)    # keeps MLflow's default artifact folder out of the repo

    run_id, metrics = run_training(cfg, "logistic_regression")

    assert run_id
    assert set(metrics) >= {"accuracy", "precision", "recall", "f1_score", "roc_auc"}
    saved = joblib.load(cfg["model"]["output_path"])
    assert saved.predict(trained.X_test.head(3)).shape == (3,)

def test_hyperparameters_come_from_the_config_file(config):
    cfg = copy.deepcopy(config)
    cfg["model"]["random_forest"]["n_estimators"] = 7
    model, _ = build_model(cfg, "random_forest")
    assert model.named_steps["clf"].n_estimators == 7
