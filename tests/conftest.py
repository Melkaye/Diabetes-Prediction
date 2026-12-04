from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
REAL_DATA = ROOT / "data" / "diabetes.csv"      # tracked by DVC, not by Git


def make_synthetic_diabetes(n=768, seed=0):
    """Synthetic data in the same format as diabetes.csv. Used only when the real
    (DVC-tracked) file is absent, so the tests run on a fresh clone."""
    rng = np.random.default_rng(seed)
    glucose = np.clip(rng.normal(120, 30, n), 56, 199).round()
    bmi = np.clip(rng.normal(32, 7, n), 18, 60).round(1)
    age = np.clip(21 + rng.gamma(2.0, 6.5, n), 21, 81).round()
    pedigree = np.clip(rng.lognormal(-0.9, 0.6, n), 0.08, 2.4).round(3)
    logit = -10.3 + 0.06 * glucose + 0.06 * bmi + 0.02 * age + 0.3 * pedigree
    outcome = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    insulin = np.clip(rng.lognormal(4.6, 0.7, n), 15, 846).round()
    skin = np.clip(rng.normal(29, 10, n), 7, 99).round()
    insulin[rng.random(n) < 0.3] = 0            # zeros mean "not measured", as in the real file
    skin[rng.random(n) < 0.2] = 0
    return pd.DataFrame({
        "Pregnancies": np.clip(rng.poisson(3.8, n), 0, 17),
        "Glucose": glucose,
        "BloodPressure": np.clip(rng.normal(69, 12, n), 30, 122).round(),
        "SkinThickness": skin,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": pedigree,
        "Age": age,
        "Outcome": outcome,
    })


@pytest.fixture(scope="session")
def config():
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    cfg["model"]["type"] = "logistic_regression"   # fast and deterministic for tests
    return cfg


@pytest.fixture(scope="session")
def data_path(tmp_path_factory):
    if REAL_DATA.exists():
        return REAL_DATA
    path = tmp_path_factory.mktemp("data") / "diabetes_synthetic.csv"
    make_synthetic_diabetes().to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def diabetes_df(data_path):
    from preprocess import load_data
    return load_data(data_path)


@pytest.fixture(scope="session")
def trained(config, diabetes_df):
    """One trained model and its train/test split, shared by the model and interface tests."""
    from sklearn.model_selection import train_test_split
    from preprocess import clean_data, split_xy
    from train import build_model

    d = config["data"]
    X, y = split_xy(clean_data(diabetes_df), d["target"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=d["test_size"], random_state=d["random_state"], stratify=y
    )
    model, _ = build_model(config, "logistic_regression")
    model.fit(X_train, y_train)
    return SimpleNamespace(
        model=model, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test
    )
