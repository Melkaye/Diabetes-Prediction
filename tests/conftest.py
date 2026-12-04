from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent

# The real dataset first; the committed copy is the fallback for machines without DVC data
DATA_CANDIDATES = [
    ROOT / "data" / "diabetes.csv",
    ROOT / "tests" / "fixtures" / "diabetes_sample.csv",
]


@pytest.fixture(scope="session")
def config():
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    cfg["model"]["type"] = "logistic_regression"   # fast and deterministic for tests
    return cfg


@pytest.fixture(scope="session")
def data_path():
    for path in DATA_CANDIDATES:
        if path.exists():
            return path
    pytest.fail(
        "Diabetes dataset not found. Expected one of: "
        + ", ".join(str(p) for p in DATA_CANDIDATES)
    )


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
