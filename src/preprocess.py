import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
TARGET = "Outcome"
# A value of 0 is physiologically impossible for these columns: it means "not measured"
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_data(path, target=TARGET):
    """Load the CSV and check it has the expected columns and a binary target."""
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty")
    if not set(df[target].dropna().unique()) <= {0, 1}:
        raise ValueError(f"Target '{target}' must contain only 0 and 1")
    return df


def clean_data(df, zero_as_missing=ZERO_AS_MISSING):
    """Return a copy with impossible zeros replaced by NaN (imputed later, inside the pipeline)."""
    out = df.copy()
    for col in zero_as_missing:
        if col in out.columns:
            out[col] = out[col].replace(0, np.nan)
    return out


def split_xy(df, target=TARGET):
    return df[FEATURES], df[target]


def build_preprocessor():
    """Median imputation + scaling. Fit only on training data, as part of the model pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
