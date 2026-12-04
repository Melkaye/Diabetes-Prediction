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

TARGET_LABELS = {
    "0": 0, "1": 1, "false": 0, "true": 1, "no": 0, "yes": 1,
    "negative": 0, "positive": 1,
    "tested_negative": 0, "tested_positive": 1,
    "non-diabetic": 0, "diabetic": 1,
}


def encode_target(series):
    """Encode a label column as 0/1 integers. Accepts 0/1, booleans and common text
    labels such as 'tested_positive'. Returns a new Series; the input is not modified."""
    if series.isna().any():
        raise ValueError("Target contains missing values")

    if pd.api.types.is_bool_dtype(series):
        encoded = series.astype(int)
    elif pd.api.types.is_numeric_dtype(series):
        encoded = series.astype(int) if (series % 1 == 0).all() else series
    else:
        mapped = series.astype(str).str.strip().str.lower().map(TARGET_LABELS)
        if mapped.isna().any():
            unknown = sorted(series[mapped.isna()].astype(str).unique())
            raise ValueError(f"Unrecognized target labels: {unknown}")
        encoded = mapped.astype(int)

    if not set(encoded.unique()) <= {0, 1}:
        raise ValueError("Target must contain only 0 and 1")
    return encoded.rename(series.name)


def load_data(path, target=TARGET):
    """Load the CSV, check the columns, and return it with a 0/1 target."""
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty")
    df[target] = encode_target(df[target])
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
