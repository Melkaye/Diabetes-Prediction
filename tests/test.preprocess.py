import numpy as np
import pandas as pd
import pytest

from preprocess import (
    FEATURES, TARGET,
    build_preprocessor, clean_data, encode_target, load_data, split_xy,
)


@pytest.fixture
def raw_df():
    """Small synthetic dataset in the same shape as diabetes.csv (no impossible zeros)."""
    rng = np.random.default_rng(0)
    n = 60
    return pd.DataFrame({
        "Pregnancies": rng.integers(0, 10, n),
        "Glucose": rng.integers(70, 200, n),
        "BloodPressure": rng.integers(50, 100, n),
        "SkinThickness": rng.integers(10, 50, n),
        "Insulin": rng.integers(30, 300, n),
        "BMI": rng.uniform(18, 45, n).round(1),
        "DiabetesPedigreeFunction": rng.uniform(0.1, 1.5, n).round(3),
        "Age": rng.integers(21, 70, n),
        "Outcome": rng.integers(0, 2, n),
    })


@pytest.fixture
def features_with_gaps(raw_df):
    """Feature matrix with three missing values."""
    X = clean_data(raw_df)[FEATURES].astype(float)
    X.loc[[0, 1], "Glucose"] = np.nan
    X.loc[2, "BMI"] = np.nan
    return X


def write_csv(df, tmp_path):
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


# ---------- Missing values ----------

def test_clean_data_turns_impossible_zeros_into_nan(raw_df):
    df = raw_df.copy()
    df.loc[0, "Glucose"] = 0
    df.loc[1, "BMI"] = 0
    df.loc[2, "Insulin"] = 0
    result = clean_data(df)
    assert np.isnan(result.loc[0, "Glucose"])
    assert np.isnan(result.loc[1, "BMI"])
    assert np.isnan(result.loc[2, "Insulin"])


def test_clean_data_keeps_zeros_where_zero_is_valid(raw_df):
    df = raw_df.copy()
    df.loc[0, "Pregnancies"] = 0
    df.loc[0, TARGET] = 0
    result = clean_data(df)
    assert result.loc[0, "Pregnancies"] == 0
    assert result.loc[0, TARGET] == 0
    assert not result[["Pregnancies", TARGET]].isna().any().any()


def test_preprocessor_imputes_median_of_observed_values(features_with_gaps):
    pre = build_preprocessor().fit(features_with_gaps)
    imputer = pre.named_steps["imputer"]
    for col in ("Glucose", "BMI"):
        expected = features_with_gaps[col].median()
        assert imputer.statistics_[FEATURES.index(col)] == pytest.approx(expected)


def test_preprocessor_output_has_no_missing_values(features_with_gaps):
    out = build_preprocessor().fit_transform(features_with_gaps)
    assert out.shape == features_with_gaps.shape
    assert not np.isnan(out).any()


# ---------- Categorical (label) encoding ----------

def test_encode_target_keeps_binary_numbers():
    out = encode_target(pd.Series([0, 1, 1, 0], name="Outcome"))
    assert out.tolist() == [0, 1, 1, 0]
    assert out.name == "Outcome"


@pytest.mark.parametrize("labels, expected", [
    (["tested_negative", "tested_positive", "tested_positive"], [0, 1, 1]),
    (["No", "Yes", "yes"], [0, 1, 1]),
    ([" negative", "POSITIVE "], [0, 1]),
    ([False, True, True], [0, 1, 1]),
    ([0.0, 1.0, 1.0], [0, 1, 1]),
])
def test_encode_target_maps_text_boolean_and_float_labels(labels, expected):
    out = encode_target(pd.Series(labels))
    assert out.tolist() == expected
    assert out.dtype.kind == "i"


@pytest.mark.parametrize("bad, message", [
    (pd.Series(["yes", "maybe"]), "maybe"),
    (pd.Series([0, np.nan, 1]), "missing"),
    (pd.Series([0, 1, 2]), "0 and 1"),
    (pd.Series([0.0, 0.5]), "0 and 1"),
])
def test_encode_target_rejects_invalid_labels(bad, message):
    with pytest.raises(ValueError, match=message):
        encode_target(bad)


# ---------- Scaling ----------

def test_scaled_features_have_zero_mean_and_unit_variance(features_with_gaps):
    out = build_preprocessor().fit_transform(features_with_gaps)
    assert np.allclose(out.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(out.std(axis=0), 1, atol=1e-9)


def test_transform_uses_training_statistics_and_does_not_refit(raw_df):
    X = clean_data(raw_df)[FEATURES].astype(float)
    X_train, X_other = X.iloc[:40], X.iloc[40:] * 100    # deliberately very different data
    pre = build_preprocessor().fit(X_train)
    mean_before = pre.named_steps["scaler"].mean_.copy()
    assert np.allclose(mean_before, X_train.mean().to_numpy())
    pre.transform(X_other)
    assert np.array_equal(pre.named_steps["scaler"].mean_, mean_before)


def test_scaled_real_data_stays_in_expected_range(diabetes_df):
    X, _ = split_xy(clean_data(diabetes_df))
    out = build_preprocessor().fit_transform(X)
    assert not np.isnan(out).any()
    assert np.allclose(out.mean(axis=0), 0, atol=1e-8)
    assert np.abs(out).max() < 10      # real outliers (insulin, pedigree) reach about 6


# ---------- Inputs are not modified ----------

def test_clean_data_does_not_modify_input(raw_df):
    df = raw_df.copy()
    df.loc[0, "Glucose"] = 0
    original = df.copy()
    clean_data(df)
    pd.testing.assert_frame_equal(df, original)


def test_preprocessor_does_not_modify_input(features_with_gaps):
    original = features_with_gaps.copy()
    build_preprocessor().fit_transform(features_with_gaps)
    pd.testing.assert_frame_equal(features_with_gaps, original)


def test_encode_target_does_not_modify_input():
    s = pd.Series(["tested_positive", "tested_negative"])
    original = s.copy()
    encode_target(s)
    pd.testing.assert_series_equal(s, original)


# ---------- Loading and splitting ----------

def test_split_xy_separates_features_and_target(raw_df):
    X, y = split_xy(raw_df)
    assert list(X.columns) == FEATURES
    assert y.name == TARGET
    assert len(X) == len(y) == len(raw_df)


def test_load_data_accepts_valid_file(raw_df, tmp_path):
    df = load_data(write_csv(raw_df, tmp_path))
    assert len(df) == 60
    assert set(df[TARGET].unique()) <= {0, 1}


def test_load_data_encodes_text_target(raw_df, tmp_path):
    text = raw_df.copy()
    text[TARGET] = text[TARGET].map({0: "tested_negative", 1: "tested_positive"})
    df = load_data(write_csv(text, tmp_path))
    assert df[TARGET].tolist() == raw_df[TARGET].tolist()


def test_load_data_rejects_missing_column(raw_df, tmp_path):
    with pytest.raises(ValueError, match="BMI"):
        load_data(write_csv(raw_df.drop(columns=["BMI"]), tmp_path))


def test_load_data_rejects_empty_file(raw_df, tmp_path):
    with pytest.raises(ValueError, match="empty"):
        load_data(write_csv(raw_df.iloc[0:0], tmp_path))


def test_load_data_rejects_non_binary_target(raw_df, tmp_path):
    bad = raw_df.copy()
    bad.loc[0, TARGET] = 2
    with pytest.raises(ValueError, match="0 and 1"):
        load_data(write_csv(bad, tmp_path))


# ---------- The real dataset ----------

def test_real_dataset_has_expected_shape(diabetes_df):
    assert set(FEATURES + [TARGET]) <= set(diabetes_df.columns)
    assert len(diabetes_df) >= 700
    assert set(diabetes_df[TARGET].unique()) == {0, 1}


@pytest.mark.parametrize("column, upper", [
    ("Pregnancies", 20), ("Glucose", 300), ("BloodPressure", 150), ("SkinThickness", 100),
    ("Insulin", 900), ("BMI", 80), ("DiabetesPedigreeFunction", 3.0), ("Age", 100),
])
def test_real_dataset_values_are_within_plausible_range(diabetes_df, column, upper):
    assert diabetes_df[column].min() >= 0
    assert diabetes_df[column].max() <= upper
