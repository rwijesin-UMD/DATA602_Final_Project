"""Prepare raw survey data for training

We split the rows first, then learn the fill values and scaling from training
rows only. The label describes a reported heart attack or angina history.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


AGE_ORDER = [
    f"Age {low} to {high}"
    for low, high in [
        (18, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 49),
        (50, 54), (55, 59), (60, 64), (65, 69), (70, 74), (75, 79),
    ]
] + ["Age 80 or older"]

CORE_FEATURES = [
    "AgeCategory", "Sex", "BMI", "Smoking", "PhysicalActivities", "SleepHours",
]

HEALTH_FEATURES = [
    "HadStroke", "HadAsthma", "HadSkinCancer", "HadCOPD",
    "HadDepressiveDisorder", "HadKidneyDisease", "HadArthritis", "HadDiabetes",
    "DeafOrHardOfHearing", "BlindOrVisionDifficulty", "DifficultyConcentrating",
    "ChestScan", "AlcoholDrinkers", "FluVaxLast12", "HighRiskLastYear",
    "CovidPos", "ECigarette",
]

EXTENDED_FEATURES = CORE_FEATURES + HEALTH_FEATURES
NUMERIC_FEATURES = ["BMI", "SleepHours"]
TARGET_COMPONENTS = {"HadHeartAttack", "HadAngina", "HeartDisease"}

_BASE_RAW_COLUMNS = [
    "AgeCategory", "Sex", "BMI", "SmokerStatus", "PhysicalActivities",
    "SleepHours", "HeightInMeters", "WeightInKilograms",
]
_EXTENDED_RAW_COLUMNS = [
    c for c in HEALTH_FEATURES if c != "ECigarette"
] + ["ECigaretteUsage"]
RAW_INPUT_COLUMNS = _BASE_RAW_COLUMNS + _EXTENDED_RAW_COLUMNS

_SMOKING_MAP = {
    "Never smoked": "Never",
    "Former smoker": "Former",
    "Current smoker - now smokes every day": "Current",
    "Current smoker - now smokes some days": "Current",
}
_ECIGARETTE_MAP = {
    "Never used e-cigarettes in my entire life": "Never",
    "Not at all (right now)": "Former",
    "Use them some days": "Current",
    "Use them every day": "Current",
}
_DIABETES_MAP = {
    "No": "No",
    "Yes": "Yes",
    "No, pre-diabetes or borderline diabetes": "Pre-diabetes",
    "Yes, but only during pregnancy (female)": "Diabetic at Pregnancy",
}


def _feature_list(feature_set: str) -> list[str]:
    if feature_set == "core":
        return list(CORE_FEATURES)
    if feature_set == "extended":
        return list(EXTENDED_FEATURES)
    raise ValueError("feature_set must be 'core' or 'extended'")


def make_target(frame: pd.DataFrame) -> pd.Series:
    """Either Yes gives 1, both No give 0, and other answers stay missing.

    A Yes still counts when the other answer is missing. We never fill labels.
    """
    positive = frame["HadHeartAttack"].eq("Yes") | frame["HadAngina"].eq("Yes")
    negative = frame["HadHeartAttack"].eq("No") & frame["HadAngina"].eq("No")
    values = np.select(
        [positive.fillna(False).to_numpy(dtype=bool),
         negative.fillna(False).to_numpy(dtype=bool)],
        [1.0, 0.0], default=np.nan,
    )
    return pd.Series(values, index=frame.index, name="HeartDisease")


def load_cohort(path: str | Path) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Load raw rows, remove exact duplicates, and keep clear labels.

    We keep the original row numbers and do not drop more rows after filling.
    Matching answers do not prove they came from the same person.
    """
    raw = pd.read_csv(path)
    required = set(RAW_INPUT_COLUMNS) | {"HadHeartAttack", "HadAngina"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Raw CSV is missing required columns: {missing}")
    for col in ["HadHeartAttack", "HadAngina"]:
        unexpected = set(raw[col].dropna().unique()) - {"Yes", "No"}
        if unexpected:
            raise ValueError(f"Unexpected target answers in {col}: {unexpected}")

    unique = raw.drop_duplicates().copy()
    target = make_target(unique)
    known = target.notna()
    X = unique.loc[known, RAW_INPUT_COLUMNS].copy()
    y = target.loc[known].astype(int)
    assert TARGET_COMPONENTS.isdisjoint(X.columns)
    assert X.index.equals(y.index) and X.index.is_unique
    flow = {
        "raw_rows": int(len(raw)),
        "raw_columns": int(raw.shape[1]),
        "exact_raw_duplicate_rows_removed": int(len(raw) - len(unique)),
        "rows_after_raw_deduplication": int(len(unique)),
        "unresolved_labels_removed": int((~known).sum()),
        "cohort_rows": int(len(X)),
        "positive_rows": int(y.sum()),
        "negative_rows": int((y == 0).sum()),
        "positive_rate": float(y.mean()),
        "post_imputation_duplicate_rows_removed": 0,
    }
    return X, y, flow


def split_cohort(
    X_raw: pd.DataFrame, y: pd.Series, seed: int = 42,
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Split rows 70/15/15 before fitting, keeping similar positive shares."""
    if not X_raw.index.is_unique or not y.index.is_unique:
        raise ValueError("Raw row identifiers must be unique before splitting")
    if not X_raw.index.equals(y.index):
        raise ValueError("X and y must have the same row identifiers and order")
    if not set(y.unique()) <= {0, 1} or y.isna().any():
        raise ValueError("Only resolved binary labels may enter the split")
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X_raw, y, test_size=0.30, stratify=y, random_state=seed,
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_holdout, y_holdout, test_size=0.50, stratify=y_holdout,
        random_state=seed,
    )
    splits = {
        "train": (X_train, y_train),
        "validation": (X_validation, y_validation),
        "test": (X_test, y_test),
    }
    partitions = [set(frame.index) for frame, _ in splits.values()]
    assert partitions[0].isdisjoint(partitions[1])
    assert partitions[0].isdisjoint(partitions[2])
    assert partitions[1].isdisjoint(partitions[2])
    assert set.union(*partitions) == set(X_raw.index)
    for frame, labels in splits.values():
        assert frame.index.equals(labels.index)
    return splits


def prepare_row_features(
    frame: pd.DataFrame, feature_set: str = "core",
) -> pd.DataFrame:
    """Clean each row without learning anything from other respondents.

    Height and weight can fill that person's missing BMI. We keep existing BMI
    values and the team's fixed limits, though not every flagged value is wrong.
    """
    features = _feature_list(feature_set)
    required = _BASE_RAW_COLUMNS + (_EXTENDED_RAW_COLUMNS if feature_set == "extended" else [])
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Raw predictors are missing required columns: {missing}")
    out = pd.DataFrame(index=frame.index)
    for col in ["AgeCategory", "Sex", "PhysicalActivities"]:
        out[col] = frame[col]
    height = pd.to_numeric(frame["HeightInMeters"], errors="coerce")
    weight = pd.to_numeric(frame["WeightInKilograms"], errors="coerce")
    height = height.where(height.between(1.2, 2.3))
    weight = weight.where(weight.between(30, 300))
    bmi = pd.to_numeric(frame["BMI"], errors="coerce")
    out["BMI"] = bmi.fillna((weight / height**2).round(2))
    sleep = pd.to_numeric(frame["SleepHours"], errors="coerce")
    out["SleepHours"] = sleep.where(sleep.between(2, 16))
    out["Smoking"] = frame["SmokerStatus"].map(_SMOKING_MAP)

    if feature_set == "extended":
        for col in _EXTENDED_RAW_COLUMNS:
            if col != "ECigaretteUsage":
                out[col] = frame[col]
        out["ECigarette"] = frame["ECigaretteUsage"].map(_ECIGARETTE_MAP)
        out["HadDiabetes"] = frame["HadDiabetes"].map(_DIABETES_MAP)
        out["CovidPos"] = frame["CovidPos"].map({
            "No": "No", "Yes": "Yes",
            "Tested positive using home test without a health professional": "Yes",
        })

    out = out[features].copy()
    # Use plain missing values so pandas and sklearn handle categories together.
    for col in [c for c in features if c not in NUMERIC_FEATURES]:
        out[col] = out[col].astype(object).where(out[col].notna(), np.nan)
    assert out.index.equals(frame.index) and len(out) == len(frame)
    return out


class RowFeatureTransformer(TransformerMixin, BaseEstimator):
    """Keep row-by-row cleaning inside each model or cross-validation fold."""

    def __init__(self, feature_set: str = "core"):
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        _feature_list(self.feature_set)
        prepare_row_features(X.iloc[:0], self.feature_set)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return prepare_row_features(X, self.feature_set)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(_feature_list(self.feature_set), dtype=object)


def _category_levels(columns: list[str]) -> list[list[str]]:
    special = {
        "AgeCategory": AGE_ORDER,
        "Sex": ["Female", "Male"],
        "Smoking": ["Never", "Former", "Current"],
        "ECigarette": ["Never", "Former", "Current"],
        "HadDiabetes": ["No", "Pre-diabetes", "Diabetic at Pregnancy", "Yes"],
    }
    return [list(special.get(col, ["No", "Yes"])) for col in columns]


def build_preprocessor(feature_set: str = "core") -> Pipeline:
    """Build the steps that fill, encode, and scale the raw inputs.

    Fit this on training rows only. Keep it inside the model pipeline so each
    cross-validation fold learns its own fill values and scaling.
    """
    features = _feature_list(feature_set)
    categoricals = [c for c in features if c not in NUMERIC_FEATURES]
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(
            categories=_category_levels(categoricals), drop="first",
            handle_unknown="ignore", sparse_output=False,
        )),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, categoricals),
    ], remainder="drop", sparse_threshold=0)
    return Pipeline([
        ("row_features", RowFeatureTransformer(feature_set)),
        ("columns", columns),
    ])
