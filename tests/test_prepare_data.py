"""Check the labels, splits, and training-only preprocessing."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from analysis.prepare_data import (
    RAW_INPUT_COLUMNS, TARGET_COMPONENTS, build_preprocessor, load_cohort,
    make_target, prepare_row_features, split_cohort,
)


def raw_predictors(n=8):
    frame = pd.DataFrame({
        "AgeCategory": ["Age 40 to 44"] * n,
        "Sex": ["Female", "Male"] * (n // 2) + (["Female"] if n % 2 else []),
        "BMI": np.linspace(20, 34, n),
        "SmokerStatus": ["Never smoked"] * n,
        "PhysicalActivities": ["Yes"] * n,
        "SleepHours": [7.0] * n,
        "HeightInMeters": [np.nan] * n,
        "WeightInKilograms": [np.nan] * n,
    })
    for col in RAW_INPUT_COLUMNS:
        if col not in frame:
            frame[col] = "No"
    frame["ECigaretteUsage"] = "Never used e-cigarettes in my entire life"
    frame.index = pd.Index(np.arange(n) + 100, name="raw_row_id")
    return frame


class DataPipelineTests(unittest.TestCase):
    def test_target_truth_table_keeps_yes_with_missing_other_answer(self):
        pairs = [(a, b) for a in ["Yes", "No", np.nan] for b in ["Yes", "No", np.nan]]
        frame = pd.DataFrame(pairs, columns=["HadHeartAttack", "HadAngina"])
        expected = np.array([1, 1, 1, 1, 0, np.nan, 1, np.nan, np.nan])
        np.testing.assert_allclose(make_target(frame), expected, equal_nan=True)

    def test_cohort_removes_only_raw_duplicates_and_unresolved_labels(self):
        raw = raw_predictors(4).reset_index(drop=True)
        raw["HadHeartAttack"] = ["Yes", "No", "No", np.nan]
        raw["HadAngina"] = [np.nan, "No", np.nan, np.nan]
        raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.csv"
            raw.to_csv(path, index=False)
            X, y, flow = load_cohort(path)
        self.assertEqual(flow["exact_raw_duplicate_rows_removed"], 1)
        self.assertEqual(flow["unresolved_labels_removed"], 2)
        self.assertEqual(flow["cohort_rows"], 2)
        self.assertEqual(y.tolist(), [1, 0])
        self.assertEqual(X.index.tolist(), [0, 1])
        self.assertTrue(TARGET_COMPONENTS.isdisjoint(X.columns))

    def test_validation_extremes_do_not_change_training_imputation_or_scaling(self):
        train = raw_predictors(6)
        train["BMI"] = [20.0, 22.0, np.nan, 28.0, 30.0, np.nan]
        train.loc[train.index[0], "AgeCategory"] = np.nan
        fitted = build_preprocessor("core").fit(train)
        columns = fitted.named_steps["columns"]
        imputer = columns.named_transformers_["numeric"].named_steps["impute"]
        scaler = columns.named_transformers_["numeric"].named_steps["scale"]
        median_before = imputer.statistics_.copy()
        mean_before = scaler.mean_.copy()
        self.assertEqual(median_before[0], 25.0)
        heldout = raw_predictors(2)
        heldout["BMI"] = [9999.0, np.nan]
        transformed = fitted.transform(heldout)
        np.testing.assert_array_equal(imputer.statistics_, median_before)
        np.testing.assert_array_equal(scaler.mean_, mean_before)
        self.assertEqual(scaler.n_samples_seen_, len(train))
        self.assertEqual(transformed.shape[0], len(heldout))
        self.assertEqual(transformed[1, 0], 0.0)  # Missing held-out BMI uses train median.

    def test_fixed_rules_recover_bmi_locally_without_mutating_or_dropping_rows(self):
        raw = raw_predictors(4)
        raw["BMI"] = [np.nan, np.nan, 99.0, 24.0]
        raw["HeightInMeters"] = [2.0, 0.5, 2.0, np.nan]
        raw["WeightInKilograms"] = [100.0, 100.0, 100.0, np.nan]
        raw["SleepHours"] = [1.0, 7.0, 17.0, 8.0]
        before = raw.copy(deep=True)
        prepared = prepare_row_features(raw)
        self.assertEqual(prepared.BMI.iloc[0], 25.0)
        self.assertTrue(np.isnan(prepared.BMI.iloc[1]))
        self.assertEqual(prepared.BMI.iloc[2], 99.0)
        self.assertEqual(prepared.SleepHours.isna().tolist(), [True, False, True, False])
        self.assertTrue(prepared.index.equals(raw.index))
        pd.testing.assert_frame_equal(raw, before)

    def test_target_components_and_body_measurements_never_reach_encoded_features(self):
        raw = raw_predictors(8)
        for col in TARGET_COMPONENTS:
            raw[col] = "Yes"
        raw["State"] = "A state"
        estimator = clone(build_preprocessor("extended"))
        transformed = estimator.fit_transform(raw)
        names = estimator.get_feature_names_out().tolist()
        for forbidden in TARGET_COMPONENTS | {"HeightInMeters", "WeightInKilograms", "State"}:
            self.assertFalse(any(forbidden in name for name in names), forbidden)
        self.assertEqual(transformed.shape, (len(raw), len(names)))

    def test_split_is_reproducible_disjoint_exhaustive_and_label_aligned(self):
        raw = raw_predictors(200)
        y = pd.Series([0, 1] * 100, index=raw.index, name="HeartDisease")
        splits = split_cohort(raw, y)
        repeated = split_cohort(raw, y)
        self.assertEqual([len(X) for X, _ in splits.values()], [140, 30, 30])
        seen = set()
        for name, (X, labels) in splits.items():
            self.assertTrue(X.index.equals(labels.index))
            self.assertTrue(seen.isdisjoint(X.index))
            self.assertTrue(X.index.equals(repeated[name][0].index))
            self.assertEqual(labels.mean(), 0.5)
            seen.update(X.index)
        self.assertEqual(seen, set(raw.index))

    def test_split_rejects_misaligned_labels(self):
        raw = raw_predictors(20)
        y = pd.Series([0, 1] * 10, index=raw.index[::-1])
        with self.assertRaisesRegex(ValueError, "same row identifiers"):
            split_cohort(raw, y)

    def test_each_cv_fold_fits_fresh_statistics_on_its_own_training_rows(self):
        raw = raw_predictors(40)
        raw.loc[raw.index[::7], "BMI"] = np.nan
        y = pd.Series([0, 1] * 20, index=raw.index)
        template = build_preprocessor("core")
        fitted_folds = []
        for train_rows, heldout_rows in StratifiedKFold(5, shuffle=True, random_state=42).split(raw, y):
            train = raw.iloc[train_rows]
            fitted = clone(template).fit(train)
            numeric = fitted.named_steps["columns"].named_transformers_["numeric"]
            expected = prepare_row_features(train)[["BMI", "SleepHours"]].median()
            np.testing.assert_allclose(numeric.named_steps["impute"].statistics_, expected)
            self.assertEqual(numeric.named_steps["scale"].n_samples_seen_, len(train))
            before = numeric.named_steps["impute"].statistics_.copy()
            self.assertTrue(np.isfinite(fitted.transform(raw.iloc[heldout_rows])).all())
            np.testing.assert_array_equal(numeric.named_steps["impute"].statistics_, before)
            fitted_folds.append(fitted)
        imputers = [f.named_steps["columns"].named_transformers_["numeric"].named_steps["impute"]
                    for f in fitted_folds]
        self.assertEqual(len({id(imputer) for imputer in imputers}), 5)
        self.assertFalse(hasattr(template.named_steps["columns"], "transformers_"))


if __name__ == "__main__":
    unittest.main()
