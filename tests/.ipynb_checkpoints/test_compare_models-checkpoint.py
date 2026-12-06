"""Check model scores and the choices made on validation data."""

import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from analysis.compare_models import make_models, score_predictions, select_threshold
from analysis.prepare_data import RAW_INPUT_COLUMNS


def synthetic_predictors(n=40):
    frame = pd.DataFrame({name: ["No"] * n for name in RAW_INPUT_COLUMNS})
    frame["AgeCategory"] = "Age 40 to 44"
    frame["Sex"] = ["Female", "Male"] * (n // 2)
    frame["BMI"] = np.linspace(20.0, 40.0, n)
    frame.loc[0, "BMI"] = np.nan
    frame["SleepHours"] = 7.0
    frame["HeightInMeters"] = np.nan
    frame["WeightInKilograms"] = np.nan
    frame["SmokerStatus"] = "Never smoked"
    frame["PhysicalActivities"] = "Yes"
    frame["ECigaretteUsage"] = "Never used e-cigarettes in my entire life"
    return frame


class ModelComparisonTests(unittest.TestCase):
    def test_scores_match_known_confusion_counts_and_probability_metrics(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        probability = np.array([0.1, 0.8, 0.4, 0.9, 0.3, 0.7])
        result = score_predictions(labels, probability, 0.5)
        self.assertEqual([result[k] for k in ["tn", "fp", "fn", "tp"]], [2, 1, 1, 2])
        for metric in ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]:
            self.assertAlmostEqual(result[metric], 2 / 3)
        self.assertAlmostEqual(result["average_precision"], (1 + 2 / 3 + 3 / 5) / 3)
        self.assertAlmostEqual(result["roc_auc"], 6 / 9)
        self.assertAlmostEqual(result["brier"], 1.4 / 6)

    def test_always_negative_ap_equals_prevalence_despite_high_accuracy(self):
        labels = np.array([0, 0, 0, 1])
        result = score_predictions(labels, np.zeros(len(labels)), 0.5)
        self.assertEqual([result[k] for k in ["tn", "fp", "fn", "tp"]], [3, 0, 1, 0])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["average_precision"], 0.25)
        self.assertEqual(result["roc_auc"], 0.5)
        self.assertEqual(result["precision"], 0)
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["f1"], 0)

    def test_validation_threshold_ties_prefer_highest_predeclared_value(self):
        # Thresholds greater than .10 through .90 all classify these perfectly.
        selected, table = select_threshold(np.array([0, 1]), np.array([0.10, 0.90]))
        self.assertEqual(selected, 0.90)
        self.assertEqual(len(table), 99)
        self.assertEqual(table.threshold.iloc[0], 0.01)
        self.assertEqual(table.threshold.iloc[-1], 0.99)
        self.assertEqual(table.set_index("threshold").loc[0.90, "f1"], 1)
        self.assertLess(table.set_index("threshold").loc[0.10, "f1"], 1)
        selected_all_tied, _ = select_threshold(np.array([0, 1]), np.zeros(2))
        self.assertEqual(selected_all_tied, 0.99)

    def test_cloned_models_fit_independent_training_preprocessing(self):
        templates = make_models()
        core = clone(templates["Core L2"])
        extended = clone(templates["Extended L2"])
        first_training = synthetic_predictors()
        second_training = first_training.copy(deep=True)
        second_training["BMI"] += 100
        labels = np.tile([0, 1], 20)
        core.fit(first_training, labels)
        extended.fit(second_training, labels)

        def numeric_imputer(pipeline):
            return pipeline.named_steps["preprocess"].named_steps["columns"].named_transformers_[
                "numeric"].named_steps["impute"]

        core_fill = numeric_imputer(core)
        extended_fill = numeric_imputer(extended)
        self.assertIsNot(core_fill, extended_fill)
        self.assertAlmostEqual(core_fill.statistics_[0], first_training.BMI.median())
        self.assertAlmostEqual(extended_fill.statistics_[0], second_training.BMI.median())
        self.assertAlmostEqual(extended_fill.statistics_[0] - core_fill.statistics_[0], 100)
        for template in [templates["Core L2"], templates["Extended L2"]]:
            self.assertFalse(hasattr(template.named_steps["model"], "coef_"))
            self.assertFalse(hasattr(template.named_steps["preprocess"].named_steps["columns"],
                                     "transformers_"))
        before = core_fill.statistics_.copy()
        heldout = synthetic_predictors(2)
        heldout["BMI"] = [1000.0, np.nan]
        probability = core.predict_proba(heldout)
        self.assertEqual(probability.shape, (2, 2))
        self.assertTrue(np.isfinite(probability).all())
        np.testing.assert_array_equal(core_fill.statistics_, before)


if __name__ == "__main__":
    unittest.main()
