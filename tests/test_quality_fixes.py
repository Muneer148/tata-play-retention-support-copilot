"""Regression tests for the capstone quality fixes.

Run from the repository root with:
    python -m unittest discover -s tests -v
"""

import unittest

import numpy as np
import pandas as pd

from mock_llm import _classify, _keyword_label
from src.part_c import (
    predict_next_recharge,
    revenue_at_risk,
    train_next_recharge_model,
)


class RegressionQualityTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        size = 50
        monthly = rng.uniform(200, 900, size)
        self.data = pd.DataFrame({
            "subscriber_id": [f"TP{i:05d}" for i in range(size)],
            "tenure_months": rng.integers(1, 60, size),
            "hours_watched_per_week": rng.uniform(1, 50, size),
            "monthly_recharge_inr": monthly,
            "add_on_count": rng.integers(0, 5, size),
            "hd_hours_per_week": rng.uniform(0, 20, size),
            "sports_hours_per_week": rng.uniform(0, 20, size),
            "channels_watched": rng.integers(10, 150, size),
            "support_calls_90d": rng.integers(0, 8, size),
            "churned": 0,
            "next_cycle_recharge_inr": monthly + rng.normal(20, 10, size),
        })

    def test_next_cycle_target_is_not_used_as_a_feature(self):
        model, scaler, features, imputation_values, metrics = train_next_recharge_model(self.data)

        self.assertNotIn("next_cycle_recharge_inr", features)
        self.assertIn("monthly_recharge_inr", features)
        self.assertGreater(metrics["training_rows"], 0)
        self.assertGreater(metrics["test_rows"], 0)
        self.assertGreaterEqual(metrics["mae"], 0)

        scored = predict_next_recharge(
            self.data, model, scaler, features, imputation_values
        )
        self.assertTrue(np.isfinite(scored["predicted_next_recharge_inr"]).all())

    def test_revenue_at_risk_requires_model_probabilities(self):
        frame = pd.DataFrame({
            "cluster": [0, 1],
            "churned": [0, 1],
            "predicted_next_recharge_inr": [300.0, 400.0],
        })
        with self.assertRaisesRegex(ValueError, "Model churn probabilities"):
            revenue_at_risk(frame, profiles=[])


class ClassificationFallbackTests(unittest.TestCase):
    def test_unrecognized_ticket_does_not_become_billing(self):
        self.assertEqual(_keyword_label("The customer needs help with an unknown issue.")[0], "unknown")

    def test_classifier_returns_unknown_for_no_matching_keywords(self):
        result = _classify(
            "TICKET CLASSIFIER: Return only the label.",
            "The customer has a question about something unrelated."
        )
        self.assertEqual(result, "unknown")


if __name__ == "__main__":
    unittest.main()
