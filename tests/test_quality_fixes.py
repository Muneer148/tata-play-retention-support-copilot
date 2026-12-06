"""Regression tests for the capstone quality fixes.

Run from the repository root with:
    python -m unittest discover -s tests -v
"""

import unittest
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from mock_llm import _classify, _keyword_label
from src.part_d import MockLLMClient
from src.part_a import Q4_QUERY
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

    def test_batch_classifier_handles_unrecognized_ticket(self):
        client = MockLLMClient()
        result = client.classify_ticket("The customer has a question about something unrelated.")
        self.assertEqual(result, "unknown")

    def test_ticket_extractor_preserves_unknown_category(self):
        client = MockLLMClient()
        result = client.extract_ticket_fields("The customer has a question about something unrelated.")
        self.assertEqual(result["category"], "unknown")


class SQLScriptTests(unittest.TestCase):
    def test_queries_sql_executes_against_project_schema(self):
        connection = sqlite3.connect(":memory:")
        try:
            connection.execute("""
                CREATE TABLE subscribers (
                    subscriber_id TEXT PRIMARY KEY, city TEXT, plan_id TEXT,
                    tenure_months INTEGER, age INTEGER, payment_mode TEXT,
                    auto_renew TEXT, add_on_count INTEGER, monthly_recharge_inr REAL,
                    hours_watched_per_week REAL, hd_hours_per_week REAL,
                    sports_hours_per_week REAL, channels_watched INTEGER,
                    support_calls_90d INTEGER, closure_request_logged TEXT,
                    next_cycle_recharge_inr REAL, churned INTEGER
                )
            """)
            connection.execute("""
                CREATE TABLE recharges (
                    recharge_id TEXT PRIMARY KEY, subscriber_id TEXT,
                    recharge_date TEXT, amount_inr REAL, status TEXT, channel TEXT
                )
            """)
            connection.execute("""
                CREATE TABLE tickets (
                    ticket_id TEXT PRIMARY KEY, subscriber_id TEXT,
                    text TEXT, true_category TEXT
                )
            """)
            connection.executemany(
                "INSERT INTO subscribers (subscriber_id) VALUES (?)",
                [("TP00001",), ("TP00002",)]
            )
            connection.execute(
                "INSERT INTO recharges (recharge_id, subscriber_id) VALUES (?, ?)",
                ("R00001", "TP00001")
            )
            script_path = Path(__file__).resolve().parents[1] / "sql" / "queries.sql"
            connection.executescript(script_path.read_text(encoding="utf-8"))
            q4 = connection.execute("""
                SELECT COUNT(DISTINCT s.subscriber_id),
                       COUNT(DISTINCT r.recharge_id),
                       ROUND(1.0 * COUNT(DISTINCT r.recharge_id) /
                             NULLIF(COUNT(DISTINCT s.subscriber_id), 0), 2)
                FROM subscribers s
                LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
            """).fetchone()
            self.assertEqual(q4, (2, 1, 0.5))

            # Verify the exact Q4 statement executed by Part A, not just
            # the standalone SQL script.
            pipeline_q4 = connection.execute(Q4_QUERY).fetchone()
            self.assertEqual(pipeline_q4, (2, 1, 0.5))
            self.assertIsNotNone(connection.execute(
                "SELECT name FROM sqlite_master WHERE type='view' AND name='vw_retention_targets'"
            ).fetchone())
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
