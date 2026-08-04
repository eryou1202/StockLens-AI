from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.run_baseline_failure_opportunity_diagnostics import build_parser
from scripts.run_research_preflight import build_parser as preflight_parser
from src.ml.baseline_failure_opportunity_diagnostics import (
    BUCKET_METRICS,
    CONCLUSION_STATUSES,
    CONTEXT_SOURCE_COLUMNS,
    HORIZONS,
    BaselineFailureOpportunityDiagnostics,
)
from src.ml.shadow_manifest import file_sha256
from src.research.research_preflight import (
    BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
    baseline_failure_opportunity_diagnostic_cli_arguments,
    baseline_failure_opportunity_diagnostic_command,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORMAL_HASHES = {
    "data/ml/evaluation/unified_oof_predictions.csv": (
        "ce6b1c3eb917a7d491c9260efed2d57d72d30f2130cf690dd5ffb7cc67f07575"
    ),
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_symbol_outcomes.csv": (
        "c22ac862003741e00007a24e8dc1c68b56ef4c8fff9e3f566db93630b01ae99f"
    ),
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_contract_manifest.json": (
        "9c9e18a1092b27daf6d61577af1032c1ecaa19ac63fa852259cf8893c28f0c06"
    ),
}


def baseline_and_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2026-06-15", periods=8).strftime("%Y-%m-%d")
    symbols = [f"S{index:03d}" for index in range(30)]
    oof_rows = []
    dataset_rows = []
    for date_index, date in enumerate(dates):
        for symbol_index, symbol in enumerate(symbols):
            oof_rows.append({
                "prediction_date": date,
                "feature_anchor_date": date,
                "symbol": symbol,
                "prediction_timing": "after_close",
                "model_score": 1.0 - symbol_index / 100.0 + date_index / 1000.0,
                "rank": symbol_index + 1,
                "future_return_5d": (15 - symbol_index) / 1000.0,
            })
            row = {
                "as_of_date": date,
                "symbol": symbol,
            }
            for column_index, column in enumerate(CONTEXT_SOURCE_COLUMNS):
                row[column] = float(date_index + column_index / 100.0)
            dataset_rows.append(row)
    return pd.DataFrame(oof_rows), pd.DataFrame(dataset_rows)


def aligned_outcomes(baseline: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for horizon in HORIZONS:
        for _, row in baseline.iterrows():
            rows.append({
                "prediction_date": row["prediction_date"],
                "symbol": row["symbol"],
                "prediction_timing": row["prediction_timing"],
                "horizon": horizon,
                "score": row["model_score"],
                "rank": row["rank"],
                "outcome_status": "completed",
                "validated_rule_executable": True,
                "gross_return": 0.01,
            })
    return pd.DataFrame(rows)


def daily_frame() -> pd.DataFrame:
    dates = pd.bdate_range("2026-06-24", periods=11).strftime("%Y-%m-%d")
    rows = []
    combinations = [
        (0.02, 0.01),
        (-0.02, 0.01),
        (0.02, -0.01),
        (-0.02, -0.01),
    ]
    for index, date in enumerate(dates):
        absolute, excess = combinations[index % len(combinations)]
        row = {
            "prediction_date": date,
            "mature_5d": index != len(dates) - 1,
            # These point-in-time fields intentionally disagree with the realized
            # outcome so the primary quadrants cannot accidentally use context.
            "context_universe_return_5d": 0.01 if index % 2 else -0.01,
            "context_breadth_up_ratio_5d": 0.6 if index % 2 else 0.4,
            "realized_universe_return_5d": -0.01 if index % 2 else 0.01,
            "realized_universe_up_ratio_5d": 0.4 if index % 2 else 0.6,
            "top20_net_return": absolute if index != len(dates) - 1 else np.nan,
            "top20_net_excess_vs_outside": excess if index != len(dates) - 1 else np.nan,
            "daily_rank_spearman_5d": -0.2 if index % 2 else 0.2,
            "top20_gross_return": absolute + 0.001,
            "top20_gross_excess_vs_outside": excess + 0.001,
            "top20_turnover": 0.4 + index / 100.0,
            "top20_transaction_cost": 0.001,
            "top20_cash_weight": 0.05,
            "validated_rule_execution_rate": 0.95,
            "top20_validated_hit_rate": 0.5,
            "close_top20_bottom20_spread_5d": 0.01,
            "executable_top10_bottom10_net_spread": 0.005,
        }
        for metric_index, metric in enumerate(BUCKET_METRICS):
            row.setdefault(metric, float(index + metric_index / 10.0))
        row["context_universe_return_5d"] = 0.01 if index % 2 else -0.01
        row["context_breadth_up_ratio_5d"] = 0.6 if index % 2 else 0.4
        row["context_market_hs300_return_5d"] = 0.01 if index % 2 else -0.01
        rows.append(row)
    return pd.DataFrame(rows)


class BaselineFailureOpportunityDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = BaselineFailureOpportunityDiagnostics()

    def test_01_dataset_and_oof_keys_align_strictly(self) -> None:
        baseline, dataset = baseline_and_dataset()
        self.service.validate_dataset_oof_alignment(dataset, baseline)

    def test_02_missing_dataset_stock_key_is_rejected(self) -> None:
        baseline, dataset = baseline_and_dataset()
        with self.assertRaisesRegex(ValueError, "missing Dataset"):
            self.service.validate_dataset_oof_alignment(dataset.iloc[1:], baseline)

    def test_03_outcomes_align_for_every_horizon(self) -> None:
        baseline, _ = baseline_and_dataset()
        report = self.service.validate_outcome_alignment(
            baseline,
            aligned_outcomes(baseline),
        )
        self.assertTrue(report["strictly_aligned"])
        self.assertEqual(set(report["by_horizon"]), {"1", "3", "5", "10"})
        self.assertEqual(
            report["alignment_semantics"],
            "strict keyed alignment; physical CSV row order is informational only",
        )
        self.assertEqual(report["warnings"], [])
        for horizon in HORIZONS:
            per_horizon = report["by_horizon"][str(horizon)]
            self.assertEqual(per_horizon["row_count"], len(baseline))
            self.assertEqual(per_horizon["duplicate_key_count"], 0)
            self.assertTrue(per_horizon["key_set_match"])
            self.assertEqual(per_horizon["missing_key_count"], 0)
            self.assertTrue(per_horizon["score_match"])
            self.assertTrue(per_horizon["rank_match"])

    def test_04_outcome_rank_mismatch_is_rejected(self) -> None:
        baseline, _ = baseline_and_dataset()
        outcomes = aligned_outcomes(baseline)
        outcomes.loc[outcomes.index[0], "rank"] = 999
        with self.assertRaisesRegex(ValueError, "strictly align"):
            self.service.validate_outcome_alignment(baseline, outcomes)

    def test_24_shuffled_outcome_rows_pass_keyed_alignment(self) -> None:
        baseline, _ = baseline_and_dataset()
        outcomes = aligned_outcomes(baseline).iloc[::-1].reset_index(drop=True)
        report = self.service.validate_outcome_alignment(baseline, outcomes)
        self.assertTrue(report["strictly_aligned"])
        self.assertTrue(
            all(
                not report["by_horizon"][str(horizon)]["key_order_match"]
                for horizon in HORIZONS
            )
        )
        self.assertEqual(
            report["warnings"],
            [
                f"horizon_{horizon}: "
                "physical_row_order_differs_but_keyed_alignment_passed"
                for horizon in HORIZONS
            ],
        )

    def test_25_missing_or_extra_outcome_key_is_rejected(self) -> None:
        baseline, _ = baseline_and_dataset()
        outcomes = aligned_outcomes(baseline)
        with self.assertRaisesRegex(ValueError, "strictly align"):
            self.service.validate_outcome_alignment(baseline, outcomes.iloc[1:])

        extra = outcomes.iloc[[0]].copy()
        extra.loc[:, "symbol"] = "EXTRA"
        with self.assertRaisesRegex(ValueError, "strictly align"):
            self.service.validate_outcome_alignment(
                baseline,
                pd.concat([outcomes, extra], ignore_index=True),
            )

    def test_26_duplicate_outcome_key_is_rejected(self) -> None:
        baseline, _ = baseline_and_dataset()
        outcomes = aligned_outcomes(baseline)
        duplicated = pd.concat([outcomes, outcomes.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "strictly align"):
            self.service.validate_outcome_alignment(baseline, duplicated)

    def test_27_outcome_score_mismatch_is_rejected(self) -> None:
        baseline, _ = baseline_and_dataset()
        outcomes = aligned_outcomes(baseline)
        outcomes.loc[outcomes.index[0], "score"] = -1.0
        with self.assertRaisesRegex(ValueError, "strictly align"):
            self.service.validate_outcome_alignment(baseline, outcomes)

    def test_28_keyed_alignment_report_is_deterministic(self) -> None:
        baseline, _ = baseline_and_dataset()
        outcomes = aligned_outcomes(baseline).iloc[::-1].reset_index(drop=True)
        first = self.service.validate_outcome_alignment(baseline, outcomes)
        second = self.service.validate_outcome_alignment(baseline, outcomes)
        self.assertEqual(first, second)

    def test_05_market_ranking_and_opportunity_groups_are_complete(self) -> None:
        daily = daily_frame()
        classified = self.service.classify_daily(
            daily,
            self.service.historical_bucket_thresholds(daily),
        )
        mature = classified.loc[classified["mature_5d"]]
        self.assertEqual(
            set(mature["primary_failure_classification"]),
            {
                "market_good_ranking_good",
                "market_bad_ranking_good",
                "market_good_ranking_bad",
                "market_bad_ranking_bad",
            },
        )
        self.assertEqual(
            set(mature["opportunity_classification"]),
            {
                "absolute_positive_relative_positive",
                "absolute_nonpositive_relative_positive",
                "absolute_positive_relative_nonpositive",
                "absolute_nonpositive_relative_nonpositive",
            },
        )
        self.assertTrue(mature["market_level_failure_signal"].any())
        self.assertTrue(mature["ranking_failure_signal"].any())
        self.assertIn("failure_mechanism_primary", mature.columns)

    def test_06_pending_outcomes_are_not_zero_return_failures(self) -> None:
        daily = daily_frame()
        classified = self.service.classify_daily(
            daily,
            self.service.historical_bucket_thresholds(daily),
        )
        pending = classified.iloc[-1]
        self.assertFalse(pending["mature_5d"])
        self.assertEqual(
            pending["primary_failure_classification"], "pending_no_5d_outcome"
        )
        self.assertEqual(
            pending["opportunity_classification"], "pending_no_5d_outcome"
        )
        self.assertEqual(
            pending["failure_mechanism_primary"], "pending_no_5d_outcome"
        )
        self.assertFalse(pending["insufficient_opportunity_signal"])

    def test_07_non_overlapping_dates_restart_from_mature_position_zero(self) -> None:
        daily = daily_frame().iloc[:10].copy()
        classified = self.service.classify_daily(
            daily,
            self.service.historical_bucket_thresholds(daily),
        )
        selected = self.service.non_overlapping_review(classified)
        self.assertEqual(selected["prediction_date"].tolist(), [
            daily.iloc[0]["prediction_date"],
            daily.iloc[5]["prediction_date"],
        ])
        self.assertTrue(selected["non_overlapping_drawdown"].notna().all())

    def test_08_bucket_thresholds_are_historical_and_deterministic(self) -> None:
        daily = daily_frame()
        first = self.service.historical_bucket_thresholds(daily)
        second = self.service.historical_bucket_thresholds(daily)
        self.assertEqual(first, second)
        self.assertEqual(set(first), set(BUCKET_METRICS))
        self.assertNotIn("net_excess", " ".join(first))

    def test_09_context_source_never_uses_future_label_columns(self) -> None:
        self.assertFalse(any(column.startswith("future_") for column in CONTEXT_SOURCE_COLUMNS))
        spec = self.service.diagnostic_spec()
        self.assertFalse(spec["context_construction"]["future_label_columns_allowed"])
        self.assertEqual(spec["context_construction"]["future_label_columns_used_for_context"], [])

    def test_10_historical_similarity_uses_pre_july_history_not_only_june(self) -> None:
        daily = daily_frame()
        daily.loc[daily.index[0], "prediction_date"] = "2025-12-15"
        daily.loc[daily.index[1], "prediction_date"] = "2026-07-01"
        daily.loc[daily.index[2], "prediction_date"] = "2026-07-02"
        thresholds = self.service.historical_bucket_thresholds(daily)
        classified = self.service.classify_daily(daily, thresholds)
        result = self.service.historical_similarity(classified, thresholds)
        self.assertTrue(result["historical_similar_date_count"].ge(0).all())
        self.assertIn("historical_state_seen", result.columns)

    def test_11_distribution_shift_identifies_out_of_history_values(self) -> None:
        daily = daily_frame()
        daily.loc[daily.index[:7], "prediction_date"] = pd.bdate_range(
            "2026-06-18", periods=7
        ).strftime("%Y-%m-%d")
        daily.loc[daily.index[7:], "prediction_date"] = pd.bdate_range(
            "2026-07-01", periods=4
        ).strftime("%Y-%m-%d")
        daily.loc[daily.index[7:], "score_dispersion"] = 999.0
        result = self.service.distribution_shift(daily)
        score = result.loc[result["context_metric"].eq("score_dispersion")].iloc[0]
        self.assertGreater(score["july_out_of_pre_july_range_date_count"], 0)

    def test_12_quadrant_and_opportunity_aggregation_use_valid_drawdown_only(self) -> None:
        daily = daily_frame()
        thresholds = self.service.historical_bucket_thresholds(daily)
        classified = self.service.classify_daily(daily, thresholds)
        non_overlap = self.service.non_overlapping_review(classified)
        quadrants = self.service.market_ranking_quadrants(classified, non_overlap)
        opportunities = self.service.opportunity_sufficiency(classified, non_overlap)
        self.assertTrue(quadrants["non_overlapping_5d_count"].ge(0).all())
        self.assertTrue(opportunities["mature_date_count"].gt(0).all())

    def test_13_conclusion_is_closed_and_never_promotes(self) -> None:
        daily = daily_frame()
        daily.loc[:, "prediction_date"] = pd.bdate_range(
            "2026-07-01", periods=len(daily)
        ).strftime("%Y-%m-%d")
        classified = self.service.classify_daily(
            daily,
            self.service.historical_bucket_thresholds(daily),
        )
        non_overlap = self.service.non_overlapping_review(classified)
        opportunity = self.service.opportunity_sufficiency(classified, non_overlap)
        decision = self.service.decision_matrix(classified, opportunity)
        self.assertIn(decision["conclusion"], CONCLUSION_STATUSES)
        self.assertFalse(decision["production_change_allowed"])

    def test_14_diagnostics_have_no_training_call(self) -> None:
        source = (
            PROJECT_ROOT / "src/ml/baseline_failure_opportunity_diagnostics.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn(".fit(", source)
        self.assertNotIn("HistGradientBoostingClassifier", source)
        self.assertNotIn("LogisticRegression", source)

    def test_15_protected_files_are_unchanged(self) -> None:
        for relative_path, expected in FORMAL_HASHES.items():
            self.assertEqual(file_sha256(PROJECT_ROOT / relative_path), expected)

    def test_16_cli_and_preflight_use_only_read_only_contract_arguments(self) -> None:
        parser = build_parser()
        args = parser.parse_args(baseline_failure_opportunity_diagnostic_cli_arguments())
        self.assertEqual(
            args.output_dir,
            "data/ml/diagnostics/baseline_failure_opportunity_v1",
        )
        options = parser._option_string_actions
        self.assertNotIn("--train", options)
        self.assertNotIn("--mode", options)
        self.assertNotIn("--overwrite", options)
        preflight = preflight_parser().parse_args([
            "--workflow",
            BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
        ])
        self.assertEqual(
            preflight.workflow,
            BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
        )

    def test_17_runbook_command_matches_real_parser(self) -> None:
        command = baseline_failure_opportunity_diagnostic_command()
        self.assertIn("scripts.run_baseline_failure_opportunity_diagnostics", command)
        runbook = (
            PROJECT_ROOT
            / "docs/operations/baseline_failure_opportunity_diagnostics_runbook.md"
        ).read_text(encoding="utf-8")
        self.assertIn("baseline-failure-opportunity-diagnostics", runbook)
        self.assertIn(".\\.venv\\Scripts\\python.exe", runbook)

    def test_18_same_inputs_produce_identical_classification(self) -> None:
        daily = daily_frame()
        thresholds = self.service.historical_bucket_thresholds(daily)
        first = self.service.classify_daily(daily, thresholds)
        second = self.service.classify_daily(daily, thresholds)
        pd.testing.assert_frame_equal(first, second)

    def test_19_context_and_realized_market_status_are_separate(self) -> None:
        daily = daily_frame().iloc[:2].copy()
        classified = self.service.classify_daily(
            daily,
            self.service.historical_bucket_thresholds(daily),
        )
        context_bad_realized_good = classified.iloc[0]
        self.assertLess(context_bad_realized_good["context_universe_return_5d"], 0)
        self.assertGreater(context_bad_realized_good["realized_universe_return_5d"], 0)
        self.assertTrue(
            context_bad_realized_good[
                "market_good_realized_universe_return_5d"
            ]
        )
        self.assertEqual(
            context_bad_realized_good["primary_market_state"], "market_good"
        )

        context_good_realized_bad = classified.iloc[1]
        self.assertGreater(context_good_realized_bad["context_universe_return_5d"], 0)
        self.assertLess(context_good_realized_bad["realized_universe_return_5d"], 0)
        self.assertFalse(
            context_good_realized_bad[
                "market_good_realized_universe_return_5d"
            ]
        )
        self.assertEqual(
            context_good_realized_bad["primary_market_state"], "market_bad"
        )

    def test_20_realized_universe_metrics_use_all_oof_symbols_equally(self) -> None:
        joined = pd.DataFrame({
            "prediction_date": ["2026-07-01"] * 4,
            "symbol": ["S001", "S002", "S003", "S004"],
            "rank": [1, 2, 3, 4],
            "model_score": [0.9, 0.8, 0.7, 0.6],
            "future_return_5d": [0.10, 0.10, -0.10, -0.30],
        })
        with patch.object(self.service, "correlation", return_value=None):
            result = self.service.model_daily_metrics(joined).iloc[0]
        self.assertEqual(result["symbol_count"], 4)
        self.assertEqual(result["realized_universe_symbol_count_5d"], 4)
        self.assertAlmostEqual(result["realized_universe_return_5d"], -0.05)
        self.assertAlmostEqual(result["realized_universe_up_ratio_5d"], 0.5)

    def test_21_absolute_loss_with_relative_gain_is_insufficient_opportunity(self) -> None:
        daily = daily_frame().iloc[:1].copy()
        daily.loc[:, "top20_net_return"] = -0.01
        daily.loc[:, "top20_net_excess_vs_outside"] = 0.01
        classified = self.service.classify_daily(
            daily,
            self.service.historical_bucket_thresholds(daily),
        ).iloc[0]
        self.assertEqual(
            classified["opportunity_classification"],
            "absolute_nonpositive_relative_positive",
        )
        self.assertTrue(classified["insufficient_opportunity_signal"])

    def test_22_positive_absolute_and_relative_return_is_not_unknown(self) -> None:
        daily = daily_frame().iloc[:1].copy()
        daily.loc[:, "top20_net_return"] = 0.01
        daily.loc[:, "top20_net_excess_vs_outside"] = 0.01
        classified = self.service.classify_daily(
            daily,
            self.service.historical_bucket_thresholds(daily),
        ).iloc[0]
        self.assertTrue(classified["no_failure_detected_signal"])
        self.assertFalse(classified["unknown_structural_change_signal"])
        self.assertEqual(classified["failure_mechanism_primary"], "no_failure_detected")

    def test_23_spec_keeps_context_and_realized_fields_separate(self) -> None:
        spec = self.service.diagnostic_spec()
        self.assertIn(
            "context_universe_return_5d",
            spec["context_construction"]["context_market_fields"],
        )
        self.assertIn(
            "realized_universe_return_5d",
            spec["realized_market_outcomes"],
        )
        self.assertIn(
            "post-hoc",
            spec["realized_market_outcomes"]["use"],
        )


if __name__ == "__main__":
    unittest.main()
