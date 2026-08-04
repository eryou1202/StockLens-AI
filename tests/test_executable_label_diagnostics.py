from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.executable_label_diagnostics import (
    ExecutableLabelDiagnostics,
    OutcomeContractParityError,
)
from src.ml.shadow_manifest import file_sha256
from src.research.july_research_archive import ARCHIVE_MANIFEST


PROJECT_ROOT = Path(__file__).resolve().parents[1]

def archived_baseline_hashes() -> dict[str, str]:
    manifest = json.loads(
        (PROJECT_ROOT / ARCHIVE_MANIFEST).read_text(encoding="utf-8")
    )
    return {
        "data/ml/evaluation/unified_oof_predictions.csv": manifest["baseline"]["oof"]["sha256"],
        "data/ml/evaluation/unified_model_evaluation_summary.json": manifest["baseline"]["summary"]["sha256"],
        "data/ml/evaluation/unified_model_evaluation_metadata.json": manifest["baseline"]["metadata"]["sha256"],
    }
EXECUTABLE_HASHES = {
    "data/ml/executable_evaluation/executable_symbol_outcomes.csv": (
        "52cd7500e0e3ba2ae3e79694cd12e2805941a2f0c89ba08cc46113c25799dd35"
    ),
    "data/ml/executable_evaluation/executable_evaluation_summary.json": (
        "2fb604d298756aa78d3e695d4f018c521bd5df97e2183bec3b8d38395cf2254b"
    ),
    "data/ml/executable_evaluation/executable_evaluation_metadata.json": (
        "ac9898403033ec7416034b8084560868503a2e4a873ce1622bf97ec37e268471"
    ),
    "data/ml/executable_evaluation/executable_data_audit.json": (
        "7c2da0f2e604668667b40194de76262a3cfd7a6df17cacc123c90cc43df881c6"
    ),
}


def synthetic_inputs(
    symbol_count: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    symbols = [f"{value:06d}.SZ" for value in range(1, symbol_count + 1)]
    dates = pd.bdate_range("2026-06-30", periods=11)
    oof_rows = []
    research_rows = []
    outcome_rows = []
    market_rows = []
    for index, symbol in enumerate(symbols, 1):
        signal_close = 100.0
        entry_open = 100.0 + index * 0.005
        future_close = {
            offset: 100.0 + offset + index * 0.01
            for offset in range(1, 11)
        }
        oof_rows.append({
            "prediction_date": dates[0].date().isoformat(),
            "symbol": symbol,
            "prediction_timing": "after_close",
            "model_score": 1.0 - index / 1000.0,
            "rank": index,
            **{
                f"future_return_{horizon}d": (
                    future_close[horizon] / signal_close - 1.0
                )
                for horizon in (1, 3, 5, 10)
            },
        })
        research_rows.append({
            "as_of_date": dates[0].date().isoformat(),
            "symbol": symbol,
            **{
                f"future_top30_{horizon}d": int(
                    index > int(symbol_count * 0.70)
                )
                for horizon in (1, 3, 5, 10)
            },
            "momentum_score": float(index),
            "risk_score": float(index / 10.0),
            "max_drawdown_20d": float(-index / 100.0),
            "volatility_20d": float(index / 100.0),
            "amount_ratio_5d": float(1.0 + index / 100.0),
        })
        for horizon in (1, 3, 5, 10):
            outcome_rows.append({
                "prediction_date": dates[0].date().isoformat(),
                "symbol": symbol,
                "prediction_timing": "after_close",
                "score": 1.0 - index / 1000.0,
                "rank": index,
                "bucket": (
                    "top20"
                    if index <= 20
                    else "outside_top50"
                    if index > 50
                    else "top50"
                ),
                "horizon": horizon,
                "entry_date": dates[1].date().isoformat(),
                "entry_price": entry_open,
                "exit_date": dates[horizon].date().isoformat(),
                "exit_price": future_close[horizon],
                "gross_return": (
                    future_close[horizon] / entry_open - 1.0
                ),
                "outcome_status": "completed",
                "validated_rule_executable": True,
                "tradability_status": "validated_rule_executable",
                "tradability_tier": "validated_rule",
                "execution_status": "executed",
                "execution_reason": "validated_point_in_time_rule",
            })
        for offset, trade_date in enumerate(dates):
            market_rows.append({
                "symbol": symbol,
                "trade_date": trade_date,
                "open": entry_open if offset == 1 else signal_close,
                "close": (
                    signal_close
                    if offset == 0
                    else future_close[offset]
                ),
            })
    return (
        pd.DataFrame(oof_rows),
        pd.DataFrame(research_rows),
        pd.DataFrame(outcome_rows),
        pd.DataFrame(market_rows),
    )


class ExecutableLabelDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.service = ExecutableLabelDiagnostics()
        cls.oof, cls.research, cls.outcomes, cls.market = synthetic_inputs()
        cls.labels = cls.service.build_executable_label_dataset(
            cls.oof,
            cls.research,
            cls.outcomes,
        )
        cls.path = cls.service.build_return_path_frame(
            cls.oof,
            cls.outcomes,
            cls.market,
            cls.research,
        )

    def test_01_entry_is_t_plus_one_open(self) -> None:
        row = self.path.iloc[0]
        self.assertEqual(
            pd.Timestamp(row["day1_date"]).date().isoformat(),
            "2026-07-01",
        )
        expected = 100.005
        self.assertAlmostEqual(float(row["entry_open"]), expected)

    def test_02_horizon_exit_dates_have_no_off_by_one(self) -> None:
        row = self.path.iloc[0]
        dates = pd.bdate_range("2026-06-30", periods=11)
        for horizon in (1, 3, 5, 10):
            with self.subTest(horizon=horizon):
                self.assertEqual(
                    pd.Timestamp(row[f"day{horizon}_date"]),
                    dates[horizon],
                )

    def test_03_overnight_and_intraday_reconstruct_close_return(self) -> None:
        row = self.path.iloc[0]
        reconstructed = (
            (1.0 + row["overnight_return"])
            * (1.0 + row["entry_day_intraday_return"])
            - 1.0
        )
        actual = row["close_1"] / row["close_0"] - 1.0
        self.assertAlmostEqual(reconstructed, actual)

    def test_04_not_executable_row_has_no_label(self) -> None:
        outcomes = self.outcomes.copy()
        mask = (
            outcomes["symbol"].eq("000001.SZ")
            & outcomes["horizon"].eq(5)
        )
        outcomes.loc[mask, "outcome_status"] = "not_executable"
        outcomes.loc[mask, "validated_rule_executable"] = False
        result = self.service.build_executable_label_dataset(
            self.oof,
            self.research,
            outcomes,
        )
        row = result.loc[
            result["symbol"].eq("000001.SZ")
            & result["horizon"].eq(5)
        ].iloc[0]
        self.assertEqual(row["outcome_status"], "not_executable")
        self.assertTrue(pd.isna(row["executable_return"]))

    def test_05_pending_row_is_preserved_without_label(self) -> None:
        outcomes = self.outcomes.copy()
        mask = (
            outcomes["symbol"].eq("000002.SZ")
            & outcomes["horizon"].eq(10)
        )
        outcomes.loc[mask, "outcome_status"] = "pending"
        outcomes.loc[mask, "validated_rule_executable"] = False
        result = self.service.build_executable_label_dataset(
            self.oof,
            self.research,
            outcomes,
        )
        row = result.loc[
            result["symbol"].eq("000002.SZ")
            & result["horizon"].eq(10)
        ].iloc[0]
        self.assertEqual(row["outcome_status"], "pending")
        self.assertTrue(pd.isna(row["executable_top30"]))

    def test_06_daily_executable_cross_section_rank_is_correct(self) -> None:
        five = self.labels.loc[self.labels["horizon"].eq(5)]
        best = five.sort_values(
            "executable_return", ascending=False
        ).iloc[0]
        self.assertEqual(best["symbol"], "000060.SZ")
        self.assertEqual(best["executable_cross_section_rank"], 1)

    def test_07_top30_overlap_and_jaccard_are_correct(self) -> None:
        labels = pd.DataFrame({
            "prediction_date": ["2026-07-01"] * 4,
            "horizon": [5] * 4,
            "symbol": ["A", "B", "C", "D"],
            "executable_label_eligible": [True] * 4,
            "original_return": [4, 3, 2, 1],
            "executable_return": [4, 2, 3, 1],
            "original_top30": [1, 1, 0, 0],
            "executable_top30": [1, 0, 1, 0],
        })
        row = self.service.build_alignment_by_date(labels).iloc[0]
        self.assertEqual(row["top30_overlap_count"], 1)
        self.assertAlmostEqual(row["top30_jaccard"], 1 / 3)
        self.assertAlmostEqual(row["top30_precision"], 0.5)
        self.assertAlmostEqual(row["top30_recall"], 0.5)

    def test_08_label_and_sign_flip_counts_are_correct(self) -> None:
        labels = pd.DataFrame({
            "prediction_date": ["2026-07-01"] * 4,
            "horizon": [5] * 4,
            "symbol": ["A", "B", "C", "D"],
            "executable_label_eligible": [True] * 4,
            "original_return": [0.1, 0.2, -0.1, -0.2],
            "executable_return": [-0.1, 0.3, 0.1, -0.3],
            "original_top30": [1, 1, 0, 0],
            "executable_top30": [0, 1, 1, 0],
        })
        row = self.service.build_alignment_by_date(labels).iloc[0]
        self.assertEqual(row["top30_label_flip_count"], 2)
        self.assertEqual(row["positive_to_negative_count"], 1)
        self.assertEqual(row["negative_to_positive_count"], 1)

    def test_09_q2_and_july_period_boundaries_are_correct(self) -> None:
        dates = pd.DatetimeIndex([
            "2026-03-31",
            "2026-04-01",
            "2026-06-30",
            "2026-07-01",
            "2026-07-24",
            "2026-07-27",
        ])
        scopes = self.service.period_scopes(dates)
        self.assertEqual(
            [value.date().isoformat() for value in scopes["2026_Q2"]],
            ["2026-04-01", "2026-06-30"],
        )
        self.assertEqual(
            [
                value.date().isoformat()
                for value in scopes["diagnostic_july"]
            ],
            ["2026-07-01", "2026-07-24"],
        )

    def test_10_incremental_contributions_reconstruct_5d(self) -> None:
        error = pd.to_numeric(
            self.path["five_day_reconstruction_error"],
            errors="coerce",
        ).abs().max()
        self.assertLess(float(error), 1e-12)

    def test_11_single_stock_extreme_contribution_is_audited(self) -> None:
        path = self.path.copy()
        mask = path["rank"].eq(1)
        path.loc[mask, "open_to_close_5d"] = -2.0
        result = self.service.build_return_path_by_date(path).iloc[0]
        self.assertEqual(
            result["largest_single_stock_symbol"],
            "000001.SZ",
        )
        self.assertTrue(result["extreme_few_stocks_driven"])

    def test_12_failure_stage_classification_is_deterministic(self) -> None:
        self.assertEqual(
            self.service.classify_failure_stage({
                "overnight": -0.01,
                "entry_day": -0.01,
                "early_holding": -0.01,
                "late_holding": -0.01,
            }),
            "persistent_failure",
        )
        self.assertEqual(
            self.service.classify_failure_stage({
                "overnight": -0.08,
                "entry_day": -0.01,
                "early_holding": 0.01,
                "late_holding": -0.01,
            }),
            "overnight_gap_failure",
        )

    def test_13_next_direction_rules_are_fixed(self) -> None:
        empty = pd.DataFrame()
        self.assertEqual(
            self.service.choose_research_direction(
                label_alignment_status="low",
                failure_path_status="mixed",
                alignment_by_period=empty,
                path_by_period=empty,
            ),
            "executable_label_challenger",
        )
        self.assertEqual(
            self.service.choose_research_direction(
                label_alignment_status="high",
                failure_path_status="holding_period_concentrated",
                alignment_by_period=empty,
                path_by_period=empty,
            ),
            "holding_period_and_exit_research",
        )
        self.assertEqual(
            self.service.choose_research_direction(
                label_alignment_status="moderate",
                failure_path_status="persistent_across_horizon",
                alignment_by_period=empty,
                path_by_period=empty,
            ),
            "regime_or_sample_weighting_research",
        )

    def test_14_baseline_files_are_unchanged(self) -> None:
        expected = archived_baseline_hashes()
        actual = {
            relative: file_sha256(PROJECT_ROOT / relative)
            for relative in expected
        }
        self.assertEqual(actual, expected)

    def test_15_executable_source_files_are_unchanged(self) -> None:
        actual = {
            relative: file_sha256(PROJECT_ROOT / relative)
            for relative in EXECUTABLE_HASHES
        }
        self.assertEqual(actual, EXECUTABLE_HASHES)

    def test_16_same_input_produces_identical_labels(self) -> None:
        second = self.service.build_executable_label_dataset(
            self.oof,
            self.research,
            self.outcomes,
        )
        pd.testing.assert_frame_equal(self.labels, second)

    def test_17_unique_label_key_has_no_duplicates(self) -> None:
        self.assertEqual(
            int(self.labels.duplicated(
                ["prediction_date", "symbol", "horizon"]
            ).sum()),
            0,
        )

    def test_18_executable_return_matches_outcome_gross_return(self) -> None:
        eligible = self.labels["executable_label_eligible"]
        difference = (
            pd.to_numeric(
                self.labels.loc[eligible, "executable_return"],
                errors="coerce",
            )
            - pd.to_numeric(
                self.labels.loc[eligible, "gross_return"],
                errors="coerce",
            )
        ).abs().max()
        self.assertLess(float(difference), 1e-15)

    def test_19_pending_only_date_is_not_an_alignment_cohort(self) -> None:
        labels = pd.DataFrame({
            "prediction_date": ["2026-07-24"],
            "horizon": [5],
            "symbol": ["000001.SZ"],
            "executable_label_eligible": [False],
            "original_return": [0.1],
            "executable_return": [np.nan],
            "original_top30": [1],
            "executable_top30": [np.nan],
        })
        self.assertTrue(
            self.service.build_alignment_by_date(labels).empty
        )

    def test_20_top30_means_top_thirty_percent(self) -> None:
        five = self.labels.loc[self.labels["horizon"].eq(5)]
        self.assertEqual(int(five["executable_top30"].sum()), 18)
        self.assertEqual(int(five["original_top30"].sum()), 18)

    def test_21_stored_and_recomputed_outcomes_have_strict_parity(self) -> None:
        report = self.service.compare_outcome_contract(
            self.outcomes,
            self.outcomes.copy(),
        )
        self.assertEqual(report["outcome_contract_parity"], "passed")
        self.assertTrue(report["key_match"])
        self.assertEqual(report["gross_return_mismatch_count"], 0)

    def test_22_outcome_parity_failure_is_a_hard_stop(self) -> None:
        recomputed = self.outcomes.copy()
        recomputed.loc[0, "outcome_status"] = "pending"
        report = self.service.compare_outcome_contract(
            self.outcomes,
            recomputed,
        )
        self.assertEqual(report["outcome_contract_parity"], "failed")
        self.assertEqual(report["status_mismatch_count"], 1)
        with self.assertRaises(OutcomeContractParityError):
            self.service.require_outcome_contract_parity(report)

    def test_23_pre_july_name_is_distinct_from_design_data_end(self) -> None:
        dates = pd.DatetimeIndex([
            "2026-06-30",
            "2026-07-01",
            "2026-07-24",
        ])
        scopes = self.service.period_scopes(dates)
        self.assertEqual(
            [
                value.date().isoformat()
                for value in scopes["pre_july_history"]
            ],
            ["2026-06-30"],
        )
        self.assertEqual(
            self.service.config.challenger_design_data_end,
            "2026-07-24",
        )
        self.assertEqual(
            list(scopes["pre_design_history"]),
            list(scopes["pre_july_history"]),
        )


if __name__ == "__main__":
    unittest.main()
