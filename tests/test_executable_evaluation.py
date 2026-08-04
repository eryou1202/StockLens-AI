from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.ml.executable_evaluation import (
    ExecutableEvaluationConfig,
    ExecutableEvaluator,
    LocalMarketDataRepository,
)
from src.ml.shadow_manifest import file_sha256


class ExecutableEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = ExecutableEvaluator(
            ExecutableEvaluationConfig(mode="smoke", smoke_date_count=2)
        )

    @staticmethod
    def _oof(symbols: int = 1, dates: tuple[str, ...] = ("2026-01-02",)) -> pd.DataFrame:
        rows = []
        for prediction_date in dates:
            for rank in range(1, symbols + 1):
                rows.append({
                    "prediction_date": prediction_date,
                    "symbol": f"{rank:06d}.SZ",
                    "prediction_timing": "after_close",
                    "model_score": 1.0 - rank / 1000,
                    "rank": rank,
                    "future_return_5d": rank / 10000,
                })
        return pd.DataFrame(rows)

    @staticmethod
    def _market(
        symbols: int = 1,
        *,
        missing_open: bool = False,
        trade_status: str | None = "1",
        limit_status: str | None = "normal",
    ) -> pd.DataFrame:
        dates = pd.bdate_range("2026-01-05", periods=10)
        rows = []
        for rank in range(1, symbols + 1):
            for offset, trade_date in enumerate(dates):
                rows.append({
                    "trade_date": trade_date,
                    "symbol": f"{rank:06d}.SZ",
                    "open": None if missing_open and offset == 0 else 10.0 + rank,
                    "close": 10.5 + rank + offset,
                    "high": 11.0 + rank + offset,
                    "low": 9.5 + rank,
                    "pre_close": 10.0 + rank,
                    "volume": 1000,
                    "amount": 10000,
                    "trade_status": trade_status,
                    "limit_status": limit_status,
                    "provider": "synthetic",
                })
        return pd.DataFrame(rows)

    def test_01_t_signal_maps_to_next_trading_day_open(self) -> None:
        outcomes = self.evaluator.evaluate_symbol_outcomes(
            self._oof(), self._market()
        )
        one = outcomes.loc[outcomes["horizon"].eq(1)].iloc[0]
        self.assertEqual(one["entry_date"], "2026-01-05")
        self.assertEqual(one["entry_price"], 11.0)
        self.assertEqual(one["entry_price_source"], "local_market_open")

    def test_02_horizon_exit_dates_have_no_off_by_one(self) -> None:
        outcomes = self.evaluator.evaluate_symbol_outcomes(
            self._oof(), self._market()
        ).set_index("horizon")
        self.assertEqual(outcomes.loc[1, "exit_date"], "2026-01-05")
        self.assertEqual(outcomes.loc[3, "exit_date"], "2026-01-07")
        self.assertEqual(outcomes.loc[5, "exit_date"], "2026-01-09")
        self.assertEqual(outcomes.loc[10, "exit_date"], "2026-01-16")

    def test_03_missing_open_is_not_fabricated(self) -> None:
        one = self.evaluator.evaluate_symbol_outcomes(
            self._oof(), self._market(missing_open=True)
        ).iloc[0]
        self.assertEqual(one["execution_reason"], "missing_open")
        self.assertTrue(one["entry_missing_price"])
        self.assertTrue(pd.isna(one["gross_return"]))

    def test_04_suspension_is_not_executable(self) -> None:
        one = self.evaluator.evaluate_symbol_outcomes(
            self._oof(), self._market(trade_status="0")
        ).iloc[0]
        self.assertEqual(one["execution_status"], "not_executable")
        self.assertEqual(one["execution_reason"], "suspended")
        self.assertTrue(one["entry_suspended"])

    def test_05_unknown_limit_status_stays_unknown(self) -> None:
        one = self.evaluator.evaluate_symbol_outcomes(
            self._oof(), self._market(limit_status=None)
        ).iloc[0]
        self.assertEqual(one["execution_status"], "unknown")
        self.assertEqual(one["execution_reason"], "unknown_limit_status")
        self.assertFalse(one["strict_executable"])
        self.assertTrue(one["permissive_executable"])

    def test_06_strict_and_permissive_metrics_are_separate(self) -> None:
        outcomes = self.evaluator.evaluate_symbol_outcomes(
            self._oof(symbols=60),
            self._market(symbols=60, limit_status=None),
        )
        by_date = self.evaluator.evaluate_by_date(outcomes)
        five = by_date.loc[by_date["horizon"].eq(5)].iloc[0]
        self.assertEqual(five["strict_executable_count"], 0)
        self.assertEqual(five["permissive_executable_count"], 60)
        self.assertEqual(five["strict_top20_net_return"], 0.0)
        self.assertTrue(pd.isna(
            five["strict_conditional_executed_only_top20_net_return"]
        ))
        self.assertFalse(pd.isna(five["permissive_top20_net_return"]))

    def test_07_transaction_cost_uses_existing_round_trip_rate(self) -> None:
        one = self.evaluator.evaluate_symbol_outcomes(
            self._oof(), self._market()
        ).loc[lambda frame: frame["horizon"].eq(1)].iloc[0]
        self.assertAlmostEqual(one["total_cost"], 0.004)
        self.assertAlmostEqual(
            one["net_return"], one["gross_return"] - 0.004
        )

    def test_08_topk_and_outside_top50_are_cumulative(self) -> None:
        outcomes = self.evaluator.evaluate_symbol_outcomes(
            self._oof(symbols=60), self._market(symbols=60)
        )
        five = self.evaluator.evaluate_by_date(outcomes).loc[
            lambda frame: frame["horizon"].eq(5)
        ].iloc[0]
        self.assertEqual(five["strict_top10_executable_count"], 10)
        self.assertEqual(five["strict_top20_executable_count"], 20)
        self.assertEqual(five["strict_top50_executable_count"], 50)
        self.assertIsNotNone(five["strict_outside_top50_net_return"])

    def test_09_weekly_entry_exit_mismatch_is_rejected(self) -> None:
        outcomes = self.evaluator.evaluate_symbol_outcomes(
            self._oof(symbols=2), self._market(symbols=2)
        )
        five_mask = outcomes["horizon"].eq(5)
        outcomes.loc[five_mask & outcomes["rank"].eq(2), "entry_date"] = "2026-01-06"
        with self.assertRaisesRegex(ValueError, "not aligned"):
            self.evaluator.evaluate_by_week(outcomes)

    def test_10_non_overlapping_five_day_cohorts_start_at_zero(self) -> None:
        dates = pd.bdate_range("2026-01-01", periods=11).strftime("%Y-%m-%d")
        rows = []
        for prediction_date in dates:
            row = {
                "prediction_date": prediction_date,
                "horizon": 5,
                "permissive_top20_net_return": 0.01,
            }
            for mode in ("strict", "permissive"):
                for top in (10, 20, 50):
                    for metric in (
                        "gross_return",
                        "net_return",
                        "gross_excess_vs_outside",
                        "net_excess_vs_outside",
                        "turnover",
                        "transaction_cost",
                    ):
                        row[f"{mode}_top{top}_{metric}"] = 0.01
                row[f"{mode}_top_bottom_spread"] = 0.01
            rows.append(row)
        periods = self.evaluator.evaluate_by_period(pd.DataFrame(rows))
        selected = periods.loc[
            (periods["period"].eq("non_overlapping_5d_cohorts"))
            & periods["horizon"].eq(5),
            "selected_dates",
        ].iloc[0]
        self.assertEqual(
            selected.split("|"),
            [dates[0], dates[5], dates[10]],
        )

    def test_11_duplicate_prediction_key_is_rejected(self) -> None:
        oof = pd.concat([self._oof(), self._oof()], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            self.evaluator.evaluate_symbol_outcomes(oof, self._market())

    def test_12_close_to_close_metrics_are_named_research_only(self) -> None:
        metrics = self.evaluator._close_to_close_metrics(
            self._oof(symbols=60)
        )
        self.assertIn("not executable", metrics["return_semantics"])
        self.assertNotIn("entry_price", metrics)

    def test_13_market_contract_uses_common_symbol_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self._market().rename(columns={"trade_date": "trade_time"})
            second = first.copy()
            first["symbol"] = "000001.SZ"
            second["symbol"] = "000002.SZ"
            second = second.iloc[:-3].copy()
            first.to_csv(root / "000001_SZ.csv", index=False)
            second.to_csv(root / "000002_SZ.csv", index=False)
            audit = LocalMarketDataRepository(root).source_audit(
                root,
                ["000001.SZ", "000002.SZ"],
                "2026-01-05",
                "2026-01-16",
            )
            self.assertEqual(audit["end_date"], "2026-01-13")
            self.assertFalse(audit["prediction_max_covered"])

    def test_14_monthly_aggregation_does_not_duplicate_horizon_key(self) -> None:
        frame = pd.DataFrame({
            "prediction_date": ["2026-01-02", "2026-01-05"],
            "horizon": [5, 5],
            "strict_top20_net_return": [0.01, 0.02],
        })
        result = self.evaluator.evaluate_by_month(frame)
        self.assertEqual(list(result["horizon"]), [5])
        self.assertEqual(result.loc[0, "date_count"], 2)

    def test_15_blocked_full_run_preserves_baseline_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            oof_path = root / "unified_oof_predictions.csv"
            metadata_path = root / "unified_model_evaluation_metadata.json"
            summary_path = root / "unified_model_evaluation_summary.json"
            market_path = root / "market"
            market_path.mkdir()
            self._oof().to_csv(oof_path, index=False)
            metadata_path.write_text("{}", encoding="utf-8")
            summary_path.write_text("{}", encoding="utf-8")
            hashes = {
                path: file_sha256(path)
                for path in (oof_path, metadata_path, summary_path)
            }
            evaluator = ExecutableEvaluator(
                ExecutableEvaluationConfig(mode="full")
            )
            result = evaluator.run(
                root / "dataset.csv",
                oof_path,
                root / "output",
                market_data_path=market_path,
            )
            self.assertEqual(
                result["metadata"]["evaluation_status"], "blocked"
            )
            self.assertEqual(
                hashes,
                {
                    path: file_sha256(path)
                    for path in (oof_path, metadata_path, summary_path)
                },
            )


if __name__ == "__main__":
    unittest.main()
