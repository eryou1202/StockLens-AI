from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.cache_coverage import CacheCoverageAuditor
from src.data.cache_store import MarketDataCache
from src.dataset.ml_dataset_builder import MLDatasetBuilder
from src.ml.executable_evaluation import (
    ExecutableEvaluationConfig,
    ExecutableEvaluator,
    LocalMarketDataRepository,
)
from src.ml.shadow_historical_replay import ShadowHistoricalReplayRunner
from src.ml.shadow_manifest import file_sha256
from src.storage.sqlite_store import SQLiteSignalStore
from src.tracking.research_data_quality import (
    RecommendationFeedbackDataQuality,
    deterministic_dedup,
)
from src.tracking.sell_signal_outcome_tracker import SellSignalOutcomeTracker
from src.workflows.unified_daily_research import (
    STAGES,
    UnifiedDailyResearchWorkflow,
    WorkflowRunContext,
)


FIXED_TIME = datetime(2026, 7, 27, 12, 0, tzinfo=timezone.utc)


class ExecutableV11Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = ExecutableEvaluator(
            ExecutableEvaluationConfig(mode="smoke", smoke_date_count=2)
        )

    @staticmethod
    def _oof(
        dates: tuple[str, ...] = ("2026-01-02",),
        symbols: int = 60,
    ) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "prediction_date": prediction_date,
                "symbol": f"{rank:06d}.SZ",
                "prediction_timing": "after_close",
                "model_score": 1 - rank / 1000,
                "rank": rank,
                "future_return_5d": 0.01,
            }
            for prediction_date in dates
            for rank in range(1, symbols + 1)
        ])

    @staticmethod
    def _market(
        symbols: int = 60,
        periods: int = 10,
        *,
        start: str = "2026-01-05",
        provider: str = "baostock",
        adjustment: str = "qfq",
    ) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "symbol": f"{rank:06d}.SZ",
                "trade_time": trade_date,
                "frequency": "1d",
                "adjust_type": adjustment,
                "open": 10.0 + rank,
                "high": 11.0 + rank,
                "low": 9.0 + rank,
                "close": 10.1 + rank + offset / 10,
                "pre_close": 10.0 + rank,
                "volume": 1000,
                "amount": 10000,
                "trade_status": "1",
                "limit_status": "normal",
                "provider": provider,
            }
            for rank in range(1, symbols + 1)
            for offset, trade_date in enumerate(
                pd.bdate_range(start, periods=periods)
            )
        ])

    def test_01_latest_10d_pending_does_not_block_earlier_horizons(self) -> None:
        oof = self._oof(("2026-01-02", "2026-01-14"), symbols=1)
        outcomes = self.evaluator.evaluate_symbol_outcomes(
            oof, self._market(symbols=1, periods=10)
        )
        audit = {}
        self.evaluator._update_audit_from_outcomes(audit, outcomes)
        self.assertTrue(audit["any_historical_replay_allowed"])
        self.assertGreater(audit["evaluable_oof_row_count_by_horizon"]["1"], 0)
        self.assertGreater(audit["pending_prediction_date_count_by_horizon"]["10"], 0)

    def test_02_each_horizon_matures_independently(self) -> None:
        outcomes = self.evaluator.evaluate_symbol_outcomes(
            self._oof(symbols=1), self._market(symbols=1, periods=4)
        ).set_index("horizon")
        self.assertEqual(outcomes.loc[1, "outcome_status"], "completed")
        self.assertEqual(outcomes.loc[3, "outcome_status"], "completed")
        self.assertEqual(outcomes.loc[5, "outcome_status"], "pending")
        self.assertEqual(outcomes.loc[10, "outcome_status"], "pending")

    def test_03_pending_and_missing_market_data_are_distinct(self) -> None:
        market = self._market(symbols=2, periods=10)
        market = market.loc[~(
            market["symbol"].eq("000002.SZ")
            & market["trade_time"].eq(pd.Timestamp("2026-01-09"))
        )]
        outcomes = self.evaluator.evaluate_symbol_outcomes(
            self._oof(symbols=2), market
        )
        missing = outcomes.loc[
            outcomes["symbol"].eq("000002.SZ")
            & outcomes["horizon"].eq(5)
        ].iloc[0]
        self.assertEqual(missing["outcome_status"], "missing_market_data")

    def test_04_multiple_cache_directories_combine_by_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "first"
            second = Path(temporary) / "second"
            first.mkdir()
            second.mkdir()
            self._market(symbols=1).to_csv(first / "000001_SZ.csv", index=False)
            frame = self._market(symbols=2)
            frame.loc[frame["symbol"].eq("000002.SZ")].to_csv(
                second / "000002_SZ.csv", index=False
            )
            repository = LocalMarketDataRepository([first, second])
            _, summary = repository.build_coverage_index(
                ["000001.SZ", "000002.SZ"],
                start_date="2026-01-05",
                end_date="2026-01-16",
            )
            self.assertEqual(
                summary["combined_source_coverage"]["covered_symbol_count"], 2
            )

    def test_05_combined_coverage_can_exceed_each_single_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            roots = [Path(temporary) / value for value in ("a", "b")]
            for root in roots:
                root.mkdir()
            self._market(symbols=1).to_csv(
                roots[0] / "000001_SZ.csv", index=False
            )
            second = self._market(symbols=2)
            second.loc[second["symbol"].eq("000002.SZ")].to_csv(
                roots[1] / "000002_SZ.csv", index=False
            )
            _, summary = LocalMarketDataRepository(roots).build_coverage_index(
                ["000001.SZ", "000002.SZ"],
                start_date="2026-01-05",
                end_date="2026-01-16",
            )
            per_directory = summary["single_source_coverage"]["per_directory"]
            self.assertTrue(all(item["covered_symbol_count"] == 1 for item in per_directory))
            self.assertEqual(summary["combined_source_coverage"]["covered_symbol_count"], 2)

    def test_06_provider_or_adjustment_mismatch_is_not_merged(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            roots = [Path(temporary) / value for value in ("a", "b")]
            for root in roots:
                root.mkdir()
            self._market(symbols=1, provider="akshare").to_csv(
                roots[0] / "000001_SZ.csv", index=False
            )
            self._market(symbols=1, adjustment="hfq").to_csv(
                roots[1] / "000001_SZ.csv", index=False
            )
            _, summary = LocalMarketDataRepository(roots).build_coverage_index(
                ["000001.SZ"],
                start_date="2026-01-05",
                end_date="2026-01-16",
            )
            self.assertEqual(summary["combined_source_coverage"]["covered_symbol_count"], 0)

    def _policy_outcomes(self) -> pd.DataFrame:
        rows = []
        for rank in range(1, 61):
            executable = rank > 2
            rows.append({
                "prediction_date": "2026-01-02",
                "horizon": 5,
                "symbol": f"{rank:06d}.SZ",
                "rank": rank,
                "gross_return": 0.10,
                "net_return": 0.096,
                "strict_executable": executable,
                "permissive_executable": executable,
                "outcome_status": "completed" if executable else "not_executable",
                "execution_status": "executed" if executable else "not_executable",
            })
        return pd.DataFrame(rows)

    def test_07_no_replacement_keeps_topk_denominator(self) -> None:
        policies = self.evaluator.evaluate_portfolio_policies(
            self._policy_outcomes()
        )
        row = policies.loc[
            policies["tradability_mode"].eq("strict")
            & policies["portfolio_policy"].eq("no_replacement_cash")
            & policies["top_k"].eq(20)
        ].iloc[0]
        self.assertAlmostEqual(row["gross_return"], 0.09)
        self.assertEqual(row["planned_position_count"], 20)

    def test_08_unfilled_positions_are_zero_return_cash(self) -> None:
        row = self.evaluator.evaluate_portfolio_policies(
            self._policy_outcomes()
        ).loc[lambda frame:
            frame["tradability_mode"].eq("strict")
            & frame["portfolio_policy"].eq("no_replacement_cash")
            & frame["top_k"].eq(20)
        ].iloc[0]
        self.assertEqual(row["cash_position_count"], 2)
        self.assertAlmostEqual(row["cash_weight"], 0.1)

    def test_09_next_ranked_replacement_uses_rank_order(self) -> None:
        row = self.evaluator.evaluate_portfolio_policies(
            self._policy_outcomes()
        ).loc[lambda frame:
            frame["tradability_mode"].eq("strict")
            & frame["portfolio_policy"].eq("next_ranked_replacement")
            & frame["top_k"].eq(20)
        ].iloc[0]
        self.assertEqual(row["replacement_count"], 2)
        self.assertTrue(row["final_holdings"].endswith("000022.SZ"))

    def test_10_conditional_executed_only_is_not_primary(self) -> None:
        policies = self.evaluator.evaluate_portfolio_policies(
            self._policy_outcomes()
        )
        conditional = policies.loc[
            policies["portfolio_policy"].eq("conditional_executed_only")
        ]
        self.assertFalse(conditional["is_primary_policy"].any())

    def test_11_turnover_changes_portfolio_cost(self) -> None:
        outcomes = pd.concat([
            self._policy_outcomes(),
            self._policy_outcomes().assign(prediction_date="2026-01-05"),
        ])
        rows = self.evaluator.evaluate_portfolio_policies(outcomes).loc[
            lambda frame:
            frame["tradability_mode"].eq("strict")
            & frame["portfolio_policy"].eq("no_replacement_cash")
            & frame["top_k"].eq(20)
        ]
        self.assertGreater(rows.iloc[0]["total_transaction_cost"], 0)
        self.assertEqual(rows.iloc[1]["total_transaction_cost"], 0)

    def test_12_overlapping_5d_has_no_valid_drawdown(self) -> None:
        by_date = pd.DataFrame([
            {
                "prediction_date": value,
                "horizon": 5,
                "permissive_top20_net_return": 0.01,
                **{
                    f"{mode}_top{top}_{metric}": 0.01
                    for mode in ("strict", "permissive")
                    for top in (10, 20, 50)
                    for metric in (
                        "gross_return", "net_return",
                        "gross_excess_vs_outside",
                        "net_excess_vs_outside", "turnover",
                        "transaction_cost",
                    )
                },
            }
            for value in pd.bdate_range("2026-01-01", periods=6).strftime("%Y-%m-%d")
        ])
        periods = self.evaluator.evaluate_by_period(by_date)
        full = periods.loc[
            periods["period"].eq("full_history")
            & periods["horizon"].eq(5)
        ].iloc[0]
        self.assertTrue(full["overlapping_forward_return_drawdown_invalid"])
        self.assertTrue(pd.isna(full["permissive_top20_max_drawdown"]))

    def test_13_weekly_has_cost_excess_equity_and_drawdown(self) -> None:
        outcomes = self.evaluator.evaluate_symbol_outcomes(
            self._oof(symbols=60), self._market()
        )
        weekly = self.evaluator.evaluate_by_week(outcomes)
        for field in (
            "selection_date", "entry_date", "exit_date", "top20_gross_return",
            "top20_net_return", "outside_return", "turnover",
            "transaction_cost", "equity", "drawdown",
            "completed_position_count", "cash_weight",
        ):
            self.assertIn(field, weekly)

    def test_14_missing_index_does_not_block_outside_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._market(symbols=1).to_csv(root / "000001_SZ.csv", index=False)
            audit, _ = self.evaluator.audit_data(
                self._oof(symbols=1),
                root / "oof.csv",
                LocalMarketDataRepository(root),
            )
            self.assertFalse(audit["benchmark_data_available"])
            self.assertTrue(audit["any_historical_replay_allowed"])


class DedupDatasetV11Tests(unittest.TestCase):
    def test_15_missing_dates_are_not_merged(self) -> None:
        frame = pd.DataFrame([
            {"id": "a", "as_of_date": None, "symbol": "000001.SZ"},
            {"id": "b", "as_of_date": None, "symbol": "000001.SZ"},
        ])
        dedup, audit, summary = deterministic_dedup(frame)
        self.assertTrue(dedup.empty)
        self.assertEqual(summary["invalid_key_row_count"], 2)
        self.assertEqual(len(audit), 2)

    def _database(self, root: Path) -> Path:
        database = root / "signals.sqlite"
        SQLiteSignalStore(str(database))
        return database

    def test_16_date_recovers_through_stable_signal_id(self) -> None:
        snapshots = pd.DataFrame([{
            "id": 7,
            "symbol": "000001.SZ",
            "as_of_time": "2026-07-24T15:00:00",
            "created_at": "2026-07-24T15:00:00",
        }])
        feedback = pd.DataFrame([{
            "signal_id": "7",
            "symbol": "000001.SZ",
            "as_of_time": None,
        }])
        prepared = RecommendationFeedbackDataQuality._prepare(
            feedback, "signal_feedback", snapshots
        )
        self.assertEqual(prepared.loc[0, "dedup_key_status"], "recovered")
        self.assertEqual(prepared.loc[0, "as_of_date"], "2026-07-24")

    def test_16b_mixed_iso_precision_remains_valid(self) -> None:
        prepared = RecommendationFeedbackDataQuality._prepare(
            pd.DataFrame([
                {
                    "signal_id": "1",
                    "symbol": "000001.SZ",
                    "as_of_time": "2026-07-24T15:00:00.123456",
                },
                {
                    "signal_id": "2",
                    "symbol": "000002.SZ",
                    "as_of_time": "2026-07-24T15:00:00",
                },
            ]),
            "signal_feedback",
            pd.DataFrame(),
        )
        self.assertTrue(prepared["dedup_key_status"].eq("valid").all())

    def test_17_unrecoverable_row_is_invalid(self) -> None:
        prepared = RecommendationFeedbackDataQuality._prepare(
            pd.DataFrame([{
                "signal_id": "missing",
                "symbol": "000001.SZ",
                "as_of_time": None,
            }]),
            "signal_feedback",
            pd.DataFrame(),
        )
        self.assertEqual(prepared.loc[0, "dedup_key_status"], "invalid")

    def test_18_semantic_collision_is_not_auto_deduped(self) -> None:
        frame = pd.DataFrame([
            {
                "signal_id": value,
                "as_of_date": "2026-07-24",
                "as_of_time": f"2026-07-24T15:0{index}:00",
                "symbol": "000001.SZ",
                "dedup_key_status": "valid",
            }
            for index, value in enumerate(("a", "b"))
        ])
        dedup, audit, summary = deterministic_dedup(frame)
        self.assertTrue(dedup.empty)
        self.assertEqual(summary["semantic_collision_group_count"], 1)
        self.assertTrue(audit["group_classification"].eq("semantic_collision").all())

    def test_19_different_signal_ids_do_not_cross_join(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = self._database(root)
            connection = sqlite3.connect(database)
            try:
                connection.executemany(
                    "INSERT INTO signal_snapshots "
                    "(symbol, as_of_time, final_level, final_score, final_decision_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        ("000001.SZ", "2026-07-24T15:00:00", "watch", 1, "{}"),
                        ("000001.SZ", "2026-07-24T15:30:00", "watch", 2, "{}"),
                    ],
                )
                ids = [row[0] for row in connection.execute(
                    "SELECT id FROM signal_snapshots ORDER BY id"
                )]
                connection.executemany(
                    "INSERT INTO signal_feedback "
                    "(signal_id, symbol, as_of_time, future_return_5d, "
                    "feedback_status, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (str(ids[0]), "000001.SZ", "2026-07-24T15:00:00", 0.01, "complete", "2026-07-24T16:00:00", "2026-07-24T16:00:00"),
                        (str(ids[1]), "000001.SZ", "2026-07-24T15:30:00", 0.02, "complete", "2026-07-24T16:30:00", "2026-07-24T16:30:00"),
                    ],
                )
                connection.commit()
            finally:
                connection.close()
            frame = MLDatasetBuilder(str(database)).build(root / "dataset.csv")
            self.assertEqual(frame["future_return_5d"].tolist(), [0.01, 0.02])
            self.assertTrue(frame["join_method"].eq("signal_id").all())

    def test_20_date_symbol_fallback_requires_unique_semantics(self) -> None:
        builder = MLDatasetBuilder("unused")
        snapshots = [{
            "id": 1,
            "symbol": "000001.SZ",
            "as_of_time": "2026-07-24T15:00:00",
            "final_level": "watch",
            "final_score": 1,
            "final_decision_json": "{}",
        }]
        feedback = [{
            "id": 2,
            "signal_id": "legacy",
            "symbol": "000001.SZ",
            "as_of_time": "2026-07-24T15:10:00",
            "future_return_5d": 0.01,
        }]
        joined, _ = builder._associate_rows(snapshots, feedback)
        self.assertEqual(joined[0]["join_method"], "validated_date_symbol_fallback")

    def test_21_builder_default_does_not_create_database(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "missing.sqlite"
            MLDatasetBuilder(str(database))
            self.assertFalse(database.exists())

    def test_22_read_only_build_preserves_sqlite_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = self._database(root)
            before = file_sha256(database)
            MLDatasetBuilder(str(database)).build(root / "dataset.csv")
            self.assertEqual(before, file_sha256(database))

    def test_23_invalid_dedup_contract_is_rejected(self) -> None:
        builder = MLDatasetBuilder("unused", source_row_mode="dedup")
        snapshots = [
            {
                "id": index,
                "symbol": "000001.SZ",
                "as_of_time": f"2026-07-24T15:0{index}:00",
                "final_level": "watch",
                "final_score": index,
                "final_decision_json": "{}",
            }
            for index in (1, 2)
        ]
        with self.assertRaisesRegex(ValueError, "contract_valid=false"):
            builder._associate_rows(snapshots, [])


class SellReplayCacheV11Tests(unittest.TestCase):
    def test_24_sell_counts_distinguish_existing_and_present(self) -> None:
        summary = SellSignalOutcomeTracker.empty_update_summary()
        self.assertIn("signals_existing_before_collection_count", summary)
        self.assertIn("signals_present_after_collection_count", summary)
        self.assertIn("eligible_outcome_rows_evaluated_count", summary)

    def test_25_dry_run_has_would_change_without_database_change(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            tracker = SellSignalOutcomeTracker(
                Path(temporary) / "signals.sqlite"
            )
            record = {"signal_id": "a", "status_1d": "pending"}
            updates = {"status_1d": "completed"}
            self.assertTrue(tracker._updates_would_change(record, updates))
            self.assertFalse(tracker._apply_updates(record, updates, True))

    @staticmethod
    def _replay_predictions(dates: int = 6) -> pd.DataFrame:
        rows = []
        for prediction_date in pd.bdate_range(
            "2026-07-01", periods=dates
        ).strftime("%Y-%m-%d"):
            for rank in range(1, 61):
                rows.append({
                    "shadow_batch_id": "batch",
                    "run_type": "historical_replay",
                    "prediction_date": prediction_date,
                    "prediction_timing": "after_close",
                    "symbol": f"{rank:06d}.SZ",
                    "model_score": 1 - rank / 100,
                    "rank": rank,
                    **{
                        f"future_return_{horizon}d": 0.01
                        for horizon in (1, 3, 5, 10)
                    },
                })
        return pd.DataFrame(rows)

    def test_26_replay_transaction_cost_follows_turnover(self) -> None:
        runner = ShadowHistoricalReplayRunner()
        portfolio = runner._build_portfolio(self._replay_predictions(2), 20)
        one = portfolio.loc[portfolio["horizon"].eq(5)]
        self.assertGreater(one.iloc[0]["transaction_cost"], 0)
        self.assertEqual(one.iloc[1]["transaction_cost"], 0)

    def test_27_multiwindow_oof_is_not_instance_strict(self) -> None:
        frame = self._replay_predictions(2)
        frame["train_start_date"] = "2025-01-01"
        frame["train_end_date"] = frame["prediction_date"]
        windows = ShadowHistoricalReplayRunner._window_manifests(frame, "batch")
        self.assertGreater(len(windows), 1)
        self.assertFalse(any(
            item["model_instance_strict_comparable"] for item in windows
        ))

    def test_28_window_manifest_identity_is_deterministic(self) -> None:
        frame = self._replay_predictions(2).assign(
            train_start_date="2025-01-01",
            train_end_date="2026-06-30",
        )
        first = ShadowHistoricalReplayRunner._window_manifests(frame, "batch")
        second = ShadowHistoricalReplayRunner._window_manifests(frame, "batch")
        self.assertEqual(first, second)

    def test_29_pending_replay_outcome_is_not_completed_performance(self) -> None:
        frame = self._replay_predictions(2)
        frame.loc[
            frame["prediction_date"].eq(frame["prediction_date"].max()),
            "future_return_10d",
        ] = None
        outcomes = ShadowHistoricalReplayRunner._build_outcomes(frame)
        latest = outcomes.loc[
            outcomes["horizon"].eq(10)
            & outcomes["prediction_date"].eq(frame["prediction_date"].max())
        ]
        self.assertTrue(latest["outcome_status"].eq("pending").all())

    def test_30_replay_equity_uses_only_nonoverlapping_rows(self) -> None:
        portfolio = ShadowHistoricalReplayRunner()._build_portfolio(
            self._replay_predictions(6), 20
        )
        five = portfolio.loc[portfolio["horizon"].eq(5)]
        self.assertEqual(five["non_overlapping_equity"].notna().sum(), 2)
        self.assertTrue(
            five["overlapping_forward_return_drawdown_invalid"].all()
        )

    def test_31_unsorted_legacy_file_uses_true_min_max(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.csv"
            pd.DataFrame({
                "symbol": ["000001.SZ"] * 3,
                "trade_time": ["2026-01-03", "2026-01-01", "2026-01-02"],
            }).to_csv(path, index=False)
            bounds = CacheCoverageAuditor._file_bounds(path)
            self.assertEqual(bounds[0].date().isoformat(), "2026-01-01")
            self.assertEqual(bounds[1].date().isoformat(), "2026-01-03")

    def test_32_internal_duplicate_dates_are_detected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.csv"
            pd.DataFrame({
                "symbol": ["000001.SZ"] * 2,
                "trade_time": ["2026-01-01", "2026-01-01"],
            }).to_csv(path, index=False)
            integrity = CacheCoverageAuditor._file_integrity(path)
            self.assertEqual(integrity["duplicate_key_count"], 2)

    def test_33_multidirectory_index_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            roots = [Path(temporary) / value for value in ("a", "b")]
            for root in roots:
                root.mkdir()
                ExecutableV11Tests._market(symbols=1).to_csv(
                    root / "000001_SZ.csv", index=False
                )
            repository = LocalMarketDataRepository(roots)
            first, first_summary = repository.build_coverage_index(
                ["000001.SZ"],
                start_date="2026-01-05",
                end_date="2026-01-16",
            )
            second, second_summary = repository.build_coverage_index(
                ["000001.SZ"],
                start_date="2026-01-05",
                end_date="2026-01-16",
            )
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(first_summary, second_summary)

    def test_34_daily_missing_ranges_have_day_boundaries(self) -> None:
        ranges = MarketDataCache._missing_ranges(
            pd.Timestamp("2026-01-01").to_pydatetime(),
            pd.Timestamp("2026-01-10").to_pydatetime(),
            pd.Timestamp("2026-01-03").to_pydatetime(),
            pd.Timestamp("2026-01-07").to_pydatetime(),
            frequency="1d",
        )
        self.assertEqual(ranges[0][1].date().isoformat(), "2026-01-02")
        self.assertEqual(ranges[1][0].date().isoformat(), "2026-01-08")


class WorkflowV11Tests(unittest.TestCase):
    @staticmethod
    def _workflow(root: Path, runner=None) -> UnifiedDailyResearchWorkflow:
        return UnifiedDailyResearchWorkflow(
            project_root=root,
            clock=lambda: FIXED_TIME,
            stage_runner=runner,
        )

    @staticmethod
    def _context(root: Path) -> WorkflowRunContext:
        return WorkflowRunContext(
            profile="after-close",
            as_of="2026-07-27",
            run_id="run",
            project_root=root,
            dry_run=True,
            stage_output_path=root / "outputs",
        )

    def test_35_as_of_is_propagated_to_supported_commands(self) -> None:
        command = UnifiedDailyResearchWorkflow._command_for(
            STAGES["sell_outcome_update"], self._context(Path("."))
        )
        self.assertIn("2026-07-27", command)

    def test_36_executable_audit_command_is_repeatable(self) -> None:
        command = UnifiedDailyResearchWorkflow._command_for(
            STAGES["executable_evaluation_update"], self._context(Path("."))
        )
        self.assertIn("--overwrite", command)

    def test_37_dry_run_existing_artifact_is_not_generated_this_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "artifact.json"
            path.write_text(json.dumps({"as_of": "2026-07-27"}), encoding="utf-8")
            record = self._workflow(root)._artifact_record(
                path, "skipped", "2026-07-27", "stage", root / "run"
            )
            self.assertEqual(record["artifact_status"], "existing_current")

    def test_38_skipped_stage_does_not_claim_generation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = self._workflow(root).run(
                profile="offline-research",
                dry_run=True,
                output_dir="workflow",
                run_id="dry",
            )
            self.assertEqual(
                result["stage_results"]["tracking_data_quality"]["status"],
                "skipped",
            )

    def test_39_five_day_readiness_uses_dataset_trading_dates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset.csv"
            pd.DataFrame({
                "as_of_date": pd.bdate_range(
                    "2026-07-01", periods=10
                ).strftime("%Y-%m-%d")
            }).to_csv(dataset, index=False)
            readiness = self._workflow(root)._five_day_readiness(
                {
                    "dataset_path": str(dataset),
                    "dataset_max_date": "2026-07-14",
                },
                {},
                "five-day-review",
                "2026-07-14",
                root,
            )
            self.assertIn("new_trading_date_count", readiness)
            self.assertIn("new_mature_5d_cohort_count", readiness)

    def test_40_unimplemented_hook_blocks_five_day_readiness(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            readiness = self._workflow(Path(temporary))._five_day_readiness(
                {"dataset_path": None, "dataset_max_date": "2026-07-24"},
                {},
                "five-day-review",
                "2026-07-27",
                Path(temporary),
            )
            self.assertEqual(
                readiness["status"], "blocked_by_unimplemented_stages"
            )

    def test_41_online_update_flag_comes_from_stage_results(self) -> None:
        self.assertTrue(UnifiedDailyResearchWorkflow._online_update_executed({
            "sell_outcome_update": {"status": "success"}
        }))
        self.assertFalse(UnifiedDailyResearchWorkflow._online_update_executed({
            "sell_outcome_update": {"status": "skipped"}
        }))

    def test_42_module_blocker_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self._workflow(Path(temporary)).run(
                profile="five-day-review",
                dry_run=True,
                output_dir="workflow",
                run_id="blocked",
            )
            self.assertTrue(result["summary"]["blocked_items"])

    def test_43_resume_keeps_profile_and_as_of_context(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workflow = self._workflow(root, lambda spec, context: {"status": "success"})
            workflow.run(
                profile="offline-research",
                as_of="2026-07-27",
                stages=("preflight", "tracking_data_quality"),
                dry_run=False,
                output_dir="workflow",
                run_id="resume",
            )
            resumed = workflow.run(
                profile="offline-research",
                as_of="2026-07-27",
                stages=("preflight", "tracking_data_quality"),
                dry_run=False,
                resume=True,
                output_dir="workflow",
            )
            self.assertEqual(resumed["manifest"]["as_of"], "2026-07-27")
            self.assertEqual(resumed["manifest"]["profile"], "offline-research")


if __name__ == "__main__":
    unittest.main()
