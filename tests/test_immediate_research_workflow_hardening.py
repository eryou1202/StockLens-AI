from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.cache_coverage import (
    CacheRequestContract,
    evaluate_cache_coverage,
    merge_market_frames,
)
from src.dataset.ml_dataset_builder import MLDatasetBuilder
from src.ml.challenger_archive import archive_regime_interaction
from src.ml.shadow_historical_replay import (
    REQUIRED_MANIFEST_FIELDS,
    ShadowHistoricalReplayRunner,
    manifest_comparability,
)
from src.ml.shadow_manifest import file_sha256
from src.ml.shadow_manifest import atomic_write_json
from src.tracking.research_data_quality import (
    RecommendationFeedbackDataQuality,
    deterministic_dedup,
)
from src.tracking.sell_signal_outcome_tracker import SellSignalOutcomeTracker
from src.workflows.unified_daily_research import (
    PROFILES,
    STAGES,
    UnifiedDailyResearchWorkflow,
)


FIXED_TIME = datetime(2026, 7, 27, 12, 0, tzinfo=timezone.utc)


class ChallengerArchiveTests(unittest.TestCase):
    def test_01_rejected_challenger_is_archived_without_source_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary = {
                "challenger_status": "rejected",
                "challenger_design_cutoff": "2026-07-24",
                "diagnostic_period_start": "2026-07-01",
                "diagnostic_period_end": "2026-07-24",
                "challenger_config_hash": "config",
                "baseline_contract": {"dataset_hash": "dataset"},
                "acceptance": {
                    "failed_rule_ids": [
                        "recent_top20_excess_improvement",
                        "non_overlapping_5d_improvement",
                    ]
                },
            }
            files = {
                "regime_interaction_summary.json": summary,
                "regime_interaction_metadata.json": {"challenger_version": "v1"},
                "challenger_config_hash.json": {
                    "challenger_config_hash": "config"
                },
                "interaction_spec.json": {"interactions": []},
                "acceptance_spec.json": {"rules": []},
            }
            for name, value in files.items():
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            before = {
                name: file_sha256(root / name)
                for name in files
            }
            archived = archive_regime_interaction(
                root, archived_at=FIXED_TIME.isoformat()
            )
            self.assertEqual(archived["status"], "rejected")
            self.assertFalse(archived["eligible_for_dual_shadow_research"])
            self.assertFalse(archived["champion_replacement_allowed"])
            self.assertEqual(
                before,
                {name: file_sha256(root / name) for name in files},
            )

    def test_02_non_rejected_challenger_cannot_be_archived(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payloads = {
                "regime_interaction_summary.json": {
                    "challenger_status": "research_candidate"
                },
                "regime_interaction_metadata.json": {},
                "challenger_config_hash.json": {},
                "interaction_spec.json": {},
                "acceptance_spec.json": {},
            }
            for name, payload in payloads.items():
                (root / name).write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "status=rejected"):
                archive_regime_interaction(root)

    def test_02b_atomic_json_normalizes_python_nan(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            atomic_write_json(path, {"missing_metric": float("nan")})
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"missing_metric": None},
            )


class TrackingFeedbackDataQualityTests(unittest.TestCase):
    @staticmethod
    def _records() -> pd.DataFrame:
        return pd.DataFrame([
            {
                "id": "old",
                "as_of_date": "2026-07-24",
                "as_of_time": "2026-07-24T15:01:00",
                "updated_at": "2026-07-24T15:02:00",
                "symbol": "000001.SZ",
                "current_price": 10.0,
                "future_return_5d": None,
            },
            {
                "id": "new",
                "as_of_date": "2026-07-24",
                "as_of_time": "2026-07-24T15:01:00",
                "updated_at": "2026-07-24T16:02:00",
                "symbol": "000001.SZ",
                "current_price": 10.0,
                "future_return_5d": 0.03,
            },
            {
                "id": "other",
                "as_of_date": "2026-07-24",
                "as_of_time": "2026-07-24T15:01:00",
                "updated_at": "2026-07-24T15:03:00",
                "symbol": "000002.SZ",
                "current_price": 20.0,
                "future_return_5d": 0.01,
            },
        ])

    def test_03_dedup_key_is_symbol_and_date(self) -> None:
        dedup, _, summary = deterministic_dedup(self._records())
        self.assertEqual(summary["dedup_key"], ["as_of_date", "symbol"])
        self.assertEqual(len(dedup), 2)
        self.assertEqual(summary["removed_duplicate_count"], 1)

    def test_04_latest_valid_snapshot_wins(self) -> None:
        dedup, _, _ = deterministic_dedup(self._records())
        selected = dedup.loc[dedup["symbol"].eq("000001.SZ")].iloc[0]
        self.assertEqual(selected["id"], "new")
        self.assertEqual(selected["future_return_5d"], 0.03)

    def test_05_dedup_is_independent_of_input_order(self) -> None:
        forward, _, _ = deterministic_dedup(self._records())
        reverse, _, _ = deterministic_dedup(
            self._records().iloc[::-1].reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            forward.reset_index(drop=True),
            reverse.reset_index(drop=True),
        )

    def test_06_same_date_different_symbols_are_not_merged(self) -> None:
        dedup, _, _ = deterministic_dedup(self._records())
        self.assertEqual(set(dedup["symbol"]), {"000001.SZ", "000002.SZ"})

    def test_07_duplicate_audit_retains_all_group_rows(self) -> None:
        _, audit, summary = deterministic_dedup(self._records())
        grouped = audit.loc[audit["duplicate_group_size"].gt(1)]
        self.assertEqual(len(grouped), 2)
        self.assertEqual(summary["duplicate_group_count"], 1)

    def test_08_read_only_sqlite_audit_preserves_database(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "signals.sqlite"
            connection = sqlite3.connect(database)
            try:
                connection.execute(
                    "CREATE TABLE recommendation_tracking "
                    "(id TEXT, as_of_time TEXT, symbol TEXT, "
                    "updated_at TEXT, current_price REAL)"
                )
                connection.execute(
                    "CREATE TABLE signal_feedback "
                    "(signal_id TEXT, as_of_time TEXT, symbol TEXT, "
                    "updated_at TEXT, future_return_5d REAL)"
                )
                connection.executemany(
                    "INSERT INTO recommendation_tracking VALUES (?, ?, ?, ?, ?)",
                    [
                        ("a", "2026-07-24T15:00:00", "000001.SZ", "2026-07-24T15:01:00", 10),
                        ("b", "2026-07-24T15:00:00", "000001.SZ", "2026-07-24T15:02:00", 11),
                    ],
                )
                connection.execute(
                    "INSERT INTO signal_feedback VALUES (?, ?, ?, ?, ?)",
                    ("s", "2026-07-24T15:00:00", "000002.SZ", "2026-07-24T15:01:00", 0.01),
                )
                connection.commit()
            finally:
                connection.close()
            before = file_sha256(database)
            result = RecommendationFeedbackDataQuality(database).run(
                tracking_dir=root / "tracking",
                feedback_dir=root / "feedback",
                data_quality_dir=root / "quality",
            )
            self.assertEqual(before, file_sha256(database))
            self.assertTrue(result["database_unchanged"])
            self.assertEqual(result["duplicate_group_count"], 1)
            self.assertFalse(result["raw_records_deleted"])

    def test_08b_ml_dataset_requires_explicit_schema_init_and_safe_raw_default(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "signals.sqlite"
            MLDatasetBuilder(str(database), initialize_schema=True)
            connection = sqlite3.connect(database)
            try:
                connection.executemany(
                    "INSERT INTO signal_snapshots "
                    "(symbol, as_of_time, final_level, final_score, "
                    "final_decision_json) VALUES (?, ?, ?, ?, ?)",
                    [
                        (
                            "000001.SZ",
                            "2026-07-24T15:00:00",
                            "watch",
                            60.0,
                            "{}",
                        ),
                        (
                            "000001.SZ",
                            "2026-07-24T15:30:00",
                            "watch",
                            61.0,
                            "{}",
                        ),
                    ],
                )
                connection.executemany(
                    "INSERT INTO signal_feedback "
                    "(signal_id, symbol, as_of_time, future_return_5d, "
                    "feedback_status, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            "first",
                            "000001.SZ",
                            "2026-07-24T15:00:00",
                            0.01,
                            "complete",
                            "2026-07-25T15:00:00",
                            "2026-07-27T15:00:00",
                        ),
                        (
                            "second",
                            "000001.SZ",
                            "2026-07-24T15:30:00",
                            0.02,
                            "complete",
                            "2026-07-25T15:30:00",
                            "2026-07-26T15:30:00",
                        ),
                    ],
                )
                connection.commit()
            finally:
                connection.close()
            raw = MLDatasetBuilder(
                str(database), source_row_mode="raw"
            ).build(root / "raw.csv")
            self.assertEqual(len(raw), 2)
            self.assertEqual(raw.attrs["source_row_mode"], "raw")
            self.assertEqual(raw.attrs["database_open_mode"], "read_only")
            with self.assertRaisesRegex(ValueError, "contract_valid=false"):
                MLDatasetBuilder(
                    str(database), source_row_mode="dedup"
                ).build(root / "dedup.csv")


class CacheCoverageTests(unittest.TestCase):
    @staticmethod
    def _request(
        symbols: tuple[str, ...] = ("000001.SZ",),
        start: str = "2026-01-01",
        end: str = "2026-01-31",
        provider: str = "baostock",
        frequency: str = "1d",
    ) -> CacheRequestContract:
        return CacheRequestContract(
            provider=provider,
            asset_type="stock",
            symbols=symbols,
            start_date=start,
            end_date=end,
            frequency=frequency,
            adjustment="qfq",
            requested_fields=("symbol", "trade_time", "open", "close"),
        )

    @staticmethod
    def _cache(
        symbols: tuple[str, ...] = ("000001.SZ",),
        start: str = "2026-01-01",
        end: str = "2026-01-31",
    ) -> dict:
        return {
            "provider": "baostock",
            "asset_type": "stock",
            "symbols": list(symbols),
            "start_date": start,
            "end_date": end,
            "frequency": "1d",
            "adjustment": "qfq",
            "requested_fields": ["symbol", "trade_time", "open", "close"],
            "schema_version": "market_data_cache_v2",
        }

    def test_09_partial_symbol_coverage_is_not_full_hit(self) -> None:
        request = self._request(
            tuple(f"{value:06d}.SZ" for value in range(500))
        )
        cache = self._cache(
            tuple(f"{value:06d}.SZ" for value in range(30))
        )
        result = evaluate_cache_coverage(cache, request)
        self.assertEqual(result["cache_status"], "partial_hit")
        self.assertEqual(len(result["missing_symbols"]), 470)

    def test_10_short_date_cache_is_partial(self) -> None:
        result = evaluate_cache_coverage(
            self._cache(end="2026-01-10"),
            self._request(end="2026-01-31"),
        )
        self.assertEqual(result["cache_status"], "partial_hit")
        self.assertTrue(result["missing_date_ranges"])

    def test_11_long_date_cache_satisfies_short_request(self) -> None:
        result = evaluate_cache_coverage(
            self._cache(start="2025-01-01", end="2026-12-31"),
            self._request(start="2026-01-05", end="2026-01-10"),
        )
        self.assertEqual(result["cache_status"], "full_hit")

    def test_12_provider_and_frequency_do_not_cross_hit(self) -> None:
        provider = evaluate_cache_coverage(
            self._cache(), self._request(provider="akshare")
        )
        frequency = evaluate_cache_coverage(
            self._cache(), self._request(frequency="5m")
        )
        self.assertEqual(provider["cache_status"], "invalid")
        self.assertEqual(frequency["cache_status"], "invalid")

    def test_13_missing_fields_invalidate_cache(self) -> None:
        cache = self._cache()
        cache["requested_fields"] = ["symbol", "trade_time", "close"]
        result = evaluate_cache_coverage(cache, self._request())
        self.assertEqual(result["cache_status"], "invalid")
        self.assertEqual(result["missing_fields"], ["open"])

    def test_14_partial_merge_has_no_duplicate_keys(self) -> None:
        first = pd.DataFrame({
            "provider": ["baostock", "baostock"],
            "symbol": ["000001.SZ", "000001.SZ"],
            "trade_time": ["2026-01-01", "2026-01-02"],
            "frequency": ["1d", "1d"],
            "adjust_type": ["qfq", "qfq"],
            "close": [10, 11],
        })
        second = pd.DataFrame({
            "provider": ["baostock", "baostock"],
            "symbol": ["000001.SZ", "000001.SZ"],
            "trade_time": ["2026-01-02", "2026-01-03"],
            "frequency": ["1d", "1d"],
            "adjust_type": ["qfq", "qfq"],
            "close": [12, 13],
        })
        merged = merge_market_frames([first, second])
        self.assertEqual(len(merged), 3)
        self.assertFalse(
            merged.duplicated(
                ["provider", "symbol", "trade_time", "frequency", "adjust_type"]
            ).any()
        )
        self.assertEqual(merged.loc[1, "close"], 12)

    def test_15_legacy_manifest_is_explicit(self) -> None:
        cache = self._cache()
        cache.pop("schema_version")
        result = evaluate_cache_coverage(cache, self._request())
        self.assertEqual(result["manifest_status"], "legacy_unknown")


class ShadowHistoricalReplayTests(unittest.TestCase):
    @staticmethod
    def _write_inputs(root: Path) -> tuple[Path, Path]:
        rows = []
        for prediction_date in ("2026-07-01", "2026-07-02", "2026-07-03"):
            for rank in range(1, 61):
                rows.append({
                    "prediction_date": prediction_date,
                    "symbol": f"{rank:06d}.SZ",
                    "prediction_timing": "after_close",
                    "model_score": 1 - rank / 100,
                    "rank": rank,
                    "train_start_date": "2025-01-02",
                    "train_end_date": "2026-06-23",
                    "future_return_1d": rank / 10000,
                    "future_return_3d": rank / 9000,
                    "future_return_5d": rank / 8000,
                    "future_return_10d": rank / 7000,
                })
        oof = root / "oof.csv"
        metadata = root / "metadata.json"
        pd.DataFrame(rows).to_csv(oof, index=False)
        metadata.write_text(json.dumps({
            "dataset_hash": "dataset",
            "feature_columns": ["a", "b"],
            "target": "future_top30_5d",
            "prediction_timing": "after_close",
            "model_type": "logistic",
            "logistic_parameters": {"class_weight": "balanced"},
            "universe_mode": "fixed_liquid500",
        }), encoding="utf-8")
        return oof, metadata

    def _run(self, root: Path, **kwargs):
        oof, metadata = self._write_inputs(root)
        return ShadowHistoricalReplayRunner(clock=lambda: FIXED_TIME).run(
            oof_path=oof,
            metadata_path=metadata,
            model_name="Baseline Logistic",
            model_version="v1",
            output_dir=root / "historical_replay",
            mode="smoke",
            **kwargs,
        )

    def test_16_replay_manifest_contract_and_run_type(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self._run(Path(temporary))
            manifest = json.loads(
                Path(result["outputs"]["manifest"]).read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["run_type"], "historical_replay")
            self.assertTrue(set(REQUIRED_MANIFEST_FIELDS).issubset(manifest))
            self.assertFalse(manifest["live_shadow_written"])

    def test_17_replay_has_unique_batch_symbol_date_keys(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self._run(Path(temporary))
            predictions = pd.read_csv(result["outputs"]["predictions"])
            self.assertFalse(
                predictions.duplicated(
                    ["shadow_batch_id", "symbol", "prediction_date"]
                ).any()
            )
            self.assertEqual(result["duplicate_key_count"], 0)

    def test_18_same_contract_is_rejected_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._run(root)
            with self.assertRaises(FileExistsError):
                self._run(root)

    def test_19_overwrite_only_replaces_same_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self._run(root)
            second = self._run(root, overwrite=True)
            self.assertEqual(first["shadow_batch_id"], second["shadow_batch_id"])

    def test_20_live_output_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            oof, metadata = self._write_inputs(root)
            with self.assertRaisesRegex(ValueError, "isolated"):
                ShadowHistoricalReplayRunner().run(
                    oof_path=oof,
                    metadata_path=metadata,
                    model_name="Baseline",
                    model_version="v1",
                    output_dir=root / "live",
                )

    def test_21_legacy_unknown_is_not_strict_comparable(self) -> None:
        result = manifest_comparability({"run_type": "legacy_unknown"})
        self.assertFalse(result["strict_comparable"])
        self.assertFalse(result["legacy_configuration_inferred"])


class SellOutcomeCountSemanticsTests(unittest.TestCase):
    def test_22_new_count_fields_preserve_legacy_fields(self) -> None:
        summary = SellSignalOutcomeTracker.empty_update_summary()
        for field in (
            "processed_count",
            "rows_changed",
            "signals_scanned_count",
            "signals_new_count",
            "signals_existing_count",
            "signal_snapshots_inserted_count",
            "outcome_rows_inserted_count",
            "outcome_rows_updated_count",
            "outcome_rows_unchanged_count",
            "completed_outcomes_count",
            "pending_outcomes_count",
            "database_rows_changed_count",
            "logical_signals_changed_count",
        ):
            self.assertIn(field, summary)
            self.assertEqual(summary[field], 0)


class UnifiedWorkflowTests(unittest.TestCase):
    @staticmethod
    def _workflow(root: Path, runner=None) -> UnifiedDailyResearchWorkflow:
        return UnifiedDailyResearchWorkflow(
            project_root=root,
            clock=lambda: FIXED_TIME,
            stage_runner=runner,
        )

    def test_23_dry_run_never_calls_business_stage_runner(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            called = []

            def runner(spec):
                called.append(spec.name)
                return {"status": "success"}

            result = self._workflow(Path(temporary), runner).run(
                profile="offline-research",
                dry_run=True,
                output_dir="workflow",
                run_id="dry",
            )
            self.assertEqual(called, [])
            self.assertTrue(result["manifest"]["dry_run"])
            self.assertFalse(
                result["manifest"]["online_data_update_executed"]
            )

    def test_24_failed_dependency_blocks_downstream_stage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            def runner(spec):
                return {
                    "status": "failed" if spec.name == "dataset_update" else "success"
                }

            result = self._workflow(Path(temporary), runner).run(
                profile="after-close",
                stages=(
                    "preflight",
                    "dataset_update",
                    "baseline_prediction_or_oof_extension",
                ),
                dry_run=False,
                continue_on_error=True,
                output_dir="workflow",
                run_id="blocked",
            )
            self.assertEqual(
                result["stage_results"]["baseline_prediction_or_oof_extension"][
                    "status"
                ],
                "blocked",
            )

    def test_25_continue_on_error_runs_independent_stage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            called = []

            def runner(spec):
                called.append(spec.name)
                if spec.name == "dataset_update":
                    return {"status": "failed"}
                return {"status": "success"}

            self._workflow(Path(temporary), runner).run(
                profile="after-close",
                stages=("preflight", "dataset_update", "sell_outcome_update"),
                dry_run=False,
                continue_on_error=True,
                output_dir="workflow",
                run_id="continue",
            )
            self.assertIn("sell_outcome_update", called)

    def test_26_resume_does_not_repeat_successful_stages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_calls = []

            def first_runner(spec):
                first_calls.append(spec.name)
                return {"status": "success"}

            workflow = self._workflow(root, first_runner)
            workflow.run(
                profile="offline-research",
                as_of="2026-07-27",
                stages=("preflight", "tracking_data_quality"),
                dry_run=False,
                output_dir="workflow",
                run_id="resume",
            )
            second_calls = []

            def second_runner(spec):
                second_calls.append(spec.name)
                return {"status": "success"}

            resumed = self._workflow(root, second_runner).run(
                profile="offline-research",
                as_of="2026-07-27",
                stages=("preflight", "tracking_data_quality"),
                dry_run=False,
                resume=True,
                output_dir="workflow",
            )
            self.assertEqual(second_calls, [])
            self.assertTrue(
                resumed["stage_results"]["tracking_data_quality"][
                    "resumed_without_rerun"
                ]
            )

    def test_27_manifest_has_required_contract_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = self._workflow(Path(temporary)).run(
                profile="offline-research",
                dry_run=True,
                output_dir="workflow",
                run_id="manifest",
            )["manifest"]
            required = {
                "run_id",
                "profile",
                "as_of",
                "started_at",
                "finished_at",
                "git_commit",
                "working_tree_dirty",
                "dataset_path",
                "dataset_hash",
                "dataset_max_date",
                "baseline_metadata_hash",
                "enabled_stages",
                "skipped_stages",
                "stage_status",
                "overall_status",
            }
            self.assertTrue(required.issubset(manifest))

    def test_28_five_day_review_is_only_scheduled_in_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self._workflow(Path(temporary)).run(
                profile="five-day-review",
                dry_run=True,
                output_dir="workflow",
                run_id="five-day",
            )
            self.assertEqual(
                result["manifest"]["enabled_stages"],
                list(PROFILES["five-day-review"]),
            )
            self.assertFalse(
                result["manifest"]["future_trading_dates_fabricated"]
            )
            self.assertEqual(
                result["summary"]["five_day_review_readiness"],
                "not_ready",
            )
            self.assertEqual(
                result["stage_results"]["dataset_status_hook"]["status"],
                "blocked",
            )

    def test_29_stage_selection_is_deterministic(self) -> None:
        first = UnifiedDailyResearchWorkflow._select_stages(
            "offline-research", None, ()
        )
        second = UnifiedDailyResearchWorkflow._select_stages(
            "offline-research", None, ()
        )
        self.assertEqual(first, second)
        self.assertEqual(first, list(PROFILES["offline-research"]))

    def test_30_no_profile_contains_online_data_update(self) -> None:
        self.assertTrue(
            all("online_data_update" not in stages for stages in PROFILES.values())
        )
        self.assertNotIn("online_data_update", STAGES)


if __name__ == "__main__":
    unittest.main()
