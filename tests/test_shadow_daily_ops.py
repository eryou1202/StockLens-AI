from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.market_cache_contract import MARKET_CACHE_SCHEMA_VERSION, market_cache_file_sha256
from src.ml.daily_dataset_refresh import (
    DailyDatasetRefreshConfig,
    DailyDatasetRefreshError,
    DailyDatasetRefreshService,
    _values_equal,
    combine_daily_dataset_segments,
    inspect_historical_feature_stability,
    inspect_label_maturity,
    label_transition_audit,
    merge_daily_dataset_segments,
    repair_historical_features,
    validate_daily_dataset,
)
from src.ml.shadow_daily_ops import (
    ShadowDailyOps,
    ShadowDailyOpsConfig,
    ShadowDailyOpsDependencies,
    shadow_frontend_status,
)
from src.ml.shadow_manifest import (
    append_manifest_history,
    append_shadow_history,
    atomic_write_csv,
    atomic_write_json,
    build_shadow_manifest,
    manifest_history_values,
    write_shadow_manifest,
)
from scripts.generate_ml_shadow_signals import _latest_promotion_allowed
from scripts.update_ml_shadow_outcomes import (
    _apply_confirmed_non_trading_status,
    _dataset_label_frontiers,
    _summary,
)


class ShadowDailyOpsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.cache = self.root / "cache"
        self.daily = self.root / "daily"
        self.shadow = self.root / "shadow"
        self.quality = self.root / "quality"
        self.source = self.root / "seed.csv"
        self.symbols = ["000001.SZ", "000002.SZ"]
        self._write_seed()
        self._write_cache()
        atomic_write_json(self.root / "conflicts.json", {"still_conflicting_count": 0})
        self.calls: list[tuple[str, str]] = []

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _config(self) -> ShadowDailyOpsConfig:
        return ShadowDailyOpsConfig(
            mode="execute",
            target_date="2026-08-11",
            cache_dir=self.cache,
            daily_dataset_dir=self.daily,
            shadow_dir=self.shadow,
            source_dataset=self.source,
            data_quality_dir=self.quality,
            material_conflict_summary=self.root / "conflicts.json",
            expected_symbol_count=2,
        )

    def _write_seed(self) -> None:
        pd.DataFrame({
            "as_of_date": ["2026-07-31", "2026-07-31"],
            "symbol": self.symbols,
            "future_top30_5d": [1, 0],
            "label_error": [None, None],
        }).to_csv(self.source, index=False, encoding="utf-8-sig")

    def _write_cache(self) -> None:
        canonical = self.cache / "baostock" / "1d" / "qfq"
        canonical.mkdir(parents=True)
        for symbol in self.symbols:
            path = canonical / f"{symbol.replace('.', '_')}.csv"
            frame = pd.DataFrame({
                "symbol": [symbol, symbol, symbol],
                "trade_time": ["2026-07-31", "2026-08-10", "2026-08-11"],
                "provider": ["baostock"] * 3,
                "frequency": ["1d"] * 3,
                "adjust_type": ["qfq"] * 3,
                "open": [1.0, 1.1, 1.2],
                "high": [1.1, 1.2, 1.3],
                "low": [0.9, 1.0, 1.1],
                "close": [1.0, 1.1, 1.2],
                "pre_close": [0.9, 1.0, 1.1],
                "trade_status": ["1"] * 3,
                "is_st": [False] * 3,
            })
            frame.to_csv(path, index=False)
            atomic_write_json(path.with_suffix(".csv.manifest.json"), {
                "schema_version": MARKET_CACHE_SCHEMA_VERSION,
                "provider": "baostock",
                "frequency": "1d",
                "adjustment": "qfq",
                "symbols": [symbol],
                "file_sha256": market_cache_file_sha256(path),
            })

    def _write_daily_dataset(self, *, stale_labels: bool = False) -> Path:
        path = self.daily / "ml_research_dataset_liquid500_context_relative_daily_20260811.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        one_day_labels = [None, None] if stale_labels else [0.01, 0.02]
        frame = pd.concat([
            pd.read_csv(self.source, encoding="utf-8-sig"),
            pd.DataFrame({
                "as_of_date": ["2026-08-10", "2026-08-10", "2026-08-11", "2026-08-11"],
                "symbol": self.symbols * 2,
                "future_top30_5d": [None, None, None, None],
                "future_return_1d": [*one_day_labels, None, None],
                "future_return_3d": [None] * 4,
                "future_return_5d": [None] * 4,
                "future_return_10d": [None] * 4,
                "label_error": [None] * 4,
            }),
        ], ignore_index=True)
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def _write_historical_feature_drift_dataset(self) -> Path:
        pd.DataFrame({
            "as_of_date": ["2026-07-31", "2026-07-31"],
            "symbol": self.symbols,
            "current_price": [10.0, 20.0],
            "future_top30_5d": [1, 0],
            "label_error": [None, None],
        }).to_csv(self.source, index=False, encoding="utf-8-sig")
        path = self._write_daily_dataset()
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frame.loc[frame["as_of_date"].eq("2026-07-31"), "current_price"] = [11.0, 22.0]
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def _manifest(self, date: str, mode: str, generated_at: str | None) -> dict:
        return build_shadow_manifest(
            model_name="shadow_logistic_future_top30_5d",
            model_version="test",
            target="future_top30_5d",
            model_type="logistic",
            model_parameters={"C": 1.0},
            feature_columns=["alpha"],
            dataset_path=self.source,
            training_start_date="2026-01-01",
            training_end_date="2026-07-31",
            label_maturity_cutoff="2026-07-31",
            purge_method="trading_calendar_maturity_purge",
            purge_version="v1",
            universe_mode="fixed_liquid500",
            universe_size=2,
            prediction_timing="after_close",
            top_k_definition="cumulative ml_rank <= [10, 20, 50]",
            random_seed=42,
            prediction_date=date,
            feature_cutoff_date=date,
            generation_mode=mode,
            generated_at=generated_at,
            commit="test",
        )

    def _append_signal(self, date: str, mode: str, generated_at: str | None) -> None:
        manifest = self._manifest(date, mode, generated_at)
        manifest_id, manifest_path = write_shadow_manifest(self.shadow, manifest)
        append_manifest_history(
            self.shadow / "ml_shadow_manifest_history.csv", manifest, manifest_path
        )
        values = manifest_history_values(manifest_id, manifest)
        rows = pd.DataFrame([
            {
                "as_of_date": date,
                "symbol": symbol,
                "ml_bucket": "top10",
                "shadow_risk_level": "low",
                "shadow_action": "ml_top10_watch",
                "ml_score": 0.9 - index * 0.1,
                "ml_rank": index + 1,
                **values,
            }
            for index, symbol in enumerate(self.symbols)
        ])
        append_shadow_history(self.shadow / "ml_shadow_history.csv", rows)
        if mode == "live_shadow":
            atomic_write_csv(self.shadow / "ml_shadow_latest.csv", rows)

    def _dependencies(self, *, fail_dataset: bool = False, fail_signal: bool = False) -> ShadowDailyOpsDependencies:
        def dataset_refresh(config: ShadowDailyOpsConfig, target: str) -> dict:
            self.calls.append(("dataset", target))
            if fail_dataset:
                raise RuntimeError("synthetic dataset failure")
            return {"output_path": str(self._write_daily_dataset()), "status": "built"}

        def signal_runner(_config: ShadowDailyOpsConfig, _dataset: str, date: str, mode: str, generated_at: str | None) -> dict:
            self.calls.append(("signal", f"{mode}:{date}:{generated_at}"))
            if fail_signal:
                raise RuntimeError("synthetic signal failure")
            self._append_signal(date, mode, generated_at)
            return {"status": "generated"}

        def outcome_runner(_config: ShadowDailyOpsConfig, _dataset: str) -> dict:
            self.calls.append(("outcome", "updated"))
            history = pd.read_csv(self.shadow / "ml_shadow_history.csv", encoding="utf-8-sig")
            outcomes = history[[
                "as_of_date", "symbol", "shadow_batch_id", "manifest_id"
            ]].copy()
            outcomes["future_return_1d"] = 0.01
            outcomes["future_return_3d"] = pd.NA
            outcomes["future_return_5d"] = pd.NA
            outcomes["future_return_10d"] = pd.NA
            outcomes.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
            atomic_write_json(self.shadow / "ml_shadow_outcome_summary.json", {
                "pending_1d_count": 0,
                "pending_3d_count": len(outcomes),
                "pending_5d_count": len(outcomes),
                "pending_10d_count": len(outcomes),
            })
            return {"status": "updated"}

        return ShadowDailyOpsDependencies(
            dataset_refresh=dataset_refresh,
            signal_runner=signal_runner,
            outcome_runner=outcome_runner,
        )

    def test_01_plan_identifies_missing_daily_dataset_before_signal_generation(self) -> None:
        config = self._config()
        result = ShadowDailyOps(
            ShadowDailyOpsConfig(**{**config.__dict__, "mode": "plan"})
        ).run()
        self.assertFalse(result["dataset_ready"])
        self.assertTrue(result["target_live_generation_required"])
        self.assertTrue((Path(result["output_dir"]) / "cache_state.json").exists())
        self.assertTrue(result["workflow_ready"])
        self.assertIn("build_daily_dataset", result["planned_actions"])
        self.assertIn("generate_target_live_shadow", result["planned_actions"])

    def test_01b_plan_missing_target_cache_is_an_execute_action_not_a_hard_blocker(self) -> None:
        path = next((self.cache / "baostock" / "1d" / "qfq").glob("*.csv"))
        frame = pd.read_csv(path)
        frame = frame.loc[frame["trade_time"].ne("2026-08-11")]
        frame.to_csv(path, index=False)
        atomic_write_json(path.with_suffix(".csv.manifest.json"), {
            "schema_version": MARKET_CACHE_SCHEMA_VERSION,
            "provider": "baostock",
            "frequency": "1d",
            "adjustment": "qfq",
            "symbols": [self.symbols[0]],
            "file_sha256": market_cache_file_sha256(path),
        })
        result = ShadowDailyOps(
            ShadowDailyOpsConfig(**{**self._config().__dict__, "mode": "plan"})
        ).run()
        self.assertTrue(result["workflow_ready"])
        self.assertIn("refresh_target_cache", result["planned_actions"])
        self.assertNotIn("target_date_not_covered", result["hard_blockers"])

    def test_02_execute_builds_dataset_then_catches_up_chronologically(self) -> None:
        result = ShadowDailyOps(self._config(), dependencies=self._dependencies()).run()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.calls[0], ("dataset", "2026-08-11"))
        self.assertEqual(self.calls[1][1], "historical_replay:2026-08-10:2026-08-10T16:00:00+08:00")
        self.assertEqual(self.calls[2][1], "live_shadow:2026-08-11:None")
        self.assertEqual(self.calls[-1][0], "outcome")

    def test_02b_missing_frozen_source_blocks_even_with_valid_dated_dataset(self) -> None:
        self._write_daily_dataset()
        self.source.unlink()
        config = ShadowDailyOpsConfig(**{**self._config().__dict__, "mode": "plan"})
        result = ShadowDailyOps(config)._write_plan("2026-08-11", ShadowDailyOps(config)._snapshot("2026-08-11"))
        self.assertFalse(result["workflow_ready"])
        self.assertIn("frozen_source_dataset_missing", result["hard_blockers"])

    def test_02c_invalid_frozen_source_blocks_even_with_valid_dated_dataset(self) -> None:
        self._write_daily_dataset()
        self.source.write_text("unexpected\nvalue\n", encoding="utf-8")
        config = ShadowDailyOpsConfig(**{**self._config().__dict__, "mode": "plan"})
        result = ShadowDailyOps(config)._write_plan("2026-08-11", ShadowDailyOps(config)._snapshot("2026-08-11"))
        self.assertFalse(result["workflow_ready"])
        self.assertIn("frozen_source_dataset_invalid", result["hard_blockers"])

    def test_02d_frozen_source_count_mismatch_blocks_even_with_valid_dated_dataset(self) -> None:
        self._write_daily_dataset()
        pd.DataFrame({
            "as_of_date": ["2026-07-31"],
            "symbol": [self.symbols[0]],
        }).to_csv(self.source, index=False, encoding="utf-8-sig")
        config = ShadowDailyOpsConfig(**{**self._config().__dict__, "mode": "plan"})
        result = ShadowDailyOps(config)._write_plan("2026-08-11", ShadowDailyOps(config)._snapshot("2026-08-11"))
        self.assertFalse(result["workflow_ready"])
        self.assertIn("fixed_universe_symbol_count_mismatch", result["hard_blockers"])

    def test_02e_frozen_source_is_the_authoritative_universe_when_valid(self) -> None:
        state = ShadowDailyOps(self._config())._snapshot("2026-08-11")["frozen_universe_state"]
        self.assertTrue(state["frozen_universe_ready"])
        self.assertEqual(state["frozen_universe_symbol_count"], 2)
        self.assertEqual(state["symbols"], self.symbols)

    def test_02f_invalid_frozen_source_blocks_execute_before_mutable_dependencies(self) -> None:
        self.source.unlink()
        result = ShadowDailyOps(self._config(), dependencies=self._dependencies()).run()
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(self.calls, [])

    def test_03_dataset_failure_blocks_signal_and_outcome(self) -> None:
        result = ShadowDailyOps(
            self._config(), dependencies=self._dependencies(fail_dataset=True)
        ).run()
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(self.calls, [("dataset", "2026-08-11")])

    def test_04_signal_failure_blocks_outcome(self) -> None:
        result = ShadowDailyOps(
            self._config(), dependencies=self._dependencies(fail_signal=True)
        ).run()
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(any(item[0] == "outcome" for item in self.calls))

    def test_05_repeated_execute_does_not_duplicate_manifested_batches(self) -> None:
        first = ShadowDailyOps(self._config(), dependencies=self._dependencies()).run()
        history_path = self.shadow / "ml_shadow_history.csv"
        first_hash = hashlib.sha256(history_path.read_bytes()).hexdigest()
        self.calls.clear()
        second = ShadowDailyOps(self._config(), dependencies=self._dependencies()).run()
        self.assertEqual(first["status"], "completed")
        self.assertEqual(second["status"], "completed")
        self.assertEqual(hashlib.sha256(history_path.read_bytes()).hexdigest(), first_hash)
        self.assertFalse(any(item[0] == "signal" for item in self.calls))

    def test_06_history_without_latest_is_not_silent_success(self) -> None:
        self._write_daily_dataset()
        self._append_signal("2026-08-10", "historical_replay", "2026-08-10T16:00:00+08:00")
        snapshot = ShadowDailyOps(self._config())._snapshot("2026-08-11")
        self.assertIn("latest_missing_with_history", snapshot["shadow_state"]["blockers"])

    def test_07_manifest_history_mismatch_blocks(self) -> None:
        self._write_daily_dataset()
        self.shadow.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "as_of_date": ["2026-08-10"], "symbol": [self.symbols[0]],
            "shadow_batch_id": ["batch"], "manifest_id": ["manifest"],
        }).to_csv(self.shadow / "ml_shadow_history.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._snapshot("2026-08-11")["shadow_state"]
        self.assertIn("history_manifest_link_missing", state["blockers"])

    def test_08_same_date_multiple_batches_are_ambiguous_for_operations(self) -> None:
        self._write_daily_dataset()
        self._append_signal("2026-08-10", "historical_replay", "2026-08-10T16:00:00+08:00")
        self._append_signal("2026-08-10", "historical_replay", "2026-08-10T16:00:01+08:00")
        state = ShadowDailyOps(self._config())._snapshot("2026-08-11")["shadow_state"]
        self.assertIn("ambiguous_operational_batch", state["blockers"])

    def test_09_outcome_maturity_is_separate_per_horizon(self) -> None:
        self._append_signal("2026-08-11", "live_shadow", None)
        history = pd.read_csv(self.shadow / "ml_shadow_history.csv", encoding="utf-8-sig")
        outcomes = history[["as_of_date", "symbol", "shadow_batch_id", "manifest_id"]].copy()
        outcomes["future_return_1d"] = [0.01, 0.02]
        outcomes["future_return_3d"] = pd.NA
        outcomes["future_return_5d"] = pd.NA
        outcomes["future_return_10d"] = pd.NA
        outcomes.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._outcome_state()
        self.assertEqual(state["completed_count_by_horizon"]["1"], 2)
        self.assertEqual(state["pending_count_by_horizon"]["5"], 2)
        self.assertIsNone(state["latest_completed_date_by_horizon"]["5"])

    def test_10_frontend_status_never_coerces_pending_to_zero_return(self) -> None:
        status = shadow_frontend_status(
            pd.DataFrame({"as_of_date": ["2026-08-11"]}),
            pd.DataFrame({"as_of_date": ["2026-08-10"]}),
            {"pending_5d_count": 4, "latest_completed_1d_date": "2026-08-11"},
        )
        self.assertEqual(status["pending_count_by_horizon"]["5"], 4)
        self.assertIsNone(status["latest_completed_date_by_horizon"]["5"])
        self.assertIn("latest_history_date_mismatch", status["warnings"])

    def test_11_cache_reader_contract_failure_blocks_before_dataset(self) -> None:
        path = next((self.cache / "baostock" / "1d" / "qfq").glob("*.csv"))
        path.with_suffix(".csv.manifest.json").unlink()
        result = ShadowDailyOps(self._config(), dependencies=self._dependencies()).run()
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(self.calls, [])

    def test_11b_plan_reader_or_manifest_contract_failure_is_a_hard_blocker(self) -> None:
        path = next((self.cache / "baostock" / "1d" / "qfq").glob("*.csv"))
        path.with_suffix(".csv.manifest.json").unlink()
        result = ShadowDailyOps(
            ShadowDailyOpsConfig(**{**self._config().__dict__, "mode": "plan"})
        ).run()
        self.assertFalse(result["workflow_ready"])
        self.assertIn("reader_contract_invalid", result["hard_blockers"])

    def test_12_latest_without_history_blocks(self) -> None:
        self._write_daily_dataset()
        self.shadow.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "as_of_date": ["2026-08-11"], "symbol": [self.symbols[0]],
            "shadow_batch_id": ["batch"], "manifest_id": ["manifest"],
        }).to_csv(self.shadow / "ml_shadow_latest.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._snapshot("2026-08-11")["shadow_state"]
        self.assertIn("latest_batch_missing_from_history", state["blockers"])

    def test_13_historical_replay_cannot_regress_latest(self) -> None:
        self.shadow.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "as_of_date": ["2026-08-11"], "symbol": [self.symbols[0]],
            "shadow_batch_id": ["live"], "manifest_id": ["live-manifest"],
        }).to_csv(self.shadow / "ml_shadow_latest.csv", index=False, encoding="utf-8-sig")
        manifest = self._manifest("2026-08-10", "historical_replay", "2026-08-10T16:00:00+08:00")
        self.assertFalse(_latest_promotion_allowed(
            self.shadow / "ml_shadow_latest.csv", manifest, "auto"
        ))

    def test_14_historical_replay_requires_pinned_timestamp(self) -> None:
        with self.assertRaisesRegex(Exception, "pinned generated_at"):
            ShadowDailyOps(self._config())._signal_runner(
                str(self.source), "2026-08-10", "historical_replay", None
            )

    def test_15_frozen_universe_rejects_same_count_with_one_replaced_symbol(self) -> None:
        seed = pd.read_csv(self.source, encoding="utf-8-sig")
        candidate = seed.copy()
        candidate.loc[0, "symbol"] = "999999.SZ"
        candidate["as_of_date"] = "2026-08-10"
        from src.ml.daily_dataset_refresh import validate_daily_dataset
        status = validate_daily_dataset(
            candidate, "2026-08-10", set(self.symbols), expected_symbol_count=2
        )
        self.assertFalse(status["valid"])
        candidate_path = self.daily / "ml_research_dataset_liquid500_context_relative_daily_20260810.csv"
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        candidate.to_csv(candidate_path, index=False, encoding="utf-8-sig")
        from src.ml.daily_dataset_refresh import DailyDatasetRefreshConfig, DailyDatasetRefreshService
        service = DailyDatasetRefreshService(DailyDatasetRefreshConfig(
            target_date="2026-08-11",
            daily_dataset_dir=self.daily,
            source_dataset=self.source,
            expected_symbol_count=2,
        ))
        self.assertEqual(service._select_seed(service.config.output_path, set(self.symbols)), self.source)

    def test_16_duplicate_keys_are_blocked_but_label_refresh_overlap_is_allowed(self) -> None:
        seed = pd.read_csv(self.source, encoding="utf-8-sig")
        duplicate = pd.concat([seed, seed.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(DailyDatasetRefreshError, "duplicate"):
            combine_daily_dataset_segments(seed, duplicate, pd.Timestamp("2026-07-31"))
        refreshed = seed.copy()
        combined = combine_daily_dataset_segments(
            seed,
            refreshed,
            pd.Timestamp("2026-08-01"),
        )
        self.assertEqual(len(combined), len(seed))

    def test_17_outcome_history_reconciliation_accepts_pending_per_horizon(self) -> None:
        self._append_signal("2026-08-11", "live_shadow", None)
        history = pd.read_csv(self.shadow / "ml_shadow_history.csv", encoding="utf-8-sig")
        outcomes = history[["as_of_date", "symbol", "shadow_batch_id", "manifest_id"]].copy()
        outcomes["future_return_1d"] = [0.01, 0.02]
        outcomes["future_return_3d"] = pd.NA
        outcomes["future_return_5d"] = pd.NA
        outcomes["future_return_10d"] = pd.NA
        outcomes.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._snapshot("2026-08-11")["outcome_state"]
        self.assertEqual(state["reconciliation_blockers"], [])
        self.assertEqual(state["completed_count_by_horizon"]["1"], 2)
        self.assertEqual(state["pending_count_by_horizon"]["5"], 2)

    def test_18_outcome_missing_or_orphan_identity_blocks(self) -> None:
        self._append_signal("2026-08-11", "live_shadow", None)
        history = pd.read_csv(self.shadow / "ml_shadow_history.csv", encoding="utf-8-sig")
        missing = history.iloc[[0]][["as_of_date", "symbol", "shadow_batch_id", "manifest_id"]].copy()
        missing["future_return_1d"] = 0.01
        missing.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._snapshot("2026-08-11")["outcome_state"]
        self.assertIn("outcome_missing_history_signal", state["reconciliation_blockers"])
        orphan = history[["as_of_date", "symbol", "shadow_batch_id", "manifest_id"]].copy()
        orphan.loc[0, "shadow_batch_id"] = "orphan"
        orphan["future_return_1d"] = 0.01
        orphan.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._snapshot("2026-08-11")["outcome_state"]
        self.assertIn("outcome_orphan_row", state["reconciliation_blockers"])

    def test_18b_latest_outcome_date_must_match_history_max(self) -> None:
        self._append_signal("2026-08-10", "historical_replay", "2026-08-10T16:00:00+08:00")
        self._append_signal("2026-08-11", "live_shadow", None)
        history = pd.read_csv(self.shadow / "ml_shadow_history.csv", encoding="utf-8-sig")
        outcomes = history.loc[history["as_of_date"].eq("2026-08-10"), [
            "as_of_date", "symbol", "shadow_batch_id", "manifest_id"
        ]].copy()
        outcomes["future_return_1d"] = 0.01
        outcomes.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._snapshot("2026-08-11")["outcome_state"]
        self.assertIn(
            "outcome_missing_history_signal", state["reconciliation_blockers"]
        )
        self.assertIn(
            "latest_outcome_signal_date_not_at_history_max", state["reconciliation_blockers"]
        )

    def _write_legacy_history_and_outcomes(self, *, legacy_date: str = "2026-08-09") -> tuple[Path, Path]:
        self.shadow.mkdir(parents=True, exist_ok=True)
        history = pd.DataFrame({
            "as_of_date": [legacy_date],
            "symbol": [self.symbols[0]],
            "shadow_batch_id": ["legacy_unknown"],
            "manifest_id": ["legacy_unknown"],
        })
        outcomes = history.copy()
        outcomes["future_return_1d"] = 0.01
        outcomes["future_return_3d"] = pd.NA
        outcomes["future_return_5d"] = pd.NA
        outcomes["future_return_10d"] = pd.NA
        history_path = self.shadow / "ml_shadow_history.csv"
        outcome_path = self.shadow / "ml_shadow_outcomes.csv"
        history.to_csv(history_path, index=False, encoding="utf-8-sig")
        outcomes.to_csv(outcome_path, index=False, encoding="utf-8-sig")
        return history_path, outcome_path

    def test_18c_legacy_history_and_outcome_are_unmanaged_not_orphans(self) -> None:
        _, outcome_path = self._write_legacy_history_and_outcomes()
        before = outcome_path.read_bytes()
        state = ShadowDailyOps(self._config())._outcome_state()
        self.assertNotIn("outcome_orphan_row", state["reconciliation_blockers"])
        self.assertEqual(state["legacy_history_row_count"], 1)
        self.assertEqual(state["legacy_outcome_row_count"], 1)
        self.assertEqual(state["legacy_history_dates"], ["2026-08-09"])
        self.assertEqual(state["legacy_outcome_dates"], ["2026-08-09"])
        self.assertIn("legacy_outcome_unmanaged", state["reconciliation_warnings"])
        self.assertEqual(outcome_path.read_bytes(), before)

    def test_18d_mixed_legacy_and_manifested_rows_strictly_reconcile(self) -> None:
        self._write_legacy_history_and_outcomes()
        self._append_signal("2026-08-11", "live_shadow", None)
        history = pd.read_csv(self.shadow / "ml_shadow_history.csv", encoding="utf-8-sig")
        outcomes = history.copy()
        outcomes["future_return_1d"] = [0.01, 0.02, 0.03]
        outcomes["future_return_3d"] = pd.NA
        outcomes["future_return_5d"] = pd.NA
        outcomes["future_return_10d"] = pd.NA
        outcomes.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._snapshot("2026-08-11")["outcome_state"]
        self.assertEqual(state["reconciliation_blockers"], [])
        self.assertEqual(state["managed_history_row_count"], 2)
        self.assertEqual(state["managed_outcome_row_count"], 2)
        self.assertEqual(state["legacy_outcome_row_count"], 1)
        self.assertEqual(state["latest_managed_outcome_signal_date"], "2026-08-11")

    def test_18e_legacy_outcome_without_legacy_history_is_warning_not_orphan(self) -> None:
        self.shadow.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "as_of_date": ["2026-08-12"],
            "symbol": [self.symbols[0]],
            "shadow_batch_id": ["legacy_unknown"],
            "manifest_id": ["legacy_unknown"],
            "future_return_1d": [0.01],
        }).to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._outcome_state()
        self.assertNotIn("outcome_orphan_row", state["reconciliation_blockers"])
        self.assertIn("legacy_outcome_unmanaged", state["reconciliation_warnings"])

    def test_18f_manifested_orphan_and_missing_outcome_still_block(self) -> None:
        self._append_signal("2026-08-11", "live_shadow", None)
        history = pd.read_csv(self.shadow / "ml_shadow_history.csv", encoding="utf-8-sig")
        orphan = history.iloc[[0]].copy()
        orphan["shadow_batch_id"] = "manifested-orphan"
        orphan["future_return_1d"] = 0.01
        orphan.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._outcome_state()
        self.assertIn("outcome_orphan_row", state["reconciliation_blockers"])
        self.assertIn("outcome_missing_history_signal", state["reconciliation_blockers"])

    def test_18g_legacy_future_date_cannot_satisfy_latest_managed_check(self) -> None:
        self._write_legacy_history_and_outcomes(legacy_date="2026-08-20")
        self._append_signal("2026-08-11", "live_shadow", None)
        history = pd.read_csv(self.shadow / "ml_shadow_history.csv", encoding="utf-8-sig")
        managed = history.loc[history["manifest_id"].ne("legacy_unknown")].copy()
        managed["future_return_1d"] = 0.01
        legacy = history.loc[history["manifest_id"].eq("legacy_unknown")].copy()
        legacy["future_return_1d"] = 0.01
        outcomes = pd.concat([managed, legacy], ignore_index=True)
        outcomes.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._snapshot("2026-08-11")["outcome_state"]
        self.assertEqual(state["latest_outcome_signal_date"], "2026-08-20")
        self.assertEqual(state["latest_managed_outcome_signal_date"], "2026-08-11")
        self.assertNotIn(
            "latest_outcome_signal_date_not_at_history_max", state["reconciliation_blockers"]
        )

    def test_18h_managed_maturity_ignores_legacy_rows(self) -> None:
        self._write_legacy_history_and_outcomes()
        self._append_signal("2026-08-11", "live_shadow", None)
        history = pd.read_csv(self.shadow / "ml_shadow_history.csv", encoding="utf-8-sig")
        outcomes = history.copy()
        outcomes["future_return_1d"] = [0.9, 0.01, 0.02]
        outcomes["future_return_3d"] = [0.9, pd.NA, pd.NA]
        outcomes["future_return_5d"] = [0.9, pd.NA, pd.NA]
        outcomes["future_return_10d"] = [0.9, pd.NA, pd.NA]
        outcomes.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._outcome_state()
        self.assertEqual(state["completed_count_by_horizon"]["1"], 2)
        self.assertEqual(state["pending_count_by_horizon"]["3"], 2)

    def test_18i_legacy_reconciliation_is_deterministic(self) -> None:
        self._write_legacy_history_and_outcomes()
        ops = ShadowDailyOps(self._config())
        first = ops._outcome_state()
        second = ops._outcome_state()
        self.assertEqual(first, second)

    def test_19_protected_artifact_change_blocks_but_daily_working_files_are_not_protected(self) -> None:
        protected = self.root / "protected.json"
        protected.write_text('{"frozen": true}', encoding="utf-8")
        config = ShadowDailyOpsConfig(**{
            **self._config().__dict__,
            "protected_artifact_paths": (protected,),
        })
        ops = ShadowDailyOps(config, dependencies=self._dependencies())
        before = ops._protected_state()
        (self.daily / "working.csv").parent.mkdir(parents=True, exist_ok=True)
        (self.daily / "working.csv").write_text("mutable", encoding="utf-8")
        self.assertEqual(ops._protected_changes(before, ops._protected_state()), [])
        protected.write_text('{"frozen": false}', encoding="utf-8")
        self.assertEqual(ops._protected_changes(before, ops._protected_state()), [str(protected)])

    def test_19b_missing_protected_file_blocks_plan(self) -> None:
        missing = self.root / "missing-protected.json"
        config = ShadowDailyOpsConfig(**{
            **self._config().__dict__,
            "mode": "plan",
            "protected_artifact_paths": (missing,),
        })
        ops = ShadowDailyOps(config)
        result = ops._write_plan("2026-08-11", ops._snapshot("2026-08-11"))
        self.assertFalse(result["workflow_ready"])
        self.assertIn(f"protected_artifact_missing:{missing}", result["hard_blockers"])

    def test_19c_missing_protected_file_blocks_execute_before_mutable_dependencies(self) -> None:
        missing = self.root / "missing-protected.json"
        config = ShadowDailyOpsConfig(**{
            **self._config().__dict__,
            "protected_artifact_paths": (missing,),
        })
        result = ShadowDailyOps(config, dependencies=self._dependencies()).run()
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(self.calls, [])

    def test_19c2_missing_protected_file_blocks_validate(self) -> None:
        missing = self.root / "missing-protected.json"
        config = ShadowDailyOpsConfig(**{
            **self._config().__dict__,
            "mode": "validate",
            "protected_artifact_paths": (missing,),
        })
        result = ShadowDailyOps(config).run()
        self.assertFalse(result["workflow_ready"])
        self.assertIn(f"protected_artifact_missing:{missing}", result["blockers"])

    def test_19d_present_protected_file_passes_and_july_drift_remains_warning(self) -> None:
        protected = self.root / "protected.json"
        protected.write_text('{"frozen": true}', encoding="utf-8")
        archive = self.root / "july_2026_research_archive_manifest.json"
        archive.write_text('{"different": true}', encoding="utf-8")
        config = ShadowDailyOpsConfig(**{
            **self._config().__dict__,
            "protected_artifact_paths": (protected, archive),
        })
        state = ShadowDailyOps(config)._protected_state()
        self.assertEqual(state["hard_blockers"], [])
        self.assertTrue(any(item["code"] == "protected_state_warning" for item in state["warnings"]))

    def test_20_repeated_plan_is_deterministic(self) -> None:
        config = ShadowDailyOpsConfig(**{**self._config().__dict__, "mode": "plan"})
        first = ShadowDailyOps(config)._write_plan("2026-08-11", ShadowDailyOps(config)._snapshot("2026-08-11"))
        second = ShadowDailyOps(config)._write_plan("2026-08-11", ShadowDailyOps(config)._snapshot("2026-08-11"))
        for key in ("hard_blockers", "planned_actions", "workflow_ready"):
            self.assertEqual(first[key], second[key])

    def test_21_structural_target_rows_with_stale_labels_are_not_valid(self) -> None:
        frame = pd.DataFrame({
            "as_of_date": ["2026-08-10", "2026-08-10", "2026-08-11", "2026-08-11"],
            "symbol": self.symbols * 2,
            "future_return_1d": [None, None, None, None],
            "future_return_3d": [None] * 4,
            "future_return_5d": [None] * 4,
            "future_return_10d": [None] * 4,
            "future_top30_5d": [None] * 4,
        })
        status = validate_daily_dataset(
            frame,
            "2026-08-11",
            set(self.symbols),
            2,
            maturity_calendar=("2026-08-10", "2026-08-11"),
        )
        self.assertTrue(status["structural_valid"])
        self.assertFalse(status["label_maturity_ready"])
        self.assertFalse(status["valid"])
        self.assertEqual(status["stale_horizons"], ["1"])

    def test_22_maturity_frontiers_use_trading_sessions_not_calendar_days(self) -> None:
        dates = (
            "2026-07-28", "2026-07-29", "2026-07-30", "2026-07-31",
            "2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06",
            "2026-08-07", "2026-08-10", "2026-08-11",
        )
        frame = pd.DataFrame({
            "as_of_date": [date for date in dates for _symbol in self.symbols],
            "symbol": self.symbols * len(dates),
        })
        for horizon in (1, 3, 5, 10):
            frame[f"future_return_{horizon}d"] = None
        frame["future_top30_5d"] = None
        maturity = inspect_label_maturity(
            frame, "2026-08-11", dates, expected_symbols=set(self.symbols), expected_symbol_count=2
        )
        self.assertEqual(maturity["expected_frontier_by_horizon"], {
            "1": "2026-08-10", "3": "2026-08-06", "5": "2026-08-04", "10": "2026-07-28",
        })

    def test_23_partial_label_date_is_not_fully_complete(self) -> None:
        frame = pd.DataFrame({
            "as_of_date": ["2026-08-10", "2026-08-10", "2026-08-11", "2026-08-11"],
            "symbol": self.symbols * 2,
            "future_return_1d": [0.01, None, None, None],
            "future_return_3d": [None] * 4,
            "future_return_5d": [None] * 4,
            "future_return_10d": [None] * 4,
            "future_top30_5d": [None] * 4,
        })
        maturity = inspect_label_maturity(
            frame,
            "2026-08-11",
            ("2026-08-10", "2026-08-11"),
            expected_symbols=set(self.symbols),
            expected_symbol_count=2,
        )
        self.assertEqual(maturity["actual_frontier_by_horizon"]["1"], None)
        self.assertEqual(maturity["partial_dates"]["1"], ["2026-08-10"])
        self.assertEqual(maturity["partial_row_counts"]["1"], {"2026-08-10": 1})

    def test_24_stale_dataset_plans_label_refresh_without_duplicate_signals(self) -> None:
        self._write_daily_dataset(stale_labels=True)
        self._append_signal("2026-08-10", "historical_replay", "2026-08-10T16:00:00+08:00")
        self._append_signal("2026-08-11", "live_shadow", None)
        plan = ShadowDailyOps(
            ShadowDailyOpsConfig(**{**self._config().__dict__, "mode": "plan"})
        ).run()
        self.assertTrue(plan["workflow_ready"])
        self.assertIn("refresh_daily_dataset_labels", plan["planned_actions"])
        self.assertNotIn("generate_target_live_shadow", plan["planned_actions"])
        self.assertNotIn("historical_replay:2026-08-10", plan["planned_actions"])

    def test_25_stale_dataset_execute_refreshes_labels_then_outcomes_without_signal(self) -> None:
        self._write_daily_dataset(stale_labels=True)
        self._append_signal("2026-08-10", "historical_replay", "2026-08-10T16:00:00+08:00")
        self._append_signal("2026-08-11", "live_shadow", None)
        result = ShadowDailyOps(self._config(), dependencies=self._dependencies()).run()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.calls[0][0], "dataset")
        self.assertEqual(self.calls[-1][0], "outcome")
        self.assertFalse(any(call[0] == "signal" for call in self.calls))

    def test_26_cache_without_target_session_blocks_label_support(self) -> None:
        for path in (self.cache / "baostock" / "1d" / "qfq").glob("*.csv"):
            frame = pd.read_csv(path)
            frame = frame.loc[frame["trade_time"].ne("2026-08-11")]
            frame.to_csv(path, index=False)
            atomic_write_json(path.with_suffix(".csv.manifest.json"), {
                "schema_version": MARKET_CACHE_SCHEMA_VERSION,
                "provider": "baostock",
                "frequency": "1d",
                "adjustment": "qfq",
                "symbols": [path.stem.replace("_", ".")],
                "file_sha256": market_cache_file_sha256(path),
            })
        state = ShadowDailyOps(self._config())._snapshot("2026-08-11")["dataset_state"]
        self.assertFalse(state["label_support_ready"])
        self.assertIn("cache_missing_required_future_sessions", state["label_support_blockers"])

    def test_27_future_top30_must_mature_with_5d_return(self) -> None:
        frame = pd.DataFrame({
            "as_of_date": ["2026-08-04", "2026-08-04", "2026-08-11", "2026-08-11"],
            "symbol": self.symbols * 2,
            "future_return_1d": [0.01, 0.02, None, None],
            "future_return_3d": [0.01, 0.02, None, None],
            "future_return_5d": [0.01, 0.02, None, None],
            "future_return_10d": [None] * 4,
            "future_top30_5d": [None] * 4,
        })
        status = validate_daily_dataset(
            frame,
            "2026-08-11",
            set(self.symbols),
            2,
            maturity_calendar=("2026-08-04", "2026-08-05", "2026-08-06", "2026-08-07", "2026-08-10", "2026-08-11"),
        )
        self.assertFalse(status["future_top30_5d_ready"])
        self.assertIn("5", status["stale_horizons"])

    def test_28_outcome_frontier_must_not_lag_dataset(self) -> None:
        self._append_signal("2026-08-10", "historical_replay", "2026-08-10T16:00:00+08:00")
        history = pd.read_csv(self.shadow / "ml_shadow_history.csv", encoding="utf-8-sig")
        outcomes = history[["as_of_date", "symbol", "shadow_batch_id", "manifest_id"]].copy()
        outcomes["future_return_1d"] = None
        outcomes.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._outcome_state(
            {"history_max_date": "2026-08-10"},
            {"actual_frontier_by_horizon": {"1": "2026-08-10"}},
        )
        self.assertIn("outcome_frontier_lags_dataset_1d", state["frontier_blockers"])

    def test_29_repeated_execute_skips_dataset_refresh_when_labels_are_current(self) -> None:
        self._write_daily_dataset()
        self._append_signal("2026-08-10", "historical_replay", "2026-08-10T16:00:00+08:00")
        self._append_signal("2026-08-11", "live_shadow", None)
        result = ShadowDailyOps(self._config(), dependencies=self._dependencies()).run()
        self.assertEqual(result["status"], "completed")
        self.assertFalse(any(call[0] == "dataset" for call in self.calls))

    def test_30_frontend_exposes_dataset_label_frontier_separately(self) -> None:
        status = shadow_frontend_status(
            pd.DataFrame(),
            pd.DataFrame(),
            {"dataset_label_actual_frontier_by_horizon": {"1": "2026-08-10"}},
        )
        self.assertEqual(status["dataset_label_frontier_by_horizon"], {"1": "2026-08-10"})

    def test_31_target_date_pending_is_normal_when_prior_frontier_is_complete(self) -> None:
        frame = pd.DataFrame({
            "as_of_date": ["2026-08-10", "2026-08-10", "2026-08-11", "2026-08-11"],
            "symbol": self.symbols * 2,
            "future_return_1d": [0.01, 0.02, None, None],
            "future_return_3d": [None] * 4,
            "future_return_5d": [None] * 4,
            "future_return_10d": [None] * 4,
            "future_top30_5d": [None] * 4,
        })
        status = validate_daily_dataset(
            frame,
            "2026-08-11",
            set(self.symbols),
            2,
            maturity_calendar=("2026-08-10", "2026-08-11"),
        )
        self.assertTrue(status["label_maturity_ready"])
        self.assertEqual(status["pending_row_count_by_horizon"]["1"], 2)
        self.assertEqual(status["actual_frontier_by_horizon"]["1"], "2026-08-10")

    def test_32_completed_managed_outcomes_align_to_dataset_frontier(self) -> None:
        self._append_signal("2026-08-10", "historical_replay", "2026-08-10T16:00:00+08:00")
        history = pd.read_csv(self.shadow / "ml_shadow_history.csv", encoding="utf-8-sig")
        outcomes = history[["as_of_date", "symbol", "shadow_batch_id", "manifest_id"]].copy()
        outcomes["future_return_1d"] = [0.01, 0.02]
        outcomes.to_csv(self.shadow / "ml_shadow_outcomes.csv", index=False, encoding="utf-8-sig")
        state = ShadowDailyOps(self._config())._outcome_state(
            {"history_max_date": "2026-08-10"},
            {"actual_frontier_by_horizon": {"1": "2026-08-10"}},
        )
        self.assertEqual(state["frontier_blockers"], [])
        self.assertTrue(state["frontier_status_by_horizon"]["1"]["ready"])

    def test_33_outcome_summary_reports_dataset_actual_frontier_without_zero_fill(self) -> None:
        frame = pd.DataFrame({
            "as_of_date": ["2026-08-10", "2026-08-10", "2026-08-11", "2026-08-11"],
            "symbol": self.symbols * 2,
            "future_return_1d": [0.01, 0.02, None, None],
            "future_return_3d": [None] * 4,
            "future_return_5d": [None] * 4,
            "future_return_10d": [None] * 4,
            "future_top30_5d": [None] * 4,
        })
        frontiers = _dataset_label_frontiers(frame)
        self.assertEqual(frontiers["dataset_label_actual_frontier_by_horizon"]["1"], "2026-08-10")
        self.assertIsNone(frontiers["dataset_label_actual_frontier_by_horizon"]["5"])

    def test_34_existing_stale_output_does_not_short_circuit_as_already_valid(self) -> None:
        self._write_daily_dataset(stale_labels=True)
        builder_called: list[bool] = []

        class FailingBuilder:
            def build(self, _request):
                raise RuntimeError("synthetic rebuild reached")

        def builder_factory(_settings, **_kwargs):
            builder_called.append(True)
            return FailingBuilder()

        service = DailyDatasetRefreshService(
            DailyDatasetRefreshConfig(
                target_date="2026-08-11",
                daily_dataset_dir=self.daily,
                source_dataset=self.source,
                cache_dir=self.cache,
                expected_symbol_count=2,
                maturity_calendar=("2026-07-31", "2026-08-10", "2026-08-11"),
            ),
            builder_factory=builder_factory,
            settings_loader=object,
        )
        with self.assertRaisesRegex(RuntimeError, "synthetic rebuild reached"):
            service.run()
        self.assertEqual(builder_called, [True])

    def test_35_existing_current_output_remains_already_valid(self) -> None:
        self._write_daily_dataset()
        service = DailyDatasetRefreshService(
            DailyDatasetRefreshConfig(
                target_date="2026-08-11",
                daily_dataset_dir=self.daily,
                source_dataset=self.source,
                cache_dir=self.cache,
                expected_symbol_count=2,
                maturity_calendar=("2026-07-31", "2026-08-10", "2026-08-11"),
            ),
            builder_factory=lambda *_args, **_kwargs: self.fail("builder should not run"),
            settings_loader=object,
        )
        result = service.run()
        self.assertEqual(result["status"], "already_valid")

    def test_36_recent_dataset_dates_must_align_to_cache_calendar(self) -> None:
        frame = pd.DataFrame({
            "as_of_date": ["2026-08-10", "2026-08-10", "2026-08-11", "2026-08-11"],
            "symbol": self.symbols * 2,
            "future_return_1d": [0.01, 0.02, None, None],
            "future_return_3d": [None] * 4,
            "future_return_5d": [None] * 4,
            "future_return_10d": [None] * 4,
            "future_top30_5d": [None] * 4,
        })
        status = validate_daily_dataset(
            frame,
            "2026-08-11",
            set(self.symbols),
            2,
            maturity_calendar=(
                "2026-07-28", "2026-07-29", "2026-07-30", "2026-07-31",
                "2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06",
                "2026-08-07", "2026-08-10", "2026-08-11",
            ),
        )
        self.assertFalse(status["recent_dataset_calendar_ready"])
        self.assertIn("2026-07-28", status["missing_dataset_trading_dates"])
        self.assertFalse(status["valid"])

    def test_37_frozen_features_remain_immutable_while_pending_labels_mature(self) -> None:
        frozen = pd.DataFrame({
            "as_of_date": ["2026-07-31", "2026-07-31"],
            "symbol": self.symbols,
            "macd_hist": [0.1, -0.2],
            "close": [10.0, 20.0],
            "future_return_5d": [np.nan, np.nan],
            "future_top30_5d": [np.nan, np.nan],
            "label_status": ["pending", "pending"],
        })
        refreshed = frozen.copy()
        refreshed["macd_hist"] = [99.0, 98.0]
        refreshed["close"] = [199.0, 198.0]
        refreshed["future_return_5d"] = [0.01, -0.02]
        refreshed["future_top30_5d"] = [1, 0]
        refreshed["label_status"] = ["completed", "completed"]

        contaminated = validate_daily_dataset(
            refreshed,
            "2026-07-31",
            set(self.symbols),
            2,
            immutable_feature_reference=frozen,
        )
        self.assertFalse(contaminated["historical_feature_stability_ready"])
        self.assertFalse(contaminated["valid"])
        self.assertIn("macd_hist", contaminated["historical_feature_mismatch_columns"])

        combined, audit = merge_daily_dataset_segments(frozen, refreshed)
        self.assertEqual(combined["macd_hist"].tolist(), [0.1, -0.2])
        self.assertEqual(combined["close"].tolist(), [10.0, 20.0])
        self.assertEqual(combined["future_return_5d"].tolist(), [0.01, -0.02])
        self.assertEqual(combined["future_top30_5d"].tolist(), [1, 0])
        self.assertEqual(audit["newly_matured_rows"], 2)
        self.assertTrue(
            inspect_historical_feature_stability(combined, frozen)[
                "historical_feature_stability_ready"
            ]
        )

    def test_38_mature_label_recompute_candidates_never_overwrite_committed_values(self) -> None:
        seed = pd.DataFrame({
            "as_of_date": ["2026-07-31", "2026-07-31"],
            "symbol": self.symbols,
            "feature_00": [1.0, 2.0],
            "future_return_5d": [0.01, 0.02],
            "future_top30_5d": [1, 0],
        })
        changed = seed.copy()
        changed.loc[0, "future_return_5d"] = 0.0100000000005
        self.assertTrue(label_transition_audit(seed, changed)["label_transition_ready"])
        changed.loc[0, "future_return_5d"] = 0.03
        merged, audit = merge_daily_dataset_segments(seed, changed)
        self.assertEqual(merged.loc[0, "future_return_5d"], 0.01)
        candidate = audit["candidate_label_recompute_audit"]
        self.assertTrue(candidate["candidate_label_source_drift_detected"])
        self.assertEqual(candidate["candidate_mature_disagreement_rows"], 1)
        self.assertEqual(candidate["candidate_mature_disagreement_columns"], ["future_return_5d"])
        self.assertAlmostEqual(candidate["candidate_mature_disagreement_max_abs_diff"], 0.02)
        self.assertEqual(
            audit["committed_label_transition_audit"]["mature_value_changed_rows"],
            0,
        )

        regressed = seed.copy()
        regressed.loc[1, "future_top30_5d"] = np.nan
        merged, audit = merge_daily_dataset_segments(seed, regressed)
        self.assertEqual(merged.loc[1, "future_top30_5d"], 0)
        self.assertEqual(
            audit["candidate_label_recompute_audit"]["candidate_regressed_to_pending_rows"],
            1,
        )

        flipped = seed.copy()
        flipped.loc[1, "future_top30_5d"] = 1
        merged, audit = merge_daily_dataset_segments(seed, flipped)
        self.assertEqual(merged.loc[1, "future_top30_5d"], 0)
        self.assertEqual(
            audit["candidate_label_recompute_audit"]["candidate_mature_disagreement_rows"],
            1,
        )

    def test_39_daily_label_merge_is_idempotent_and_never_mutates_seed(self) -> None:
        seed = pd.DataFrame({
            "as_of_date": ["2026-07-31", "2026-07-31"],
            "symbol": self.symbols,
            "feature_00": [1.0, 2.0],
            "future_return_5d": [np.nan, np.nan],
            "future_top30_5d": [np.nan, np.nan],
        })
        seed_before = seed.copy(deep=True)
        refreshed = seed.copy()
        refreshed["feature_00"] = [4.0, 5.0]
        refreshed["future_return_5d"] = [0.01, 0.02]
        refreshed["future_top30_5d"] = [1, 0]
        once, _ = merge_daily_dataset_segments(seed, refreshed)
        twice, audit = merge_daily_dataset_segments(once, refreshed)
        pd.testing.assert_frame_equal(seed, seed_before)
        pd.testing.assert_frame_equal(once, twice)
        self.assertEqual(audit["mature_value_changed_rows"], 0)
        self.assertEqual(audit["regressed_to_pending_rows"], 0)

    def test_40_new_dates_keep_their_full_refreshed_signal_inputs(self) -> None:
        seed = pd.DataFrame({
            "as_of_date": ["2026-07-31", "2026-07-31"],
            "symbol": self.symbols,
            "feature_00": [1.0, 2.0],
            "future_return_5d": [np.nan, np.nan],
        })
        refreshed = pd.DataFrame({
            "as_of_date": ["2026-08-01", "2026-08-01"],
            "symbol": self.symbols,
            "feature_00": [3.0, 4.0],
            "future_return_5d": [np.nan, np.nan],
        })
        combined, audit = merge_daily_dataset_segments(seed, refreshed)
        self.assertEqual(audit["new_fresh_row_count"], 2)
        self.assertEqual(
            combined.loc[combined["as_of_date"].eq("2026-08-01"), "feature_00"].tolist(),
            [3.0, 4.0],
        )

    def test_41_service_repairs_existing_historical_feature_drift(self) -> None:
        output = self._write_historical_feature_drift_dataset()
        frozen_hash_before = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.shadow.mkdir(parents=True, exist_ok=True)
        shadow_history = self.shadow / "ml_shadow_history.csv"
        shadow_history.write_bytes(b"as_of_date,symbol\n2026-08-11,000001.SZ\n")
        shadow_hash_before = hashlib.sha256(shadow_history.read_bytes()).hexdigest()
        contaminated = pd.read_csv(output, encoding="utf-8-sig")
        label_columns = ["future_top30_5d", "future_return_1d", "future_return_3d", "future_return_5d", "future_return_10d"]
        labels_before = contaminated.loc[:, label_columns].copy()
        builder_calls: list[bool] = []

        class FakeBuilder:
            def build(self, _request):
                builder_calls.append(True)
                return []

        service = DailyDatasetRefreshService(
            DailyDatasetRefreshConfig(
                target_date="2026-08-11",
                daily_dataset_dir=self.daily,
                source_dataset=self.source,
                cache_dir=self.cache,
                expected_symbol_count=2,
                maturity_calendar=("2026-07-31", "2026-08-10", "2026-08-11"),
            ),
            builder_factory=lambda *_args, **_kwargs: FakeBuilder(),
            settings_loader=object,
        )
        with patch(
            "src.ml.ml_dataset_store.MLDatasetStore.to_frame",
            return_value=contaminated,
        ):
            result = service.run()
        repaired = pd.read_csv(output, encoding="utf-8-sig")
        self.assertEqual(result["status"], "feature_repair_only")
        self.assertEqual(result["existing_output_status"], "historical_feature_drift")
        self.assertEqual(builder_calls, [])
        self.assertEqual(
            repaired.loc[
                repaired["as_of_date"].eq("2026-07-31"), "current_price"
            ].tolist(),
            [10.0, 20.0],
        )
        self.assertTrue(result["historical_feature_stability_ready"])
        self.assertEqual(result["historical_feature_mismatch_rows"], 0)
        pd.testing.assert_frame_equal(repaired.loc[:, label_columns], labels_before)
        self.assertEqual(
            hashlib.sha256(self.source.read_bytes()).hexdigest(), frozen_hash_before
        )
        self.assertEqual(
            hashlib.sha256(shadow_history.read_bytes()).hexdigest(), shadow_hash_before
        )
        repeated = service.run()
        self.assertEqual(repeated["status"], "already_valid")
        self.assertEqual(builder_calls, [])

    def test_42_historical_feature_drift_is_repairable_without_signal_regeneration(self) -> None:
        output = self._write_historical_feature_drift_dataset()
        self._append_signal("2026-08-10", "historical_replay", "2026-08-10T16:00:00+08:00")
        self._append_signal("2026-08-11", "live_shadow", None)
        ops = ShadowDailyOps(self._config())
        snapshot = ops._snapshot("2026-08-11")
        state = snapshot["dataset_state"]
        self.assertTrue(state["structural_ready"])
        self.assertTrue(state["label_maturity_ready"])
        self.assertFalse(state["historical_feature_stability_ready"])
        self.assertGreater(state["historical_feature_mismatch_rows"], 0)
        self.assertIn("current_price", state["historical_feature_mismatch_columns"])
        self.assertFalse(state["ready"])

        plan = ops._write_plan("2026-08-11", snapshot)
        self.assertTrue(plan["workflow_ready"])
        self.assertIn(
            "repair_daily_dataset_historical_features",
            plan["planned_actions"],
        )
        self.assertNotIn("generate_target_live_shadow", plan["planned_actions"])
        self.assertFalse(any(
            action.startswith("historical_replay:")
            for action in plan["planned_actions"]
        ))

        final = ops._validation_result("2026-08-11", snapshot)
        self.assertFalse(final["workflow_ready"])
        self.assertIn("daily_dataset_not_ready", final["blockers"])
        self.assertFalse(final["historical_feature_stability_ready"])

        repaired = pd.read_csv(output, encoding="utf-8-sig")
        repaired.loc[repaired["as_of_date"].eq("2026-07-31"), "current_price"] = [10.0, 20.0]
        repaired.to_csv(output, index=False, encoding="utf-8-sig")
        repeated_plan = ShadowDailyOps(
            ShadowDailyOpsConfig(**{**self._config().__dict__, "mode": "plan"})
        ).run()
        self.assertNotIn(
            "repair_daily_dataset_historical_features",
            repeated_plan["planned_actions"],
        )

    def test_43_default_dataset_refresh_passes_frozen_reference_explicitly(self) -> None:
        captured: dict[str, DailyDatasetRefreshConfig] = {}

        class FakeRefreshService:
            def __init__(self, config: DailyDatasetRefreshConfig) -> None:
                captured["config"] = config

            def run(self) -> dict[str, str]:
                return {"status": "synthetic"}

        with patch("src.ml.shadow_daily_ops.DailyDatasetRefreshService", FakeRefreshService):
            result = ShadowDailyOps._default_dataset_refresh(
                self._config(), "2026-08-11"
            )
        self.assertEqual(result["status"], "synthetic")
        self.assertEqual(
            Path(captured["config"].immutable_feature_reference),
            self.source,
        )
        self.assertEqual(
            captured["config"].confirmed_non_trading_by_date,
            {},
        )

    def test_44_values_equal_handles_nullable_numeric_missingness_without_mutation(self) -> None:
        old = pd.Series([1, pd.NA], dtype="Int64")
        new = pd.Series([1, 0], dtype="Int64")
        old_before = old.copy(deep=True)
        np.testing.assert_array_equal(_values_equal(old, new), [True, False])
        np.testing.assert_array_equal(
            _values_equal(
                pd.Series([pd.NA], dtype="Int64"),
                pd.Series([pd.NA], dtype="Int64"),
            ),
            [True],
        )
        np.testing.assert_array_equal(
            _values_equal(
                pd.Series([pd.NA], dtype="Float64"),
                pd.Series([0.01], dtype="Float64"),
            ),
            [False],
        )
        np.testing.assert_array_equal(
            _values_equal(
                pd.Series([np.nan, 0.01], dtype="float64"),
                pd.Series([np.nan, 0.01], dtype="float64"),
            ),
            [True, True],
        )
        np.testing.assert_array_equal(
            _values_equal(
                pd.Series(["same", None], dtype="object"),
                pd.Series(["same", None], dtype="object"),
            ),
            [True, True],
        )
        np.testing.assert_array_equal(
            _values_equal(
                pd.Series([True, pd.NA], dtype="boolean"),
                pd.Series([True, pd.NA], dtype="boolean"),
            ),
            [True, True],
        )
        pd.testing.assert_series_equal(old, old_before)

    def test_45_nullable_label_replacement_normalizes_blanks_without_changing_transitions(self) -> None:
        def frame(value: object, *, column: str = "future_top30_5d", dtype: str | None = None) -> pd.DataFrame:
            values = pd.Series([value], dtype=dtype) if dtype else [value]
            return pd.DataFrame({
                "as_of_date": ["2026-07-31"],
                "symbol": [self.symbols[0]],
                "feature_00": [1.0],
                column: values,
            })

        pending = frame(pd.NA, dtype="Int64")
        matured = frame(1, dtype="Int64")
        merged, audit = merge_daily_dataset_segments(pending, matured)
        self.assertTrue(audit["label_transition_ready"])
        self.assertEqual(merged["future_top30_5d"].dtype.name, "Int64")
        self.assertEqual(merged.loc[0, "future_top30_5d"], 1)

        changed = frame(0, dtype="Int64")
        changed_merged, changed_audit = merge_daily_dataset_segments(changed, matured)
        self.assertEqual(changed_merged.loc[0, "future_top30_5d"], 0)
        self.assertEqual(
            changed_audit["candidate_label_recompute_audit"][
                "candidate_mature_disagreement_rows"
            ],
            1,
        )
        regressed_merged, regressed_audit = merge_daily_dataset_segments(
            matured,
            pending,
        )
        self.assertEqual(regressed_merged.loc[0, "future_top30_5d"], 1)
        self.assertEqual(
            regressed_audit["candidate_label_recompute_audit"][
                "candidate_regressed_to_pending_rows"
            ],
            1,
        )

        blank = frame("")
        blank_merged, blank_audit = merge_daily_dataset_segments(pending, blank)
        self.assertTrue(blank_audit["label_transition_ready"])
        self.assertEqual(blank_merged["future_top30_5d"].dtype.name, "Int64")
        self.assertTrue(pd.isna(blank_merged.loc[0, "future_top30_5d"]))

        float_pending = frame(pd.NA, column="future_return_5d", dtype="Float64")
        float_matured = frame(0.0125, column="future_return_5d", dtype="Float64")
        float_merged, float_audit = merge_daily_dataset_segments(
            float_pending,
            float_matured,
        )
        self.assertTrue(float_audit["label_transition_ready"])
        self.assertAlmostEqual(float_merged.loc[0, "future_return_5d"], 0.0125)

        string_seed = frame(pd.NA, column="label_error", dtype="string")
        string_refreshed = frame("late_source", column="label_error", dtype="string")
        string_merged, _ = merge_daily_dataset_segments(string_seed, string_refreshed)
        self.assertEqual(string_merged["label_error"].dtype.name, "string")
        self.assertEqual(string_merged.loc[0, "label_error"], "late_source")

    def test_46_feature_repair_restores_416_historical_rows_without_touching_labels(self) -> None:
        dates = pd.bdate_range("2026-01-02", periods=208).strftime("%Y-%m-%d")
        reference = pd.DataFrame([
            {
                "as_of_date": date,
                "symbol": symbol,
                "current_price": float(index + 10),
                "trend_score": float(index),
                "future_return_5d": 0.01 if index % 2 else -0.01,
                "future_top30_5d": int(index % 2),
            }
            for index, date in enumerate(dates)
            for symbol in self.symbols
        ])
        working = reference.copy()
        working["current_price"] = working["current_price"] + 100.0
        working["trend_score"] = working["trend_score"] - 100.0
        labels_before = working.loc[:, ["future_return_5d", "future_top30_5d"]].copy()

        repaired, audit = repair_historical_features(reference, working)

        self.assertEqual(audit["historical_feature_repair_input_mismatch_rows"], 416)
        self.assertEqual(audit["historical_feature_repair_output_mismatch_rows"], 0)
        pd.testing.assert_frame_equal(
            repaired.loc[:, ["future_return_5d", "future_top30_5d"]],
            labels_before,
        )

    def test_47_confirmed_suspension_reduces_only_maturity_denominator(self) -> None:
        symbols = [f"{index:06d}.SZ" for index in range(500)]
        suspended = symbols[-1]
        frame = pd.DataFrame({
            "as_of_date": ["2026-08-10"] * 500 + ["2026-08-11"] * 500,
            "symbol": symbols * 2,
            "future_return_1d": [0.01] * 499 + [np.nan] + [np.nan] * 500,
            "future_return_3d": [np.nan] * 1000,
            "future_return_5d": [np.nan] * 1000,
            "future_return_10d": [np.nan] * 1000,
            "future_top30_5d": [np.nan] * 1000,
        })
        maturity = inspect_label_maturity(
            frame,
            "2026-08-11",
            ("2026-08-10", "2026-08-11"),
            expected_symbols=set(symbols),
            expected_symbol_count=500,
            confirmed_non_trading_by_date={"2026-08-10": [suspended]},
        )
        status = maturity["date_status_by_horizon"]["1"][0]
        self.assertEqual(status["original_expected_symbol_count"], 500)
        self.assertEqual(status["eligible_expected_symbol_count"], 499)
        self.assertEqual(status["excluded_non_trading_count"], 1)
        self.assertEqual(status["excluded_non_trading_symbols"], [suspended])
        self.assertEqual(status["unknown_missing_symbol_count"], 0)
        self.assertEqual(status["completed_eligible_label_count"], 499)
        self.assertEqual(status["status"], "fully_complete")
        self.assertTrue(maturity["label_maturity_ready"])

    def test_48_unknown_missing_symbol_remains_a_label_maturity_blocker(self) -> None:
        symbols = [f"{index:06d}.SZ" for index in range(500)]
        frame = pd.DataFrame({
            "as_of_date": ["2026-08-10"] * 499 + ["2026-08-11"] * 500,
            "symbol": symbols[:-1] + symbols,
            "future_return_1d": [0.01] * 499 + [np.nan] * 500,
            "future_return_3d": [np.nan] * 999,
            "future_return_5d": [np.nan] * 999,
            "future_return_10d": [np.nan] * 999,
            "future_top30_5d": [np.nan] * 999,
        })
        maturity = inspect_label_maturity(
            frame,
            "2026-08-11",
            ("2026-08-10", "2026-08-11"),
            expected_symbols=set(symbols),
            expected_symbol_count=500,
        )
        status = maturity["date_status_by_horizon"]["1"][0]
        self.assertEqual(status["unknown_missing_symbol_count"], 1)
        self.assertEqual(status["unknown_missing_symbols"], [symbols[-1]])
        self.assertEqual(status["excluded_non_trading_count"], 0)
        self.assertEqual(status["status"], "partial")
        self.assertFalse(maturity["label_maturity_ready"])

    def test_49_systemic_cache_stale_is_a_hard_blocker_not_suspension(self) -> None:
        for path in (self.cache / "baostock" / "1d" / "qfq").glob("*.csv"):
            frame = pd.read_csv(path)
            frame = frame.loc[frame["trade_time"].ne("2026-08-11")]
            frame.to_csv(path, index=False)
            atomic_write_json(path.with_suffix(".csv.manifest.json"), {
                "schema_version": MARKET_CACHE_SCHEMA_VERSION,
                "provider": "baostock",
                "frequency": "1d",
                "adjustment": "qfq",
                "symbols": [path.stem.replace("_", ".")],
                "file_sha256": market_cache_file_sha256(path),
            })
        cache = ShadowDailyOps(self._config())._cache_state(
            "2026-08-11",
            ShadowDailyOps(self._config())._frozen_universe_state(),
        )
        self.assertTrue(cache["systemic_cache_stale"])
        self.assertIn("systemic_cache_stale", cache["blocking_failures"])
        self.assertEqual(cache["target_covered_symbol_count"], 0)
        self.assertEqual(cache["unknown_missing_count"], 2)
        self.assertEqual(cache["target_confirmed_non_trading_count"], 0)

    def test_50_no_suspension_evidence_preserves_existing_maturity_result(self) -> None:
        frame = pd.DataFrame({
            "as_of_date": ["2026-08-10", "2026-08-10", "2026-08-11", "2026-08-11"],
            "symbol": self.symbols * 2,
            "future_return_1d": [0.01, 0.02, None, None],
            "future_return_3d": [None] * 4,
            "future_return_5d": [None] * 4,
            "future_return_10d": [None] * 4,
            "future_top30_5d": [None] * 4,
        })
        without_evidence = inspect_label_maturity(
            frame, "2026-08-11", ("2026-08-10", "2026-08-11"),
            expected_symbols=set(self.symbols), expected_symbol_count=2,
        )
        with_empty_evidence = inspect_label_maturity(
            frame, "2026-08-11", ("2026-08-10", "2026-08-11"),
            expected_symbols=set(self.symbols), expected_symbol_count=2,
            confirmed_non_trading_by_date={},
        )
        self.assertEqual(with_empty_evidence, without_evidence)

    def test_51_target_suspension_is_explicit_and_does_not_change_frozen_universe(self) -> None:
        cache_path = self.cache / "baostock" / "1d" / "qfq" / "000002_SZ.csv"
        cache_frame = pd.read_csv(cache_path)
        cache_frame.loc[cache_frame["trade_time"].eq("2026-08-11"), "trade_status"] = 0
        cache_frame.to_csv(cache_path, index=False)
        atomic_write_json(cache_path.with_suffix(".csv.manifest.json"), {
            "schema_version": MARKET_CACHE_SCHEMA_VERSION,
            "provider": "baostock",
            "frequency": "1d",
            "adjustment": "qfq",
            "symbols": [self.symbols[1]],
            "file_sha256": market_cache_file_sha256(cache_path),
        })
        dataset_path = self._write_daily_dataset()
        dataset = pd.read_csv(dataset_path, encoding="utf-8-sig")
        dataset = dataset.loc[~(
            dataset["as_of_date"].eq("2026-08-11")
            & dataset["symbol"].eq(self.symbols[1])
        )]
        dataset.to_csv(dataset_path, index=False, encoding="utf-8-sig")

        ops = ShadowDailyOps(self._config())
        snapshot = ops._snapshot("2026-08-11")
        cache = snapshot["cache_state"]
        dataset_state = snapshot["dataset_state"]
        plan = ops._write_plan("2026-08-11", snapshot)

        self.assertEqual(snapshot["frozen_universe_state"]["frozen_universe_symbol_count"], 2)
        self.assertEqual(cache["target_confirmed_non_trading_symbols"], [self.symbols[1]])
        self.assertEqual(dataset_state["excluded_non_trading_symbols"], [self.symbols[1]])
        self.assertTrue(dataset_state["ready"])
        self.assertTrue(plan["workflow_ready"])
        self.assertIn("generate_target_live_shadow", plan["planned_actions"])

    def test_52_confirmed_non_trading_outcome_is_not_executable_not_zero_return(self) -> None:
        outcomes = pd.DataFrame({
            "as_of_date": ["2026-08-11", "2026-08-11"],
            "symbol": self.symbols,
            "future_return_5d": [np.nan, 0.03],
            "outcome_status": ["pending", "complete"],
        })
        result = _apply_confirmed_non_trading_status(
            outcomes,
            {"2026-08-11": [self.symbols[0]]},
        )
        self.assertEqual(result.loc[0, "outcome_status"], "not_executable")
        self.assertTrue(result.loc[0, "confirmed_non_trading"])
        self.assertTrue(pd.isna(result.loc[0, "future_return_5d"]))
        self.assertEqual(result.loc[1, "outcome_status"], "complete")
        self.assertFalse(result.loc[1, "confirmed_non_trading"])

    def test_53_not_executable_outcomes_do_not_enter_research_aggregation(self) -> None:
        outcomes = pd.DataFrame({
            "as_of_date": ["2026-08-11", "2026-08-11"],
            "symbol": self.symbols,
            "ml_bucket": ["top10", "top10"],
            "shadow_risk_level": ["low", "low"],
            "shadow_action": ["ml_top10_watch", "ml_top10_watch"],
            "future_return_1d": [0.50, 0.01],
            "future_return_3d": [0.50, 0.01],
            "future_return_5d": [0.50, 0.01],
            "future_return_10d": [0.50, 0.01],
            "future_excess_return_5d": [0.50, 0.01],
            "future_rank_pct_5d": [1.0, 0.5],
            "hit_5d": [1, 1],
            "outcome_status": ["not_executable", "complete"],
        })
        dataset = pd.DataFrame({
            "as_of_date": ["2026-08-11", "2026-08-11"],
            "symbol": self.symbols,
        })
        summary = _summary(
            outcomes,
            "synthetic-history.csv",
            "synthetic-dataset.csv",
            dataset,
        )
        self.assertEqual(summary["not_executable_row_count"], 1)
        self.assertEqual(summary["performance_evaluation_row_count"], 1)
        self.assertAlmostEqual(summary["top10_avg_return_5d"], 0.01)

    def test_54_future_window_suspension_does_not_exclude_prediction_date(self) -> None:
        """Only an as-of-date suspension can change that date's denominator."""

        frame = pd.DataFrame({
            "as_of_date": ["2026-08-10", "2026-08-10"],
            "symbol": self.symbols,
            "future_return_1d": [0.01, 0.02],
            "future_return_3d": [0.01, 0.02],
            "future_return_5d": [0.01, 0.02],
            "future_return_10d": [0.01, 0.02],
            "future_top30_5d": [1, 0],
        })
        maturity = inspect_label_maturity(
            frame,
            "2026-08-10",
            ("2026-08-10",),
            expected_symbols=set(self.symbols),
            expected_symbol_count=2,
            # This evidence belongs to a later holding-window date, not to
            # the date whose label maturity is being assessed.
            confirmed_non_trading_by_date={"2026-08-12": [self.symbols[1]]},
        )
        status = maturity["date_status_by_horizon"]["5"][0]
        self.assertEqual(status["excluded_non_trading_count"], 0)
        self.assertEqual(status["eligible_expected_symbol_count"], 2)
        self.assertEqual(status["status"], "fully_complete")


if __name__ == "__main__":
    unittest.main()
