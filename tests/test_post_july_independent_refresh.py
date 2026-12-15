from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.run_post_july_independent_refresh import build_parser, summary_payload
from src.ml.daily_dataset_refresh import (
    label_transition_audit,
    merge_daily_dataset_segments,
)
from src.ml.executable_evaluation import ExecutableEvaluationConfig, ExecutableEvaluator
from src.ml.post_july_independent_refresh import (
    PostJulyIndependentRefresh,
    PostJulyIndependentRefreshConfig,
    PostJulyIndependentRefreshError,
)
from src.ml.shadow_manifest import atomic_write_csv, atomic_write_json, file_sha256


class PostJulyIndependentRefreshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.temp.name)
        self.symbols = [f"{index:06d}.SZ" for index in range(1, 61)]
        self.dates = pd.bdate_range("2026-05-01", "2026-08-11")
        self.frozen_end = pd.Timestamp("2026-07-31")
        self.paths = self._write_fixture()
        self.config = PostJulyIndependentRefreshConfig(
            target_date="2026-08-11",
            working_dataset_path=self.paths["working"],
            frozen_dataset_path=self.paths["frozen_dataset"],
            frozen_oof_path=self.paths["frozen_oof"],
            frozen_metadata_path=self.paths["metadata"],
            frozen_summary_path=self.paths["summary"],
            executable_contract_dir=self.paths["contract"],
            canonical_cache_dir=self.paths["cache"],
            output_dir=self.root / "output",
            expected_frozen_dataset_sha256=None,
            expected_frozen_oof_sha256=None,
            expected_feature_count=72,
            minimum_symbols=60,
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _feature_columns(self) -> list[str]:
        return [f"feature_{index:02d}" for index in range(72)]

    def _frame(self, *, include_future_dates: bool) -> pd.DataFrame:
        features = self._feature_columns()
        last = pd.Timestamp("2026-08-11") if include_future_dates else self.frozen_end
        dates = self.dates[self.dates <= last]
        rows: list[dict[str, object]] = []
        for date_index, date in enumerate(dates):
            for symbol_index, symbol in enumerate(self.symbols):
                row: dict[str, object] = {
                    "as_of_date": date.date().isoformat(),
                    "symbol": symbol,
                    "future_top30_5d": int(symbol_index < 30)
                    if date <= pd.Timestamp("2026-08-05")
                    else np.nan,
                }
                for horizon in (1, 3, 5, 10):
                    mature = date <= {
                        1: pd.Timestamp("2026-08-11"),
                        3: pd.Timestamp("2026-08-07"),
                        5: pd.Timestamp("2026-08-05"),
                        10: pd.Timestamp("2026-07-29"),
                    }[horizon]
                    row[f"future_return_{horizon}d"] = (
                        (symbol_index - 30) / 10000 + date_index / 100000
                        if mature else np.nan
                    )
                    row[f"future_excess_return_{horizon}d"] = row[
                        f"future_return_{horizon}d"
                    ]
                for feature_index, feature in enumerate(features):
                    row[feature] = float(
                        feature_index + symbol_index / 100 + date_index / 1000
                    )
                rows.append(row)
        return pd.DataFrame(rows)

    def _frozen_oof(self, frame: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        dates = sorted(frame["as_of_date"].unique())
        prediction_dates = [date for date in dates if date >= "2026-07-01"]
        for prediction_date in prediction_dates:
            group = frame.loc[frame["as_of_date"].eq(prediction_date)]
            for rank, row in enumerate(
                group.sort_values("symbol", kind="stable").itertuples(index=False),
                start=1,
            ):
                rows.append({
                    "as_of_date": prediction_date,
                    "feature_anchor_date": prediction_date,
                    "prediction_date": prediction_date,
                    "feature_cutoff_date": prediction_date,
                    "evaluation_anchor_date": prediction_date,
                    "symbol": row.symbol,
                    "model_score": 1.0 - rank / 100,
                    "rank": rank,
                    "percentile_rank": 1.0 - (rank - 1) / 59,
                    "top10_flag": int(rank <= 10),
                    "top20_flag": int(rank <= 20),
                    "top50_flag": int(rank <= 50),
                    "outside_top50_flag": int(rank > 50),
                    "future_return_1d": row.future_return_1d,
                    "future_return_3d": row.future_return_3d,
                    "future_return_5d": row.future_return_5d,
                    "future_return_10d": row.future_return_10d,
                    "future_excess_return_1d": row.future_excess_return_1d,
                    "future_excess_return_3d": row.future_excess_return_3d,
                    "future_excess_return_5d": row.future_excess_return_5d,
                    "future_excess_return_10d": row.future_excess_return_10d,
                    "walk_forward_window_id": "wf_2026-07",
                    "train_start_date": "2026-05-01",
                    "train_end_date": "2026-06-30",
                    "label_maturity_cutoff": "2026-06-30",
                    "feature_count": 72,
                    "target": "future_top30_5d",
                    "model_type": "logistic",
                    "prediction_timing": "after_close",
                    "evaluation_source": "synthetic",
                })
        return pd.DataFrame(rows)

    def _write_fixture(self) -> dict[str, Path]:
        frozen = self._frame(include_future_dates=False)
        working = self._frame(include_future_dates=True)
        frozen_dataset = self.root / "frozen_dataset.csv"
        working_dataset = self.root / "working_dataset.csv"
        atomic_write_csv(frozen_dataset, frozen)
        atomic_write_csv(working_dataset, working)
        oof = self._frozen_oof(frozen)
        oof_path = self.root / "frozen_oof.csv"
        atomic_write_csv(oof_path, oof)
        features = self._feature_columns()
        signature = {
            "dataset_hash": file_sha256(frozen_dataset),
            "dataset_rows": len(frozen),
            "dataset_min_date": str(frozen["as_of_date"].min()),
            "dataset_max_date": "2026-07-31",
        }
        parameters = {
            "C": 1.0, "class_weight": "balanced", "max_iter": 2000,
            "random_state": 42, "solver": "lbfgs", "penalty": "deprecated",
            "dual": False, "fit_intercept": True, "intercept_scaling": 1,
            "l1_ratio": 0.0, "n_jobs": None, "tol": 0.0001,
            "verbose": 0, "warm_start": False,
        }
        metadata_path = self.root / "metadata.json"
        atomic_write_json(metadata_path, {
            "dataset_signature": signature,
            "dataset_hash": signature["dataset_hash"],
            "dataset_rows": signature["dataset_rows"],
            "dataset_min_date": signature["dataset_min_date"],
            "dataset_max_date": signature["dataset_max_date"],
            "target": "future_top30_5d", "model_type": "logistic",
            "prediction_timing": "after_close", "feature_count": 72,
            "feature_columns": sorted(features), "purge_method": "test_purge",
            "purge_version": "test_v1", "oof_config": {
                "initial_train_end": "2026-06-30", "min_train_samples": 5000,
                "minimum_symbols": 60,
            },
            "walk_forward_windows": [{
                "status": "trained", "feature_columns": features,
                "model_parameters": parameters,
            }],
        })
        summary_path = self.root / "summary.json"
        atomic_write_json(summary_path, {"research_only": True})
        working_metadata = Path(str(working_dataset) + ".meta.json")
        atomic_write_json(working_metadata, {
            "build_mode": "daily_cache_only_partial_future_v1",
            "target_date": "2026-08-11",
            "max_as_of_date": "2026-08-11",
            "symbols_count": len(self.symbols),
            "feature_columns": features,
            "label_columns": [
                column for column in working.columns
                if column.startswith(("future_", "hit_"))
            ],
            "source_frozen_dataset": str(frozen_dataset),
            "source_dataset": "synthetic-prior-daily-dataset.csv",
            "symbols_file": "synthetic-liquid500.txt",
            "symbols_hash": "synthetic",
            "network_access": False,
        })
        contract = self.root / "contract"
        contract.mkdir()
        outcomes = self._outcomes(oof)
        outcomes_path = contract / "executable_symbol_outcomes.csv"
        atomic_write_csv(outcomes_path, outcomes)
        executable_metadata = {
            "evaluation_version": "executable_evaluation_v1", "mode": "full",
            "entry_price": "open", "prediction_timing": "after_close",
            "cost_config": {
                "buy_commission_rate": 0.001, "sell_commission_rate": 0.001,
                "minimum_commission": None, "stamp_duty_rate": 0.0,
                "slippage_rate": 0.002, "transfer_fee_rate": 0.0,
                "round_lot_size": 100, "cost_model_version": "unified_round_trip_rate_v1",
                "minimum_commission_not_modeled": True,
                "position_sizing_not_modeled": True,
            },
            "provider": "baostock", "frequency": "1d", "adjustment": "qfq",
            "authoritative_research_execution_tier": "validated_rule",
            "tradability_rule_version": "a_share_price_limit_rules_v1",
            "limit_detection_mode": "validated_point_in_time_rule",
            "market_data_hash": "synthetic", "primary_portfolio_policy": "no_replacement_cash",
            "reader_contract_version": "market_cache_reader_contract_v1",
            "market_source_selection_contract": {
                "version": "local_market_coverage_v1",
                "source_roots": ["synthetic/cache"],
            },
        }
        exec_metadata = contract / "executable_evaluation_metadata.json"
        atomic_write_json(exec_metadata, executable_metadata)
        audit = contract / "executable_data_audit.json"
        atomic_write_json(audit, {"audit_version": "synthetic"})
        source_manifest = contract / "executable_market_source_manifest.csv"
        atomic_write_csv(source_manifest, pd.DataFrame())
        manifest = contract / "executable_contract_manifest.json"
        atomic_write_json(manifest, {
            "contract_version": "executable_outcome_frozen_contract_v1",
            "outcomes_sha256": file_sha256(outcomes_path),
            "metadata_sha256": file_sha256(exec_metadata),
            "audit_sha256": file_sha256(audit),
            "baseline_oof_sha256": file_sha256(oof_path),
            "market_data_hash": "synthetic",
            "market_source_manifest_hash": file_sha256(source_manifest),
            "evaluation_code_version": "executable_evaluation_v1",
            "tradability_rule_version": "a_share_price_limit_rules_v1",
            "cost_config_hash": self._stable_payload_hash(executable_metadata["cost_config"]),
            "reader_contract_version": "market_cache_reader_contract_v1",
            "row_count": len(outcomes), "duplicate_key_count": 0,
        })
        return {
            "frozen_dataset": frozen_dataset, "working": working_dataset,
            "working_metadata": working_metadata,
            "frozen_oof": oof_path, "metadata": metadata_path, "summary": summary_path,
            "contract": contract, "cache": self.root / "cache",
        }

    @staticmethod
    def _stable_payload_hash(value: dict) -> str:
        import hashlib
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _outcomes(oof: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for row in oof.itertuples(index=False):
            for horizon in (1, 3, 5, 10):
                rows.append({
                    "prediction_date": row.prediction_date, "symbol": row.symbol,
                    "prediction_timing": "after_close", "horizon": horizon,
                    "score": row.model_score, "rank": row.rank,
                    "outcome_status": "completed", "validated_rule_executable": True,
                    "entry_date": row.prediction_date, "exit_date": row.prediction_date,
                    "entry_price": 10.0, "exit_price": 10.1,
                    "gross_return": 0.01, "execution_reason": "validated_rule_executable",
                })
        return pd.DataFrame(rows)

    def _frozen(self) -> dict:
        service = PostJulyIndependentRefresh(self.config)
        paths = service._input_paths()
        return service._validate_frozen_contract(
            pd.read_csv(paths["frozen_dataset"]),
            pd.read_csv(paths["frozen_oof"]),
            json.loads(paths["frozen_metadata"].read_text(encoding="utf-8")),
            json.loads(paths["frozen_summary"].read_text(encoding="utf-8")),
            service._hashes(paths.values()),
        )

    def test_01_snapshot_separates_feature_and_observation_cutoffs(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        frozen = self._frozen()
        with patch.object(service, "_cache_common_dates", return_value=[
            "2026-07-28", "2026-07-29", "2026-07-30", "2026-07-31",
            "2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06",
            "2026-08-07", "2026-08-10", "2026-08-11", "2026-08-12",
        ]):
            snapshot = service._snapshot_contract(
                pd.read_csv(self.paths["working"]),
                frozen,
                json.loads(self.paths["working_metadata"].read_text(encoding="utf-8")),
            )
        self.assertEqual(snapshot["feature_data_end_date"], "2026-08-11")
        self.assertEqual(snapshot["label_observation_cutoff_date"], "2026-08-12")
        self.assertEqual(snapshot["actual_label_frontier_by_horizon"]["5"], "2026-08-05")
        self.assertEqual(snapshot["future_top30_5d_frontier"], "2026-08-05")

    def test_02_frozen_oof_is_an_authoritative_direct_reference(self) -> None:
        frozen = self._frozen()
        oof = pd.read_csv(self.paths["frozen_oof"]).sample(frac=1.0, random_state=7)
        report = PostJulyIndependentRefresh(self.config)._frozen_oof_reference(
            oof, frozen
        )
        self.assertTrue(report["frozen_oof_integrity_passed"])
        self.assertEqual(report["mode"], "authoritative_direct_reference")
        self.assertFalse(report["historical_oof_replay_performed"])
        self.assertEqual(report["duplicate_key_count"], 0)
        self.assertEqual(report["required_columns_missing"], [])

    def test_03_pending_5d_is_not_zero_filled(self) -> None:
        frozen = self._frozen()
        service = PostJulyIndependentRefresh(self.config)
        post = pd.DataFrame({
            "prediction_date": ["2026-08-03"] * 60 + ["2026-08-05"] * 60,
            "symbol": self.symbols * 2, "prediction_timing": ["after_close"] * 120,
            "future_return_1d": [0.01] * 120, "future_return_3d": [0.01] * 120,
            "future_return_5d": [0.01] * 60 + [np.nan] * 60,
            "future_return_10d": [np.nan] * 120,
            "model_score": list(np.linspace(1, 0, 60)) * 2,
            "rank": list(range(1, 61)) * 2, "feature_cutoff_date": ["2026-08-03"] * 60 + ["2026-08-05"] * 60,
            "evaluation_anchor_date": ["2026-08-03"] * 60 + ["2026-08-05"] * 60,
        })
        maturity = service._maturity_summary(post, frozen["symbols"])
        daily = service._post_daily_metrics(post, maturity, frozen)
        pending = daily.loc[(daily["prediction_date"].eq("2026-08-05")) & daily["horizon"].eq(5)].iloc[0]
        self.assertEqual(pending["outcome_status"], "pending")
        self.assertTrue(pd.isna(pending["top20_gross_return"]))

    def test_04_less_than_ten_mature_5d_dates_is_early_checkpoint(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        oof = pd.DataFrame({
            "prediction_date": ["2026-08-03"] * 60 + ["2026-08-04"] * 60 + ["2026-08-05"] * 60,
            "symbol": self.symbols * 3,
            "future_return_1d": [0.01] * 180,
            "future_return_3d": [0.01] * 180,
            "future_return_5d": [0.01] * 180,
            "future_return_10d": [np.nan] * 180,
        })
        maturity = service._maturity_summary(oof, tuple(self.symbols))
        self.assertEqual(maturity["by_horizon"]["5"]["mature_date_count"], 3)
        self.assertLess(maturity["by_horizon"]["5"]["mature_date_count"], 10)

    def test_04b_cache_observation_frontier_keeps_later_labels_pending(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        oof = pd.DataFrame({
            "prediction_date": ["2026-08-05"] * 60 + ["2026-08-06"] * 60,
            "symbol": self.symbols * 2,
            "future_return_1d": [0.01] * 120,
            "future_return_3d": [0.01] * 120,
            "future_return_5d": [0.01] * 120,
            "future_return_10d": [np.nan] * 120,
        })
        maturity = service._maturity_summary(
            oof,
            tuple(self.symbols),
            maximum_mature_dates={"1": "2026-08-11", "3": "2026-08-07", "5": "2026-08-05", "10": "2026-07-29"},
        )
        self.assertEqual(maturity["by_horizon"]["5"]["mature_dates"], ["2026-08-05"])
        self.assertEqual(
            maturity["date_status_by_horizon"]["5"]["2026-08-06"], "pending"
        )

    def test_05_input_hashes_are_unchanged_by_contract_checks(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        paths = service._input_paths()
        before = service._hashes(paths.values())
        self._frozen()
        after = service._hashes(paths.values())
        self.assertEqual(before, after)

    def test_06_feature_contract_change_is_blocked(self) -> None:
        working = pd.read_csv(self.paths["working"])
        working = working.drop(columns=["feature_71"])
        atomic_write_csv(self.paths["working"], working)
        frozen = self._frozen()
        with patch.object(PostJulyIndependentRefresh, "_cache_common_dates", return_value=["2026-08-11"]):
            with self.assertRaisesRegex(PostJulyIndependentRefreshError, "feature order"):
                PostJulyIndependentRefresh(self.config)._snapshot_contract(
                    working,
                    frozen,
                    json.loads(
                        self.paths["working_metadata"].read_text(encoding="utf-8")
                    ),
                )

    def test_07_cli_supports_only_execute_and_documents_real_flags(self) -> None:
        args = build_parser().parse_args([
            "--mode", "execute", "--target-date", "2026-08-11",
            "--working-dataset", "synthetic.csv",
        ])
        self.assertEqual(args.mode, "execute")
        self.assertEqual(args.target_date, "2026-08-11")
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["--mode", "smoke"])

    def test_08_target_universe_mismatch_blocks_snapshot(self) -> None:
        working = pd.read_csv(self.paths["working"])
        target = working["as_of_date"].eq("2026-08-11")
        working = working.loc[~(target & working["symbol"].eq(self.symbols[-1]))]
        frozen = self._frozen()
        with self.assertRaisesRegex(
            PostJulyIndependentRefreshError, "target universe differs"
        ):
            PostJulyIndependentRefresh(self.config)._snapshot_contract(
                working, frozen
            )

    def test_09_historical_label_maturity_uses_frozen_labels_only(self) -> None:
        oof = pd.DataFrame({
            "prediction_date": ["2026-07-30", "2026-07-30", "2026-07-31"],
            "future_return_5d": [0.01, 0.02, np.nan],
            "future_return_1d": [0.01, 0.02, 0.03],
        })
        maturity = PostJulyIndependentRefresh._label_maturity_from_oof(oof)
        self.assertEqual(
            maturity["date_status_by_horizon"]["5"]["2026-07-30"], "mature"
        )
        self.assertEqual(
            maturity["date_status_by_horizon"]["5"]["2026-07-31"], "pending"
        )

    def test_10_synthetic_run_writes_only_the_versioned_extension(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        frozen = self._frozen()
        working = pd.read_csv(self.paths["working"])
        post = self._frozen_oof(working).loc[
            lambda frame: frame["prediction_date"].gt("2026-07-31")
        ].reset_index(drop=True)
        outcomes = self._outcomes(post)
        executable = {
            "outcomes": outcomes,
            "parity_report": {
                "historical_contract_a_static_integrity_passed": True,
            },
            "market_contract": {"current_market_data_hash": "synthetic"},
            "coverage": {},
            "maturity_by_horizon": {},
        }
        input_paths = service._input_paths()
        before = service._hashes(input_paths.values())
        with (
            patch.object(service, "_cache_common_dates", return_value=[
                "2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06",
                "2026-08-07", "2026-08-10", "2026-08-11", "2026-08-12",
            ]),
            patch.object(service, "_build_post_july_oof", return_value=(post, [])),
            patch.object(service, "_build_executable_extension", return_value=executable),
            patch.object(service, "_post_daily_metrics", return_value=pd.DataFrame()),
            patch.object(service, "_topk_summary", return_value=pd.DataFrame()),
            patch.object(service, "_market_opportunity", return_value=pd.DataFrame()),
            patch.object(service, "_july_comparison", return_value=pd.DataFrame()),
            patch.object(service, "_validate_archived_research_boundaries", return_value={}),
            patch.object(service, "_protected_paths", side_effect=lambda paths: list(paths.values())),
        ):
            result = service.run()
        self.assertTrue(result["summary"]["research_only"])
        self.assertEqual(
            result["summary"]["checkpoint_status"], "early_independent_checkpoint"
        )
        self.assertFalse(result["summary"]["production_write_performed"])
        self.assertTrue(result["paths"]["dataset_manifest"].is_file())
        self.assertTrue(result["paths"]["oof"].is_file())
        self.assertTrue(result["paths"]["outcomes"].is_file())
        self.assertEqual(list(self.root.glob(".output.staging_*")), [])
        self.assertEqual(before, service._hashes(input_paths.values()))
        with self.assertRaises(FileExistsError):
            service.run()

    def test_11_archive_immutable_records_exclude_live_state_reference(self) -> None:
        immutable = self.root / "immutable.json"
        mutable = self.root / "current_state.md"
        immutable.write_text("frozen", encoding="utf-8")
        mutable.write_text("live", encoding="utf-8")
        archive = self.root / "archive.json"
        atomic_write_json(archive, {
            "immutable": {"path": str(immutable), "sha256": file_sha256(immutable)},
            "current_state": {
                "path": str(mutable),
                "sha256": "historic-hash",
                "mutable_reference": True,
                "live_reference": True,
            },
        })
        paths = PostJulyIndependentRefresh._archive_immutable_paths(archive)
        self.assertEqual(paths, {immutable})

    def test_12_invalid_archived_boundary_blocks_before_output(self) -> None:
        archive = self.root / "july_2026_research_archive_manifest.json"
        archive.write_text("{}", encoding="utf-8")
        blocked = PostJulyIndependentRefresh(self.config)
        with (
            patch.object(
                PostJulyIndependentRefresh,
                "PROTECTED_ARTIFACT_PATHS",
                (archive,),
            ),
            patch(
            "src.research.july_research_archive.verify_july_2026_research_archive",
            return_value={"archive_ready": False},
            ),
        ):
            with self.assertRaisesRegex(
                PostJulyIndependentRefreshError, "archive validation failed"
            ):
                blocked._validate_archived_research_boundaries()

    def test_13_missing_or_mismatched_daily_ops_metadata_blocks_snapshot(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        frozen = self._frozen()
        working = pd.read_csv(self.paths["working"])
        with patch.object(service, "_cache_common_dates", return_value=["2026-08-12"]):
            with self.assertRaisesRegex(
                PostJulyIndependentRefreshError, "metadata is missing or invalid"
            ):
                service._snapshot_contract(working, frozen, None)
            metadata = json.loads(
                self.paths["working_metadata"].read_text(encoding="utf-8")
            )
            metadata["target_date"] = "2026-08-10"
            with self.assertRaisesRegex(
                PostJulyIndependentRefreshError, "metadata contract mismatch: target_date"
            ):
                service._snapshot_contract(working, frozen, metadata)

    def test_14_frozen_logistic_parameters_are_explicitly_applied(self) -> None:
        class FakePipeline:
            def __init__(self) -> None:
                self.values: dict[str, object] = {}

            def set_params(self, **values: object) -> "FakePipeline":
                self.values.update(values)
                return self

        pipeline = FakePipeline()
        service = PostJulyIndependentRefresh(self.config)
        with patch.object(service.preprocessor, "build_pipeline", return_value=pipeline):
            result = service._build_frozen_logistic_pipeline({
                "max_iter": 2000,
                "class_weight": "balanced",
                "random_state": 42,
            })
        self.assertIs(result, pipeline)
        self.assertEqual(pipeline.values["model__max_iter"], 2000)
        self.assertEqual(pipeline.values["model__class_weight"], "balanced")
        self.assertEqual(pipeline.values["model__random_state"], 42)

    def test_15_authoritative_training_uses_frozen_features_and_matured_labels(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        frozen = self._frozen()
        working = pd.read_csv(self.paths["working"])
        frozen["frozen_dataset"].loc[0, "future_top30_5d"] = np.nan
        working.loc[0, "future_top30_5d"] = 1
        training, parity = service._authoritative_training_frame(working, frozen)
        historical = training.loc[training["as_of_date"].le("2026-07-31")]
        expected = pd.read_csv(self.paths["frozen_dataset"])
        self.assertTrue(parity["parity_passed"])
        self.assertEqual(
            historical["feature_00"].tolist(), expected["feature_00"].tolist()
        )
        self.assertEqual(training.loc[0, "future_top30_5d"], 1)
        self.assertEqual(parity["label_transition_audit"]["newly_matured_rows"], 1)
        self.assertTrue(parity["feature_parity"]["feature_parity_passed"])
        pd.testing.assert_frame_equal(
            training.loc[training["as_of_date"].gt("2026-07-31")].reset_index(
                drop=True
            ),
            working.loc[working["as_of_date"].gt("2026-07-31")].reset_index(
                drop=True
            ),
            check_dtype=False,
        )

    def test_16_working_historical_feature_drift_hard_blocks_training(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        frozen = self._frozen()
        working = pd.read_csv(self.paths["working"])
        working.loc[0, "feature_00"] += 1.0
        with self.assertRaisesRegex(
            PostJulyIndependentRefreshError, "feature_mismatch_rows"
        ):
            service._authoritative_training_frame(working, frozen)

    def test_17_working_mature_target_recompute_drift_is_warning_only(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        frozen = self._frozen()
        working = pd.read_csv(self.paths["working"])
        frozen_value = int(frozen["frozen_dataset"].loc[0, "future_top30_5d"])
        working.loc[0, "future_top30_5d"] = 1 - int(
            working.loc[0, "future_top30_5d"]
        )
        training, parity = service._authoritative_training_frame(working, frozen)
        self.assertTrue(parity["parity_passed"])
        self.assertTrue(parity["candidate_label_source_drift_detected"])
        self.assertTrue(parity["committed_label_transition_passed"])
        self.assertEqual(training.loc[0, "future_top30_5d"], frozen_value)
        self.assertEqual(
            parity["target_maturity_audit"]["mature_disagreement_rows"], 1
        )
        self.assertEqual(
            parity["target_maturity_audit"][
                "committed_mature_value_changed_rows"
            ],
            0,
        )
        self.assertIn("mature_label_recompute_disagreement", parity["warnings"])

    def test_17b_non_target_candidate_disagreement_is_warning_only(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        frozen = self._frozen()
        working = pd.read_csv(self.paths["working"])
        frozen["frozen_dataset"]["future_rank_pct_2d"] = 0.5
        working["future_rank_pct_2d"] = 0.5
        working.loc[0, "future_rank_pct_2d"] = 0.5020040080160321
        training, parity = service._authoritative_training_frame(working, frozen)
        self.assertTrue(parity["parity_passed"])
        self.assertEqual(training.loc[0, "future_rank_pct_2d"], 0.5)
        self.assertEqual(
            parity["candidate_label_recompute_audit"][
                "candidate_mature_disagreement_rows"
            ],
            1,
        )
        self.assertEqual(
            parity["candidate_label_recompute_audit"][
                "candidate_mature_disagreement_columns"
            ],
            ["future_rank_pct_2d"],
        )
        self.assertTrue(parity["committed_label_transition_passed"])

    def test_17c_committed_mature_change_still_hard_blocks(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        frozen = self._frozen()
        working = pd.read_csv(self.paths["working"])
        authoritative, audit = merge_daily_dataset_segments(
            frozen["frozen_dataset"], working
        )
        authoritative.loc[0, "future_top30_5d"] = 1 - int(
            authoritative.loc[0, "future_top30_5d"]
        )
        audit["committed_label_transition_audit"] = label_transition_audit(
            frozen["frozen_dataset"], authoritative
        )
        with (
            patch(
                "src.ml.post_july_independent_refresh."
                "merge_daily_dataset_segments",
                return_value=(authoritative, audit),
            ),
            self.assertRaisesRegex(
                PostJulyIndependentRefreshError, "mature_value_changed_rows"
            ),
        ):
            service._authoritative_training_frame(working, frozen)

    def test_17d_committed_mature_regression_still_hard_blocks(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        frozen = self._frozen()
        working = pd.read_csv(self.paths["working"])
        authoritative, audit = merge_daily_dataset_segments(
            frozen["frozen_dataset"], working
        )
        authoritative.loc[0, "future_top30_5d"] = np.nan
        audit["committed_label_transition_audit"] = label_transition_audit(
            frozen["frozen_dataset"], authoritative
        )
        with (
            patch(
                "src.ml.post_july_independent_refresh."
                "merge_daily_dataset_segments",
                return_value=(authoritative, audit),
            ),
            self.assertRaisesRegex(
                PostJulyIndependentRefreshError, "regressed_to_pending_rows"
            ),
        ):
            service._authoritative_training_frame(working, frozen)

    def test_17e_authoritative_frame_reuses_shared_merge_helper(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        frozen = self._frozen()
        working = pd.read_csv(self.paths["working"])
        with patch(
            "src.ml.post_july_independent_refresh.merge_daily_dataset_segments",
            wraps=merge_daily_dataset_segments,
        ) as merge_helper:
            training, parity = service._authoritative_training_frame(
                working, frozen
            )
        merge_helper.assert_called_once()
        self.assertTrue(parity["parity_passed"])
        self.assertEqual(len(training), len(working))

    def test_18_staging_failure_leaves_no_final_output(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        original_write_json = atomic_write_json
        calls = 0

        def fail_mid_staging(path: Path, payload: dict) -> None:
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("synthetic staged write failure")
            original_write_json(path, payload)

        frozen = self._frozen()
        working = pd.read_csv(self.paths["working"])
        post = self._frozen_oof(working).loc[
            lambda frame: frame["prediction_date"].gt("2026-07-31")
        ].reset_index(drop=True)
        executable = {
            "outcomes": self._outcomes(post),
            "parity_report": {
                "historical_contract_a_static_integrity_passed": True,
            },
            "market_contract": {"current_market_data_hash": "synthetic"},
            "coverage": {}, "maturity_by_horizon": {},
        }
        with (
            patch.object(service, "_cache_common_dates", return_value=["2026-08-12"]),
            patch.object(service, "_build_post_july_oof", return_value=(post, [])),
            patch.object(service, "_build_executable_extension", return_value=executable),
            patch.object(service, "_post_daily_metrics", return_value=pd.DataFrame()),
            patch.object(service, "_topk_summary", return_value=pd.DataFrame()),
            patch.object(service, "_market_opportunity", return_value=pd.DataFrame()),
            patch.object(service, "_july_comparison", return_value=pd.DataFrame()),
            patch.object(service, "_validate_archived_research_boundaries", return_value={}),
            patch.object(service, "_protected_paths", side_effect=lambda paths: list(paths.values())),
            patch("src.ml.post_july_independent_refresh.atomic_write_json", side_effect=fail_mid_staging),
        ):
            with self.assertRaisesRegex(RuntimeError, "staged write failure"):
                service.run()
        self.assertFalse(self.config.resolved_output_dir.exists())
        self.assertEqual(list(self.root.glob(".output.staging_*")), [])

    def test_19_protected_hash_failure_leaves_no_final_output(self) -> None:
        service = PostJulyIndependentRefresh(self.config)
        original_hashes = service._hashes
        calls = 0

        def changed_after_write(paths: list[Path]) -> dict[str, str]:
            nonlocal calls
            calls += 1
            values = original_hashes(paths)
            if calls == 2:
                values["synthetic_protected_change"] = "changed"
            return values

        frozen = self._frozen()
        working = pd.read_csv(self.paths["working"])
        post = self._frozen_oof(working).loc[
            lambda frame: frame["prediction_date"].gt("2026-07-31")
        ].reset_index(drop=True)
        executable = {
            "outcomes": self._outcomes(post),
            "parity_report": {
                "historical_contract_a_static_integrity_passed": True,
            },
            "market_contract": {"current_market_data_hash": "synthetic"},
            "coverage": {}, "maturity_by_horizon": {},
        }
        with (
            patch.object(service, "_cache_common_dates", return_value=["2026-08-12"]),
            patch.object(service, "_build_post_july_oof", return_value=(post, [])),
            patch.object(service, "_build_executable_extension", return_value=executable),
            patch.object(service, "_post_daily_metrics", return_value=pd.DataFrame()),
            patch.object(service, "_topk_summary", return_value=pd.DataFrame()),
            patch.object(service, "_market_opportunity", return_value=pd.DataFrame()),
            patch.object(service, "_july_comparison", return_value=pd.DataFrame()),
            patch.object(service, "_validate_archived_research_boundaries", return_value={}),
            patch.object(service, "_protected_paths", side_effect=lambda paths: list(paths.values())),
            patch.object(service, "_hashes", side_effect=changed_after_write),
        ):
            with self.assertRaisesRegex(PostJulyIndependentRefreshError, "frozen input changed"):
                service.run()
        self.assertFalse(self.config.resolved_output_dir.exists())
        self.assertEqual(list(self.root.glob(".output.staging_*")), [])

    def test_20_executable_evaluation_is_path_dependent(self) -> None:
        oof = self._frozen_oof(pd.read_csv(self.paths["frozen_dataset"]))
        selected_dates = sorted(oof["prediction_date"].unique())[-2:]
        outcomes = self._outcomes(oof.loc[oof["prediction_date"].isin(selected_dates)])
        evaluator = ExecutableEvaluator(ExecutableEvaluationConfig())
        continuous = evaluator.evaluate_by_date(outcomes)
        separate = pd.concat([
            evaluator.evaluate_by_date(
                outcomes.loc[outcomes["prediction_date"].eq(date)]
            )
            for date in selected_dates
        ], ignore_index=True)
        key = (
            continuous["prediction_date"].eq(selected_dates[-1])
            & continuous["horizon"].eq(5)
        )
        continuous_turnover = continuous.loc[key,
            "validated_rule_no_replacement_cash_top20_total_turnover"
        ].iloc[0]
        separate_turnover = separate.loc[
            (separate["prediction_date"].eq(selected_dates[-1]))
            & separate["horizon"].eq(5),
            "validated_rule_no_replacement_cash_top20_total_turnover"
        ].iloc[0]
        self.assertNotEqual(continuous_turnover, separate_turnover)

    def test_21_runner_reports_current_frozen_reference_fields(self) -> None:
        payload = summary_payload({
            "summary": {
                "checkpoint_status": "early_independent_checkpoint",
                "mature_5d_date_count": 5,
                "formal_stability_decision_allowed": False,
                "frozen_oof_integrity_passed": True,
                "historical_training_input_parity_passed": True,
                "executable_contract_a_static_integrity_passed": True,
            },
            "paths": {"summary": self.root / "output" / "summary.json"},
        })
        self.assertTrue(payload["frozen_oof_integrity_passed"])
        self.assertTrue(payload["historical_training_input_parity_passed"])
        self.assertTrue(
            payload["executable_contract_a_static_integrity_passed"]
        )
        self.assertNotIn("overlap_parity_passed", payload)


if __name__ == "__main__":
    unittest.main()
