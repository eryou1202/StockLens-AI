from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.run_research_preflight import build_parser
from src.ml.executable_outcome_reconciliation import (
    build_frozen_contract_manifest,
)
from src.ml.post_july_independent_refresh import (
    PostJulyIndependentRefresh,
    PostJulyIndependentRefreshError,
)
from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    file_sha256,
)
from src.research.research_preflight import (
    BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
    POST_JULY_INDEPENDENT_REFRESH_WORKFLOW,
    ResearchPreflight,
    ResearchPreflightConfig,
    training_memory_command,
)


class ResearchPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.temp.name)
        self.paths = self._build_fixture()
        self.service = ResearchPreflight(ResearchPreflightConfig(
            project_root=self.root,
            dataset="dataset.csv",
            baseline_oof="baseline_oof.csv",
            baseline_metadata="baseline_metadata.json",
            baseline_summary="baseline_summary.json",
            executable_outcomes="contract/executable_symbol_outcomes.csv",
            executable_metadata="contract/executable_evaluation_metadata.json",
            executable_audit="contract/executable_data_audit.json",
            executable_contract_manifest="contract/executable_contract_manifest.json",
            market_source_manifest="contract/executable_market_source_manifest.csv",
        ))

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _build_fixture(self) -> dict[str, Path]:
        contract = self.root / "contract"
        market = self.root / "market"
        contract.mkdir(parents=True)
        market.mkdir(parents=True)
        dataset_path = self.root / "dataset.csv"
        oof_path = self.root / "baseline_oof.csv"
        metadata_path = self.root / "baseline_metadata.json"
        summary_path = self.root / "baseline_summary.json"
        outcomes_path = contract / "executable_symbol_outcomes.csv"
        executable_metadata_path = contract / "executable_evaluation_metadata.json"
        audit_path = contract / "executable_data_audit.json"
        source_manifest_path = contract / "executable_market_source_manifest.csv"
        manifest_path = contract / "executable_contract_manifest.json"

        dataset = pd.DataFrame([
            {"as_of_date": "2026-07-30", "symbol": "000001.SZ", "feature": 1.0},
            {"as_of_date": "2026-07-31", "symbol": "000001.SZ", "feature": 2.0},
        ])
        atomic_write_csv(dataset_path, dataset)
        signature = {
            "dataset_hash": file_sha256(dataset_path),
            "dataset_rows": 2,
            "dataset_min_date": "2026-07-30",
            "dataset_max_date": "2026-07-31",
        }
        oof = pd.DataFrame([{
            "prediction_date": "2026-07-31",
            "symbol": "000001.SZ",
            "prediction_timing": "after_close",
            "target": "future_top30_5d",
        }])
        atomic_write_csv(oof_path, oof)
        atomic_write_json(metadata_path, {
            "dataset_hash": signature["dataset_hash"],
            "dataset_signature": signature,
            "feature_columns": ["feature"],
            "feature_count": 1,
            "target": "future_top30_5d",
            "prediction_timing": "after_close",
        })
        atomic_write_json(summary_path, {"research_only": True})

        source = market / "000001_SZ.csv"
        source.write_text("date,close\n2026-07-31,10.0\n", encoding="utf-8")
        sidecar = source.with_suffix(source.suffix + ".manifest.json")
        atomic_write_json(sidecar, {"schema_version": "test"})
        source_manifest = pd.DataFrame([{
            "symbol": "000001.SZ",
            "source_path": str(source),
            "source_file_sha256": file_sha256(source),
            "manifest_sha256": file_sha256(sidecar),
            "provider": "baostock",
            "frequency": "1d",
            "adjustment": "qfq",
            "reader_contract_version": "market_cache_reader_contract_v1",
        }])
        atomic_write_csv(source_manifest_path, source_manifest)

        outcomes = pd.DataFrame([{
            "prediction_date": "2026-07-31",
            "symbol": "000001.SZ",
            "prediction_timing": "after_close",
            "horizon": 1,
        }])
        atomic_write_csv(outcomes_path, outcomes)
        executable_metadata = {
            "evaluation_version": "executable_evaluation_v1",
            "mode": "full",
            "entry_price": "open",
            "prediction_timing": "after_close",
            "provider": "baostock",
            "frequency": "1d",
            "adjustment": "qfq",
            "authoritative_research_execution_tier": "validated_rule",
            "reader_contract_version": "market_cache_reader_contract_v1",
            "tradability_rule_version": "a_share_price_limit_rules_v1",
            "limit_detection_mode": "validated_point_in_time_rule",
            "market_data_hash": "market-hash",
            "primary_portfolio_policy": "no_replacement_cash",
            "market_source_selection_contract": {
                "version": "local_market_coverage_v1",
                "source_roots": [str(market)],
            },
            "cost_config": {
                "buy_commission_rate": 0.001,
                "sell_commission_rate": 0.001,
                "minimum_commission": None,
                "stamp_duty_rate": 0.0,
                "slippage_rate": 0.002,
                "transfer_fee_rate": 0.0,
                "round_lot_size": 100,
                "cost_model_version": "unified_round_trip_rate_v1",
                "minimum_commission_not_modeled": True,
                "position_sizing_not_modeled": True,
            },
        }
        atomic_write_json(executable_metadata_path, executable_metadata)
        atomic_write_json(audit_path, {"network_access_used": False})
        frozen = build_frozen_contract_manifest(
            outcomes_path=outcomes_path,
            metadata_path=executable_metadata_path,
            audit_path=audit_path,
            baseline_oof_path=oof_path,
            market_source_manifest_path=source_manifest_path,
            metadata=executable_metadata,
            outcomes=outcomes,
            generated_at="2026-08-01T00:00:00+00:00",
        )
        atomic_write_json(manifest_path, frozen)
        return {
            "dataset": dataset_path,
            "oof": oof_path,
            "metadata": metadata_path,
            "summary": summary_path,
            "outcomes": outcomes_path,
            "executable_metadata": executable_metadata_path,
            "audit": audit_path,
            "source_manifest": source_manifest_path,
            "contract_manifest": manifest_path,
            "source": source,
            "sidecar": sidecar,
        }

    def _post_july_service(self) -> ResearchPreflight:
        return ResearchPreflight(ResearchPreflightConfig(
            workflow=POST_JULY_INDEPENDENT_REFRESH_WORKFLOW,
            project_root=self.root,
            dataset="dataset.csv",
            baseline_oof="baseline_oof.csv",
            baseline_metadata="baseline_metadata.json",
            baseline_summary="baseline_summary.json",
            executable_outcomes="contract/executable_symbol_outcomes.csv",
            executable_metadata="contract/executable_evaluation_metadata.json",
            executable_audit="contract/executable_data_audit.json",
            executable_contract_manifest="contract/executable_contract_manifest.json",
            market_source_manifest="contract/executable_market_source_manifest.csv",
        ))

    def test_01_preflight_cli_parser(self) -> None:
        args = build_parser().parse_args([
            "--workflow", "training-memory",
            "--output", "report.json",
        ])
        self.assertEqual(args.workflow, "training-memory")
        self.assertEqual(args.output, "report.json")

    def test_02_missing_sklearn_blocks_without_installing(self) -> None:
        real_import = importlib.import_module

        def import_without_sklearn(name: str):
            if name == "sklearn":
                raise ModuleNotFoundError("No module named 'sklearn'")
            return real_import(name)

        with patch(
            "src.research.research_preflight.importlib.import_module",
            side_effect=import_without_sklearn,
        ):
            result = self.service.check_environment()
        self.assertFalse(result["environment_ready"])
        self.assertFalse(result["sklearn_available"])
        self.assertFalse(result["automatic_install_performed"])
        self.assertTrue(
            result["dependency_declarations"]["scikit_learn_declared"] is False
            or result["environment_repair_commands"] == []
        )

    def test_03_dataset_and_oof_date_mismatch_blocks(self) -> None:
        oof = pd.read_csv(self.paths["oof"])
        oof["prediction_date"] = "2026-07-30"
        atomic_write_csv(self.paths["oof"], oof)
        result = self.service.check_data_contract(
            self.service._paths(), environment_ready=False
        )
        self.assertFalse(result["data_contract_ready"])
        self.assertIn("dataset_max_matches_oof_max", result["blocking_reasons"])

    def test_04_valid_structural_data_contract_passes(self) -> None:
        result = self.service.check_data_contract(
            self.service._paths(), environment_ready=False
        )
        self.assertTrue(result["data_contract_ready"])
        self.assertEqual(result["dataset_duplicate_key_count"], 0)
        self.assertEqual(result["oof_duplicate_key_count"], 0)

    def test_05_manifest_hash_error_blocks(self) -> None:
        manifest = json.loads(
            self.paths["contract_manifest"].read_text(encoding="utf-8")
        )
        manifest["outcomes_sha256"] = "0" * 64
        atomic_write_json(self.paths["contract_manifest"], manifest)
        result = self.service.check_executable_contract(self.service._paths())
        self.assertFalse(result["executable_contract_ready"])
        self.assertFalse(result["outcomes_hash_match"])

    def test_06_correct_frozen_contract_passes(self) -> None:
        result = self.service.check_executable_contract(self.service._paths())
        self.assertTrue(result["executable_contract_ready"])
        self.assertTrue(result["market_data_hash_match"])
        self.assertTrue(
            result["market_source_integrity"]["source_snapshot_unchanged"]
        )

    def test_07_ready_workflow_returns_smoke_command(self) -> None:
        environment = {
            "environment_ready": True,
            "blocking_reasons": [],
            "warnings": [],
            "environment_repair_commands": [],
        }
        data = {
            "data_contract_ready": True,
            "blocking_reasons": [],
            "warnings": [],
        }
        executable = {
            "executable_contract_ready": True,
            "blocking_reasons": [],
            "warnings": [],
        }
        with patch.object(self.service, "check_environment", return_value=environment), \
                patch.object(self.service, "check_data_contract", return_value=data), \
                patch.object(
                    self.service,
                    "check_executable_contract",
                    return_value=executable,
                ):
            report = self.service.run(self.root / "ready.json")
        self.assertTrue(report["workflow_ready"])
        self.assertEqual(report["next_command"], training_memory_command("smoke"))

    def test_08_output_structure_is_deterministic(self) -> None:
        with patch.object(
            self.service,
            "check_environment",
            return_value={
                "environment_ready": False,
                "blocking_reasons": ["test_environment"],
                "warnings": [],
                "environment_repair_commands": [],
            },
        ):
            self.service.run(self.root / "first.json")
            self.service.run(self.root / "second.json")
        self.assertEqual(
            (self.root / "first.json").read_bytes(),
            (self.root / "second.json").read_bytes(),
        )

    def test_09_preflight_does_not_modify_formal_inputs(self) -> None:
        before = {
            name: file_sha256(path)
            for name, path in self.paths.items()
            if path.is_file()
        }
        self.service.check_data_contract(
            self.service._paths(), environment_ready=False
        )
        self.service.check_executable_contract(self.service._paths())
        after = {
            name: file_sha256(path)
            for name, path in self.paths.items()
            if path.is_file()
        }
        self.assertEqual(before, after)

    def test_10_read_only_baseline_diagnostic_does_not_require_sklearn(self) -> None:
        service = ResearchPreflight(ResearchPreflightConfig(
            workflow=BASELINE_FAILURE_OPPORTUNITY_DIAGNOSTIC_WORKFLOW,
            project_root=self.root,
        ))
        real_import = importlib.import_module

        def import_without_sklearn(name: str):
            if name == "sklearn":
                raise ModuleNotFoundError("No module named 'sklearn'")
            return real_import(name)

        with patch(
            "src.research.research_preflight.importlib.import_module",
            side_effect=import_without_sklearn,
        ):
            result = service.check_environment()
        self.assertFalse(result["sklearn_available"])
        self.assertNotIn(
            "missing_python_package:sklearn", result["blocking_reasons"]
        )

    def test_11_post_july_static_contract_allows_mutable_source_bytes(self) -> None:
        self.paths["source"].write_text(
            "date,close\n2026-07-31,10.0\n2026-08-14,10.2\n",
            encoding="utf-8",
        )
        result = self._post_july_service().check_executable_contract(
            self._post_july_service()._paths()
        )
        self.assertTrue(result["executable_contract_ready"])
        self.assertEqual(
            result["contract_validation_mode"], "frozen_static_integrity"
        )
        self.assertTrue(result["stored_contract_replayable"])
        self.assertTrue(result["market_data_hash_match"])
        self.assertFalse(
            result["current_mutable_cache_matches_historical_snapshot"]
        )
        self.assertIn(
            "historical_source_bytes_drift_expected_for_mutable_canonical_cache",
            result["warnings"],
        )

    def test_12_post_july_modified_frozen_outcomes_still_blocks(self) -> None:
        self.paths["outcomes"].write_text("changed", encoding="utf-8")
        service = self._post_july_service()
        result = service.check_executable_contract(service._paths())
        self.assertFalse(result["executable_contract_ready"])
        self.assertFalse(result["outcomes_hash_match"])

    def test_13_post_july_modified_frozen_metadata_still_blocks(self) -> None:
        metadata = json.loads(
            self.paths["executable_metadata"].read_text(encoding="utf-8")
        )
        metadata["mode"] = "changed"
        atomic_write_json(self.paths["executable_metadata"], metadata)
        service = self._post_july_service()
        result = service.check_executable_contract(service._paths())
        self.assertFalse(result["executable_contract_ready"])
        self.assertFalse(result["metadata_hash_match"])

    def test_14_post_july_modified_source_manifest_still_blocks(self) -> None:
        source_manifest = pd.read_csv(self.paths["source_manifest"])
        source_manifest.loc[0, "source_file_sha256"] = "0" * 64
        atomic_write_csv(self.paths["source_manifest"], source_manifest)
        service = self._post_july_service()
        result = service.check_executable_contract(service._paths())
        self.assertFalse(result["executable_contract_ready"])
        self.assertFalse(result["market_source_manifest_hash_match"])

    def test_15_legacy_workflow_keeps_source_snapshot_requirement(self) -> None:
        self.paths["source"].write_text(
            "date,close\n2026-07-31,10.0\n2026-08-14,10.2\n",
            encoding="utf-8",
        )
        result = self.service.check_executable_contract(self.service._paths())
        self.assertFalse(result["executable_contract_ready"])
        self.assertIn("market_source_snapshot_changed", result["blocking_reasons"])

    def test_16_post_july_cache_contract_error_includes_message(self) -> None:
        service = self._post_july_service()
        paths = service._paths()
        paths.update({
            "post_july_working_dataset": self.paths["dataset"],
            "post_july_working_dataset_metadata": self.root / "working.meta.json",
            "post_july_frozen_dataset": self.paths["dataset"],
            "post_july_output_dir": self.root / "post-output",
        })
        atomic_write_json(paths["post_july_working_dataset_metadata"], {})
        with (
            patch.object(
                PostJulyIndependentRefresh,
                "_validate_frozen_contract",
                return_value={},
            ),
            patch.object(
                PostJulyIndependentRefresh,
                "_validate_archived_research_boundaries",
                return_value={},
            ),
            patch.object(
                PostJulyIndependentRefresh,
                "_protected_paths",
                side_effect=lambda values: list(values.values()),
            ),
            patch.object(
                PostJulyIndependentRefresh,
                "_snapshot_contract",
                side_effect=PostJulyIndependentRefreshError(
                    "canonical cache reader contract invalid"
                ),
            ),
        ):
            result = service.check_post_july_independent_refresh_contract(paths)
        self.assertFalse(result["workflow_contract_ready"])
        self.assertEqual(result["exception_type"], "PostJulyIndependentRefreshError")
        self.assertEqual(
            result["exception_message"], "canonical cache reader contract invalid"
        )
        self.assertIn(
            "post_july_contract_read_or_validation_failed:"
            "PostJulyIndependentRefreshError:canonical cache reader contract invalid",
            result["blocking_reasons"],
        )


if __name__ == "__main__":
    unittest.main()
