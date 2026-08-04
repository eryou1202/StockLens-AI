from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from scripts.run_training_memory_counterfactual import build_parser
from src.data.market_cache_contract import (
    MARKET_CACHE_READER_CONTRACT_VERSION,
)
from src.market.a_share_tradability import AShareTradabilityRuleService
from src.ml.executable_evaluation import (
    EXECUTABLE_EVALUATION_VERSION,
    ExecutableCostConfig,
    ExecutableEvaluator,
)
from src.ml.executable_label_diagnostics import ExecutableLabelDiagnostics
from src.ml.executable_outcome_reconciliation import (
    ExecutableOutcomeContractReconciler,
    FrozenOutcomeContractError,
    aggregate_mismatches,
    build_evaluator_from_metadata,
    build_frozen_contract_manifest,
    compare_outcomes_detailed,
    stable_payload_hash,
    unique_contract_directory,
    validate_frozen_contract_manifest,
)
from src.ml.shadow_manifest import file_sha256
from src.ml.training_memory_counterfactual import (
    TrainingMemoryCounterfactual,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_HASHES = {
    "data/ml/evaluation/unified_oof_predictions.csv": (
        "ce6b1c3eb917a7d491c9260efed2d57d72d30f2130cf690dd5ffb7cc67f07575"
    ),
    "data/ml/evaluation/unified_model_evaluation_summary.json": (
        "9146f18af78535bd915589b741ca4d2087f8ede108d112552ca366db0939f71f"
    ),
    "data/ml/evaluation/unified_model_evaluation_metadata.json": (
        "d20ea485834868ba7b759be867ed6fbf4319916e4e8f16321347acfdf7ab0d90"
    ),
}
OLD_OUTCOMES = (
    PROJECT_ROOT
    / "data"
    / "ml"
    / "executable_evaluation"
    / "executable_symbol_outcomes.csv"
)
OLD_OUTCOMES_HASH = (
    "52cd7500e0e3ba2ae3e79694cd12e2805941a2f0c89ba08cc46113c25799dd35"
)


def complete_metadata() -> dict:
    rules = AShareTradabilityRuleService()
    return {
        "evaluation_version": EXECUTABLE_EVALUATION_VERSION,
        "mode": "full",
        "entry_price": "open",
        "entry_semantics": "T+1 trading-day open",
        "prediction_timing": "after_close",
        "cost_config": asdict(ExecutableCostConfig()),
        "provider": "baostock",
        "frequency": "1d",
        "adjustment": "qfq",
        "authoritative_research_execution_tier": "validated_rule",
        "tradability_rule_version": rules.schema_version,
        "limit_detection_mode": "validated_point_in_time_rule",
        "market_data_hash": "market-hash",
        "primary_portfolio_policy": "no_replacement_cash",
        "reader_contract_version": MARKET_CACHE_READER_CONTRACT_VERSION,
        "market_source_selection_contract": {
            "version": "local_market_coverage_v1",
            "source_roots": ["data/ml/cache/baostock/1d/qfq"],
            "selection_policy": "deterministic_source_priority",
        },
    }


def outcomes() -> pd.DataFrame:
    return pd.DataFrame({
        "prediction_date": ["2026-07-01", "2026-07-02"],
        "symbol": ["000001.SZ", "000002.SZ"],
        "prediction_timing": ["after_close", "after_close"],
        "horizon": [1, 5],
        "outcome_status": ["completed", "completed"],
        "validated_rule_executable": [True, True],
        "entry_date": ["2026-07-02", "2026-07-03"],
        "entry_price": [10.0, 20.0],
        "exit_date": ["2026-07-02", "2026-07-09"],
        "exit_price": [10.5, 21.0],
        "gross_return": [0.05, 0.05],
        "execution_reason": [
            "validated_point_in_time_rule",
            "validated_point_in_time_rule",
        ],
    })


def evaluator_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    oof = pd.DataFrame({
        "prediction_date": ["2026-06-30"],
        "symbol": ["000001.SZ"],
        "prediction_timing": ["after_close"],
        "model_score": [0.5],
        "rank": [1],
    })
    dates = pd.bdate_range("2026-06-30", periods=11)
    market = pd.DataFrame({
        "symbol": ["000001.SZ"] * len(dates),
        "trade_date": dates,
        "open": [10.0] * len(dates),
        "high": [10.2] * len(dates),
        "low": [9.8] * len(dates),
        "close": [10.0 + index * 0.1 for index in range(len(dates))],
        "pre_close": [9.9] + [10.0 + index * 0.1 for index in range(len(dates) - 1)],
        "trade_status": [True] * len(dates),
        "is_st": [False] * len(dates),
        "volume": [1000.0] * len(dates),
        "provider": ["baostock"] * len(dates),
        "known_listed_on_or_before_date": [pd.Timestamp("2020-01-01")] * len(dates),
    })
    return oof, market


class ExecutableOutcomeReconciliationTests(unittest.TestCase):
    def test_01_metadata_rebuilds_evaluator_config(self) -> None:
        bundle = build_evaluator_from_metadata(complete_metadata())
        self.assertTrue(bundle.report["stored_contract_replayable"])
        self.assertEqual(bundle.evaluator.config.entry_price, "open")
        self.assertEqual(bundle.provider, "baostock")

    def test_02_missing_metadata_is_not_replayable(self) -> None:
        metadata = complete_metadata()
        metadata.pop("provider")
        bundle = build_evaluator_from_metadata(metadata)
        self.assertFalse(bundle.report["stored_contract_replayable"])
        self.assertIn(
            "provider", bundle.report["missing_replay_contract_fields"]
        )

    def test_03_identical_outcomes_have_exact_parity(self) -> None:
        report, mismatch = compare_outcomes_detailed(
            outcomes(), outcomes().copy()
        )
        self.assertEqual(report["outcome_contract_parity"], "passed")
        self.assertTrue(mismatch.empty)

    def test_04_market_hash_mismatch_blocks_frozen_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            report = self._frozen_contract(temp, current_hash="other-hash")
        self.assertFalse(report["market_data_hash_match"])
        self.assertFalse(report["frozen_outcomes_contract_valid"])

    def test_05_mismatch_aggregation_by_date_is_correct(self) -> None:
        changed = outcomes().copy()
        changed.loc[:, "outcome_status"] = "pending"
        _, mismatch = compare_outcomes_detailed(outcomes(), changed)
        by_date, _, _, _ = aggregate_mismatches(mismatch)
        self.assertEqual(int(by_date["mismatch_count"].sum()), 2)
        self.assertEqual(len(by_date), 2)

    def test_06_mismatch_aggregation_by_horizon_is_correct(self) -> None:
        changed = outcomes().copy()
        changed.loc[:, "gross_return"] += 0.1
        _, mismatch = compare_outcomes_detailed(outcomes(), changed)
        _, by_horizon, _, _ = aggregate_mismatches(mismatch)
        self.assertEqual(set(by_horizon["horizon"]), {1, 5})

    def test_07_missing_dates_are_normalized_equally(self) -> None:
        left = outcomes().iloc[[0]].copy()
        right = left.copy()
        left.loc[:, "entry_date"] = pd.NaT
        right.loc[:, "entry_date"] = ""
        report, _ = compare_outcomes_detailed(left, right)
        self.assertEqual(report["entry_date_mismatch_count"], 0)

    def test_08_serialization_difference_is_separate(self) -> None:
        changed = outcomes().copy()
        changed.loc[0, "entry_price"] += 5e-9
        report, mismatch = compare_outcomes_detailed(outcomes(), changed)
        self.assertEqual(report["serialization_only_row_count"], 1)
        self.assertEqual(
            mismatch.iloc[0]["entry_price_difference_class"],
            "serialization_only",
        )

    def test_09_source_change_has_source_drift_root_cause(self) -> None:
        changed = outcomes().copy()
        changed.loc[0, "entry_price"] += 0.1
        _, mismatch = compare_outcomes_detailed(
            outcomes(),
            changed,
            context={
                "market_data_hash_match": False,
                "source_selection_contract_match": False,
            },
        )
        self.assertEqual(mismatch.iloc[0]["root_cause"], "source_selection_drift")

    def test_10_rule_change_has_rule_drift_root_cause(self) -> None:
        changed = outcomes().copy()
        changed.loc[0, "validated_rule_executable"] = False
        _, mismatch = compare_outcomes_detailed(
            outcomes(),
            changed,
            context={"tradability_rule_version_match": False},
        )
        self.assertEqual(mismatch.iloc[0]["root_cause"], "tradability_rule_drift")

    def test_11_calendar_change_has_calendar_drift_root_cause(self) -> None:
        changed = outcomes().copy()
        changed.loc[0, "exit_date"] = "2026-07-03"
        _, mismatch = compare_outcomes_detailed(outcomes(), changed)
        self.assertEqual(mismatch.iloc[0]["root_cause"], "calendar_contract_drift")

    def test_12_old_outcomes_are_not_overwritten(self) -> None:
        self.assertEqual(file_sha256(OLD_OUTCOMES), OLD_OUTCOMES_HASH)

    def test_13_new_contract_directory_is_unique(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "contract_reconciled"
            first.mkdir()
            second = unique_contract_directory(temp, "contract_reconciled")
            self.assertEqual(second.name, "contract_reconciled_02")

    def test_14_two_recomputations_are_identical(self) -> None:
        oof, market = evaluator_inputs()
        evaluator = ExecutableEvaluator()
        first = evaluator.evaluate_symbol_outcomes(oof, market)
        second = evaluator.evaluate_symbol_outcomes(oof, market)
        pd.testing.assert_frame_equal(first, second)

    def test_15_contract_manifest_hashes_validate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            report = self._frozen_contract(temp, current_hash="market-hash")
        self.assertTrue(report["frozen_outcomes_contract_valid"])

    def test_16_label_diagnostics_rejects_missing_manifest(self) -> None:
        with self.assertRaises(FrozenOutcomeContractError):
            ExecutableLabelDiagnostics().run(
                dataset_path="unused.csv",
                baseline_oof_path="unused.csv",
                executable_outcomes_path="unused.csv",
                executable_metadata_path="unused.json",
                executable_audit_path="unused.json",
                executable_contract_manifest_path=None,
                market_data_path="unused",
                output_dir="unused",
            )

    def test_17_counterfactual_without_parity_hard_stops(self) -> None:
        with self.assertRaises(RuntimeError):
            TrainingMemoryCounterfactual.require_counterfactual_contract_gate({
                "outcome_contract_parity": "failed",
            })

    def test_18_counterfactual_parser_has_no_parity_bypass(self) -> None:
        parser = build_parser()
        options = {action.dest for action in parser._actions}
        self.assertNotIn("force_ignore_parity", options)
        self.assertIn("executable_contract_manifest", options)

    def test_19_baseline_hashes_are_unchanged(self) -> None:
        actual = {
            relative: file_sha256(PROJECT_ROOT / relative)
            for relative in BASELINE_HASHES
        }
        self.assertEqual(actual, BASELINE_HASHES)

    def test_20_same_inputs_produce_deterministic_mismatch_output(self) -> None:
        changed = outcomes().copy()
        changed.loc[0, "gross_return"] += 0.1
        first_report, first = compare_outcomes_detailed(outcomes(), changed)
        second_report, second = compare_outcomes_detailed(outcomes(), changed)
        self.assertEqual(first_report, second_report)
        pd.testing.assert_frame_equal(first, second)

    def test_21_conflict_symbol_concentration_is_reported(self) -> None:
        changed = outcomes().copy()
        changed.loc[:, "gross_return"] += 0.1
        _, mismatch = compare_outcomes_detailed(outcomes(), changed)
        by_date, by_horizon, _, _ = aggregate_mismatches(mismatch)
        focus = ExecutableOutcomeContractReconciler._focus_summary(
            mismatch,
            by_date,
            by_horizon,
            historical_conflict_symbols={"000001.SZ"},
            historical_conflict_source="synthetic.csv",
        )
        self.assertEqual(focus["material_conflict_symbol_overlap_count"], 1)
        self.assertEqual(focus["material_conflict_symbol_mismatch_row_count"], 1)

    @staticmethod
    def _frozen_contract(temp: str, *, current_hash: str) -> dict:
        root = Path(temp)
        outcome_path = root / "executable_symbol_outcomes.csv"
        metadata_path = root / "executable_evaluation_metadata.json"
        audit_path = root / "executable_data_audit.json"
        oof_path = root / "unified_oof_predictions.csv"
        source_path = root / "executable_market_source_manifest.csv"
        manifest_path = root / "executable_contract_manifest.json"
        frame = outcomes()
        frame.to_csv(outcome_path, index=False)
        metadata = complete_metadata()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        audit_path.write_text(json.dumps({"audit": 1}), encoding="utf-8")
        frame.loc[:, ["prediction_date", "symbol"]].to_csv(oof_path, index=False)
        pd.DataFrame({"source": ["cache.csv"]}).to_csv(source_path, index=False)
        manifest = build_frozen_contract_manifest(
            outcomes_path=outcome_path,
            metadata_path=metadata_path,
            audit_path=audit_path,
            baseline_oof_path=oof_path,
            market_source_manifest_path=source_path,
            metadata=metadata,
            outcomes=frame,
            generated_at="2026-07-31T00:00:00Z",
        )
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return validate_frozen_contract_manifest(
            manifest_path,
            outcomes_path=outcome_path,
            metadata_path=metadata_path,
            audit_path=audit_path,
            baseline_oof_path=oof_path,
            current_market_data_hash=current_hash,
        )


if __name__ == "__main__":
    unittest.main()
