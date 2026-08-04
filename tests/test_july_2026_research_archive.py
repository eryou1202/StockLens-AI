from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.verify_july_2026_research_archive import build_parser
from src.ml.shadow_manifest import file_sha256
from src.research.july_research_archive import (
    ARCHIVE_MANIFEST,
    NEXT_OPERATIONAL_TRIGGER,
    build_july_2026_research_archive_manifest,
    verify_july_2026_research_archive,
    write_july_2026_research_archive_manifest,
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def create_archive_fixture(root: Path) -> None:
    write_csv(
        root / "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv",
        ["as_of_date", "symbol", "feature"],
        [
            {"as_of_date": "2025-01-02", "symbol": "AAA", "feature": 1},
            {"as_of_date": "2026-07-31", "symbol": "BBB", "feature": 2},
        ],
    )
    write_csv(
        root / "data/ml/evaluation/unified_oof_predictions.csv",
        ["prediction_date", "symbol", "prediction_timing"],
        [
            {"prediction_date": "2025-10-09", "symbol": "AAA", "prediction_timing": "after_close"},
            {"prediction_date": "2026-07-31", "symbol": "BBB", "prediction_timing": "after_close"},
        ],
    )
    baseline_metadata = {
        "feature_count": 72,
        "target": "future_top30_5d",
        "universe_mode": "fixed_liquid500",
        "model_type": "logistic",
        "walk_forward_method": "monthly expanding window; one Logistic model per prediction month",
        "prediction_timing": "after_close",
    }
    write_json(root / "data/ml/evaluation/unified_model_evaluation_metadata.json", baseline_metadata)
    write_json(root / "data/ml/evaluation/unified_model_evaluation_summary.json", {})

    executable = root / "data/ml/executable_evaluation_runs/month_end_20260731_contract_a"
    write_csv(executable / "executable_symbol_outcomes.csv", ["value"], [{"value": 1}])
    write_json(executable / "executable_evaluation_metadata.json", {"evaluation_version": "executable_evaluation_v1"})
    write_json(executable / "executable_data_audit.json", {})
    write_json(executable / "executable_contract_manifest.json", {"contract_version": "executable_outcome_frozen_contract_v1"})

    training = root / "data/ml/challengers/training_memory_v1"
    write_json(
        training / "training_memory_summary.json",
        {
            "variant_acceptance": {
                "rolling_126_equal_weight": {"status": "rejected"},
                "expanding_exponential_half_life_63": {"status": "rejected"},
            },
            "training_memory_hypothesis_status": "not_supported",
            "next_research_direction": "nonlinear_same_target_candidate",
            "protected_files_unchanged": True,
        },
    )
    write_json(training / "training_memory_metadata.json", {})
    write_json(
        training / "executable_outcome_parity.json",
        {
            "outcome_contract_parity": "passed",
            "market_contract": {"market_data_hash_match": True},
            "frozen_contract_validation": {"frozen_outcomes_contract_valid": True},
        },
    )

    nonlinear = root / "data/ml/challengers/nonlinear_same_target_v1"
    write_csv(nonlinear / "hist_gradient_boosting_oof_predictions.csv", ["score"], [{"score": 0.1}])
    write_json(
        nonlinear / "nonlinear_same_target_summary.json",
        {
            "candidate_status": "rejected",
            "acceptance": {"passed_rule_count": 6, "failed_rule_count": 6},
            "formal_recommendation_allowed": False,
            "model_registry_write_allowed": False,
            "champion_replacement_allowed": False,
            "protected_files_unchanged": True,
        },
    )
    write_json(nonlinear / "nonlinear_same_target_metadata.json", {})
    write_json(nonlinear / "nonlinear_same_target_result_errata.json", {"metrics_unchanged": True})

    regime = root / "data/ml/challengers/regime_interaction"
    write_json(regime / "ARCHIVED.json", {"status": "rejected"})
    write_json(regime / "regime_interaction_summary.json", {"challenger_status": "rejected"})

    nonlinear_failure = root / "data/ml/diagnostics/nonlinear_candidate_failure_v1"
    write_json(
        nonlinear_failure / "diagnostic_summary.json",
        {
            "decision_status": "nonlinear_signal_not_useful",
            "retraining_performed": False,
            "promotion_allowed": False,
        },
    )
    write_json(nonlinear_failure / "diagnostic_metadata.json", {})

    baseline_failure = root / "data/ml/diagnostics/baseline_failure_opportunity_v1"
    write_json(
        baseline_failure / "diagnostic_summary.json",
        {
            "diagnostic_status": "completed_read_only",
            "conclusion": "insufficient_opportunity_supported",
            "production_change_allowed": False,
            "independent_validation_boundary": {
                "diagnostic_july_is_design_diagnostic_period": True,
                "future_independent_evidence_required": "one mature future cohort",
            },
        },
    )
    write_json(baseline_failure / "diagnostic_metadata.json", {"protected_inputs_unchanged": True})
    write_csv(
        baseline_failure / "daily_failure_classification.csv",
        [
            "prediction_date",
            "mature_5d",
            "insufficient_opportunity_signal",
            "primary_failure_classification",
        ],
        [
            {
                "prediction_date": "2026-07-01",
                "mature_5d": True,
                "insufficient_opportunity_signal": True,
                "primary_failure_classification": "market_bad_ranking_bad",
            },
            {
                "prediction_date": "2026-07-08",
                "mature_5d": True,
                "insufficient_opportunity_signal": False,
                "primary_failure_classification": "market_good_ranking_good",
            },
        ],
    )
    write_json(
        root / "data/research_state/baseline_failure_opportunity_preflight.json",
        {
            "workflow_contract": {
                "details": {
                    "outcome_contract": {
                        "strictly_aligned": True,
                        "alignment_semantics": "strict keyed alignment; physical CSV row order is informational only",
                        "warnings": [],
                    }
                }
            }
        },
    )
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "docs/current_research_state.md").write_text(
        "\n".join([
            "Opportunity Gate v1 remains rejected",
            "Gate v1 research line is closed",
            "Baseline remains unchanged.",
            "All current challengers are rejected.",
            "No Shadow, Production, recommendation, position, acceptance, threshold,",
            "13/15 Acceptance passed",
            "Failure Diagnostics completed with status `completed_read_only`",
            "primary conclusion `july_specific_protection_not_generalizable`",
            "future independent data",
        ]),
        encoding="utf-8",
    )


class JulyResearchArchiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        create_archive_fixture(self.root)
        self.manifest = build_july_2026_research_archive_manifest(self.root)
        self.path = write_july_2026_research_archive_manifest(
            self.manifest,
            project_root=self.root,
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def report(self) -> dict:
        return verify_july_2026_research_archive(self.path, self.root)

    def rewrite_manifest(self) -> None:
        write_july_2026_research_archive_manifest(
            self.manifest,
            self.path,
            self.root,
        )

    def test_01_complete_archive_is_ready(self) -> None:
        report = self.report()
        self.assertTrue(report["archive_ready"])
        self.assertEqual(report["hash_mismatch_count"], 0)
        self.assertEqual(report["immutable_checked_file_count"], 23)
        self.assertEqual(report["immutable_hash_match_count"], 23)
        self.assertEqual(report["mutable_reference_checked_count"], 1)
        self.assertEqual(report["mutable_reference_hash_match_count"], 1)
        self.assertEqual(report["next_operational_trigger"], NEXT_OPERATIONAL_TRIGGER)

    def test_02_missing_referenced_file_blocks_archive(self) -> None:
        (self.root / "data/ml/evaluation/unified_oof_predictions.csv").unlink()
        report = self.report()
        self.assertFalse(report["archive_ready"])
        self.assertTrue(any("referenced file is missing" in item for item in report["blocking_reasons"]))

    def test_03_changed_hash_blocks_archive(self) -> None:
        path = self.root / "data/ml/evaluation/unified_oof_predictions.csv"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        report = self.report()
        self.assertFalse(report["archive_ready"])
        self.assertEqual(report["hash_mismatch_count"], 1)
        self.assertEqual(report["immutable_hash_mismatch_count"], 1)
        self.assertEqual(report["mutable_reference_checked_count"], 1)

    def test_04_current_state_is_mutable_reference_drift_only(self) -> None:
        path = self.root / "docs/current_research_state.md"
        original_expected = self.manifest["current_state_document"][
            "original_expected_sha256"
        ]
        path.write_text(path.read_text(encoding="utf-8") + "\nUpdated closeout note\n", encoding="utf-8")
        report = self.report()
        self.assertTrue(report["archive_ready"])
        self.assertEqual(report["hash_mismatch_count"], 0)
        self.assertEqual(report["immutable_hash_mismatch_count"], 0)
        self.assertEqual(report["immutable_checked_file_count"], 23)
        self.assertEqual(report["mutable_reference_checked_count"], 1)
        self.assertEqual(report["mutable_reference_hash_match_count"], 0)
        self.assertEqual(report["mutable_reference_drift_count"], 1)
        self.assertEqual(report["mutable_reference_drift"], ["docs/current_research_state.md"])
        self.assertEqual(
            self.manifest["current_state_document"]["original_expected_sha256"],
            original_expected,
        )
        self.assertTrue(any("mutable reference drift" in item for item in report["warnings"]))

    def test_05_original_mutable_reference_hash_is_retained(self) -> None:
        record = self.manifest["current_state_document"]
        self.assertEqual(record["reference_type"], "mutable_reference")
        self.assertTrue(record["mutable_reference"])
        self.assertEqual(record["original_expected_sha256"], record["sha256"])

    def test_06_unmarked_document_is_not_silently_ignored(self) -> None:
        self.manifest["current_state_document"].pop("reference_type")
        self.manifest["current_state_document"].pop("mutable_reference")
        self.manifest["current_state_document"].pop("original_expected_sha256")
        self.rewrite_manifest()
        report = self.report()
        self.assertFalse(report["archive_ready"])
        self.assertTrue(any("not explicitly marked" in item for item in report["blocking_reasons"]))

    def test_07_null_required_value_never_passes(self) -> None:
        self.manifest["dataset"]["max_date"] = None
        self.rewrite_manifest()
        report = self.report()
        self.assertFalse(report["archive_ready"])
        self.assertTrue(any("required archive field is null" in item for item in report["blocking_reasons"]))

    def test_08_all_challengers_must_be_rejected(self) -> None:
        self.manifest["nonlinear_same_target"]["candidate_status"] = "inconclusive"
        self.rewrite_manifest()
        report = self.report()
        self.assertFalse(report["archive_ready"])
        self.assertTrue(any("challenger is not rejected" in item for item in report["blocking_reasons"]))

    def test_09_baseline_and_production_boundaries_are_required(self) -> None:
        self.manifest["final_boundaries"]["baseline_unchanged"] = None
        self.manifest["final_boundaries"]["production_change_approved"] = True
        self.rewrite_manifest()
        report = self.report()
        self.assertFalse(report["archive_ready"])
        self.assertTrue(any("baseline_unchanged" in item for item in report["blocking_reasons"]))
        self.assertTrue(any("production_change_approved" in item for item in report["blocking_reasons"]))

    def test_10_current_state_frozen_conclusions_are_required(self) -> None:
        self.manifest["current_state_document"]["frozen_conclusion_checks"]["all_challengers_rejected"] = False
        self.rewrite_manifest()
        report = self.report()
        self.assertFalse(report["archive_ready"])
        self.assertTrue(any("current research state" in item for item in report["blocking_reasons"]))

    def test_11_manifest_core_content_is_deterministic(self) -> None:
        second = build_july_2026_research_archive_manifest(self.root)
        self.assertEqual(self.manifest, second)

    def test_12_verifier_does_not_modify_protected_files(self) -> None:
        protected = [
            self.root / "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv",
            self.root / "data/ml/evaluation/unified_oof_predictions.csv",
            self.path,
        ]
        before = {path: file_sha256(path) for path in protected}
        self.assertTrue(self.report()["archive_ready"])
        self.assertEqual(before, {path: file_sha256(path) for path in protected})

    def test_13_parser_has_only_read_only_inputs(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.manifest, str(ARCHIVE_MANIFEST))
        options = build_parser()._option_string_actions
        self.assertNotIn("--write", options)
        self.assertNotIn("--overwrite", options)


if __name__ == "__main__":
    unittest.main()
