from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.create_opportunity_gate_v1_closeout_manifest import build_parser as create_parser
from scripts.verify_opportunity_gate_v1_closeout import build_parser
from src.ml.shadow_manifest import file_sha256
from src.research.opportunity_gate_closeout import (
    CLOSEOUT_MANIFEST,
    DIAGNOSTIC_OUTPUT_FILES,
    EXPECTED_FAILED_RULES,
    GATE_OUTPUT_FILES,
    build_opportunity_gate_v1_closeout_manifest,
    verify_opportunity_gate_v1_closeout,
    write_opportunity_gate_v1_closeout_manifest,
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def write_output_files(directory: Path, files: dict[str, str]) -> None:
    for filename in files.values():
        (directory / filename).parent.mkdir(parents=True, exist_ok=True)
        (directory / filename).write_text("{}\n", encoding="utf-8")


def output_hashes(directory: Path, files: dict[str, str]) -> dict[str, str]:
    return {name: file_sha256(directory / filename) for name, filename in files.items()}


def gate_summary() -> dict:
    failed = [
        {
            "name": name,
            "operator": "ge",
            "passed": False,
            "threshold": values["threshold"],
            "value": values["value"],
        }
        for name, values in EXPECTED_FAILED_RULES.items()
    ]
    passed = [
        {"name": f"passed_rule_{index}", "operator": "eq", "passed": True, "threshold": True, "value": True}
        for index in range(13)
    ]
    return {
        "candidate_status": "rejected",
        "acceptance": {
            "passed_rule_count": 13,
            "failed_rule_count": 2,
            "inconclusive_rule_count": 0,
            "rules": [*passed, *failed],
        },
    }


def diagnostic_summary() -> dict:
    return {
        "diagnostic_status": "completed_read_only",
        "primary_conclusion": "july_specific_protection_not_generalizable",
        "primary_conclusion_evidence": {
            "future_research_hypothesis": "independent_validation_of_state_trigger_transportability"
        },
        "shadow_write_performed": False,
        "production_change_allowed": False,
        "registry_write_performed": False,
        "v2_approved": False,
        "threshold_change_performed": False,
    }


def create_fixture(root: Path) -> None:
    gate = root / "data/ml/exposure_research/opportunity_gate_v1"
    diagnostic = root / "data/ml/exposure_research/opportunity_gate_v1_failure_diagnostics"
    write_output_files(gate, GATE_OUTPUT_FILES)
    write_json(gate / "opportunity_gate_summary.json", gate_summary())
    write_json(
        gate / "opportunity_gate_metadata.json",
        {
            "output_hashes": output_hashes(gate, GATE_OUTPUT_FILES),
            "input_hashes_before": {"dataset": "frozen"},
            "input_hashes_after": {"dataset": "frozen"},
        },
    )

    protected = root / "data/protected_input.txt"
    protected.parent.mkdir(parents=True, exist_ok=True)
    protected.write_text("frozen\n", encoding="utf-8")
    july_archive = root / "data/research_state/july_2026_research_archive_manifest.json"
    write_json(july_archive, {"archive_name": "july_2026"})
    write_output_files(diagnostic, DIAGNOSTIC_OUTPUT_FILES)
    write_json(diagnostic / "opportunity_gate_v1_failure_summary.json", diagnostic_summary())
    write_json(
        diagnostic / "opportunity_gate_v1_failure_metadata.json",
        {
            "output_hashes": output_hashes(diagnostic, DIAGNOSTIC_OUTPUT_FILES),
            "input_hashes_before": {
                "data/protected_input.txt": file_sha256(protected),
                "data/research_state/july_2026_research_archive_manifest.json": file_sha256(july_archive),
            },
            "input_hashes_after": {
                "data/protected_input.txt": file_sha256(protected),
                "data/research_state/july_2026_research_archive_manifest.json": file_sha256(july_archive),
            },
        },
    )

    state = root / "docs/current_research_state.md"
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(
        "\n".join([
            "Opportunity Gate v1 remains rejected",
            "13/15 Acceptance passed",
            "pre-July and Q2 safety",
            "`completed_read_only`",
            "`july_specific_protection_not_generalizable`",
            "No Shadow / Production / v2 approved",
            "No Shadow, Production, recommendation, position, acceptance, threshold, exposure-state, or Gate v2 change is approved",
            "Gate v1 research line is closed",
            "future independent data",
            "future independent evidence does not restore Gate candidate eligibility",
        ]),
        encoding="utf-8",
    )


class OpportunityGateCloseoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        create_fixture(self.root)
        self.manifest = build_opportunity_gate_v1_closeout_manifest(self.root)
        self.path = write_opportunity_gate_v1_closeout_manifest(
            self.manifest,
            project_root=self.root,
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def report(self) -> dict:
        return verify_opportunity_gate_v1_closeout(self.path, self.root)

    def rewrite(self) -> None:
        write_opportunity_gate_v1_closeout_manifest(self.manifest, self.path, self.root)

    def test_01_complete_closeout_is_ready(self) -> None:
        report = self.report()
        self.assertTrue(report["closeout_ready"])
        self.assertEqual(report["hash_mismatch_count"], 0)
        self.assertEqual(report["gate_candidate_status"], "rejected")
        self.assertEqual(report["diagnostic_status"], "completed_read_only")

    def test_02_non_rejected_gate_is_blocked(self) -> None:
        self.manifest["gate_v1"]["candidate_status"] = "inconclusive"
        self.rewrite()
        self.assertFalse(self.report()["closeout_ready"])
        self.assertTrue(any("candidate status" in item for item in self.report()["blocking_reasons"]))

    def test_03_failed_rule_count_and_names_must_be_exact(self) -> None:
        self.manifest["gate_v1"]["acceptance"]["failed_rule_count"] = 1
        self.manifest["gate_v1"]["failed_rules"] = []
        self.rewrite()
        report = self.report()
        self.assertFalse(report["closeout_ready"])
        self.assertTrue(any("acceptance" in item for item in report["blocking_reasons"]))

    def test_04_primary_conclusion_mismatch_is_blocked(self) -> None:
        self.manifest["failure_diagnostics"]["primary_conclusion"] = "insufficient_evidence"
        self.rewrite()
        self.assertFalse(self.report()["closeout_ready"])
        self.assertTrue(any("primary conclusion" in item for item in self.report()["blocking_reasons"]))

    def test_05_missing_formal_file_is_blocked(self) -> None:
        (self.root / "data/ml/exposure_research/opportunity_gate_v1/top10_sensitivity.csv").unlink()
        report = self.report()
        self.assertFalse(report["closeout_ready"])
        self.assertTrue(any("missing" in item or "membership" in item for item in report["blocking_reasons"]))

    def test_06_changed_hash_is_blocked(self) -> None:
        path = self.root / "data/ml/exposure_research/opportunity_gate_v1/baseline_vs_gate_by_date.csv"
        path.write_text("changed\n", encoding="utf-8")
        report = self.report()
        self.assertFalse(report["closeout_ready"])
        self.assertGreater(report["hash_mismatch_count"], 0)
        self.assertGreater(report["immutable_hash_mismatches"], 0)

    def test_07_boundaries_require_no_shadow_production_registry_or_v2(self) -> None:
        self.manifest["final_boundaries"]["v2_approved"] = True
        self.manifest["final_boundaries"]["shadow_allowed"] = True
        self.manifest["final_boundaries"]["production_allowed"] = True
        self.manifest["final_boundaries"]["registry_write_allowed"] = True
        self.rewrite()
        report = self.report()
        self.assertFalse(report["closeout_ready"])
        self.assertTrue(any("v2_approved" in item for item in report["blocking_reasons"]))

    def test_08_null_field_does_not_pass(self) -> None:
        self.manifest["failure_diagnostics"]["primary_conclusion_evidence"] = None
        self.rewrite()
        self.assertFalse(self.report()["closeout_ready"])
        self.assertTrue(any("evidence is null" in item for item in self.report()["blocking_reasons"]))

    def test_09_core_manifest_is_deterministic(self) -> None:
        self.assertEqual(self.manifest, build_opportunity_gate_v1_closeout_manifest(self.root))

    def test_10_verifier_does_not_modify_protected_files(self) -> None:
        protected = [
            self.root / "data/protected_input.txt",
            self.root / "data/ml/exposure_research/opportunity_gate_v1/opportunity_gate_summary.json",
            self.root / "data/ml/exposure_research/opportunity_gate_v1_failure_diagnostics/opportunity_gate_v1_failure_summary.json",
            self.path,
        ]
        before = {path: file_sha256(path) for path in protected}
        self.assertTrue(self.report()["closeout_ready"])
        self.assertEqual(before, {path: file_sha256(path) for path in protected})

    def test_11_parser_is_read_only(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.manifest, str(CLOSEOUT_MANIFEST))
        self.assertNotIn("--write", build_parser()._option_string_actions)
        self.assertNotIn("--overwrite", build_parser()._option_string_actions)

    def test_12_manifest_creator_uses_only_manifest_output_arguments(self) -> None:
        args = create_parser().parse_args([])
        self.assertEqual(args.output, str(CLOSEOUT_MANIFEST))
        self.assertNotIn("--overwrite", create_parser()._option_string_actions)

    def test_13_current_state_drift_with_post_july_content_is_warning_only(self) -> None:
        state = self.root / "docs/current_research_state.md"
        expected_sha = self.manifest["current_state_document"]["sha256"]
        state.write_text(
            state.read_text(encoding="utf-8")
            + "\nPost-July and Daily Ops status updated.\n",
            encoding="utf-8",
        )
        report = self.report()
        self.assertTrue(report["closeout_ready"])
        self.assertEqual(report["immutable_hash_mismatches"], 0)
        self.assertEqual(report["mutable_reference_drifts"], 1)
        self.assertIn(
            "mutable current-state reference drift: docs/current_research_state.md",
            report["warnings"],
        )
        self.assertEqual(
            self.manifest["current_state_document"]["sha256"],
            expected_sha,
        )

    def test_14_missing_live_gate_rejected_fact_blocks(self) -> None:
        state = self.root / "docs/current_research_state.md"
        state.write_text(
            state.read_text(encoding="utf-8").replace(
                "Opportunity Gate v1 remains rejected\n",
                "",
            ),
            encoding="utf-8",
        )
        report = self.report()
        self.assertFalse(report["closeout_ready"])
        self.assertIn(
            "current_state_gate_closure_fact_missing:gate_v1_rejected",
            report["blocking_reasons"],
        )

    def test_15_live_gate_approved_fact_blocks(self) -> None:
        state = self.root / "docs/current_research_state.md"
        state.write_text(
            state.read_text(encoding="utf-8").replace(
                "Opportunity Gate v1 remains rejected",
                "Opportunity Gate v1 is approved",
            ),
            encoding="utf-8",
        )
        report = self.report()
        self.assertFalse(report["closeout_ready"])
        self.assertIn(
            "current_state_gate_closure_fact_reversed:gate_v1_approved",
            report["blocking_reasons"],
        )

    def test_16_july_archive_manifest_drift_is_warning_only(self) -> None:
        archive = self.root / "data/research_state/july_2026_research_archive_manifest.json"
        archive.write_text('{"archive_name":"updated"}', encoding="utf-8")
        report = self.report()
        self.assertTrue(report["closeout_ready"])
        self.assertEqual(report["immutable_hash_mismatches"], 0)
        self.assertEqual(report["mutable_reference_drifts"], 1)
        self.assertIn(
            "mutable schema-reference drift: "
            "data/research_state/july_2026_research_archive_manifest.json",
            report["warnings"],
        )

    def test_17_unmarked_document_hash_drift_remains_immutable(self) -> None:
        document = self.root / "docs/archived_research_note.md"
        document.write_text("frozen\n", encoding="utf-8")
        self.manifest["protected_inputs"].append({
            "path": "docs/archived_research_note.md",
            "sha256": file_sha256(document),
        })
        self.rewrite()
        document.write_text("changed\n", encoding="utf-8")
        report = self.report()
        self.assertFalse(report["closeout_ready"])
        self.assertGreater(report["immutable_hash_mismatches"], 0)
        self.assertTrue(
            any("protected input hash mismatch" in item for item in report["blocking_reasons"])
        )

    def test_18_repeated_verifier_is_deterministic(self) -> None:
        self.assertEqual(self.report(), self.report())


if __name__ == "__main__":
    unittest.main()
