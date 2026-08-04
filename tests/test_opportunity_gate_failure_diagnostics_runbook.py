from __future__ import annotations

import unittest
from pathlib import Path

from scripts.run_opportunity_gate_failure_diagnostics import build_parser as diagnostic_parser
from scripts.run_research_preflight import build_parser as preflight_parser
from src.research.research_preflight import (
    OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW,
    opportunity_gate_failure_diagnostic_cli_arguments,
    opportunity_gate_failure_diagnostic_command,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class OpportunityGateFailureDiagnosticsRunbookTests(unittest.TestCase):
    def test_01_diagnostic_command_arguments_match_parser(self) -> None:
        args = diagnostic_parser().parse_args(
            opportunity_gate_failure_diagnostic_cli_arguments()
        )
        self.assertEqual(args.gate_dir, "data/ml/exposure_research/opportunity_gate_v1")
        self.assertEqual(
            args.output_dir,
            "data/ml/exposure_research/opportunity_gate_v1_failure_diagnostics",
        )

    def test_02_preflight_workflow_matches_parser(self) -> None:
        args = preflight_parser().parse_args([
            "--workflow", OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW,
        ])
        self.assertEqual(args.workflow, OPPORTUNITY_GATE_FAILURE_DIAGNOSTIC_WORKFLOW)

    def test_03_runbook_uses_explicit_venv_and_supported_parameters(self) -> None:
        text = (PROJECT_ROOT / "docs/operations/opportunity_gate_failure_diagnostics_runbook.md").read_text(encoding="utf-8")
        self.assertIn(r".\.venv\Scripts\python.exe", text)
        self.assertIn("--workflow opportunity-gate-failure-diagnostics", text)
        for argument in diagnostic_parser()._actions:
            if argument.option_strings and argument.option_strings[0] != "-h":
                self.assertIn(argument.option_strings[0], text)
        command_block = text.split("## B. Diagnostic Command", 1)[1].split("```", 2)[1]
        self.assertNotIn("--overwrite", command_block)

    def test_04_generated_command_is_read_only_and_has_no_overwrite(self) -> None:
        command = opportunity_gate_failure_diagnostic_command()
        self.assertTrue(command.startswith(r".\.venv\Scripts\python.exe"))
        self.assertIn("scripts.run_opportunity_gate_failure_diagnostics", command)
        self.assertNotIn("--overwrite", command)
        self.assertNotIn("--mode", command)

    def test_05_runbook_and_code_preserve_no_v2_boundary(self) -> None:
        runbook = (PROJECT_ROOT / "docs/operations/opportunity_gate_failure_diagnostics_runbook.md").read_text(encoding="utf-8")
        source = (PROJECT_ROOT / "src/ml/opportunity_gate_failure_diagnostics.py").read_text(encoding="utf-8")
        self.assertIn("Gate v2", runbook)
        self.assertIn('"v2_approved": False', source)

    def test_06_scope_partition_fix_does_not_change_diagnostic_cli(self) -> None:
        options = {
            option
            for action in diagnostic_parser()._actions
            for option in action.option_strings
            if option not in {"-h", "--help"}
        }
        self.assertEqual(options, {
            "--dataset",
            "--baseline-oof",
            "--baseline-metadata",
            "--baseline-summary",
            "--executable-dir",
            "--gate-dir",
            "--archive-manifest",
            "--state-document",
            "--output-dir",
        })


if __name__ == "__main__":
    unittest.main()
