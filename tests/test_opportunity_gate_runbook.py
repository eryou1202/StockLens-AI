from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_opportunity_gate_counterfactual import build_parser as gate_parser
from scripts.run_research_preflight import build_parser as preflight_parser
from src.research.research_preflight import (
    OPPORTUNITY_GATE_WORKFLOW,
    ResearchPreflight,
    ResearchPreflightConfig,
    opportunity_gate_cli_arguments,
    opportunity_gate_command,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class OpportunityGateRunbookTests(unittest.TestCase):
    def test_01_smoke_command_matches_parser(self) -> None:
        args = gate_parser().parse_args(opportunity_gate_cli_arguments("smoke"))
        self.assertEqual(args.mode, "smoke")
        self.assertEqual(args.smoke_date_count, 3)
        self.assertTrue(args.overwrite)
        self.assertEqual(
            args.output_dir,
            "data/ml/exposure_research/opportunity_gate_v1_smoke",
        )

    def test_02_full_command_matches_parser_and_cannot_overwrite(self) -> None:
        arguments = opportunity_gate_cli_arguments("full")
        args = gate_parser().parse_args(arguments)
        self.assertEqual(args.mode, "full")
        self.assertFalse(args.overwrite)
        self.assertNotIn("--overwrite", arguments)
        self.assertNotIn("--start-date", arguments)
        self.assertNotIn("--end-date", arguments)

    def test_03_preflight_workflow_is_supported(self) -> None:
        args = preflight_parser().parse_args([
            "--workflow", OPPORTUNITY_GATE_WORKFLOW,
        ])
        self.assertEqual(args.workflow, OPPORTUNITY_GATE_WORKFLOW)

    def test_04_runbook_uses_explicit_venv_and_real_parameters(self) -> None:
        path = PROJECT_ROOT / "docs/operations/opportunity_gate_counterfactual_runbook.md"
        text = path.read_text(encoding="utf-8")
        self.assertIn(r".\.venv\Scripts\python.exe", text)
        self.assertIn("--workflow opportunity-gate-counterfactual", text)
        self.assertIn("--mode smoke", text)
        self.assertIn("--mode full", text)
        self.assertNotIn("--start-date", text)
        self.assertNotIn("--end-date", text)
        self.assertNotIn("--market-data", text)

    def test_05_generated_commands_are_explicit_and_frozen(self) -> None:
        smoke = opportunity_gate_command("smoke")
        full = opportunity_gate_command("full")
        self.assertTrue(smoke.startswith(r".\.venv\Scripts\python.exe"))
        self.assertIn("--overwrite", smoke)
        self.assertNotIn("--overwrite", full)
        self.assertIn("opportunity_gate_v1_smoke", smoke)
        self.assertIn("opportunity_gate_v1", full)

    def test_06_gate_preflight_does_not_require_sklearn(self) -> None:
        service = ResearchPreflight(ResearchPreflightConfig(
            workflow=OPPORTUNITY_GATE_WORKFLOW,
            project_root=PROJECT_ROOT,
        ))
        real_import = __import__("importlib").import_module

        def import_without_sklearn(name: str):
            if name == "sklearn" or name.startswith("sklearn."):
                raise ImportError("synthetic missing sklearn")
            return real_import(name)

        with patch(
            "src.research.research_preflight.importlib.import_module",
            side_effect=import_without_sklearn,
        ):
            result = service.check_environment()
        self.assertNotIn(
            "missing_python_package:sklearn", result["blocking_reasons"]
        )


if __name__ == "__main__":
    unittest.main()
