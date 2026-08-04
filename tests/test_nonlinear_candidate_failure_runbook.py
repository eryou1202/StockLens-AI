from __future__ import annotations

import re
import unittest
from pathlib import Path

from scripts.run_nonlinear_candidate_failure_diagnostics import build_parser
from scripts.run_research_preflight import build_parser as preflight_parser
from src.research.research_preflight import (
    NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
    VENV_PYTHON,
    nonlinear_failure_diagnostic_cli_arguments,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNBOOK = (
    PROJECT_ROOT
    / "docs/operations/nonlinear_candidate_failure_diagnostics_runbook.md"
)


def documented_command(marker: str) -> list[str]:
    text = RUNBOOK.read_text(encoding="utf-8")
    match = re.search(
        rf"<!-- {re.escape(marker)} -->\s*```powershell\s*(.*?)```",
        text,
        flags=re.DOTALL,
    )
    if not match:
        raise AssertionError(f"documented command not found: {marker}")
    return match.group(1).replace("`\n", " ").strip().split()


class NonlinearCandidateFailureRunbookTests(unittest.TestCase):
    def test_01_preflight_command_parses(self) -> None:
        tokens = documented_command("nonlinear-failure-preflight-command")
        self.assertEqual(tokens[:3], [
            VENV_PYTHON,
            "-m",
            "scripts.run_research_preflight",
        ])
        args = preflight_parser().parse_args(tokens[3:])
        self.assertEqual(
            args.workflow,
            NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
        )

    def test_02_diagnostic_command_matches_parser_contract(self) -> None:
        tokens = documented_command("nonlinear-failure-diagnostic-command")
        self.assertEqual(tokens[:3], [
            VENV_PYTHON,
            "-m",
            "scripts.run_nonlinear_candidate_failure_diagnostics",
        ])
        args = build_parser().parse_args(tokens[3:])
        self.assertEqual(
            tokens[3:], nonlinear_failure_diagnostic_cli_arguments()
        )
        self.assertEqual(
            args.output_dir,
            "data/ml/diagnostics/nonlinear_candidate_failure_v1",
        )

    def test_03_documented_command_has_no_training_or_overwrite_flag(self) -> None:
        tokens = documented_command("nonlinear-failure-diagnostic-command")
        self.assertNotIn("--train", tokens)
        self.assertNotIn("--model", tokens)
        self.assertNotIn("--overwrite", tokens)

    def test_04_python_commands_use_explicit_project_venv(self) -> None:
        text = RUNBOOK.read_text(encoding="utf-8")
        blocks = re.findall(r"```powershell\s*(.*?)```", text, re.DOTALL)
        for block in (item for item in blocks if " -m " in item):
            self.assertEqual(block.strip().split()[0], VENV_PYTHON)


if __name__ == "__main__":
    unittest.main()
