from __future__ import annotations

import re
import unittest
from pathlib import Path

from scripts.run_nonlinear_same_target_candidate import build_parser
from scripts.run_research_preflight import build_parser as preflight_parser
from src.research.research_preflight import (
    NONLINEAR_WORKFLOW,
    VENV_PYTHON,
    nonlinear_same_target_cli_arguments,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNBOOK = (
    PROJECT_ROOT
    / "docs"
    / "operations"
    / "nonlinear_same_target_runbook.md"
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


class NonlinearSameTargetRunbookTests(unittest.TestCase):
    def test_01_preflight_command_parses(self) -> None:
        tokens = documented_command("nonlinear-preflight-command")
        self.assertEqual(tokens[:3], [
            VENV_PYTHON,
            "-m",
            "scripts.run_research_preflight",
        ])
        args = preflight_parser().parse_args(tokens[3:])
        self.assertEqual(args.workflow, NONLINEAR_WORKFLOW)

    def test_02_smoke_command_matches_parser_contract(self) -> None:
        tokens = documented_command("nonlinear-smoke-command")
        self.assertEqual(tokens[:3], [
            VENV_PYTHON,
            "-m",
            "scripts.run_nonlinear_same_target_candidate",
        ])
        args = build_parser().parse_args(tokens[3:])
        self.assertEqual(args.mode, "smoke")
        self.assertEqual(tokens[3:], nonlinear_same_target_cli_arguments("smoke"))

    def test_03_full_command_matches_without_scope_overrides(self) -> None:
        tokens = documented_command("nonlinear-full-command")
        args = build_parser().parse_args(tokens[3:])
        self.assertEqual(args.mode, "full")
        self.assertEqual(tokens[3:], nonlinear_same_target_cli_arguments("full"))
        self.assertNotIn("--start-date", tokens)
        self.assertNotIn("--end-date", tokens)
        self.assertNotIn("--overwrite", tokens)
        self.assertNotIn("--market-data", tokens)

    def test_04_every_python_command_uses_explicit_venv(self) -> None:
        text = RUNBOOK.read_text(encoding="utf-8")
        blocks = re.findall(r"```powershell\s*(.*?)```", text, re.DOTALL)
        for block in (item for item in blocks if " -m " in item):
            self.assertEqual(block.strip().split()[0], VENV_PYTHON)


if __name__ == "__main__":
    unittest.main()
