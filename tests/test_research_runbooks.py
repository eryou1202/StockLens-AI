from __future__ import annotations

import re
import unittest
from pathlib import Path

from scripts.run_research_preflight import build_parser as preflight_parser
from scripts.run_training_memory_counterfactual import (
    build_parser as training_parser,
)
from src.research.research_preflight import (
    PROJECT_ROOT,
    VENV_PYTHON,
    training_memory_cli_arguments,
)


RUNBOOK = (
    PROJECT_ROOT
    / "docs"
    / "operations"
    / "training_memory_counterfactual_runbook.md"
)


def documented_command(marker: str) -> list[str]:
    text = RUNBOOK.read_text(encoding="utf-8")
    pattern = rf"<!-- {re.escape(marker)} -->\s*```powershell\s*(.*?)```"
    match = re.search(pattern, text, flags=re.DOTALL)
    if not match:
        raise AssertionError(f"documented command not found: {marker}")
    normalized = match.group(1).replace("`\n", " ").strip()
    return normalized.split()


class ResearchRunbookContractTests(unittest.TestCase):
    def test_01_smoke_documented_arguments_parse(self) -> None:
        tokens = documented_command("training-memory-smoke-command")
        self.assertEqual(tokens[:3], [
            VENV_PYTHON,
            "-m",
            "scripts.run_training_memory_counterfactual",
        ])
        args = training_parser().parse_args(tokens[3:])
        self.assertEqual(args.mode, "smoke")
        self.assertEqual(args.smoke_date_count, 3)
        self.assertEqual(tokens[3:], training_memory_cli_arguments("smoke"))

    def test_02_full_documented_arguments_parse_without_dates(self) -> None:
        tokens = documented_command("training-memory-full-command")
        args = training_parser().parse_args(tokens[3:])
        self.assertEqual(args.mode, "full")
        self.assertIsNone(args.start_date)
        self.assertIsNone(args.end_date)
        self.assertEqual(tokens[3:], training_memory_cli_arguments("full"))

    def test_03_training_commands_do_not_use_nonexistent_metadata_options(self) -> None:
        text = RUNBOOK.read_text(encoding="utf-8")
        smoke = documented_command("training-memory-smoke-command")
        full = documented_command("training-memory-full-command")
        self.assertNotIn("--baseline-metadata", smoke)
        self.assertNotIn("--baseline-summary", smoke)
        self.assertNotIn("--baseline-metadata", full)
        self.assertNotIn("--baseline-summary", full)
        self.assertNotIn("--baseline-metadata", text)
        self.assertNotIn("--baseline-summary", text)

    def test_04_full_command_has_no_scope_or_market_override(self) -> None:
        tokens = documented_command("training-memory-full-command")
        self.assertNotIn("--start-date", tokens)
        self.assertNotIn("--end-date", tokens)
        self.assertNotIn("--market-data", tokens)

    def test_05_all_documented_python_commands_are_explicit_venv(self) -> None:
        text = RUNBOOK.read_text(encoding="utf-8")
        blocks = re.findall(r"```powershell\s*(.*?)```", text, re.DOTALL)
        python_blocks = [block for block in blocks if " -m " in block]
        self.assertTrue(python_blocks)
        for block in python_blocks:
            first = block.strip().split()[0]
            self.assertEqual(first, VENV_PYTHON)

    def test_06_preflight_documented_arguments_parse(self) -> None:
        text = RUNBOOK.read_text(encoding="utf-8")
        match = re.search(
            r"## A\. Environment Preflight.*?```powershell\s*(.*?)```",
            text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(match)
        tokens = match.group(1).replace("`\n", " ").strip().split()
        self.assertEqual(tokens[:3], [
            VENV_PYTHON,
            "-m",
            "scripts.run_research_preflight",
        ])
        args = preflight_parser().parse_args(tokens[3:])
        self.assertEqual(args.workflow, "training-memory")

    def test_07_repository_declares_scikit_learn(self) -> None:
        requirements = (PROJECT_ROOT / "requirements.txt").read_text(
            encoding="utf-8"
        )
        self.assertIn("scikit-learn>=1.4.0", requirements)


if __name__ == "__main__":
    unittest.main()
