from __future__ import annotations

import unittest
from pathlib import Path

from scripts.run_ml_shadow_daily_ops import build_parser


class ShadowDailyOpsRunbookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = Path("docs/operations/ml_shadow_daily_ops_runbook.md").read_text(
            encoding="utf-8"
        )

    def test_01_documented_plan_command_parses(self) -> None:
        args = build_parser().parse_args(["--mode", "plan", "--target-date", "2026-08-11"])
        self.assertEqual(args.mode, "plan")

    def test_02_documented_execute_command_parses(self) -> None:
        args = build_parser().parse_args(["--mode", "execute", "--target-date", "2026-08-11"])
        self.assertEqual(args.mode, "execute")

    def test_03_documented_validate_command_parses(self) -> None:
        args = build_parser().parse_args(["--mode", "validate", "--target-date", "2026-08-11"])
        self.assertEqual(args.mode, "validate")

    def test_04_runbook_uses_explicit_project_interpreter(self) -> None:
        self.assertIn(".\\.venv\\Scripts\\python.exe", self.text)
        self.assertIn("historical_replay", self.text)
        self.assertIn("pending", self.text.lower())

    def test_05_runbook_defines_plan_readiness_by_hard_blockers(self) -> None:
        self.assertIn("workflow_ready=true", self.text)
        self.assertIn("hard_blockers", self.text)
        self.assertIn("planned_actions", self.text)

    def test_06_runbook_distinguishes_feature_coverage_from_label_maturity(self) -> None:
        self.assertIn("refresh_daily_dataset_labels", self.text)
        self.assertIn("label_cache_support_incomplete", self.text)
        self.assertIn("Dataset maximum date is feature coverage only", self.text)


if __name__ == "__main__":
    unittest.main()
