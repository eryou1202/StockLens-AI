from __future__ import annotations

import unittest
from pathlib import Path

from scripts.run_post_july_independent_refresh import build_parser as build_refresh_parser
from scripts.run_research_preflight import build_parser as build_preflight_parser
from src.research.research_preflight import (
    POST_JULY_INDEPENDENT_REFRESH_WORKFLOW,
    ResearchPreflight,
    ResearchPreflightConfig,
    post_july_independent_refresh_cli_arguments,
)


class PostJulyIndependentRefreshRunbookTests(unittest.TestCase):
    def test_01_runbook_uses_real_refresh_cli_arguments(self) -> None:
        arguments = post_july_independent_refresh_cli_arguments()
        parsed = build_refresh_parser().parse_args(arguments)
        self.assertEqual(parsed.mode, "execute")
        self.assertEqual(parsed.target_date, "2026-08-14")
        self.assertTrue(parsed.working_dataset.endswith("20260814.csv"))

    def test_02_preflight_parser_accepts_the_documented_workflow(self) -> None:
        parsed = build_preflight_parser().parse_args([
            "--workflow", "post-july-independent-refresh",
            "--output", "data/research_state/post_july.json",
        ])
        self.assertEqual(
            parsed.workflow, POST_JULY_INDEPENDENT_REFRESH_WORKFLOW
        )

    def test_03_runbook_has_no_smoke_or_overwrite_mode(self) -> None:
        root = Path(__file__).resolve().parents[1]
        text = (root / "docs" / "operations" / "post_july_independent_refresh_runbook.md").read_text(
            encoding="utf-8"
        )
        self.assertIn(".\\.venv\\Scripts\\python.exe", text)
        self.assertIn("--mode execute", text)
        self.assertIn("--target-date 2026-08-14", text)
        self.assertIn("20260814.csv", text)
        self.assertIn("frozen_oof_integrity_passed", text)
        self.assertIn("historical_training_input_parity_passed", text)
        self.assertNotIn("--mode smoke", text)
        self.assertNotIn("--overwrite", text)

    def test_04_versioned_output_is_not_a_required_input_file(self) -> None:
        service = ResearchPreflight(ResearchPreflightConfig(
            workflow=POST_JULY_INDEPENDENT_REFRESH_WORKFLOW,
            project_root=Path.cwd(),
        ))
        report = service.check_files({
            "baseline_oof": Path(__file__),
            "post_july_output_dir": Path(__file__).parent / "absent-output",
        })
        self.assertTrue(report["all_required_files_present"])
        self.assertNotIn("post_july_output_dir", report["required_files"])


if __name__ == "__main__":
    unittest.main()
