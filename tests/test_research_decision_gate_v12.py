from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.ml.executable_evaluation import (
    ExecutableEvaluator,
    LocalMarketDataRepository,
)
from src.ml.shadow_manifest import file_sha256
from src.research.july_research_archive import ARCHIVE_MANIFEST
from src.tracking.research_data_quality import deterministic_dedup
from src.workflows.unified_daily_research import UnifiedDailyResearchWorkflow


class FiveDayReadinessV12Tests(unittest.TestCase):
    @staticmethod
    def _readiness(root: Path) -> dict:
        dataset = root / "dataset.csv"
        dates = pd.bdate_range("2026-07-13", "2026-07-31")
        pd.DataFrame({
            "as_of_date": dates.strftime("%Y-%m-%d"),
        }).to_csv(dataset, index=False)
        return UnifiedDailyResearchWorkflow(
            project_root=root,
            initial_review_anchor_date="2026-07-24",
        )._five_day_readiness(
            {
                "dataset_path": str(dataset),
                "dataset_max_date": "2026-07-31",
            },
            {},
            "five-day-review",
            "2026-07-31",
            root,
        )

    def test_01_first_review_uses_configured_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self._readiness(Path(temporary))
        self.assertEqual(result["review_anchor_source"], "configured_initial_anchor")
        self.assertEqual(result["review_anchor_date"], "2026-07-24")
        self.assertIsNone(result["last_review_dataset_max_date"])

    def test_02_five_new_trading_dates_are_counted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self._readiness(Path(temporary))
        self.assertEqual(result["new_trading_date_count"], 5)

    def test_03_anchor_becomes_newly_mature_after_five_days(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self._readiness(Path(temporary))
        self.assertIn(
            "2026-07-24",
            result["newly_matured_5d_prediction_dates"],
        )
        self.assertEqual(
            result["current_latest_mature_5d_prediction_date"],
            "2026-07-24",
        )

    def test_04_new_dates_do_not_wait_another_five_days(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self._readiness(Path(temporary))
        self.assertTrue(result["newly_matured_5d_prediction_dates"])
        self.assertTrue(
            all(
                value <= "2026-07-24"
                for value in result["newly_matured_5d_prediction_dates"]
            )
        )

    def test_05_first_review_does_not_permanently_report_zero(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self._readiness(Path(temporary))
        self.assertGreater(
            result["newly_matured_5d_prediction_date_count"],
            0,
        )
        self.assertGreater(result["new_non_overlapping_5d_cohort_count"], 0)

    def test_06_unimplemented_stage_still_has_priority(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self._readiness(Path(temporary))
        self.assertEqual(result["status"], "blocked_by_unimplemented_stages")


class ResearchDecisionGateV12Tests(unittest.TestCase):
    @staticmethod
    def _periods(
        *,
        strict_full: float = 0.01,
        strict_pre: float = 0.01,
        strict_recent: float = 0.01,
        permissive: float = 0.02,
    ) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "period": period,
                "horizon": 5,
                "strict_top20_net_excess_vs_outside": strict_value,
                "permissive_top20_net_excess_vs_outside": permissive,
            }
            for period, strict_value in (
                ("full_history", strict_full),
                ("pre_design_history", strict_pre),
                ("diagnostic_july", strict_recent),
                ("last_40_trading_days", strict_recent),
            )
        ])

    @staticmethod
    def _outcomes(*, strict: bool = True, date_count: int = 25) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "prediction_date": value.date().isoformat(),
                "gross_return": 0.01,
                "strict_executable": strict,
            }
            for value in pd.bdate_range("2026-01-02", periods=date_count)
        ])

    @staticmethod
    def _weekly(count: int = 4, *, net: float = 0.01) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "week_type": "full_week",
                "strict_top20_net_return": net,
                "strict_net_excess_vs_outside": net,
                "strict_top20_execution_count": 20,
                "strict_drawdown": min(0.0, net),
            }
            for _ in range(count)
        ])

    @staticmethod
    def _audit(*, strict_supported: bool) -> dict:
        return {
            "any_historical_replay_allowed": True,
            "strict_tradability_supported": strict_supported,
        }

    def test_07_positive_permissive_cannot_override_missing_strict(self) -> None:
        result = ExecutableEvaluator._research_decision_gate(
            self._audit(strict_supported=False),
            self._periods(),
            {"top20_5d_excess_vs_outside": 0.03},
            self._weekly(),
            self._outcomes(strict=False),
        )
        self.assertEqual(
            result["next_model_direction"],
            "wait_for_tradability_resolution",
        )
        self.assertNotEqual(
            result["next_model_direction"],
            "nonlinear_same_target_candidate",
        )

    def test_08_zero_strict_executed_dates_are_blocked(self) -> None:
        result = ExecutableEvaluator._research_decision_gate(
            self._audit(strict_supported=True),
            self._periods(),
            {},
            self._weekly(),
            self._outcomes(strict=False),
        )
        self.assertEqual(
            result["executable_signal_status"],
            "blocked_by_tradability_data",
        )
        self.assertEqual(result["strict_executed_date_count"], 0)

    def test_09_negative_weekly_result_blocks_nonlinear_direction(self) -> None:
        result = ExecutableEvaluator._research_decision_gate(
            self._audit(strict_supported=True),
            self._periods(),
            {},
            self._weekly(net=-0.01),
            self._outcomes(),
        )
        self.assertEqual(result["next_model_direction"], "execution_and_label_research")
        self.assertEqual(result["executable_signal_status"], "negative")

    def test_10_insufficient_weekly_sample_is_inconclusive(self) -> None:
        result = ExecutableEvaluator._research_decision_gate(
            self._audit(strict_supported=True),
            self._periods(),
            {},
            self._weekly(count=3),
            self._outcomes(),
        )
        self.assertEqual(
            result["executable_signal_status"],
            "completed_partial_inconclusive",
        )
        self.assertIn(
            "insufficient_completed_full_weeks",
            result["failed_conditions"],
        )


class LocalMarketAuditV12Tests(unittest.TestCase):
    @staticmethod
    def _market(
        dates: list[str],
        *,
        open_values: list[float] | None = None,
        close_values: list[float] | None = None,
    ) -> pd.DataFrame:
        size = len(dates)
        return pd.DataFrame({
            "symbol": ["000001.SZ"] * size,
            "trade_time": dates,
            "provider": ["baostock"] * size,
            "frequency": ["1d"] * size,
            "adjust_type": ["qfq"] * size,
            "open": open_values or [10.0] * size,
            "high": [10.5] * size,
            "low": [9.5] * size,
            "close": close_values or [10.1] * size,
            "pre_close": [10.0] * size,
            "volume": [1000] * size,
            "amount": [10000] * size,
            "trade_status": ["1"] * size,
        })

    def _conflicted_repository(
        self,
        root: Path,
    ) -> LocalMarketDataRepository:
        first = root / "first"
        second = root / "second"
        first.mkdir()
        second.mkdir()
        dates = ["2026-01-05", "2026-01-06", "2026-01-07"]
        self._market(dates).to_csv(first / "000001_SZ.csv", index=False)
        self._market(
            dates,
            open_values=[11.0, 10.0, 10.0],
            close_values=[10.1 + 1e-10, 10.1, 10.1],
        ).to_csv(second / "000001_SZ.csv", index=False)
        repository = LocalMarketDataRepository([first, second])
        repository.build_coverage_index(
            ["000001.SZ"],
            start_date=dates[0],
            end_date=dates[-1],
            expected_trading_dates=dates,
        )
        return repository

    def test_11_material_price_conflict_is_identified(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            repository = self._conflicted_repository(Path(temporary))
            conflicts = repository.source_conflicts
        self.assertTrue(
            conflicts["conflict_classification"]
            .eq("material_price_conflict")
            .any()
        )

    def test_12_tiny_float_difference_is_equivalent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            repository = self._conflicted_repository(Path(temporary))
            conflicts = repository.source_conflicts
        close = conflicts.loc[conflicts["field"].eq("close")]
        self.assertTrue(
            close["conflict_classification"]
            .eq("equivalent_within_tolerance")
            .any()
        )

    def test_13_resolved_priority_does_not_mean_no_material_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            summary = self._conflicted_repository(
                Path(temporary)
            ).source_conflict_summary
        self.assertEqual(summary["unresolved_conflict_count"], 0)
        self.assertGreater(summary["material_conflict_count"], 0)
        self.assertTrue(
            summary["priority_resolution_does_not_imply_value_equivalence"]
        )

    def test_14_min_max_bounds_do_not_hide_middle_missing_date(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._market(["2026-01-05", "2026-01-07"]).to_csv(
                root / "000001_SZ.csv",
                index=False,
            )
            _, summary = LocalMarketDataRepository(root).build_coverage_index(
                ["000001.SZ"],
                start_date="2026-01-05",
                end_date="2026-01-07",
                expected_trading_dates=[
                    "2026-01-05",
                    "2026-01-06",
                    "2026-01-07",
                ],
            )
        coverage = summary["per_symbol_date_coverage"][0]
        self.assertEqual(coverage["missing_trading_dates"], ["2026-01-06"])
        self.assertEqual(
            summary["combined_source_coverage"][
                "fully_date_covered_symbol_count"
            ],
            0,
        )

    def test_15_market_update_plan_points_to_safe_dry_run(self) -> None:
        coverage = {
            "provider": "baostock",
            "per_symbol_date_coverage": [{
                "symbol": "000001.SZ",
                "missing_trading_dates": ["2026-07-10"],
            }],
        }
        plan = ExecutableEvaluator._local_market_update_plan(
            coverage,
            symbols=["000001.SZ"],
        )
        self.assertFalse(plan["network_access_used"])
        self.assertFalse(plan["command_executed"])
        self.assertTrue(plan["recommended_command_is_currently_executable"])
        self.assertIn("refresh_local_market_cache", plan["recommended_command_template"])
        self.assertIn("--mode dry-run", plan["recommended_command_template"])
        self.assertFalse(plan["duplicate_downloader_required"])

    def test_16_point_in_time_limit_rule_is_data_driven(self) -> None:
        gap = ExecutableEvaluator._tradability_rule_gap({
            "limit_status_available": False,
            "validated_rule_supported": False,
        })
        self.assertTrue(gap["existing_tested_a_share_limit_rule_module_found"])
        self.assertFalse(gap["hardcoded_rule_added"])
        self.assertEqual(gap["validated_rule_status"], "blocked")

    def test_17_dedup_and_collision_exclusion_counts_are_separate(self) -> None:
        frame = pd.DataFrame([
            {
                "id": "1",
                "as_of_date": "2026-01-05",
                "symbol": "000001.SZ",
                "signal_id": "s1",
                "dedup_key_status": "valid",
            },
            {
                "id": "2",
                "as_of_date": "2026-01-05",
                "symbol": "000001.SZ",
                "signal_id": "s2",
                "dedup_key_status": "valid",
            },
            {
                "id": "3",
                "as_of_date": "2026-01-05",
                "symbol": "000002.SZ",
                "signal_id": "s3",
                "dedup_key_status": "valid",
            },
            {
                "id": "4",
                "as_of_date": "2026-01-05",
                "symbol": "000002.SZ",
                "signal_id": "s3",
                "dedup_key_status": "valid",
            },
            {
                "id": "5",
                "as_of_date": pd.NA,
                "symbol": "000003.SZ",
                "signal_id": "s4",
                "dedup_key_status": "invalid",
            },
        ])
        _, _, summary = deterministic_dedup(frame)
        self.assertEqual(summary["auto_deduplicated_row_count"], 1)
        self.assertEqual(summary["semantic_collision_excluded_row_count"], 2)
        self.assertEqual(summary["invalid_key_excluded_row_count"], 1)
        self.assertEqual(summary["total_excluded_from_default_cohort_count"], 4)
        self.assertEqual(summary["removed_duplicate_count"], 4)

    def test_18_frozen_baseline_hashes_are_unchanged(self) -> None:
        manifest = json.loads(ARCHIVE_MANIFEST.read_text(encoding="utf-8"))
        expected = {
            Path("data/ml/evaluation/unified_oof_predictions.csv"):
                manifest["baseline"]["oof"]["sha256"],
            Path("data/ml/evaluation/unified_model_evaluation_summary.json"):
                manifest["baseline"]["summary"]["sha256"],
            Path("data/ml/evaluation/unified_model_evaluation_metadata.json"):
                manifest["baseline"]["metadata"]["sha256"],
        }
        self.assertEqual(
            {path: file_sha256(path) for path in expected},
            expected,
        )

    def test_19_same_input_produces_identical_audit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            repository = self._conflicted_repository(Path(temporary))
            first_conflicts = repository.source_conflicts
            first_summary = repository.source_conflict_summary
            repository.build_coverage_index(
                ["000001.SZ"],
                start_date="2026-01-05",
                end_date="2026-01-07",
                expected_trading_dates=[
                    "2026-01-05",
                    "2026-01-06",
                    "2026-01-07",
                ],
            )
            second_conflicts = repository.source_conflicts
            second_summary = repository.source_conflict_summary
        pd.testing.assert_frame_equal(first_conflicts, second_conflicts)
        self.assertEqual(first_summary, second_summary)


if __name__ == "__main__":
    unittest.main()
