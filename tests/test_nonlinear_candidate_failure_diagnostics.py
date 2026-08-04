from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_nonlinear_candidate_failure_diagnostics import build_parser
from scripts.run_research_preflight import build_parser as preflight_parser
from src.ml.nonlinear_candidate_failure_diagnostics import (
    BASELINE_VARIANT,
    CANDIDATE_VARIANT,
    DECISION_STATUSES,
    PERIODS,
    SELECTION_GROUPS,
    NonlinearCandidateFailureDiagnostics,
)
from src.ml.shadow_manifest import file_sha256
from src.research.research_preflight import (
    NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
    nonlinear_failure_diagnostic_cli_arguments,
    nonlinear_failure_diagnostic_command,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_DIR = (
    PROJECT_ROOT / "data/ml/challengers/nonlinear_same_target_v1"
)
FORMAL_HASHES = {
    "nonlinear_same_target_summary.json": (
        "801f10a5d60de46621e15de4b50a67f53e1936bf8b16d7b547b29b7dc1a70657"
    ),
    "nonlinear_same_target_metadata.json": (
        "b20c014d3ed96e9a5bb25a2cf8929e66f3c25411ab00ce58b553a4eb1bea2382"
    ),
    "hist_gradient_boosting_oof_predictions.csv": (
        "fd3489d9652dbd54d97e6d136c021ce4dfe8b37a0be45c3141304107013f3d6a"
    ),
    "baseline_vs_candidate_by_date.csv": (
        "4928c3b86e10de79ed0fd92d9481e2cfe4fa4c4600b3286bf422329041a20674"
    ),
    "baseline_vs_candidate_by_month.csv": (
        "78e3fd3fe62a1573cd2cc0ddfda678633ec599ba1c4d761ccd1d2804724a20b8"
    ),
    "baseline_vs_candidate_by_week.csv": (
        "0fc62cbc6d972a112990642ed4f3ef28b84ce01cd1c0029f335b2aee002b5f24"
    ),
    "baseline_vs_candidate_by_period.csv": (
        "dbebf53aa570200aab8d3c6e7fc584ded5cb9a26eb53897be956b526201b6d30"
    ),
    "training_window_audit.csv": (
        "778fb5ea4f8dfc22ff4cf0194f89c4f2d5abf77218d185922f92da8d2d4bab7b"
    ),
}


def aligned_oof() -> tuple[pd.DataFrame, pd.DataFrame]:
    symbols = ["A", "B", "C", "D"]
    baseline = pd.DataFrame({
        "prediction_date": ["2026-07-01"] * 4,
        "symbol": symbols,
        "prediction_timing": ["after_close"] * 4,
        "rank": [1, 2, 25, 26],
        "model_score": [0.9, 0.8, 0.4, 0.3],
    })
    candidate = pd.DataFrame({
        "prediction_date": ["2026-07-01"] * 4,
        "symbol": symbols,
        "prediction_timing": ["after_close"] * 4,
        "rank": [1, 25, 2, 26],
        "model_score": [0.8, 0.3, 0.9, 0.2],
    })
    return baseline, candidate


def outcomes() -> pd.DataFrame:
    return pd.DataFrame({
        "prediction_date": ["2026-07-01"] * 4,
        "symbol": ["A", "B", "C", "D"],
        "prediction_timing": ["after_close"] * 4,
        "horizon": [5] * 4,
        "outcome_status": ["completed"] * 4,
        "validated_rule_executable": [True, True, False, True],
        "gross_return": [0.10, -0.02, 0.50, 0.01],
        "net_return": [0.096, -0.024, 0.496, 0.006],
    })


def period_frame(
    *,
    baseline_gross: float = 0.01,
    candidate_gross: float = 0.008,
    baseline_cost: float = 0.001,
    candidate_cost: float = 0.002,
) -> pd.DataFrame:
    rows = []
    for period in PERIODS:
        selected_dates = "2026-07-01" if "non_overlapping" in period else ""
        for variant, gross, cost, turnover in (
            (BASELINE_VARIANT, baseline_gross, baseline_cost, 0.5),
            (CANDIDATE_VARIANT, candidate_gross, candidate_cost, 0.8),
        ):
            rows.append({
                "period": period,
                "variant": variant,
                "horizon": 5,
                "date_count": 1,
                "selected_dates": selected_dates,
                "executable_top20_gross_excess_vs_outside": gross,
                "executable_top20_net_excess_vs_outside": gross - cost,
                "executable_top20_turnover": turnover,
                "executable_top20_transaction_cost": cost,
            })
    return pd.DataFrame(rows)


def july_frame() -> pd.DataFrame:
    rows = []
    for offset, date in enumerate(pd.bdate_range("2026-07-01", periods=3)):
        for variant, net, turnover in (
            (BASELINE_VARIANT, -0.02 + offset * 0.01, 0.5),
            (CANDIDATE_VARIANT, -0.01 + offset * 0.015, 0.8),
        ):
            rows.append({
                "variant": variant,
                "prediction_date": date.date().isoformat(),
                "horizon": 5,
                "executable_top20_net_excess_vs_outside": net,
                "executable_top20_turnover": turnover,
                "top20_overlap_vs_baseline": 12 if variant == CANDIDATE_VARIANT else 20,
                "top20_jaccard_vs_baseline": 0.43 if variant == CANDIDATE_VARIANT else 1.0,
            })
    return pd.DataFrame(rows)


def stability_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = [
        "2026-04-29",
        "2026-04-30",
        "2026-05-06",
        "2026-05-07",
        "2026-05-08",
        "2026-05-11",
    ]
    symbols = [f"S{index:03d}" for index in range(60)]
    baseline_rows = []
    candidate_rows = []
    daily_rows = []
    for date_index, date in enumerate(dates):
        candidate_order = np.roll(np.arange(60), date_index % 4)
        candidate_ranks = np.empty(60, dtype=int)
        candidate_ranks[candidate_order] = np.arange(1, 61)
        for symbol_index, symbol in enumerate(symbols):
            baseline_rows.append({
                "prediction_date": date,
                "symbol": symbol,
                "prediction_timing": "after_close",
                "rank": symbol_index + 1,
                "model_score": 0.9 - symbol_index * 0.01,
            })
            candidate_rows.append({
                "prediction_date": date,
                "symbol": symbol,
                "prediction_timing": "after_close",
                "rank": int(candidate_ranks[symbol_index]),
                "model_score": 0.8 - candidate_ranks[symbol_index] * 0.008,
            })
        for variant, delta in (
            (BASELINE_VARIANT, 0.0),
            (CANDIDATE_VARIANT, 0.002),
        ):
            daily_rows.append({
                "variant": variant,
                "prediction_date": date,
                "horizon": 5,
                "executable_top20_net_excess_vs_outside": 0.01 + delta,
                "executable_top20_turnover": 0.5 + delta * 10,
                "rank_spearman_vs_baseline": 1.0 - delta,
                "top20_overlap_vs_baseline": 20 if not delta else 18,
                "top20_jaccard_vs_baseline": 1.0 if not delta else 18 / 22,
            })
    monthly_rows = []
    for month, count in (("2026-04", 2), ("2026-05", 4)):
        for variant, delta in (
            (BASELINE_VARIANT, 0.0),
            (CANDIDATE_VARIANT, 0.002),
        ):
            monthly_rows.append({
                "variant": variant,
                "month": month,
                "horizon": 5,
                "date_count": count,
                "executable_top20_gross_excess_vs_outside": 0.012 + delta,
                "executable_top20_net_excess_vs_outside": 0.01 + delta,
                "executable_top20_turnover": 0.5 + delta * 10,
                "executable_top20_transaction_cost": 0.002,
                "rank_spearman_vs_baseline": 1.0 - delta,
                "top20_overlap_vs_baseline": 20 if not delta else 18,
                "top20_jaccard_vs_baseline": 1.0 if not delta else 18 / 22,
            })
    return (
        pd.DataFrame(baseline_rows),
        pd.DataFrame(candidate_rows),
        pd.DataFrame(daily_rows),
        pd.DataFrame(monthly_rows),
    )


class NonlinearCandidateFailureDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = NonlinearCandidateFailureDiagnostics()

    def test_01_selection_groups_are_mutually_exclusive_and_complete(self) -> None:
        baseline, candidate = aligned_oof()
        frame, audit = self.service.build_selection_frame(
            baseline,
            candidate,
            outcomes(),
        )
        self.assertTrue(audit["groups_mutually_exclusive"])
        self.assertTrue(audit["groups_complete"])
        self.assertEqual(set(frame["selection_group"]), set(SELECTION_GROUPS))

    def test_02_selection_group_definitions_are_exact(self) -> None:
        baseline, candidate = aligned_oof()
        frame, _ = self.service.build_selection_frame(
            baseline,
            candidate,
            outcomes(),
        )
        groups = frame.set_index("symbol")["selection_group"].to_dict()
        self.assertEqual(groups, {
            "A": "overlap",
            "B": "baseline_only",
            "C": "hgb_only",
            "D": "neither",
        })

    def test_03_gross_net_decomposition_identity(self) -> None:
        result = self.service.gross_net_attribution(period_frame())
        expected = (
            result["gross_excess_delta"]
            - result["transaction_cost_delta"]
        )
        np.testing.assert_allclose(result["net_excess_delta"], expected)
        np.testing.assert_allclose(
            result["decomposition_residual"], 0.0, atol=1e-12
        )

    def test_04_cost_primary_failure_is_distinguished_from_gross(self) -> None:
        frame = period_frame(
            baseline_gross=0.01,
            candidate_gross=0.012,
            baseline_cost=0.001,
            candidate_cost=0.005,
        )
        result = self.service.gross_net_attribution(frame)
        self.assertTrue(result["high_turnover_primary_failure"].all())
        self.assertEqual(set(result["primary_failure_driver"]), {"transaction_cost"})

    def test_05_no_replacement_cash_keeps_group_denominator(self) -> None:
        baseline, candidate = aligned_oof()
        frame, _ = self.service.build_selection_frame(
            baseline,
            candidate,
            outcomes(),
        )
        result = self.service.selection_group_attribution(
            frame,
            period_frame(),
        )
        hgb_only = result.loc[
            result["period"].eq("full_history")
            & result["selection_group"].eq("hgb_only")
        ].iloc[0]
        self.assertEqual(hgb_only["stock_row_count"], 1)
        self.assertEqual(hgb_only["completed_validated_stock_count"], 0)
        self.assertEqual(hgb_only["executable_gross_return"], 0.0)
        self.assertEqual(hgb_only["cash_weight"], 1.0)

    def test_06_july_improvement_classes_are_deterministic(self) -> None:
        first = self.service.july_daily_improvement(july_frame())
        second = self.service.july_daily_improvement(july_frame())
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), 3)
        self.assertAlmostEqual(
            first["positive_improvement_contribution_share"].sum(),
            1.0,
        )

    def test_07_adjacent_rank_and_top20_stability(self) -> None:
        first, _ = aligned_oof()
        second = first.copy()
        second["prediction_date"] = "2026-07-02"
        frame = pd.concat([first, second], ignore_index=True)
        result = self.service.adjacent_model_stability(frame)
        self.assertTrue(pd.isna(result.iloc[0]["adjacent_rank_spearman"]))
        self.assertEqual(result.iloc[1]["adjacent_rank_spearman"], 1.0)
        self.assertEqual(result.iloc[1]["adjacent_top20_jaccard"], 1.0)

    def test_08_decision_status_is_from_closed_vocabulary(self) -> None:
        baseline, candidate = aligned_oof()
        selection_frame, _ = self.service.build_selection_frame(
            baseline,
            candidate,
            outcomes(),
        )
        selection = self.service.selection_group_attribution(
            selection_frame,
            period_frame(),
        )
        decision = self.service.decision_matrix(
            self.service.gross_net_attribution(period_frame()),
            selection,
            self.service.july_daily_improvement(july_frame()),
        )
        self.assertIn(decision["decision_status"], DECISION_STATUSES)
        self.assertFalse(decision["new_model_approval"])

    def test_09_errata_hashes_match_frozen_files(self) -> None:
        errata = json.loads(
            (CANDIDATE_DIR / "nonlinear_same_target_result_errata.json")
            .read_text(encoding="utf-8")
        )
        self.service.validate_errata(
            errata,
            CANDIDATE_DIR / "nonlinear_same_target_summary.json",
            CANDIDATE_DIR / "hist_gradient_boosting_oof_predictions.csv",
        )
        self.assertTrue(errata["metrics_unchanged"])
        self.assertFalse(errata["retraining_performed"])

    def test_10_formal_metrics_and_predictions_are_unchanged(self) -> None:
        for name, expected in FORMAL_HASHES.items():
            self.assertEqual(file_sha256(CANDIDATE_DIR / name), expected, name)

    def test_11_diagnostic_module_has_no_training_call(self) -> None:
        source = (
            PROJECT_ROOT
            / "src/ml/nonlinear_candidate_failure_diagnostics.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn(".fit(", source)
        self.assertNotIn("HistGradientBoostingClassifier(", source)
        self.assertNotIn("build_candidate_pipeline", source)

    def test_12_cli_contains_only_read_only_input_and_output_options(self) -> None:
        parser = build_parser()
        args = parser.parse_args(nonlinear_failure_diagnostic_cli_arguments())
        self.assertEqual(
            args.output_dir,
            "data/ml/diagnostics/nonlinear_candidate_failure_v1",
        )
        options = parser._option_string_actions
        self.assertNotIn("--train", options)
        self.assertNotIn("--model", options)
        self.assertNotIn("--overwrite", options)

    def test_13_preflight_parser_and_next_command_contract(self) -> None:
        args = preflight_parser().parse_args([
            "--workflow",
            NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
        ])
        self.assertEqual(
            args.workflow,
            NONLINEAR_FAILURE_DIAGNOSTIC_WORKFLOW,
        )
        command = nonlinear_failure_diagnostic_command()
        self.assertIn(
            "scripts.run_nonlinear_candidate_failure_diagnostics",
            command,
        )

    def test_14_future_metadata_fields_are_split(self) -> None:
        source = (
            PROJECT_ROOT / "src/ml/nonlinear_same_target_candidate.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"baseline_walk_forward_method"', source)
        self.assertIn('"candidate_walk_forward_method"', source)
        self.assertIn("one HistGradientBoostingClassifier", source)

    def test_15_spec_forbids_training_and_promotion(self) -> None:
        spec = self.service.diagnostic_spec()
        self.assertFalse(spec["training_allowed"])
        self.assertFalse(spec["parameter_search_allowed"])
        self.assertFalse(spec["promotion_allowed"])

    def test_16_same_inputs_produce_identical_attribution(self) -> None:
        first = self.service.gross_net_attribution(period_frame())
        second = self.service.gross_net_attribution(period_frame())
        pd.testing.assert_frame_equal(first, second)

    def test_17_boundary_stability_marks_month_positions(self) -> None:
        baseline, candidate, by_date, _ = stability_frames()
        result = self.service.boundary_stability(
            baseline,
            candidate,
            by_date,
        )
        starts = result.loc[result["is_month_start"], "prediction_date"].tolist()
        self.assertEqual(starts, ["2026-04-29", "2026-05-06"])
        self.assertEqual(
            result.loc[
                result["prediction_date"].eq("2026-05-06"),
                "boundary_bucket",
            ].iloc[0],
            "month_start_day1",
        )
        self.assertIn("hgb_adjacent_top20_jaccard", result.columns)

    def test_18_score_and_monthly_stability_are_complete(self) -> None:
        baseline, candidate, by_date, by_month = stability_frames()
        boundary = self.service.boundary_stability(
            baseline,
            candidate,
            by_date,
        )
        score = self.service.score_stability(
            baseline,
            candidate,
            boundary,
        )
        self.assertEqual(len(score), 12)
        self.assertTrue(score["top20_top50_score_gap"].notna().all())
        self.assertTrue(
            score.loc[
                score["month"].eq("2026-05"),
                "monthly_score_mean_delta_vs_previous_month",
            ].notna().all()
        )
        monthly = self.service.monthly_stability(
            by_month,
            boundary,
            score,
        )
        self.assertEqual(monthly["month"].tolist(), ["2026-04", "2026-05"])
        self.assertIn("first_5_day_net_excess_delta", monthly.columns)
        self.assertIn("hgb_month_boundary_turnover", monthly.columns)

    def test_19_pending_dates_are_excluded_not_cash_returns(self) -> None:
        baseline, candidate = aligned_oof()
        pending = outcomes()
        pending["outcome_status"] = "pending"
        pending["validated_rule_executable"] = False
        pending["gross_return"] = np.nan
        pending["net_return"] = np.nan
        frame, _ = self.service.build_selection_frame(
            baseline,
            candidate,
            pending,
        )
        result = self.service.selection_group_attribution(
            frame,
            period_frame(),
        )
        full = result.loc[result["period"].eq("full_history")]
        self.assertTrue(full["date_count"].eq(0).all())
        self.assertTrue(full["executable_gross_return"].isna().all())


if __name__ == "__main__":
    unittest.main()
