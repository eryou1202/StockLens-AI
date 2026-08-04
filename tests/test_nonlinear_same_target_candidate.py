from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts.run_nonlinear_same_target_candidate import (
    build_parser as candidate_parser,
)
from scripts.run_research_preflight import build_parser as preflight_parser
from src.ml.nonlinear_same_target_candidate import (
    ALLOWED_STATUSES,
    BASELINE_VARIANT,
    CANDIDATE_VARIANT,
    CHALLENGER_DESIGN_DATA_END,
    DIAGNOSTIC_JULY_END,
    FIXED_MODEL_PARAMETERS,
    FORMAL_OUTPUT,
    NonlinearCandidateConfig,
    NonlinearSameTargetCandidate,
)
from src.ml.regime_interaction_challenger import BaselineBundle
from src.ml.shadow_manifest import file_sha256
from src.ml.training_memory_counterfactual import ACCEPTANCE_THRESHOLDS
from src.ml.walk_forward import mature_training_mask, normalized_trading_dates
from src.research.research_preflight import (
    NONLINEAR_WORKFLOW,
    ResearchPreflight,
    ResearchPreflightConfig,
    nonlinear_same_target_cli_arguments,
    nonlinear_same_target_command,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTECTED_HASHES = {
    "data/ml/evaluation/unified_oof_predictions.csv": (
        "ce6b1c3eb917a7d491c9260efed2d57d72d30f2130cf690dd5ffb7cc67f07575"
    ),
    "data/ml/evaluation/unified_model_evaluation_summary.json": (
        "9146f18af78535bd915589b741ca4d2087f8ede108d112552ca366db0939f71f"
    ),
    "data/ml/evaluation/unified_model_evaluation_metadata.json": (
        "d20ea485834868ba7b759be867ed6fbf4319916e4e8f16321347acfdf7ab0d90"
    ),
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a/"
    "executable_symbol_outcomes.csv": (
        "c22ac862003741e00007a24e8dc1c68b56ef4c8fff9e3f566db93630b01ae99f"
    ),
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a/"
    "executable_evaluation_metadata.json": (
        "3d2d634dd29f64736ff29708798bfacffb617bbc489051fe3bdfe80152f6895f"
    ),
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a/"
    "executable_data_audit.json": (
        "2c488a05ea0ce534242cdaa159d755b911794802cc910f91354d2ae84b11e15e"
    ),
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a/"
    "executable_contract_manifest.json": (
        "9c9e18a1092b27daf6d61577af1032c1ecaa19ac63fa852259cf8893c28f0c06"
    ),
}


def synthetic_training_bundle() -> tuple[pd.DataFrame, BaselineBundle, pd.DataFrame]:
    dates = pd.bdate_range("2026-01-02", periods=42)
    symbols = [f"S{index:02d}" for index in range(6)]
    features = [f"feature_{index:02d}" for index in range(72)]
    rows = []
    for date_index, date in enumerate(dates):
        for symbol_index, symbol in enumerate(symbols):
            row = {
                "as_of_date": date.date().isoformat(),
                "_as_of_date": date,
                "symbol": symbol,
                "future_top30_5d": int(
                    (date_index + symbol_index) % 3 == 0
                ),
            }
            for feature_index, feature in enumerate(features):
                row[feature] = (
                    date_index * 0.01
                    + symbol_index * 0.1
                    + feature_index * 0.001
                )
            rows.append(row)
    frame = pd.DataFrame(rows)
    cutoff = dates[-8]
    calendar = normalized_trading_dates(frame["_as_of_date"])
    mature_mask = mature_training_mask(
        frame["_as_of_date"],
        pd.to_numeric(frame["future_top30_5d"]),
        "future_top30_5d",
        cutoff,
        max_sample_date=cutoff,
        trading_dates=calendar,
    )
    oof_rows = []
    for date in dates[-2:]:
        for rank, symbol in enumerate(symbols, start=1):
            oof_rows.append({
                "prediction_date": date.date().isoformat(),
                "feature_cutoff_date": date.date().isoformat(),
                "symbol": symbol,
                "prediction_timing": "after_close",
                "walk_forward_window_id": "2026-02",
                "model_score": 1.0 - rank / 10.0,
                "rank": rank,
            })
    scope = pd.DataFrame(oof_rows)
    signature = {
        "dataset_hash": "synthetic",
        "dataset_rows": len(frame),
        "dataset_min_date": dates.min().date().isoformat(),
        "dataset_max_date": dates.max().date().isoformat(),
    }
    bundle = BaselineBundle(
        oof=scope.copy(),
        metadata={
            "feature_columns": features,
            "feature_count": 72,
            "target": "future_top30_5d",
            "prediction_timing": "after_close",
            "walk_forward_method": "monthly expanding",
            "walk_forward_schedule": "monthly",
            "walk_forward_windows": [{
                "walk_forward_window_id": "2026-02",
                "status": "trained",
                "label_maturity_cutoff": cutoff.date().isoformat(),
                "training_rows": int(mature_mask.sum()),
            }],
            "dataset_signature": signature,
        },
        summary={},
        feature_columns=features,
        model_parameters={"class_weight": "balanced"},
        contract={
            "dataset_signature": signature,
            "training_memory_date_contract": {
                "baseline_dataset_max_date": dates.max().date().isoformat(),
                "baseline_oof_max_prediction_date": dates.max().date().isoformat(),
            },
        },
        file_hashes={"baseline_oof": "synthetic"},
    )
    return frame, bundle, scope


def acceptance_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2026-07-01", periods=3)
    improvements = [0.02, 0.01, 0.0]
    daily = []
    for date, improvement in zip(dates, improvements):
        for variant, value in (
            (BASELINE_VARIANT, 0.0),
            (CANDIDATE_VARIANT, improvement),
        ):
            daily.append({
                "variant": variant,
                "prediction_date": date.date().isoformat(),
                "horizon": 5,
                "executable_top20_net_excess_vs_outside": value,
            })

    def row(period: str, variant: str, **metrics: float) -> dict:
        return {
            "period": period,
            "variant": variant,
            "horizon": 5,
            "date_count": 10,
            **metrics,
        }

    period = [
        row(
            "diagnostic_july",
            BASELINE_VARIANT,
            executable_top20_net_excess_vs_outside=0.0,
        ),
        row(
            "diagnostic_july",
            CANDIDATE_VARIANT,
            executable_top20_net_excess_vs_outside=0.01,
        ),
        row(
            "diagnostic_july_non_overlapping_5d",
            BASELINE_VARIANT,
            executable_top20_net_excess_vs_outside=0.0,
        ),
        row(
            "diagnostic_july_non_overlapping_5d",
            CANDIDATE_VARIANT,
            executable_top20_net_excess_vs_outside=0.01,
        ),
    ]
    period[-2]["date_count"] = 3
    period[-1]["date_count"] = 3
    for name in ("pre_july_history", "full_history", "2026_Q2"):
        period.extend([
            row(
                name,
                BASELINE_VARIANT,
                executable_top20_net_excess_vs_outside=0.01,
                executable_top20_turnover=0.50,
            ),
            row(
                name,
                CANDIDATE_VARIANT,
                executable_top20_net_excess_vs_outside=0.01,
                executable_top20_turnover=0.50,
            ),
        ])
    period.extend([
        row(
            "weekly_full_week",
            BASELINE_VARIANT,
            weekly_net_return=0.01,
            weekly_net_excess=0.01,
        ),
        row(
            "weekly_full_week",
            CANDIDATE_VARIANT,
            weekly_net_return=0.01,
            weekly_net_excess=0.01,
        ),
        row(
            "non_overlapping_5d",
            BASELINE_VARIANT,
            non_overlapping_drawdown=-0.10,
        ),
        row(
            "non_overlapping_5d",
            CANDIDATE_VARIANT,
            non_overlapping_drawdown=-0.10,
        ),
    ])
    return pd.DataFrame(daily), pd.DataFrame(period)


class NonlinearSameTargetCandidateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = NonlinearSameTargetCandidate()

    def test_01_fixed_model_parameters_are_exact(self) -> None:
        pipeline = self.service.build_candidate_pipeline()
        actual = self.service.validate_candidate_pipeline(pipeline)
        self.assertEqual(
            {name: actual[name] for name in FIXED_MODEL_PARAMETERS},
            FIXED_MODEL_PARAMETERS,
        )

    def test_02_pipeline_reuses_existing_preprocessing_order(self) -> None:
        pipeline = self.service.build_candidate_pipeline()
        self.assertEqual(
            list(pipeline.named_steps),
            ["imputer", "scaler", "model"],
        )
        self.assertEqual(pipeline.named_steps["imputer"].strategy, "median")

    def test_03_spec_keeps_72_features_and_same_target(self) -> None:
        _, baseline, _ = synthetic_training_bundle()
        spec = self.service.candidate_spec(baseline)
        self.assertEqual(spec["feature_count"], 72)
        self.assertEqual(spec["feature_columns"], baseline.feature_columns)
        self.assertEqual(spec["target"], "future_top30_5d")
        self.assertFalse(spec["training_memory_variants_used"])

    def test_04_full_mode_rejects_date_truncation(self) -> None:
        with self.assertRaises(ValueError):
            NonlinearCandidateConfig(
                mode="full",
                start_date="2026-07-01",
            ).validate()

    def test_05_smoke_selects_latest_three_prediction_dates(self) -> None:
        dates = pd.bdate_range("2026-07-20", periods=5)
        oof = pd.DataFrame({
            "prediction_date": [date.date().isoformat() for date in dates],
            "symbol": ["A"] * 5,
            "prediction_timing": ["after_close"] * 5,
        })
        selected = self.service._baseline_scope(oof)
        self.assertEqual(selected["prediction_date"].nunique(), 3)
        self.assertEqual(selected["prediction_date"].min(), "2026-07-22")

    def test_06_candidate_uses_same_monthly_window_and_purge(self) -> None:
        frame, baseline, scope = synthetic_training_bundle()
        fake = SimpleNamespace(
            _prepare_frame=lambda source: (source.copy(), None, None)
        )
        self.service._unified_evaluator = lambda metadata: fake
        candidate, audit = self.service.build_candidate_oof(
            frame,
            baseline,
            baseline_scope=scope,
        )
        expected = baseline.metadata["walk_forward_windows"][0][
            "training_rows"
        ]
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit.iloc[0]["selected_training_row_count"], expected)
        self.assertEqual(
            audit.iloc[0]["mature_training_row_count"],
            expected,
        )
        self.assertTrue(audit.iloc[0]["expanding_equal_weight"])
        self.assertEqual(len(candidate), len(scope))

    def test_07_candidate_oof_keys_align_exactly(self) -> None:
        baseline = pd.DataFrame({
            "prediction_date": ["2026-07-01", "2026-07-01"],
            "symbol": ["A", "B"],
            "prediction_timing": ["after_close", "after_close"],
        })
        candidate = baseline.copy()
        report = self.service.validate_two_way_alignment(baseline, candidate)
        self.assertTrue(report["strictly_aligned"])
        self.assertEqual(report["candidate_duplicate_key_count"], 0)

    def test_08_alignment_rejects_missing_candidate_key(self) -> None:
        baseline = pd.DataFrame({
            "prediction_date": ["2026-07-01", "2026-07-01"],
            "symbol": ["A", "B"],
            "prediction_timing": ["after_close", "after_close"],
        })
        with self.assertRaises(ValueError):
            self.service.validate_two_way_alignment(
                baseline,
                baseline.iloc[:1].copy(),
            )

    def test_09_candidate_scores_are_deterministic(self) -> None:
        frame, baseline, scope = synthetic_training_bundle()
        fake = SimpleNamespace(
            _prepare_frame=lambda source: (source.copy(), None, None)
        )
        self.service._unified_evaluator = lambda metadata: fake
        first, _ = self.service.build_candidate_oof(
            frame,
            baseline,
            baseline_scope=scope,
        )
        second, _ = self.service.build_candidate_oof(
            frame,
            baseline,
            baseline_scope=scope,
        )
        pd.testing.assert_series_equal(
            first["model_score"],
            second["model_score"],
        )

    def test_10_acceptance_reuses_training_memory_thresholds(self) -> None:
        spec = self.service.candidate_acceptance_spec()
        self.assertEqual(spec["thresholds"], ACCEPTANCE_THRESHOLDS)
        self.assertEqual(tuple(spec["allowed_statuses"]), ALLOWED_STATUSES)

    def test_11_eligible_status_is_candidate_specific(self) -> None:
        by_date, by_period = acceptance_frames()
        result = self.service.evaluate_acceptance(
            CANDIDATE_VARIANT,
            by_date,
            by_period,
            outcome_contract_parity="passed",
        )
        normalized, status = NonlinearSameTargetCandidate(
            NonlinearCandidateConfig(mode="full")
        ).finalize_candidate_acceptance(result)
        self.assertEqual(status, "completed")
        self.assertEqual(
            normalized["status"],
            "eligible_for_future_dual_shadow",
        )

    def test_12_smoke_can_never_produce_eligible_status(self) -> None:
        result = {
            "status": "eligible_for_dual_shadow_research",
            "status_meaning": "eligible_for_future_dual_shadow",
        }
        normalized, status = self.service.finalize_candidate_acceptance(result)
        self.assertEqual(status, "smoke_completed")
        self.assertEqual(normalized["status"], "inconclusive")

    def test_13_empty_mature_period_is_inconclusive_not_zero(self) -> None:
        rows = []
        for variant in (BASELINE_VARIANT, CANDIDATE_VARIANT):
            for horizon in (1, 3, 5, 10):
                rows.append({
                    "variant": variant,
                    "prediction_date": "2026-07-31",
                    "horizon": horizon,
                    "close_top20_return": 0.01,
                    "executable_top20_net_excess_vs_outside": np.nan,
                })
        by_date = pd.DataFrame(rows)
        by_week = pd.DataFrame(columns=[
            "variant",
            "week_type",
            "week_end_date",
            "executable_top20_net_return",
            "executable_top20_net_excess_vs_outside",
            "executable_turnover",
            "executable_transaction_cost",
        ])
        outcomes = {
            variant: pd.DataFrame(columns=[
                "prediction_date",
                "outcome_status",
                "validated_rule_executable",
            ])
            for variant in (BASELINE_VARIANT, CANDIDATE_VARIANT)
        }
        result = self.service.evaluate_candidate_by_period(
            by_date,
            by_week,
            outcomes,
        )
        selected = result.loc[
            result["period"].eq("non_overlapping_5d")
            & result["variant"].eq(CANDIDATE_VARIANT)
        ].iloc[0]
        self.assertEqual(selected["date_count"], 0)
        self.assertEqual(
            selected["evaluation_status"],
            "insufficient_mature_outcomes",
        )
        self.assertTrue(
            pd.isna(selected["executable_top20_net_excess_vs_outside"])
        )

    def test_14_design_boundary_stays_frozen(self) -> None:
        self.assertEqual(CHALLENGER_DESIGN_DATA_END, "2026-07-24")
        self.assertEqual(DIAGNOSTIC_JULY_END, "2026-07-24")

    def test_15_specs_freeze_deterministically_and_reject_conflict(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            root = Path(temp)
            paths = {
                key: root / name
                for key, name in self.service.OUTPUT_NAMES.items()
            }
            spec = {
                "feature_columns_hash": "abc",
                "baseline_dataset_max_date": "2026-07-31",
                "baseline_oof_max_prediction_date": "2026-07-31",
            }
            acceptance = self.service.candidate_acceptance_spec()
            self.service._freeze_candidate_specs(
                paths,
                spec,
                acceptance,
                "hash",
            )
            before = {
                name: file_sha256(paths[name])
                for name in ("candidate_spec", "acceptance_spec", "config_hash")
            }
            self.service._freeze_candidate_specs(
                paths,
                spec,
                acceptance,
                "hash",
            )
            after = {
                name: file_sha256(paths[name])
                for name in before
            }
            self.assertEqual(before, after)
            with self.assertRaises(ValueError):
                self.service._freeze_candidate_specs(
                    paths,
                    {**spec, "feature_columns_hash": "changed"},
                    acceptance,
                    "hash",
                )

    def test_16_full_output_is_fixed_and_smoke_is_isolated(self) -> None:
        full = NonlinearSameTargetCandidate(
            NonlinearCandidateConfig(mode="full")
        )
        full._validate_candidate_output_path(PROJECT_ROOT / FORMAL_OUTPUT)
        with self.assertRaises(ValueError):
            full._validate_candidate_output_path(
                PROJECT_ROOT / "data/ml/challengers/other"
            )
        self.service._validate_candidate_output_path(
            PROJECT_ROOT / "data/ml/challengers/nonlinear_smoke_test"
        )

    def test_17_candidate_parser_has_no_parity_bypass(self) -> None:
        parser = candidate_parser()
        options = parser._option_string_actions
        self.assertIn("--executable-contract-manifest", options)
        self.assertNotIn("--force-ignore-parity", options)
        self.assertNotIn("--skip-parity", options)

    def test_18_preflight_and_cli_commands_use_real_arguments(self) -> None:
        preflight = preflight_parser().parse_args([
            "--workflow",
            NONLINEAR_WORKFLOW,
        ])
        self.assertEqual(preflight.workflow, NONLINEAR_WORKFLOW)
        smoke = nonlinear_same_target_cli_arguments("smoke")
        args = candidate_parser().parse_args(smoke)
        self.assertEqual(args.mode, "smoke")
        self.assertEqual(args.smoke_date_count, 3)
        self.assertTrue(args.overwrite)
        full = nonlinear_same_target_cli_arguments("full")
        full_args = candidate_parser().parse_args(full)
        self.assertEqual(full_args.mode, "full")
        self.assertIsNone(full_args.start_date)
        self.assertIsNone(full_args.end_date)
        self.assertFalse(full_args.overwrite)

    def test_19_nonlinear_preflight_requires_model_and_72_features(self) -> None:
        service = ResearchPreflight(ResearchPreflightConfig(
            workflow=NONLINEAR_WORKFLOW
        ))
        ready = service.check_workflow_contract(
            {"hist_gradient_boosting_available": True},
            {
                "feature_count": 72,
                "target": "future_top30_5d",
                "prediction_timing": "after_close",
            },
        )
        self.assertTrue(ready["workflow_contract_ready"])
        blocked = service.check_workflow_contract(
            {"hist_gradient_boosting_available": True},
            {
                "feature_count": 71,
                "target": "future_top30_5d",
                "prediction_timing": "after_close",
            },
        )
        self.assertFalse(blocked["workflow_contract_ready"])

    def test_20_preflight_next_command_is_nonlinear_smoke(self) -> None:
        service = ResearchPreflight(ResearchPreflightConfig(
            workflow=NONLINEAR_WORKFLOW
        ))
        self.assertEqual(
            service._next_command(),
            nonlinear_same_target_command("smoke"),
        )

    def test_21_protected_baseline_and_executable_hashes_are_unchanged(self) -> None:
        for relative, expected in PROTECTED_HASHES.items():
            path = PROJECT_ROOT / relative
            self.assertTrue(path.is_file(), relative)
            self.assertEqual(file_sha256(path), expected, relative)

    def test_22_existing_formal_candidate_remains_rejected_and_read_only(self) -> None:
        output = PROJECT_ROOT / FORMAL_OUTPUT
        self.assertTrue(output.is_dir())
        summary = json.loads(
            (output / "nonlinear_same_target_summary.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(summary["evaluation_mode"], "full")
        self.assertEqual(summary["candidate_status"], "rejected")


if __name__ == "__main__":
    unittest.main()
