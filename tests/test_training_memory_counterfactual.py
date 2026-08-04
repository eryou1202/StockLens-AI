from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.ml.regime_interaction_challenger import (
    BaselineBundle,
    BaselineContractError,
    RegimeInteractionConfig,
)
from src.ml.shadow_manifest import file_sha256
from src.ml.training_memory_counterfactual import (
    BASELINE_DATE_CONTRACT_VERSION,
    CHALLENGER_DESIGN_DATA_END,
    DIAGNOSTIC_JULY_END,
    EXPONENTIAL_HALF_LIFE,
    EXECUTABLE_DAILY_COLUMNS,
    ROLLING_TRADING_DAYS,
    TRAINED_VARIANTS,
    VARIANTS,
    ExecutableDailyContractError,
    TrainingMemoryConfig,
    TrainingMemoryCounterfactual,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_HASHES = {
    "data/ml/evaluation/unified_oof_predictions.csv": (
        "ce6b1c3eb917a7d491c9260efed2d57d72d30f2130cf690dd5ffb7cc67f07575"
    ),
    "data/ml/evaluation/unified_model_evaluation_summary.json": (
        "9146f18af78535bd915589b741ca4d2087f8ede108d112552ca366db0939f71f"
    ),
    "data/ml/evaluation/unified_model_evaluation_metadata.json": (
        "d20ea485834868ba7b759be867ed6fbf4319916e4e8f16321347acfdf7ab0d90"
    ),
}
FROZEN_EXECUTABLE_HASHES = {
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


def mature_frame(date_count: int) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    calendar = pd.bdate_range("2025-01-02", periods=date_count)
    frame = pd.DataFrame({
        "_as_of_date": calendar,
        "future_top30_5d": np.arange(date_count) % 2,
        "feature": np.arange(date_count, dtype=float),
    })
    return frame, calendar


def aligned_oof() -> pd.DataFrame:
    return pd.DataFrame({
        "prediction_date": [
            "2026-06-29",
            "2026-06-29",
            "2026-06-30",
            "2026-06-30",
        ],
        "symbol": ["A", "B", "A", "B"],
        "prediction_timing": ["after_close"] * 4,
        "model_score": [0.8, 0.2, 0.7, 0.3],
        "rank": [1, 2, 1, 2],
    })


def baseline_date_bundle(
    *,
    dataset_max: str = "2026-07-31",
    metadata_max: str | None = None,
    oof_max: str | None = None,
    dataset_hash: str = "dataset-hash",
    metadata_hash: str | None = None,
) -> tuple[pd.DataFrame, BaselineBundle]:
    metadata_max = metadata_max or dataset_max
    oof_max = oof_max or dataset_max
    metadata_hash = metadata_hash or dataset_hash
    signature = {
        "dataset_hash": dataset_hash,
        "dataset_rows": 2,
        "dataset_min_date": "2026-07-30",
        "dataset_max_date": dataset_max,
    }
    metadata_signature = {
        **signature,
        "dataset_hash": metadata_hash,
        "dataset_max_date": metadata_max,
    }
    frame = pd.DataFrame({
        "as_of_date": ["2026-07-30", dataset_max],
        "symbol": ["000001.SZ", "000001.SZ"],
    })
    bundle = BaselineBundle(
        oof=pd.DataFrame({
            "prediction_date": ["2026-07-30", oof_max],
            "symbol": ["000001.SZ", "000001.SZ"],
            "prediction_timing": ["after_close", "after_close"],
        }),
        metadata={
            "dataset_hash": metadata_hash,
            "dataset_signature": metadata_signature,
            "walk_forward_method": "monthly expanding",
        },
        summary={},
        feature_columns=["feature"],
        model_parameters={"solver": "lbfgs"},
        contract={"dataset_signature": signature},
        file_hashes={},
    )
    return frame, bundle


def acceptance_inputs(
    *,
    july_improvements: tuple[float, ...] = (0.015, 0.015, 0.0),
    pre_july_delta: float = 0.0,
    full_delta: float = 0.0,
    q2_delta: float = 0.0,
    weekly_return_delta: float = 0.0,
    weekly_excess_delta: float = 0.0,
    turnover_delta: float = 0.0,
    drawdown_delta: float = 0.0,
    july_non_overlap_delta: float = 0.01,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    variant = "rolling_126_equal_weight"
    dates = pd.bdate_range(
        "2026-07-01", periods=len(july_improvements)
    )
    daily_rows = []
    for date, improvement in zip(dates, july_improvements):
        text = date.date().isoformat()
        daily_rows.extend([
            {
                "variant": "baseline_expanding_equal_weight",
                "prediction_date": text,
                "horizon": 5,
                "executable_top20_net_excess_vs_outside": 0.0,
            },
            {
                "variant": variant,
                "prediction_date": text,
                "horizon": 5,
                "executable_top20_net_excess_vs_outside": improvement,
            },
        ])
    period_rows = []

    def pair(
        period: str,
        column: str,
        baseline: float,
        challenger: float,
        *,
        date_count: int = 10,
    ) -> None:
        period_rows.extend([
            {
                "period": period,
                "variant": "baseline_expanding_equal_weight",
                "horizon": 5,
                "date_count": date_count,
                column: baseline,
            },
            {
                "period": period,
                "variant": variant,
                "horizon": 5,
                "date_count": date_count,
                column: challenger,
            },
        ])

    pair(
        "diagnostic_july",
        "executable_top20_net_excess_vs_outside",
        0.0,
        float(np.mean(july_improvements)),
    )
    pair(
        "diagnostic_july_non_overlapping_5d",
        "executable_top20_net_excess_vs_outside",
        0.0,
        july_non_overlap_delta,
        date_count=3,
    )
    pair(
        "pre_july_history",
        "executable_top20_net_excess_vs_outside",
        0.01,
        0.01 + pre_july_delta,
    )
    pair(
        "full_history",
        "executable_top20_net_excess_vs_outside",
        0.01,
        0.01 + full_delta,
    )
    pair(
        "2026_Q2",
        "executable_top20_net_excess_vs_outside",
        0.01,
        0.01 + q2_delta,
    )
    pair(
        "weekly_full_week",
        "weekly_net_return",
        0.01,
        0.01 + weekly_return_delta,
    )
    for row in period_rows[-2:]:
        row["weekly_net_excess"] = (
            0.01
            if row["variant"] == "baseline_expanding_equal_weight"
            else 0.01 + weekly_excess_delta
        )
    pair(
        "full_history",
        "executable_top20_turnover",
        0.5,
        0.5 + turnover_delta,
    )
    pair(
        "non_overlapping_5d",
        "non_overlapping_drawdown",
        -0.10,
        -0.10 + drawdown_delta,
        date_count=20,
    )
    combined = pd.DataFrame(period_rows)
    combined = combined.groupby(
        ["period", "variant", "horizon"],
        as_index=False,
        sort=False,
    ).first()
    return pd.DataFrame(daily_rows), combined


class TrainingMemoryCounterfactualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.service = TrainingMemoryCounterfactual()

    def test_01_rolling_uses_126_trading_dates_not_calendar_days(self) -> None:
        mature, calendar = mature_frame(130)
        selected, audit = self.service.select_rolling_training_rows(
            mature,
            calendar,
            calendar[-1],
        )
        self.assertEqual(audit["selected_training_date_count"], 126)
        self.assertEqual(
            selected["_as_of_date"].min(),
            calendar[4],
        )
        self.assertGreater(
            (calendar[-1] - calendar[4]).days,
            ROLLING_TRADING_DAYS,
        )

    def test_02_rolling_is_applied_after_maturity_purge(self) -> None:
        work, calendar = mature_frame(140)
        mature_mask = pd.Series(False, index=work.index)
        mature_mask.iloc[:130] = True
        purged = self.service._purged_row_count(
            work,
            work["future_top30_5d"],
            calendar[-1],
            mature_mask,
        )
        selected, _ = self.service.select_rolling_training_rows(
            work.loc[mature_mask],
            calendar,
            calendar[-1],
        )
        self.assertEqual(purged, 10)
        self.assertLessEqual(
            selected["_as_of_date"].max(),
            calendar[129],
        )

    def test_03_short_history_uses_all_mature_dates(self) -> None:
        mature, calendar = mature_frame(50)
        selected, audit = self.service.select_rolling_training_rows(
            mature,
            calendar,
            calendar[-1],
        )
        self.assertEqual(len(selected), 50)
        self.assertEqual(audit["selected_training_date_count"], 50)

    def test_04_exp63_latest_raw_weight_is_one(self) -> None:
        _, calendar = mature_frame(80)
        dates = pd.Series(calendar)
        result = self.service.exponential_time_weights(dates, calendar)
        self.assertAlmostEqual(float(result["raw_weight"].iloc[-1]), 1.0)

    def test_05_exp63_weight_is_half_after_63_trading_days(self) -> None:
        _, calendar = mature_frame(64)
        dates = pd.Series([calendar[0], calendar[-1]])
        result = self.service.exponential_time_weights(
            dates,
            calendar,
            half_life=EXPONENTIAL_HALF_LIFE,
        )
        self.assertAlmostEqual(float(result["raw_weight"].iloc[0]), 0.5)

    def test_06_same_date_stocks_receive_same_weight(self) -> None:
        _, calendar = mature_frame(5)
        dates = pd.Series([calendar[0], calendar[0], calendar[-1]])
        result = self.service.exponential_time_weights(dates, calendar)
        self.assertEqual(
            result["sample_weight"].iloc[0],
            result["sample_weight"].iloc[1],
        )

    def test_07_future_training_date_is_rejected(self) -> None:
        _, calendar = mature_frame(5)
        with self.assertRaises(ValueError):
            self.service.exponential_time_weights(
                pd.Series(calendar),
                calendar,
                maximum_allowed_date=calendar[-2],
            )

    def test_08_normalized_sample_weight_mean_is_one(self) -> None:
        _, calendar = mature_frame(100)
        result = self.service.exponential_time_weights(
            pd.Series(calendar),
            calendar,
        )
        self.assertAlmostEqual(
            float(result["sample_weight"].mean()),
            1.0,
        )

    def test_09_effective_sample_size_is_correct(self) -> None:
        _, calendar = mature_frame(10)
        result = self.service.exponential_time_weights(
            pd.Series(calendar),
            calendar,
        )
        weights = result["sample_weight"].to_numpy(dtype=float)
        expected = weights.sum() ** 2 / np.square(weights).sum()
        self.assertAlmostEqual(
            result["statistics"]["effective_sample_size"],
            expected,
        )

    def test_10_three_oof_key_sets_align(self) -> None:
        baseline = aligned_oof()
        report = self.service.validate_three_way_alignment(
            baseline,
            baseline.copy(),
            baseline.copy(),
        )
        self.assertTrue(report["strictly_aligned"])
        self.assertEqual(
            report["baseline_key_hash"],
            report["rolling_126_key_hash"],
        )

    def test_11_duplicate_oof_key_is_rejected(self) -> None:
        baseline = aligned_oof()
        duplicate = pd.concat(
            [baseline, baseline.iloc[[0]]],
            ignore_index=True,
        )
        with self.assertRaises(ValueError):
            self.service.validate_three_way_alignment(
                baseline,
                duplicate,
                baseline.copy(),
            )

    def test_12_baseline_oof_files_remain_unchanged(self) -> None:
        actual = {
            relative: file_sha256(PROJECT_ROOT / relative)
            for relative in BASELINE_HASHES
        }
        self.assertEqual(actual, BASELINE_HASHES)

    def test_13_validated_execution_is_the_selected_tier(self) -> None:
        raw = pd.DataFrame({
            "prediction_date": ["2026-07-01"],
            "horizon": [5],
            "completed_count": [60],
            "pending_count": [0],
            "validated_rule_execution_rate": [0.8],
            "validated_rule_top20_net_return": [0.02],
            "permissive_top20_net_return": [0.20],
        })
        selected = self.service._select_executable_daily(raw)
        self.assertAlmostEqual(
            selected["executable_top20_net_return"].iloc[0],
            0.02,
        )

    def test_14_permissive_is_forbidden_in_acceptance(self) -> None:
        spec = self.service.acceptance_spec()
        self.assertFalse(spec["permissive_allowed"])
        self.assertEqual(
            spec["decision_tradability_tier"],
            "validated_rule",
        )

    def test_15_july_non_overlapping_rule_uses_july_scope(self) -> None:
        daily, periods = acceptance_inputs()
        result = self.service.evaluate_acceptance(
            "rolling_126_equal_weight",
            daily,
            periods,
            outcome_contract_parity="passed",
        )
        rules = {item["name"]: item for item in result["rules"]}
        self.assertTrue(
            rules[
                "diagnostic_july_non_overlapping_5d_improvement"
            ]["passed"]
        )

    def test_16_pre_july_and_full_history_safety_lines_apply(self) -> None:
        daily, periods = acceptance_inputs(
            pre_july_delta=-0.004,
            full_delta=-0.004,
        )
        result = self.service.evaluate_acceptance(
            "rolling_126_equal_weight",
            daily,
            periods,
            outcome_contract_parity="passed",
        )
        rules = {item["name"]: item for item in result["rules"]}
        self.assertFalse(rules["pre_july_history_safety"]["passed"])
        self.assertFalse(rules["full_history_safety"]["passed"])

    def test_17_weekly_turnover_and_drawdown_safety_apply(self) -> None:
        daily, periods = acceptance_inputs(
            weekly_return_delta=-0.003,
            weekly_excess_delta=-0.003,
            turnover_delta=0.16,
            drawdown_delta=-0.04,
        )
        result = self.service.evaluate_acceptance(
            "rolling_126_equal_weight",
            daily,
            periods,
            outcome_contract_parity="passed",
        )
        rules = {item["name"]: item for item in result["rules"]}
        self.assertFalse(rules["weekly_net_return_safety"]["passed"])
        self.assertFalse(rules["weekly_net_excess_safety"]["passed"])
        self.assertFalse(rules["turnover_safety"]["passed"])
        self.assertFalse(
            rules["non_overlapping_drawdown_safety"]["passed"]
        )

    def test_18_single_date_improvement_cannot_advance(self) -> None:
        daily, periods = acceptance_inputs(
            july_improvements=(0.04, 0.0, 0.0),
        )
        result = self.service.evaluate_acceptance(
            "rolling_126_equal_weight",
            daily,
            periods,
            outcome_contract_parity="passed",
        )
        self.assertNotEqual(
            result["status"],
            "eligible_for_dual_shadow_research",
        )

    def test_19_all_fixed_acceptance_rules_can_pass(self) -> None:
        daily, periods = acceptance_inputs()
        result = self.service.evaluate_acceptance(
            "rolling_126_equal_weight",
            daily,
            periods,
            outcome_contract_parity="passed",
        )
        self.assertEqual(
            result["status"],
            "eligible_for_dual_shadow_research",
        )

    def test_20_configuration_freeze_hash_is_stable(self) -> None:
        payload = {
            "rolling": ROLLING_TRADING_DAYS,
            "half_life": EXPONENTIAL_HALF_LIFE,
            "variants": list(TRAINED_VARIANTS),
        }
        self.assertEqual(
            self.service._hash_payload(payload),
            self.service._hash_payload(dict(reversed(list(payload.items())))),
        )
        root = PROJECT_ROOT / "data" / "ml" / "challengers"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            paths = {
                "training_spec": Path(temp) / "training_memory_spec.json",
                "acceptance_spec": Path(temp) / "acceptance_spec.json",
                "config_hash": Path(temp) / "counterfactual_config_hash.json",
            }
            self.service._freeze_specs(
                paths,
                {"value": 1},
                {"value": 2},
                "stable",
            )
            self.service._freeze_specs(
                paths,
                {"value": 1},
                {"value": 2},
                "stable",
            )

    def test_21_only_three_frozen_versions_exist(self) -> None:
        bundle = BaselineBundle(
            oof=pd.DataFrame(),
            metadata={"walk_forward_method": "monthly"},
            summary={},
            feature_columns=["feature"],
            model_parameters={"solver": "lbfgs", "C": 1.0},
            contract={},
            file_hashes={},
        )
        spec = self.service.training_memory_spec(bundle)
        self.assertEqual(spec["variant_count"], 3)
        self.assertFalse(spec["additional_variants_allowed"])

    def test_22_monthly_window_and_purge_contract_are_reused(self) -> None:
        bundle = BaselineBundle(
            oof=pd.DataFrame(),
            metadata={"walk_forward_method": "monthly expanding"},
            summary={},
            feature_columns=["feature"],
            model_parameters={"solver": "lbfgs", "C": 1.0},
            contract={},
            file_hashes={},
        )
        spec = self.service.training_memory_spec(bundle)
        self.assertEqual(spec["walk_forward"], "monthly expanding")
        self.assertIn("trading-calendar", spec["purge_method"])

    def test_23_model_registry_and_formal_recommendation_are_disabled(self) -> None:
        spec = self.service.acceptance_spec()
        self.assertFalse(spec["model_registry_write_allowed"])
        self.assertFalse(spec["champion_replacement_allowed"])

    def test_24_identical_weight_inputs_are_deterministic(self) -> None:
        _, calendar = mature_frame(80)
        dates = pd.Series(calendar)
        first = self.service.exponential_time_weights(dates, calendar)
        second = self.service.exponential_time_weights(dates, calendar)
        pd.testing.assert_series_equal(
            first["sample_weight"],
            second["sample_weight"],
        )
        self.assertEqual(first["statistics"], second["statistics"])

    def test_25_synthetic_two_variant_oof_smoke(self) -> None:
        symbols = [f"S{index:03d}" for index in range(70)]
        calendar = pd.bdate_range("2026-01-02", periods=16)
        rows = []
        for date_index, trade_date in enumerate(calendar):
            for symbol_index, symbol in enumerate(symbols):
                rows.append({
                    "as_of_date": trade_date.date().isoformat(),
                    "symbol": symbol,
                    "feature": float(symbol_index + date_index),
                    "future_top30_5d": int(symbol_index % 3 == 0),
                    "future_return_1d": symbol_index / 1000.0,
                    "future_return_3d": symbol_index / 900.0,
                    "future_return_5d": symbol_index / 800.0,
                    "future_return_10d": symbol_index / 700.0,
                })
        frame = pd.DataFrame(rows)
        cutoff = calendar[14]
        from src.ml.walk_forward import mature_training_mask

        dates = pd.to_datetime(frame["as_of_date"]).dt.normalize()
        mature_mask = mature_training_mask(
            dates,
            frame["future_top30_5d"],
            "future_top30_5d",
            cutoff,
            max_sample_date=cutoff,
            trading_dates=calendar,
        )
        oof = pd.DataFrame({
            "prediction_date": [calendar[15].date().isoformat()] * 70,
            "feature_cutoff_date": [
                calendar[15].date().isoformat()
            ] * 70,
            "symbol": symbols,
            "prediction_timing": ["after_close"] * 70,
            "model_score": np.linspace(1.0, 0.0, 70),
            "rank": np.arange(1, 71),
            "walk_forward_window_id": ["wf_synthetic"] * 70,
        })
        metadata = {
            "top_k": [10, 20, 50],
            "minimum_symbols_per_date": 60,
            "random_seed": 42,
            "oof_config": {
                "initial_train_end": "2025-12-31",
                "min_train_samples": 1,
            },
            "transaction_cost_config": {
                "transaction_cost_bps": 10.0,
                "slippage_bps": 10.0,
            },
            "walk_forward_windows": [{
                "walk_forward_window_id": "wf_synthetic",
                "status": "trained",
                "label_maturity_cutoff": cutoff.date().isoformat(),
                "training_rows": int(mature_mask.sum()),
            }],
        }
        bundle = BaselineBundle(
            oof=oof,
            metadata=metadata,
            summary={},
            feature_columns=["feature"],
            model_parameters={"fake": True},
            contract={},
            file_hashes={},
        )

        class FakePipeline:
            def __init__(self) -> None:
                self.named_steps = {
                    "model": SimpleNamespace(
                        coef_=np.asarray([[1.0]], dtype=float)
                    )
                }

            def fit(self, features, target, **kwargs):
                weights = kwargs.get(
                    "model__sample_weight",
                    np.ones(len(features)),
                )
                value = np.average(
                    features.iloc[:, 0].to_numpy(dtype=float),
                    weights=weights,
                )
                self.named_steps["model"].coef_ = np.asarray(
                    [[value]],
                    dtype=float,
                )
                return self

            def predict_proba(self, features):
                values = features.iloc[:, 0].to_numpy(dtype=float)
                scores = 1.0 / (1.0 + np.exp(-values / 100.0))
                return np.column_stack([1.0 - scores, scores])

        with patch(
            "src.ml.training_memory_counterfactual.pipeline_model_parameters",
            return_value={"fake": True},
        ):
            original = self.service.preprocessor.build_pipeline
            self.service.preprocessor.build_pipeline = (
                lambda model_type: FakePipeline()
            )
            try:
                variants, audit = self.service.build_variant_oof(
                    frame,
                    bundle,
                    baseline_scope=oof,
                )
            finally:
                self.service.preprocessor.build_pipeline = original
        self.assertEqual(set(variants), set(TRAINED_VARIANTS))
        self.assertEqual(len(audit), 2)
        report = self.service.validate_three_way_alignment(
            oof,
            variants["rolling_126_equal_weight"],
            variants["expanding_exponential_half_life_63"],
        )
        self.assertTrue(report["strictly_aligned"])

    def test_26_dynamic_date_contract_accepts_july_31(self) -> None:
        _, bundle = baseline_date_bundle()
        contract = self.service.validate_baseline_date_contract(bundle)
        self.assertEqual(contract["status"], "matched")
        self.assertEqual(contract["baseline_dataset_max_date"], "2026-07-31")
        self.assertEqual(
            contract["baseline_metadata_dataset_max_date"],
            "2026-07-31",
        )
        self.assertEqual(
            contract["baseline_oof_max_prediction_date"],
            "2026-07-31",
        )

    def test_27_load_baseline_disables_archived_date_gate(self) -> None:
        frame, bundle = baseline_date_bundle()
        with patch(
            "src.ml.training_memory_counterfactual."
            "RegimeInteractionChallenger"
        ) as factory:
            factory.return_value.validate_baseline_contract.return_value = (
                frame,
                bundle,
            )
            _, loaded = self.service._load_baseline(
                "dataset.csv",
                "oof.csv",
                "metadata.json",
                "summary.json",
            )
        config = factory.call_args.args[0]
        self.assertIsNone(config.required_dataset_max_date)
        self.assertEqual(
            loaded.contract["training_memory_date_contract"][
                "baseline_dataset_max_date"
            ],
            "2026-07-31",
        )

    def test_28_regime_interaction_default_remains_archived(self) -> None:
        self.assertEqual(
            RegimeInteractionConfig().required_dataset_max_date,
            "2026-07-24",
        )

    def test_29_dataset_and_metadata_max_date_mismatch_fails(self) -> None:
        _, bundle = baseline_date_bundle(metadata_max="2026-07-30")
        with self.assertRaises(BaselineContractError):
            self.service.validate_baseline_date_contract(bundle)

    def test_30_dataset_and_oof_max_date_mismatch_fails(self) -> None:
        _, bundle = baseline_date_bundle(oof_max="2026-07-30")
        with self.assertRaises(BaselineContractError):
            self.service.validate_baseline_date_contract(bundle)

    def test_31_dataset_hash_mismatch_fails(self) -> None:
        _, bundle = baseline_date_bundle(metadata_hash="wrong-hash")
        with self.assertRaises(BaselineContractError):
            self.service.validate_baseline_date_contract(bundle)

    def test_32_design_and_diagnostic_boundaries_remain_frozen(self) -> None:
        _, bundle = baseline_date_bundle()
        date_contract = self.service.validate_baseline_date_contract(bundle)
        bundle.contract["training_memory_date_contract"] = date_contract
        spec = self.service.training_memory_spec(bundle)
        self.assertEqual(CHALLENGER_DESIGN_DATA_END, "2026-07-24")
        self.assertEqual(DIAGNOSTIC_JULY_END, "2026-07-24")
        self.assertEqual(
            spec["challenger_design_data_end"], "2026-07-24"
        )
        self.assertEqual(spec["diagnostic_july_end"], "2026-07-24")
        self.assertEqual(
            spec["baseline_date_contract_version"],
            BASELINE_DATE_CONTRACT_VERSION,
        )

    def test_33_full_mode_uses_complete_baseline_oof(self) -> None:
        service = TrainingMemoryCounterfactual(
            TrainingMemoryConfig(mode="full")
        )
        oof = pd.DataFrame({
            "prediction_date": pd.bdate_range(
                "2026-07-27", periods=5
            ).strftime("%Y-%m-%d"),
            "symbol": ["000001.SZ"] * 5,
        })
        scoped = service._baseline_scope(oof)
        pd.testing.assert_frame_equal(scoped, oof)

    def test_34_smoke_mode_limits_prediction_dates(self) -> None:
        service = TrainingMemoryCounterfactual(
            TrainingMemoryConfig(mode="smoke", smoke_date_count=3)
        )
        dates = pd.bdate_range("2026-07-20", periods=6)
        oof = pd.DataFrame({
            "prediction_date": [
                value.strftime("%Y-%m-%d")
                for value in dates
                for _ in range(2)
            ],
            "symbol": ["000001.SZ", "000002.SZ"] * len(dates),
        })
        scoped = service._baseline_scope(oof)
        self.assertEqual(scoped["prediction_date"].nunique(), 3)
        self.assertEqual(
            scoped["prediction_date"].max(),
            dates[-1].strftime("%Y-%m-%d"),
        )

    def test_35_date_contract_is_part_of_stable_config_hash(self) -> None:
        _, bundle = baseline_date_bundle()
        date_contract = self.service.validate_baseline_date_contract(bundle)
        bundle.contract["training_memory_date_contract"] = date_contract
        first = self.service.training_memory_spec(bundle)
        second = self.service.training_memory_spec(bundle)
        self.assertEqual(
            self.service._hash_payload(first),
            self.service._hash_payload(second),
        )
        self.assertEqual(
            first["baseline_oof_max_prediction_date"], "2026-07-31"
        )

    def test_36_empty_executable_daily_has_stable_schema(self) -> None:
        result = self.service._select_executable_daily(pd.DataFrame())
        self.assertTrue(result.empty)
        self.assertEqual(tuple(result.columns), EXECUTABLE_DAILY_COLUMNS)
        for top_k in (10, 20, 50):
            for metric in (
                "gross_return",
                "net_return",
                "gross_excess_vs_outside",
                "net_excess_vs_outside",
                "turnover",
                "transaction_cost",
                "cash_weight",
            ):
                self.assertIn(
                    f"executable_top{top_k}_{metric}", result.columns
                )

    def test_37_none_executable_daily_has_stable_schema(self) -> None:
        result = self.service._select_executable_daily(None)
        self.assertEqual(tuple(result.columns), EXECUTABLE_DAILY_COLUMNS)

    def test_38_nonempty_executable_daily_missing_keys_fails(self) -> None:
        with self.assertRaisesRegex(
            ExecutableDailyContractError,
            "missing required columns: horizon",
        ):
            self.service._select_executable_daily(pd.DataFrame({
                "prediction_date": ["2026-07-31"],
                "completed_count": [1],
            }))

    def test_39_empty_evaluator_result_keeps_daily_schema(self) -> None:
        symbols = ["A", "B"]
        rows = []
        for symbol_index, symbol in enumerate(symbols):
            row = {
                "prediction_date": "2026-07-31",
                "symbol": symbol,
                "model_score": float(2 - symbol_index),
                "rank": symbol_index + 1,
            }
            for horizon in (1, 3, 5, 10):
                row[f"future_return_{horizon}d"] = 0.01 * (symbol_index + 1)
            rows.append(row)
        oof = pd.DataFrame(rows)
        oof_by_variant = {variant: oof.copy() for variant in VARIANTS}
        outcomes_by_variant = {
            variant: pd.DataFrame() for variant in VARIANTS
        }
        with patch.object(
            self.service.executable_evaluator,
            "evaluate_by_date",
            return_value=pd.DataFrame(),
        ):
            result = self.service.evaluate_by_date(
                oof_by_variant, outcomes_by_variant
            )
        self.assertEqual(len(result), len(VARIANTS) * 4)
        self.assertTrue(
            result["executable_top20_net_return"].isna().all()
        )

    def test_40_pending_smoke_periods_have_zero_mature_dates(self) -> None:
        by_date, by_week, outcomes = self._pending_smoke_inputs()
        with patch.object(
            self.service.executable_evaluator,
            "evaluate_by_date",
        ) as evaluate:
            result = self.service.evaluate_by_period(
                by_date, by_week, outcomes
            )
        evaluate.assert_not_called()
        selected = result.loc[result["period"].isin((
            "non_overlapping_5d",
            "diagnostic_july_non_overlapping_5d",
        ))]
        self.assertEqual(len(selected), len(VARIANTS) * 2)
        self.assertTrue(selected["date_count"].eq(0).all())
        self.assertTrue(selected["selected_dates"].eq("").all())
        self.assertTrue(selected["evaluation_status"].eq(
            "insufficient_mature_outcomes"
        ).all())
        self.assertTrue(
            selected["executable_top20_net_return"].isna().all()
        )

    def test_41_empty_selected_dates_skip_executable_evaluator(self) -> None:
        part = pd.DataFrame(columns=[
            "variant", "prediction_date", "horizon", "close_top20_return"
        ])
        outcomes = {
            variant: pd.DataFrame(columns=["prediction_date"])
            for variant in VARIANTS
        }
        with patch.object(
            self.service.executable_evaluator,
            "evaluate_by_date",
        ) as evaluate:
            result = self.service._replace_non_overlapping_executable_metrics(
                part, pd.DatetimeIndex([]), outcomes
            )
        evaluate.assert_not_called()
        self.assertIn("executable_top20_net_return", result.columns)

    def test_42_empty_or_unvalidated_subset_preserves_close_metrics(self) -> None:
        selected_date = pd.DatetimeIndex([pd.Timestamp("2026-07-31")])
        part = pd.DataFrame([
            {
                "variant": variant,
                "prediction_date": "2026-07-31",
                "horizon": 5,
                "close_top20_return": 0.03,
            }
            for variant in VARIANTS
        ])
        outcomes = {
            variant: pd.DataFrame([{
                "prediction_date": "2026-07-31",
                "outcome_status": "pending",
                "validated_rule_executable": False,
            }])
            for variant in VARIANTS
        }
        with patch.object(
            self.service.executable_evaluator,
            "evaluate_by_date",
        ) as evaluate:
            result = self.service._replace_non_overlapping_executable_metrics(
                part, selected_date, outcomes
            )
        evaluate.assert_not_called()
        self.assertTrue(result["close_top20_return"].eq(0.03).all())
        self.assertTrue(result["executable_top20_net_return"].isna().all())

    def test_43_pending_is_not_filled_with_zero_return(self) -> None:
        by_date, by_week, outcomes = self._pending_smoke_inputs()
        result = self.service.evaluate_by_period(
            by_date, by_week, outcomes
        )
        non_overlap = result.loc[
            result["period"].eq("non_overlapping_5d")
        ]
        self.assertTrue(
            non_overlap["executable_top20_gross_return"].isna().all()
        )
        self.assertTrue(
            non_overlap["executable_top20_net_excess_vs_outside"].isna().all()
        )

    def test_44_smoke_completion_is_inconclusive_not_promotion(self) -> None:
        daily, periods = acceptance_inputs()
        variant = "rolling_126_equal_weight"
        acceptance = {variant: self.service.evaluate_acceptance(
            variant,
            daily,
            periods,
            outcome_contract_parity="passed",
        )}
        finalized, hypothesis, direction, status = (
            self.service.finalize_evaluation_status(acceptance, daily)
        )
        self.assertEqual(status, "smoke_completed")
        self.assertEqual(hypothesis, "inconclusive")
        self.assertEqual(direction, "no_new_model_yet")
        self.assertTrue(
            all(item["status"] == "inconclusive" for item in finalized.values())
        )

    def test_45_full_mature_acceptance_is_unchanged(self) -> None:
        service = TrainingMemoryCounterfactual(
            TrainingMemoryConfig(mode="full")
        )
        daily, periods = acceptance_inputs()
        variant = "rolling_126_equal_weight"
        acceptance = {variant: service.evaluate_acceptance(
            variant,
            daily,
            periods,
            outcome_contract_parity="passed",
        )}
        finalized, hypothesis, direction, status = (
            service.finalize_evaluation_status(acceptance, daily)
        )
        self.assertEqual(status, "completed")
        self.assertEqual(hypothesis, "supported")
        self.assertEqual(
            direction, "future_dual_shadow_for_weighted_logistic"
        )
        self.assertTrue(all(
            item["status"] == "eligible_for_dual_shadow_research"
            for item in finalized.values()
        ))

    def test_46_baseline_and_frozen_executable_hashes_are_unchanged(self) -> None:
        expected = {**BASELINE_HASHES, **FROZEN_EXECUTABLE_HASHES}
        actual = {
            relative: file_sha256(PROJECT_ROOT / relative)
            for relative in expected
        }
        self.assertEqual(actual, expected)

    def test_47_pending_period_output_is_deterministic(self) -> None:
        by_date, by_week, outcomes = self._pending_smoke_inputs()
        first = self.service.evaluate_by_period(
            by_date, by_week, outcomes
        )
        second = self.service.evaluate_by_period(
            by_date, by_week, outcomes
        )
        pd.testing.assert_frame_equal(first, second)

    @staticmethod
    def _pending_smoke_inputs() -> tuple[
        pd.DataFrame,
        pd.DataFrame,
        dict[str, pd.DataFrame],
    ]:
        dates = ["2026-07-29", "2026-07-30", "2026-07-31"]
        by_date = pd.DataFrame([
            {
                "variant": variant,
                "prediction_date": prediction_date,
                "horizon": 5,
                "close_spearman": 0.1,
                "close_top20_return": 0.02,
                "close_top20_excess_vs_outside": 0.01,
                "executable_top20_net_excess_vs_outside": np.nan,
            }
            for variant in VARIANTS
            for prediction_date in dates
        ])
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
            variant: pd.DataFrame([
                {
                    "prediction_date": prediction_date,
                    "outcome_status": "pending",
                    "validated_rule_executable": False,
                }
                for prediction_date in dates
            ])
            for variant in VARIANTS
        }
        return by_date, by_week, outcomes


if __name__ == "__main__":
    unittest.main()
