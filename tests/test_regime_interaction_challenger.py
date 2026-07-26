from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_regime_interaction_challenger import build_parser
from src.ml.regime_interaction_challenger import (
    ACCEPTANCE_THRESHOLDS,
    INTERACTION_CANDIDATES,
    BaselineContractError,
    FixedInteractionTransformer,
    RegimeInteractionChallenger,
    RegimeInteractionConfig,
)
from src.ml.ml_preprocess import MLPreprocessor
from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    file_sha256,
    pipeline_model_parameters,
)
from src.ml.unified_model_evaluation import (
    PURGE_METHOD,
    PURGE_VERSION,
    UnifiedEvaluationConfig,
    UnifiedModelEvaluator,
)
from tests.test_unified_model_evaluation import synthetic_research_frame


def challenger_frame() -> pd.DataFrame:
    frame = synthetic_research_frame(include_open=False)
    frame["momentum_score"] = frame["feature_alpha"]
    frame["trend_score"] = frame["feature_alpha"] * 0.7 + frame["risk_score"]
    frame["breadth_up_ratio_5d"] = frame["breadth_up_ratio_1d"]
    frame["breadth_above_ma20_ratio"] = (
        frame["breadth_up_ratio_1d"] * 0.8 + 0.1
    )
    frame["return_5d"] = frame["feature_beta"] / 100.0
    frame["market_hs300_return_20d"] = (
        frame.groupby("as_of_date", sort=False)["market_hs300_return_1d"]
        .transform("first")
        * 4.0
    )
    return frame


def build_baseline_fixture(root: Path) -> dict[str, Path | pd.DataFrame | dict]:
    frame = challenger_frame()
    dataset = root / "research.csv"
    baseline_dir = root / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    oof_path = baseline_dir / "unified_oof_predictions.csv"
    metadata_path = baseline_dir / "unified_model_evaluation_metadata.json"
    summary_path = baseline_dir / "unified_model_evaluation_summary.json"
    atomic_write_csv(dataset, frame)

    config = UnifiedEvaluationConfig(
        mode="full",
        prediction_timing="after_close",
        start_date="2026-06-01",
        end_date="2026-07-17",
        initial_train_end="2026-05-29",
        minimum_symbols=55,
        min_train_samples=1000,
    )
    evaluator = UnifiedModelEvaluator(config)
    oof, audit = evaluator.build_oof_predictions(frame)
    atomic_write_csv(oof_path, oof)
    dates = pd.to_datetime(frame["as_of_date"], errors="coerce")
    signature = {
        "dataset_hash": file_sha256(dataset),
        "dataset_rows": int(len(frame)),
        "dataset_min_date": dates.min().date().isoformat(),
        "dataset_max_date": dates.max().date().isoformat(),
    }
    metadata = {
        **audit,
        "dataset_hash": signature["dataset_hash"],
        "dataset_signature": signature,
        "target": "future_top30_5d",
        "model_type": "logistic",
        "feature_columns": audit["feature_columns"],
        "feature_count": audit["feature_count"],
        "oof_config": {
            "target": "future_top30_5d",
            "prediction_timing": "after_close",
            "initial_train_end": "2026-05-29",
            "min_train_samples": 1000,
            "minimum_symbols": 55,
            "top_k": [10, 20, 50],
        },
        "purge_method": PURGE_METHOD,
        "purge_version": PURGE_VERSION,
        "prediction_timing": "after_close",
        "universe_mode": "fixed_liquid500",
        "point_in_time_universe": False,
        "top_k": [10, 20, 50],
        "top_k_semantics": "cumulative ranks 1..K; outside_top50 is rank > 50",
        "minimum_symbols_per_date": 55,
        "random_seed": 42,
        "transaction_cost_config": {
            "transaction_cost_bps": 10.0,
            "slippage_bps": 10.0,
            "round_trip_cost_rate": 0.004,
            "definition": (
                "2 * (transaction_cost_bps + slippage_bps) / 10000"
            ),
        },
        "transaction_cost_application": (
            "full round-trip cost deducted from each non-overlapping "
            "portfolio return"
        ),
        "turnover_definition": (
            "1 - intersection(previous_top_k,current_top_k) / top_k"
        ),
    }
    atomic_write_json(metadata_path, metadata)
    atomic_write_json(summary_path, {
        "dataset_hash": signature["dataset_hash"],
        "research_only": True,
    })
    return {
        "frame": frame,
        "dataset": dataset,
        "oof": oof_path,
        "metadata": metadata_path,
        "summary": summary_path,
        "metadata_payload": metadata,
        "evaluator": evaluator,
    }


class RegimeInteractionChallengerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.temp.name)
        cls.fixture = build_baseline_fixture(cls.root)
        cls.config = RegimeInteractionConfig(
            mode="smoke",
            required_dataset_max_date=None,
            required_feature_count=None,
            required_initial_train_end="2026-05-29",
            smoke_date_count=3,
        )
        cls.challenger = RegimeInteractionChallenger(cls.config)
        cls.output = cls.root / "challenger-a"
        cls.formal_sentinels = {
            cls.root / "model_registry.json": b"registry",
            cls.root / "shadow.csv": b"shadow",
            cls.root / "tracking.csv": b"tracking",
            cls.root / "feedback.sqlite": b"feedback",
            cls.root / "positions.sqlite": b"positions",
        }
        for path, payload in cls.formal_sentinels.items():
            path.write_bytes(payload)
        cls.baseline_hashes_before = {
            key: file_sha256(cls.fixture[key])
            for key in ("oof", "metadata", "summary")
        }
        cls.result = cls.challenger.run(
            cls.fixture["dataset"],
            cls.fixture["oof"],
            cls.output,
            baseline_metadata_path=cls.fixture["metadata"],
            baseline_summary_path=cls.fixture["summary"],
        )
        cls.baseline_hashes_after = {
            key: file_sha256(cls.fixture[key])
            for key in ("oof", "metadata", "summary")
        }

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_01_context_audit_classifies_from_within_date_values(self) -> None:
        dates = np.repeat(pd.date_range("2026-01-01", periods=4), 3)
        frame = pd.DataFrame({
            "as_of_date": dates,
            "stock": [1, 2, 3] * 4,
            "context": np.repeat([0.1, 0.2, 0.3, 0.4], 3),
            "mixed": [1, 2, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3],
            "invalid": [np.inf] * 12,
        })
        audit = self.challenger.audit_context_features(
            frame, ["stock", "context", "mixed", "invalid"]
        ).set_index("feature")
        self.assertEqual(audit.loc["stock", "classification"], "stock_varying")
        self.assertEqual(
            audit.loc["context", "classification"], "date_constant_context"
        )
        self.assertEqual(audit.loc["mixed", "classification"], "mixed")
        self.assertEqual(audit.loc["invalid", "classification"], "invalid")
        self.assertEqual(audit.loc["context", "date_constant_rate"], 1.0)

    def test_02_date_constant_linear_term_does_not_change_daily_rank(self) -> None:
        stock_score = pd.Series([0.2, 0.8, 0.4])
        context = pd.Series([0.7, 0.7, 0.7])
        before = stock_score.rank(ascending=False, method="first")
        after = (stock_score + 2.5 * context).rank(
            ascending=False, method="first"
        )
        pd.testing.assert_series_equal(before, after)

    def test_03_stock_context_interaction_can_change_daily_rank(self) -> None:
        frame = pd.DataFrame({
            "stock": [1.0, 2.0, 1.0, 2.0],
            "context": [1.0, 1.0, -1.0, -1.0],
        })
        transformer = FixedInteractionTransformer(
            ["stock", "context"],
            [("interaction", "stock", "context")],
        )
        transformed = transformer.fit(frame).transform(frame)
        first = transformed.iloc[:2]["interaction"].rank(
            ascending=False, method="first"
        )
        second = transformed.iloc[2:]["interaction"].rank(
            ascending=False, method="first"
        ).reset_index(drop=True)
        self.assertEqual(first.idxmin(), 1)
        self.assertEqual(second.idxmin(), 0)

    def test_04_interaction_order_and_names_are_stable(self) -> None:
        audit = pd.read_csv(
            self.output / "context_feature_audit.csv",
            encoding="utf-8-sig",
        )
        selected, _ = self.challenger.select_interactions(
            audit, self.result["metadata"]["baseline_feature_columns"]
        )
        expected = [
            self.challenger.interaction_name(stock, context)
            for stock, context in INTERACTION_CANDIDATES
            if self.challenger.interaction_name(stock, context)
            in {item.name for item in selected}
        ]
        self.assertEqual([item.name for item in selected], expected)

    def test_05_missing_candidate_fields_are_explicitly_skipped(self) -> None:
        skipped = self.result["metadata"]["skipped_interactions"]
        self.assertTrue(skipped)
        self.assertTrue(
            all(item.get("skipped_reason") for item in skipped)
        )

    def test_06_transformer_does_not_generate_all_pairs(self) -> None:
        generated = self.result["metadata"]["interaction_columns"]
        self.assertLessEqual(len(generated), len(INTERACTION_CANDIDATES))
        self.assertTrue(
            set(generated).issubset({
                self.challenger.interaction_name(stock, context)
                for stock, context in INTERACTION_CANDIDATES
            })
        )

    def test_07_baseline_preprocessor_and_pipeline_remain_unchanged(self) -> None:
        preprocessor = MLPreprocessor()
        before = pipeline_model_parameters(
            preprocessor.build_pipeline("logistic")
        )
        self.challenger.build_pipeline(
            self.result["metadata"]["baseline_feature_columns"], []
        )
        after = pipeline_model_parameters(
            preprocessor.build_pipeline("logistic")
        )
        self.assertEqual(before, after)
        self.assertEqual(
            before, self.result["metadata"]["model_parameters"]
        )

    def test_08_challenger_reuses_monthly_walk_forward_windows(self) -> None:
        audit = self.result["metadata"]["walk_forward_training_audit"]
        represented = {
            row["walk_forward_window_id"]
            for row in self._challenger_oof().to_dict(orient="records")
        }
        trained = {
            row["walk_forward_window_id"]
            for row in audit["walk_forward_windows"]
        }
        self.assertEqual(represented, trained)
        self.assertEqual(
            audit["fit_count"], len(represented)
        )
        self.assertTrue(
            all(row["fit_count"] == 1 for row in audit["walk_forward_windows"])
        )

    def test_09_label_maturity_purge_matches_baseline(self) -> None:
        audit = self.result["metadata"]["walk_forward_training_audit"]
        self.assertEqual(
            audit["leakage_check_summary"]["immature_training_label_count"], 0
        )
        baseline_windows = {
            row["walk_forward_window_id"]: row["label_maturity_cutoff"]
            for row in self.fixture["metadata_payload"]["walk_forward_windows"]
            if row["status"] == "trained"
        }
        for row in audit["walk_forward_windows"]:
            self.assertEqual(
                row["label_maturity_cutoff"],
                baseline_windows[row["walk_forward_window_id"]],
            )

    def test_10_oof_keys_and_order_align_exactly(self) -> None:
        alignment = self.result["metadata"]["row_alignment"]
        self.assertTrue(alignment["strictly_aligned"])
        self.assertEqual(
            alignment["baseline_key_hash"], alignment["challenger_key_hash"]
        )
        self.assertEqual(alignment["missing_baseline_key_count"], 0)
        self.assertEqual(alignment["missing_challenger_key_count"], 0)

    def test_11_duplicate_key_count_is_zero(self) -> None:
        oof = self._challenger_oof()
        self.assertEqual(
            int(oof.duplicated(
                ["prediction_date", "symbol", "prediction_timing"]
            ).sum()),
            0,
        )
        self.assertEqual(self.result["summary"]["duplicate_key_count"], 0)

    def test_12_recent_period_ranges_use_trading_date_cohorts(self) -> None:
        periods = {
            row["period"]: row
            for row in self.result["summary"]["period_comparison"]
        }
        full_count = self._challenger_oof()["prediction_date"].nunique()
        self.assertEqual(periods["full_history"]["date_count"], full_count)
        self.assertEqual(
            periods["last_20_trading_days"]["date_count"],
            min(20, full_count),
        )
        self.assertEqual(
            periods["last_40_trading_days"]["date_count"],
            min(40, full_count),
        )

    def test_13_non_overlapping_five_day_cohorts_are_every_fifth_date(self) -> None:
        dates = pd.bdate_range("2026-01-01", periods=11)
        daily = pd.DataFrame({
            "prediction_date": dates.astype(str),
            "top20_excess_vs_outside_5d": np.arange(11, dtype=float),
        })
        periods = self.challenger.period_comparison(
            daily, daily, pd.DataFrame(), pd.DataFrame()
        )
        row = next(
            item for item in periods
            if item["period"] == "non_overlapping_5d_cohorts"
        )
        self.assertEqual(row["date_count"], 3)
        self.assertEqual(
            row["selected_dates"],
            [value.date().isoformat() for value in dates[::5]],
        )

    def test_14_turnover_cost_and_drawdown_use_unified_definitions(self) -> None:
        periods = {
            row["period"]: row
            for row in self.result["summary"]["period_comparison"]
        }
        weekly = periods["weekly_full_week"]
        self.assertEqual(
            weekly["baseline_weekly_top20_avg_transaction_cost"], 0.004
        )
        self.assertGreaterEqual(
            weekly["baseline_weekly_top20_avg_turnover"], 0.0
        )
        self.assertLessEqual(
            weekly["baseline_weekly_top20_avg_turnover"], 1.0
        )
        self.assertIsNotNone(
            weekly["baseline_weekly_top20_max_drawdown"]
        )

    def test_15_acceptance_rules_cover_candidate_reject_and_inconclusive(self) -> None:
        periods = self._passing_periods()
        by_date = pd.DataFrame({
            "prediction_date": [
                "2026-05-01", "2026-05-04", "2026-07-01", "2026-07-02"
            ],
            "challenger_minus_baseline_top20_excess_vs_outside_5d": [
                0.01, 0.01, 0.01, 0.01
            ],
        })
        candidate = self.challenger.evaluate_acceptance(
            periods, by_date, mode="full"
        )
        self.assertEqual(candidate["challenger_status"], "research_candidate")
        rejected_periods = [dict(row) for row in periods]
        next(
            row for row in rejected_periods
            if row["period"] == "full_history"
        )["top20_excess_5d_delta"] = -0.01
        rejected = self.challenger.evaluate_acceptance(
            rejected_periods, by_date, mode="full"
        )
        self.assertEqual(rejected["challenger_status"], "rejected")
        concentrated = by_date.assign(
            prediction_date=["2026-07-01"] * 4
        )
        inconclusive = self.challenger.evaluate_acceptance(
            periods, concentrated, mode="full"
        )
        self.assertEqual(inconclusive["challenger_status"], "inconclusive")
        self.assertEqual(
            set(candidate["challenger_status"] for _ in [0]),
            {"research_candidate"},
        )

    def test_16_baseline_and_formal_sentinels_are_not_modified(self) -> None:
        self.assertEqual(
            self.baseline_hashes_before, self.baseline_hashes_after
        )
        self.assertEqual(
            {
                path: path.read_bytes()
                for path in self.formal_sentinels
            },
            self.formal_sentinels,
        )
        self.assertFalse(
            self.result["summary"]["acceptance"]["model_registry_write_allowed"]
        )

    def test_17_identical_inputs_produce_deterministic_outputs(self) -> None:
        names = (
            "context_feature_audit.csv",
            "context_feature_audit.json",
            "interaction_spec.json",
            "acceptance_spec.json",
            "challenger_config_hash.json",
            "challenger_oof_predictions.csv",
            "baseline_vs_challenger_by_date.csv",
            "baseline_vs_challenger_by_month.csv",
            "baseline_vs_challenger_by_week.csv",
            "regime_interaction_summary.json",
            "regime_interaction_metadata.json",
        )
        before = {
            name: (self.output / name).read_bytes()
            for name in names
        }
        RegimeInteractionChallenger(self.config).run(
            self.fixture["dataset"],
            self.fixture["oof"],
            self.output,
            baseline_metadata_path=self.fixture["metadata"],
            baseline_summary_path=self.fixture["summary"],
            overwrite=True,
        )
        for name in names:
            self.assertEqual(
                before[name], (self.output / name).read_bytes()
            )

    def test_18_dataset_hash_mismatch_rejects_before_comparison(self) -> None:
        metadata = json.loads(
            Path(self.fixture["metadata"]).read_text(encoding="utf-8")
        )
        metadata["dataset_signature"]["dataset_hash"] = "wrong"
        broken = self.root / "broken-metadata.json"
        atomic_write_json(broken, metadata)
        output = self.root / "contract-rejected"
        challenger = RegimeInteractionChallenger(self.config)
        with self.assertRaises(BaselineContractError):
            challenger.run(
                self.fixture["dataset"],
                self.fixture["oof"],
                output,
                baseline_metadata_path=broken,
                baseline_summary_path=self.fixture["summary"],
            )
        payload = json.loads(
            (output / "regime_interaction_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(payload["contract_status"], "mismatch")
        self.assertFalse(payload["effectiveness_conclusion_generated"])

    def test_19_cli_supports_required_options(self) -> None:
        args = build_parser().parse_args([
            "--dataset", "dataset.csv",
            "--baseline-oof", "baseline.csv",
            "--output-dir", "challenger",
            "--mode", "smoke",
            "--start-date", "2026-07-01",
            "--end-date", "2026-07-24",
            "--overwrite",
        ])
        self.assertEqual(args.mode, "smoke")
        self.assertTrue(args.overwrite)

    def test_20_acceptance_spec_is_frozen_and_has_all_thresholds(self) -> None:
        payload = json.loads(
            (self.output / "acceptance_spec.json").read_text(encoding="utf-8")
        )
        self.assertEqual(payload["thresholds"], ACCEPTANCE_THRESHOLDS)
        self.assertEqual(
            payload["research_candidate_meaning"],
            "eligible_for_dual_shadow_research",
        )
        self.assertFalse(payload["champion_replacement_allowed"])

    def test_21_diagnostic_july_non_overlap_restarts_inside_july(self) -> None:
        pre_design = pd.bdate_range("2026-06-25", periods=4)
        july = pd.bdate_range("2026-07-01", periods=11)
        daily = self._daily_cohorts(pre_design.append(july))
        periods = {
            row["period"]: row
            for row in self.challenger.period_comparison(
                daily, daily, pd.DataFrame(), pd.DataFrame()
            )
        }
        self.assertEqual(
            periods["diagnostic_july_non_overlapping_5d_cohorts"][
                "selected_dates"
            ],
            [value.date().isoformat() for value in july[::5]],
        )
        self.assertNotEqual(
            periods["diagnostic_july_non_overlapping_5d_cohorts"][
                "selected_dates"
            ],
            [
                value.date().isoformat()
                for value in pre_design.append(july)[::5]
                if value >= pd.Timestamp("2026-07-01")
            ],
        )

    def test_22_pre_design_and_last40_non_overlap_restart_in_scope(self) -> None:
        dates = pd.bdate_range(end="2026-07-24", periods=52)
        daily = self._daily_cohorts(dates)
        periods = {
            row["period"]: row
            for row in self.challenger.period_comparison(
                daily, daily, pd.DataFrame(), pd.DataFrame()
            )
        }
        pre_design = dates[dates <= pd.Timestamp("2026-06-30")]
        self.assertEqual(
            periods["pre_design_non_overlapping_5d_cohorts"][
                "selected_dates"
            ],
            [value.date().isoformat() for value in pre_design[::5]],
        )
        self.assertEqual(
            periods["last_40_non_overlapping_5d_cohorts"]["selected_dates"],
            [value.date().isoformat() for value in dates[-40:][::5]],
        )

    def test_23_fewer_than_three_july_cohorts_is_inconclusive(self) -> None:
        periods = self._passing_periods()
        july = next(
            row for row in periods
            if row["period"]
            == "diagnostic_july_non_overlapping_5d_cohorts"
        )
        july["date_count"] = 2
        result = self.challenger.evaluate_acceptance(
            periods, self._passing_by_date(), mode="full"
        )
        rule = self._acceptance_rule(
            result, "non_overlapping_5d_improvement"
        )
        self.assertIsNone(rule["passed"])
        self.assertEqual(result["challenger_status"], "inconclusive")

    def test_24_full_history_gain_cannot_mask_july_non_overlap_loss(self) -> None:
        periods = self._passing_periods()
        next(
            row for row in periods
            if row["period"] == "non_overlapping_5d_cohorts"
        )["top20_excess_5d_delta"] = 0.02
        next(
            row for row in periods
            if row["period"]
            == "diagnostic_july_non_overlapping_5d_cohorts"
        )["top20_excess_5d_delta"] = -0.001
        result = self.challenger.evaluate_acceptance(
            periods, self._passing_by_date(), mode="full"
        )
        rule = self._acceptance_rule(
            result, "non_overlapping_5d_improvement"
        )
        self.assertFalse(rule["passed"])
        self.assertNotEqual(
            result["challenger_status"], "research_candidate"
        )

    def test_25_positive_july_non_overlap_passes_the_core_rule(self) -> None:
        result = self.challenger.evaluate_acceptance(
            self._passing_periods(), self._passing_by_date(), mode="full"
        )
        rule = self._acceptance_rule(
            result, "non_overlapping_5d_improvement"
        )
        self.assertTrue(rule["passed"])
        self.assertEqual(
            rule["observed"]["scope"],
            "diagnostic_july_non_overlapping_5d_cohorts",
        )

    def test_26_diagnostic_july_improvement_counts_and_share(self) -> None:
        by_date = pd.DataFrame({
            "prediction_date": [
                "2026-06-30",
                "2026-07-01",
                "2026-07-02",
                "2026-07-03",
                "2026-07-06",
            ],
            "challenger_minus_baseline_top20_excess_vs_outside_5d": [
                1.0, 0.02, -0.01, 0.03, 0.0
            ],
        })
        result = self.challenger.evaluate_acceptance(
            self._passing_periods(), by_date, mode="full"
        )
        self.assertEqual(result["diagnostic_july_mature_date_count"], 4)
        self.assertEqual(
            result["diagnostic_july_positive_improvement_date_count"], 2
        )
        self.assertEqual(
            result["diagnostic_july_negative_improvement_date_count"], 1
        )
        self.assertAlmostEqual(
            result["diagnostic_july_avg_improvement"], 0.01
        )
        self.assertAlmostEqual(
            result["diagnostic_july_largest_single_date_improvement"], 0.03
        )
        self.assertAlmostEqual(
            result["diagnostic_july_largest_single_date_share"], 0.6
        )

    def test_27_single_date_july_concentration_cannot_advance(self) -> None:
        by_date = pd.DataFrame({
            "prediction_date": [
                "2026-05-01",
                "2026-06-01",
                "2026-07-01",
                "2026-07-02",
                "2026-07-03",
            ],
            "challenger_minus_baseline_top20_excess_vs_outside_5d": [
                0.01, 0.01, 0.05, -0.01, -0.01
            ],
        })
        result = self.challenger.evaluate_acceptance(
            self._passing_periods(), by_date, mode="full"
        )
        rule = self._acceptance_rule(
            result, "diagnostic_july_multi_date_improvement"
        )
        self.assertFalse(rule["passed"])
        self.assertEqual(
            result["diagnostic_july_positive_improvement_date_count"], 1
        )
        self.assertEqual(
            result["diagnostic_july_largest_single_date_share"], 1.0
        )
        self.assertNotEqual(
            result["challenger_status"], "research_candidate"
        )

    def test_28_non_overlap_uses_identical_shared_mature_dates(self) -> None:
        dates = pd.bdate_range("2026-07-01", periods=11)
        baseline = self._daily_cohorts(dates)
        challenger = baseline.copy()
        challenger.loc[5, "top20_excess_vs_outside_5d"] = np.nan
        periods = {
            row["period"]: row
            for row in self.challenger.period_comparison(
                baseline, challenger, pd.DataFrame(), pd.DataFrame()
            )
        }
        row = periods["diagnostic_july_non_overlapping_5d_cohorts"]
        self.assertEqual(
            row["baseline_selected_dates"],
            row["challenger_selected_dates"],
        )
        self.assertEqual(row["selected_dates"], row["baseline_selected_dates"])
        self.assertNotIn("2026-07-08", row["selected_dates"])

    def test_29_weekly_key_set_mismatch_is_rejected(self) -> None:
        baseline = self._weekly_cohorts("2026-07-10")
        challenger = self._weekly_cohorts("2026-07-17")
        with self.assertRaisesRegex(ValueError, "weekly key alignment failed"):
            self.challenger.comparison_by_week(baseline, challenger)

    def test_30_duplicate_weekly_keys_are_rejected(self) -> None:
        baseline = self._weekly_cohorts("2026-07-10")
        baseline = pd.concat([baseline, baseline], ignore_index=True)
        challenger = self._weekly_cohorts("2026-07-10")
        with self.assertRaisesRegex(ValueError, "duplicate key rows"):
            self.challenger.comparison_by_week(baseline, challenger)

    def _challenger_oof(self) -> pd.DataFrame:
        return pd.read_csv(
            self.output / "challenger_oof_predictions.csv",
            encoding="utf-8-sig",
            low_memory=False,
        )

    @staticmethod
    def _passing_periods() -> list[dict]:
        return [
            {"period": "2026_Q3_to_date", "top20_excess_5d_delta": 0.02},
            {"period": "last_40_trading_days", "top20_excess_5d_delta": 0.015},
            {
                "period": "non_overlapping_5d_cohorts",
                "top20_excess_5d_delta": 0.005,
            },
            {
                "period": "diagnostic_july_non_overlapping_5d_cohorts",
                "date_count": 3,
                "selected_dates": [
                    "2026-07-01", "2026-07-08", "2026-07-15"
                ],
                "top20_excess_5d_delta": 0.005,
            },
            {"period": "full_history", "top20_excess_5d_delta": 0.0},
            {
                "period": "weekly_full_week",
                "top20_avg_net_return_delta": 0.0,
                "top20_avg_turnover_delta": 0.01,
                "top20_max_drawdown_delta": 0.0,
            },
            {
                "period": "pre_design_history",
                "top20_excess_5d_delta": 0.0,
                "top20_avg_net_return_delta": 0.0,
            },
        ]

    @staticmethod
    def _passing_by_date() -> pd.DataFrame:
        return pd.DataFrame({
            "prediction_date": [
                "2026-05-01",
                "2026-06-01",
                "2026-07-01",
                "2026-07-02",
            ],
            "challenger_minus_baseline_top20_excess_vs_outside_5d": [
                0.01, 0.01, 0.01, 0.01
            ],
        })

    @staticmethod
    def _acceptance_rule(
        result: dict, rule_id: str
    ) -> dict:
        return next(
            rule for rule in result["rules"] if rule["rule_id"] == rule_id
        )

    @staticmethod
    def _daily_cohorts(dates: pd.DatetimeIndex) -> pd.DataFrame:
        values = np.arange(len(dates), dtype=float) / 100.0
        return pd.DataFrame({
            "prediction_date": dates.astype(str),
            "top10_avg_return_5d": values,
            "top20_avg_return_5d": values,
            "top50_avg_return_5d": values,
            "top10_excess_vs_outside_5d": values,
            "top20_excess_vs_outside_5d": values,
            "top50_excess_vs_outside_5d": values,
        })

    @staticmethod
    def _weekly_cohorts(next_week_last_date: str) -> pd.DataFrame:
        return pd.DataFrame([{
            "week_end_date": "2026-07-03",
            "next_week_first_date": "2026-07-06",
            "next_week_last_date": next_week_last_date,
            "week_type": "full_week",
            "top20_net_return": 0.01,
        }])


if __name__ == "__main__":
    unittest.main()
