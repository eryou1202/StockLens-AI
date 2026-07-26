from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.ml.shadow_manifest import (
    SHADOW_MANIFEST_REQUIRED_FIELDS,
    annotate_shadow_manifest_status,
    build_shadow_manifest,
    manifest_history_values,
    write_shadow_manifest,
)
from src.ml.unified_failure_diagnostics import (
    FailureDiagnosticsConfig,
    UnifiedFailureDiagnostics,
)


class FakeModel:
    def __init__(self, coefficients: list[float]) -> None:
        self.coef_ = np.asarray([coefficients], dtype=float)

    @staticmethod
    def get_params(deep: bool = False) -> dict[str, object]:
        del deep
        return {"max_iter": 2000, "class_weight": "balanced", "random_state": 42}


class FakePipeline:
    def __init__(self, coefficients: list[float]) -> None:
        self.named_steps = {"scaler": object(), "model": FakeModel(coefficients)}


def synthetic_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    reference_dates = pd.bdate_range("2026-06-22", "2026-06-30")
    failure_dates = pd.bdate_range("2026-07-01", "2026-07-10")
    dates = reference_dates.append(failure_dates)
    symbols = [f"{index:06d}.SZ" for index in range(1, 61)]
    dataset_rows: list[dict[str, object]] = []
    oof_rows: list[dict[str, object]] = []
    daily_rows: list[dict[str, object]] = []
    for date_index, date in enumerate(dates):
        failure = date >= pd.Timestamp("2026-07-01")
        immature = date == failure_dates[-1]
        date_returns: list[float] = []
        for symbol_index, symbol in enumerate(symbols):
            rank = symbol_index + 1
            feature_flip = float(60 - symbol_index)
            future_return = (-feature_flip if failure else feature_flip) / 1000.0
            if immature:
                future_return = np.nan
            feature_drift = symbol_index / 60.0 + (2.0 if failure else 0.0)
            risk_score = float(90 if failure and rank <= 20 else 30 + symbol_index / 3.0)
            row = {
                "as_of_date": date.date().isoformat(),
                "symbol": symbol,
                "stock_name": f"Stock {symbol_index}",
                "feature_stable": float(symbol_index / 10.0),
                "feature_drift": feature_drift,
                "feature_flip": feature_flip,
                "risk_score": risk_score,
                "overheat_score": float(80 if failure and rank <= 20 else symbol_index),
                "volatility_20d": float(0.5 if failure and rank <= 20 else 0.1),
                "volatility_5d": float(0.4 if failure and rank <= 20 else 0.08),
                "rsi_14": float(50 + symbol_index / 2.0),
                "momentum_score": float(60 - symbol_index),
                "trend_score": float(symbol_index),
                "volume_score": float(symbol_index % 10),
                "amount_ratio_5d": float(1 + symbol_index / 100.0),
                "amount_ratio_20d": float(1 + symbol_index / 200.0),
                "quant_score": float(50 + symbol_index / 5.0),
                "quant_decision_encoded": float(symbol_index % 3),
                "market_hs300_return_5d": -0.02 if failure else 0.01,
                "breadth_up_ratio_5d": 0.35 if failure else 0.60,
                "future_top30_5d": float(rank <= 18) if not immature else np.nan,
                "future_return_5d": future_return,
                "label_error": None,
            }
            dataset_rows.append(row)
            oof_rows.append({
                "as_of_date": date.date().isoformat(),
                "prediction_date": date.date().isoformat(),
                "symbol": symbol,
                "rank": rank,
                "model_score": 1.0 - rank / 100.0 + (0.02 if failure else 0.0),
                "future_return_5d": future_return,
                "future_excess_return_5d": future_return,
                "train_start_date": "2025-01-01",
                "train_end_date": "2026-06-25" if failure else "2026-05-25",
                "label_maturity_cutoff": "2026-06-30" if failure else "2026-05-29",
            })
            if not pd.isna(future_return):
                date_returns.append(float(future_return))
        daily_rows.append({
            "prediction_date": date.date().isoformat(),
            "daily_spearman_5d": -0.5 if failure and not immature else (
                0.5 if not failure else np.nan
            ),
            "top10_excess_vs_outside_5d": -0.04 if failure and not immature else 0.02,
            "top20_excess_vs_outside_5d": -0.03 if failure and not immature else 0.015,
            "top50_excess_vs_outside_5d": -0.01 if failure and not immature else 0.005,
            "top_bottom_spread_5d": -0.05 if failure and not immature else 0.03,
        })
    features = [
        "feature_stable", "feature_drift", "feature_flip", "risk_score",
        "overheat_score", "volatility_20d", "volatility_5d", "rsi_14",
        "momentum_score", "trend_score", "volume_score", "amount_ratio_5d",
        "amount_ratio_20d", "quant_score", "quant_decision_encoded",
        "market_hs300_return_5d", "breadth_up_ratio_5d",
    ]
    return pd.DataFrame(dataset_rows), pd.DataFrame(oof_rows), pd.DataFrame(daily_rows), features


class UnifiedFailureDiagnosticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset, self.oof, self.daily, self.features = synthetic_inputs()
        self.diagnostics = UnifiedFailureDiagnostics(FailureDiagnosticsConfig(
            min_concept_rows=20
        ))
        self.joined, self.safe_features = self.diagnostics.prepare_analysis_frame(
            self.oof, self.dataset, self.features
        )
        masks = self.diagnostics._period_masks(self.joined)
        self.reference = self.joined.loc[masks["reference_period_q2"]]
        self.failure = self.joined.loc[masks["failure_period"]]

    def test_01_psi_and_smd_are_correct(self) -> None:
        reference = pd.Series([0.0] * 50 + [1.0] * 50)
        failure = pd.Series([0.0] * 25 + [1.0] * 75)
        expected_psi = (0.25 - 0.50) * np.log(0.25 / 0.50) + (
            0.75 - 0.50
        ) * np.log(0.75 / 0.50)
        self.assertAlmostEqual(
            self.diagnostics.population_stability_index(reference, failure), expected_psi
        )
        self.assertAlmostEqual(
            self.diagnostics.standardized_mean_difference(
                pd.Series([0.0, 1.0]), pd.Series([1.0, 2.0])
            ),
            2.0,
        )

    def test_02_drift_feature_list_excludes_labels_and_metadata(self) -> None:
        candidates = [
            *self.features, "future_return_5d", "future_top30_5d",
            "symbol", "as_of_date", "label_error",
        ]
        safe = self.diagnostics.safe_feature_columns(
            self.dataset, candidates, "future_top30_5d"
        )
        for forbidden in (
            "future_return_5d", "future_top30_5d", "symbol", "as_of_date", "label_error"
        ):
            self.assertNotIn(forbidden, safe)

    def test_03_concept_drift_uses_only_mature_5d_labels(self) -> None:
        concept = self.diagnostics.feature_concept_drift(
            self.reference, self.failure, ["feature_flip"]
        ).iloc[0]
        mature_failure_dates = self.failure.loc[
            self.failure["future_return_5d"].notna(), "prediction_date"
        ].nunique()
        self.assertEqual(concept["failure_valid_return_date_count"], mature_failure_dates)
        self.assertEqual(
            concept["failure_valid_rows"],
            int(self.failure["future_return_5d"].notna().sum()),
        )

    def test_04_sign_flip_is_detected(self) -> None:
        concept = self.diagnostics.feature_concept_drift(
            self.reference, self.failure, ["feature_flip"]
        ).iloc[0]
        self.assertGreater(concept["reference_spearman"], 0)
        self.assertLess(concept["failure_spearman"], 0)
        self.assertTrue(concept["sign_flipped"])

    def test_05_june_and_july_coefficients_compare_correctly(self) -> None:
        features = ["alpha", "beta", "gamma"]
        june = self.diagnostics.extract_standardized_coefficients(
            FakePipeline([1.0, -2.0, 0.5]), features, "2026-06"
        )
        july = self.diagnostics.extract_standardized_coefficients(
            FakePipeline([-1.0, -1.0, 2.0]), features, "2026-07"
        )
        change, summary = self.diagnostics.compare_model_coefficients(
            pd.concat([june, july], ignore_index=True)
        )
        alpha = change.loc[change["feature"].eq("alpha")].iloc[0]
        self.assertTrue(alpha["sign_changed"])
        self.assertEqual(alpha["absolute_change"], 2.0)
        self.assertEqual(summary["coefficient_sign_change_count"], 1)

    def test_06_standardized_coefficient_order_matches_features(self) -> None:
        features = ["first", "second", "third"]
        extracted = self.diagnostics.extract_standardized_coefficients(
            FakePipeline([0.1, 0.9, -0.2]), features, "2026-07"
        )
        coefficient_by_feature = extracted.set_index("feature")["coefficient"].to_dict()
        self.assertEqual(coefficient_by_feature, {
            "first": 0.1, "second": 0.9, "third": -0.2
        })
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.diagnostics.extract_standardized_coefficients(
                FakePipeline([0.1, 0.9]), features, "2026-07"
            )

    def test_07_score_distribution_statistics_are_correct(self) -> None:
        score = self.diagnostics.score_distribution_shift({
            "reference_period_q2": self.reference,
            "failure_period": self.failure,
            "recent_20": self.failure,
        })
        failure = score.loc[score["period"].eq("failure_period")].iloc[0]
        self.assertAlmostEqual(
            failure["score_mean"], self.failure["model_score"].mean()
        )
        self.assertGreater(failure["top20_vs_outside_score_gap"], 0)
        self.assertGreaterEqual(failure["score_p90"], failure["score_p50"])

    def test_08_top20_and_outside_top50_groups_are_correct(self) -> None:
        exposure = self.diagnostics.top20_exposure_shift(
            self.reference, self.failure, ["risk_score"]
        ).iloc[0]
        failure_dates = self.failure["prediction_date"].nunique()
        self.assertEqual(exposure["failure_top20_count"], failure_dates * 20)
        self.assertEqual(exposure["failure_outside_top50_count"], failure_dates * 10)
        self.assertGreater(exposure["failure_top20_mean"], exposure["failure_outside_top50_mean"])

    def test_09_non_overlapping_cohorts_are_five_dates_apart(self) -> None:
        by_date = self.diagnostics.july_failure_by_date(self.daily, self.failure)
        selected = by_date.loc[by_date["non_overlapping_5d_cohort"]]
        positions = selected.index.to_numpy()
        self.assertTrue(np.all(np.diff(positions) == 5))
        self.assertEqual(selected["non_overlapping_cohort_id"].nunique(), len(selected))

    def test_10_legacy_shadow_without_manifest_is_marked_unknown(self) -> None:
        legacy = pd.DataFrame({
            "as_of_date": ["2026-07-01"], "symbol": ["000001.SZ"]
        })
        annotated = annotate_shadow_manifest_status(legacy)
        self.assertEqual(annotated.loc[0, "manifest_id"], "legacy_unknown")
        self.assertEqual(annotated.loc[0, "manifest_status"], "legacy_unknown")

    def test_11_new_shadow_manifest_is_complete(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "dataset.csv"
            dataset_path.write_text("a\n1\n", encoding="utf-8")
            manifest = build_shadow_manifest(
                model_name="shadow_logistic",
                model_version="v1",
                target="future_top30_5d",
                model_type="logistic",
                model_parameters={"max_iter": 2000},
                feature_columns=["alpha", "beta"],
                dataset_path=dataset_path,
                training_start_date="2025-01-01",
                training_end_date="2026-06-25",
                label_maturity_cutoff="2026-06-30",
                purge_method="label maturity",
                purge_version="v1",
                universe_mode="fixed_liquid500",
                universe_size=500,
                prediction_timing="after_close",
                top_k_definition="rank <= 10/20/50",
                random_seed=42,
                generated_at="2026-07-22T00:00:00+08:00",
                commit="abc123",
            )
            self.assertTrue(set(SHADOW_MANIFEST_REQUIRED_FIELDS).issubset(manifest))
            manifest_id, path = write_shadow_manifest(temp_dir, manifest)
            self.assertTrue(path.exists())
            values = manifest_history_values(manifest_id, manifest)
            self.assertEqual(values["manifest_status"], "available")

    def test_12_run_existing_does_not_modify_inputs_or_shadow_or_database(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "evaluation"
            output.mkdir()
            dataset_path = root / "dataset.csv"
            oof_path = output / "unified_oof_predictions.csv"
            shadow_path = root / "ml_shadow_history.csv"
            database_path = root / "formal.db"
            self.dataset.to_csv(dataset_path, index=False, encoding="utf-8-sig")
            self.oof.to_csv(oof_path, index=False, encoding="utf-8-sig")
            self.daily.to_csv(
                output / "daily_evaluation_by_date.csv", index=False, encoding="utf-8-sig"
            )
            pd.DataFrame({"month": ["2026-07"]}).to_csv(
                output / "monthly_stability.csv", index=False, encoding="utf-8-sig"
            )
            pd.DataFrame({"window_days": [20]}).to_csv(
                output / "rolling_stability.csv", index=False, encoding="utf-8-sig"
            )
            (output / "unified_model_evaluation_metadata.json").write_text(
                json.dumps({"target": "future_top30_5d", "feature_columns": self.features}),
                encoding="utf-8",
            )
            shadow_path.write_bytes(b"legacy-shadow\n")
            database_path.write_bytes(b"sqlite-placeholder\n")
            before = {
                "dataset": dataset_path.read_bytes(),
                "oof": oof_path.read_bytes(),
                "shadow": shadow_path.read_bytes(),
                "database": database_path.read_bytes(),
            }
            result = self.diagnostics.run_existing(
                dataset_path, output, rebuild_coefficients=False
            )
            self.assertTrue(Path(result["output_files"]["failure_diagnostics_summary"]).exists())
            self.assertEqual(before["dataset"], dataset_path.read_bytes())
            self.assertEqual(before["oof"], oof_path.read_bytes())
            self.assertEqual(before["shadow"], shadow_path.read_bytes())
            self.assertEqual(before["database"], database_path.read_bytes())

    def test_13_identical_inputs_are_deterministic(self) -> None:
        first = self.diagnostics.analyze(
            self.oof, self.daily, self.dataset, self.features
        )
        second = self.diagnostics.analyze(
            self.oof, self.daily, self.dataset, self.features
        )
        for key in self.diagnostics.OUTPUT_NAMES:
            if key == "failure_diagnostics_summary":
                self.assertEqual(first[key], second[key])
            else:
                assert_frame_equal(first[key], second[key])


if __name__ == "__main__":
    unittest.main()
