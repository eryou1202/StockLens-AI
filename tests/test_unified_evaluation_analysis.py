from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.ml.ml_preprocess import MLPreprocessor
from src.ml.unified_evaluation_analysis import UnifiedEvaluationAnalyzer
from src.ml.unified_model_evaluation import UnifiedEvaluationConfig, UnifiedModelEvaluator


def synthetic_daily(dates: pd.DatetimeIndex) -> pd.DataFrame:
    index = np.arange(len(dates), dtype=float)
    frame = pd.DataFrame({
        "as_of_date": dates.strftime("%Y-%m-%d"),
        "prediction_date": dates.strftime("%Y-%m-%d"),
        "prediction_timing": "after_close",
        "market_all_avg_return_5d": index / 10000.0,
        "top_bottom_spread_5d": (index - len(dates) / 2.0) / 1000.0,
    })
    for horizon in (1, 3, 5, 10):
        frame[f"daily_spearman_{horizon}d"] = (index + horizon) / 1000.0
    for top_k, offset in ((10, 0.003), (20, 0.002), (50, 0.001)):
        frame[f"top{top_k}_excess_vs_outside_5d"] = (
            (index % 7) - 2.0
        ) / 1000.0 + offset
    return frame


def reconciliation_frames(target: str = "future_top30_5d") -> tuple[pd.DataFrame, pd.DataFrame]:
    symbols = [f"{index:06d}.SZ" for index in range(1, 61)]
    oof = pd.DataFrame({
        "prediction_date": "2026-07-06",
        "symbol": symbols,
        "rank": np.arange(1, 61),
        "model_score": np.linspace(1.0, 0.0, 60),
        "future_return_5d": np.linspace(0.06, -0.03, 60),
        "target": target,
    })
    shadow_order = symbols[5:] + symbols[:5]
    shadow = pd.DataFrame({
        "as_of_date": "2026-07-06",
        "symbol": shadow_order,
        "ml_rank": np.arange(1, 61),
        "ml_score": np.linspace(0.9, 0.1, 60),
        "return_5d": 999.0,
        "ml_target": target,
        "ml_model_id": "shadow-model",
        "ml_model_name": "Shadow Logistic",
    })
    return oof, shadow


class UnifiedEvaluationAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.analyzer = UnifiedEvaluationAnalyzer()

    def test_01_mixed_label_error_is_string_without_dtype_warning(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mixed.csv"
            frame = pd.DataFrame({
                "as_of_date": pd.bdate_range("2026-01-01", periods=6000).strftime("%Y-%m-%d"),
                "symbol": [f"{index % 100:06d}.SZ" for index in range(6000)],
                "feature_alpha": np.arange(6000),
                "future_top30_5d": np.arange(6000) % 2,
                "label_error": [index if index < 3000 else f"error-{index}" for index in range(6000)],
            })
            frame.to_csv(path, index=False, encoding="utf-8-sig")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                loaded = UnifiedModelEvaluator.read_research_csv(path)
            self.assertFalse(any(isinstance(item.message, pd.errors.DtypeWarning) for item in caught))
            self.assertEqual(str(loaded["label_error"].dtype), "string")
            features = MLPreprocessor().select_features(loaded, "future_top30_5d")
            self.assertNotIn("label_error", features)

    def test_02_horizon_count_uses_valid_dates(self) -> None:
        dates = pd.bdate_range("2026-01-01", periods=12)
        daily = pd.DataFrame({
            "prediction_date": dates.strftime("%Y-%m-%d"),
        })
        for horizon in (1, 3, 5, 10):
            valid_count = len(dates) - horizon
            values = pd.Series([0.1] * valid_count + [np.nan] * horizon)
            daily[f"daily_spearman_{horizon}d"] = values
            daily[f"top_bottom_spread_{horizon}d"] = values
            for top_k in (10, 20, 50):
                daily[f"top{top_k}_avg_return_{horizon}d"] = values
                daily[f"top{top_k}_excess_vs_outside_{horizon}d"] = values
        evaluator = UnifiedModelEvaluator(UnifiedEvaluationConfig(
            mode="smoke", minimum_symbols=55, min_train_samples=1
        ))
        result = evaluator.horizon_comparison(daily, pd.DataFrame())
        daily_rows = result.loc[result["evaluation_mode"].eq("daily_historical")]
        for horizon in (1, 3, 5, 10):
            counts = daily_rows.loc[
                daily_rows["horizon"].eq(f"{horizon}D"), "date_or_week_count"
            ].unique()
            self.assertEqual(counts.tolist(), [len(dates) - horizon])

    def test_03_monthly_grouping_and_extremes(self) -> None:
        dates = pd.DatetimeIndex([
            "2026-01-29", "2026-01-30", "2026-02-02", "2026-02-03"
        ])
        daily = synthetic_daily(dates)
        daily["top20_excess_vs_outside_5d"] = [-0.01, 0.02, 0.03, -0.04]
        monthly = self.analyzer.monthly_stability(daily)
        self.assertEqual(monthly["month"].tolist(), ["2026-01", "2026-02"])
        self.assertEqual(monthly["valid_date_count"].tolist(), [2, 2])
        january = monthly.loc[monthly["month"].eq("2026-01")].iloc[0]
        self.assertEqual(january["best_date"], "2026-01-30")
        self.assertEqual(january["worst_date"], "2026-01-29")

    def test_04_rolling_windows_do_not_use_future_rows(self) -> None:
        dates = pd.bdate_range("2026-01-01", periods=65)
        daily = synthetic_daily(dates)
        daily["top20_excess_vs_outside_5d"] = np.arange(65, dtype=float)
        baseline = self.analyzer.rolling_stability(daily)
        self.assertEqual(set(baseline["window_days"]), {20, 40, 60})
        for window in (20, 40, 60):
            changed = daily.copy()
            changed.loc[window:, "top20_excess_vs_outside_5d"] = 10000.0
            rerun = self.analyzer.rolling_stability(changed)
            first_baseline = baseline.loc[baseline["window_days"].eq(window)].iloc[0]
            first_rerun = rerun.loc[rerun["window_days"].eq(window)].iloc[0]
            self.assertEqual(
                first_baseline["window_end_date"], dates[window - 1].date().isoformat()
            )
            self.assertEqual(
                first_baseline["rolling_top20_excess_5d"],
                first_rerun["rolling_top20_excess_5d"],
            )
            self.assertEqual(
                first_baseline["rolling_top20_excess_5d"], (window - 1) / 2.0
            )

    def test_04b_short_history_returns_typed_empty_rolling_output(self) -> None:
        daily = synthetic_daily(pd.bdate_range("2026-07-01", periods=10))
        rolling = self.analyzer.rolling_stability(daily)

        self.assertTrue(rolling.empty)
        self.assertIn("window_days", rolling.columns)
        summary = self.analyzer.temporal_summary(
            self.analyzer.monthly_stability(daily),
            rolling,
            self.analyzer.recent_period_comparison(daily),
            daily,
            pd.DataFrame(),
            {},
        )
        self.assertEqual(
            summary["temporal_stability_summary"]["latest_rolling_by_window"],
            {},
        )

    def test_05_recent_period_ranges_are_exact(self) -> None:
        dates = pd.bdate_range("2025-10-01", "2026-07-10")
        recent = self.analyzer.recent_period_comparison(synthetic_daily(dates))
        last20 = recent.loc[recent["period"].eq("last_20_trading_days")].iloc[0]
        self.assertEqual(last20["date_count"], 20)
        self.assertEqual(last20["start_date"], dates[-20].date().isoformat())
        q2 = recent.loc[recent["period"].eq("2026_Q2")].iloc[0]
        self.assertGreater(q2["date_count"], 0)
        self.assertGreaterEqual(q2["start_date"], "2026-04-01")
        self.assertLessEqual(q2["end_date"], "2026-06-30")
        q3 = recent.loc[recent["period"].eq("2026_Q3_to_date")].iloc[0]
        self.assertEqual(q3["start_date"], "2026-07-01")
        self.assertEqual(q3["end_date"], "2026-07-10")

    def test_06_topk_overlap_and_jaccard(self) -> None:
        oof, shadow = reconciliation_frames()
        metadata = {"target": "future_top30_5d", "prediction_timing": "after_close"}
        by_date, _ = self.analyzer.reconcile_live_shadow(oof, shadow, metadata)
        row = by_date.iloc[0]
        self.assertEqual(row["top10_overlap_count"], 5)
        self.assertAlmostEqual(row["top10_jaccard"], 5 / 15)
        self.assertEqual(row["top20_overlap_count"], 15)
        self.assertAlmostEqual(row["top20_jaccard"], 15 / 25)
        self.assertEqual(row["top50_overlap_count"], 45)
        self.assertAlmostEqual(row["top50_jaccard"], 45 / 55)
        expected_shadow_return = oof.set_index("symbol").loc[
            shadow.head(20)["symbol"], "future_return_5d"
        ].mean()
        self.assertAlmostEqual(row["shadow_top20_future_return_5d"], expected_shadow_return)
        self.assertNotEqual(row["shadow_top20_future_return_5d"], 999.0)

    def test_07_model_config_mismatch_is_not_directly_comparable(self) -> None:
        oof, shadow = reconciliation_frames(target="different_target")
        metadata = {"target": "future_top30_5d", "prediction_timing": "after_close"}
        by_date, summary = self.analyzer.reconcile_live_shadow(oof, shadow, metadata)
        self.assertEqual(summary["checks"]["target"]["status"], "mismatch")
        self.assertTrue(summary["cannot_directly_compare"])
        self.assertFalse(summary["live_vs_oof_comparable"])
        self.assertTrue(by_date["cannot_directly_compare"].all())

    def test_08_analysis_does_not_modify_shadow_file(self) -> None:
        dates = pd.bdate_range("2026-04-01", periods=65)
        daily = synthetic_daily(dates)
        oof, shadow = reconciliation_frames()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "evaluation"
            output.mkdir()
            shadow_path = root / "shadow.csv"
            oof.to_csv(output / "unified_oof_predictions.csv", index=False, encoding="utf-8-sig")
            daily.to_csv(output / "daily_evaluation_by_date.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame({"week": pd.Series(dtype=str)}).to_csv(
                output / "weekly_evaluation_by_week.csv", index=False, encoding="utf-8-sig"
            )
            (output / "unified_model_evaluation_metadata.json").write_text(
                json.dumps({"target": "future_top30_5d"}), encoding="utf-8"
            )
            (output / "unified_model_evaluation_summary.json").write_text(
                json.dumps({"legacy_field": True}), encoding="utf-8"
            )
            shadow.to_csv(shadow_path, index=False, encoding="utf-8-sig")
            before = shadow_path.read_bytes()
            self.analyzer.analyze_existing(output, shadow_path)
            after = shadow_path.read_bytes()
            self.assertEqual(before, after)
            summary = json.loads(
                (output / "unified_model_evaluation_summary.json").read_text(encoding="utf-8")
            )
            self.assertTrue(summary["legacy_field"])

    def test_09_identical_inputs_are_deterministic(self) -> None:
        dates = pd.bdate_range("2026-01-01", periods=65)
        daily = synthetic_daily(dates)
        oof, shadow = reconciliation_frames()
        metadata = {"target": "future_top30_5d", "prediction_timing": "after_close"}
        first = self.analyzer.analyze(oof, daily, pd.DataFrame(), metadata, shadow)
        second = self.analyzer.analyze(oof, daily, pd.DataFrame(), metadata, shadow)
        for key in (
            "monthly_stability", "rolling_stability", "recent_period_comparison",
            "live_shadow_reconciliation",
        ):
            assert_frame_equal(first[key], second[key])
        self.assertEqual(first["summary_fields"], second["summary_fields"])


if __name__ == "__main__":
    unittest.main()
