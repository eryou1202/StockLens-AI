from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.run_unified_model_evaluation import build_parser
from src.ml.unified_model_evaluation import (
    UNIVERSE_WARNINGS,
    UnifiedEvaluationConfig,
    UnifiedModelEvaluator,
)
from src.ml.walk_forward import label_maturity_dates, mature_training_mask


def synthetic_research_frame(include_open: bool = True) -> pd.DataFrame:
    dates = pd.bdate_range("2026-04-01", "2026-07-31")
    dates = dates[dates != pd.Timestamp("2026-06-17")]
    symbols = [f"{index:06d}.SZ" for index in range(1, 61)]
    rows: list[dict] = []
    price: dict[tuple[pd.Timestamp, str], float] = {}
    open_price: dict[tuple[pd.Timestamp, str], float] = {}
    for date_index, date in enumerate(dates):
        for symbol_index, symbol in enumerate(symbols):
            trend = 0.006 + (symbol_index % 12) * 0.0007
            value = 10.0 + symbol_index * 0.04 + date_index * trend
            price[(date, symbol)] = value
            open_price[(date, symbol)] = value * (0.995 + (symbol_index % 3) * 0.001)

    for date_index, date in enumerate(dates):
        daily_rows: list[dict] = []
        for symbol_index, symbol in enumerate(symbols):
            row = {
                "sample_id": f"{date.date()}-{symbol}",
                "symbol": symbol,
                "stock_name": f"Stock {symbol_index + 1}",
                "as_of_date": date.date().isoformat(),
                "current_price": price[(date, symbol)],
                "feature_alpha": float(symbol_index % 12),
                "feature_beta": float(np.sin(symbol_index + date_index / 5.0)),
                "risk_score": float((symbol_index % 10) / 10.0),
                "quant_score": float(50 + symbol_index % 20),
                "market_hs300_return_1d": float((date_index % 7 - 3) / 1000.0),
                "breadth_up_ratio_1d": float(0.35 + (date_index % 10) / 30.0),
            }
            if include_open:
                row["open"] = open_price[(date, symbol)]
            for horizon in (1, 3, 5, 10):
                column = f"future_return_{horizon}d"
                if date_index + horizon < len(dates):
                    future = price[(dates[date_index + horizon], symbol)]
                    row[column] = future / price[(date, symbol)] - 1.0
                else:
                    row[column] = np.nan
            daily_rows.append(row)
        daily = pd.DataFrame(daily_rows)
        for horizon in (1, 3, 5, 10):
            returns = pd.to_numeric(daily[f"future_return_{horizon}d"], errors="coerce")
            daily[f"future_excess_return_{horizon}d"] = returns - returns.mean()
        rank_pct = pd.to_numeric(daily["future_return_5d"], errors="coerce").rank(
            ascending=False, pct=True, method="first"
        )
        daily["future_top30_5d"] = np.where(
            daily["future_return_5d"].notna(), rank_pct.le(0.30).astype(float), np.nan
        )
        rows.extend(daily.to_dict(orient="records"))
    return pd.DataFrame(rows)


class UnifiedModelEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = synthetic_research_frame(include_open=True)
        cls.calendar = pd.DatetimeIndex(
            pd.to_datetime(cls.frame["as_of_date"]).drop_duplicates().sort_values()
        )
        cls.full_config = UnifiedEvaluationConfig(
            mode="full",
            prediction_timing="after_close",
            start_date="2026-06-01",
            end_date="2026-07-17",
            initial_train_end="2026-05-29",
            minimum_symbols=55,
            min_train_samples=1000,
        )
        cls.full_evaluator = UnifiedModelEvaluator(cls.full_config)
        cls.full_oof, cls.full_audit = cls.full_evaluator.build_oof_predictions(cls.frame)
        cls.daily = cls.full_evaluator.daily_evaluation(cls.full_oof)
        cls.weekly, cls.weekly_skipped = cls.full_evaluator.weekly_evaluation(
            cls.full_oof, cls.frame
        )

        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.dataset_path = Path(cls.temp.name) / "synthetic.csv"
        cls.output_dir = Path(cls.temp.name) / "evaluation"
        cls.smoke_frame = cls.frame.drop(columns=["open"])
        cls.smoke_frame.to_csv(cls.dataset_path, index=False, encoding="utf-8-sig")
        cls.smoke_config = UnifiedEvaluationConfig(
            mode="smoke",
            prediction_timing="pre_open",
            case_date="2026-07-06",
            initial_train_end="2026-05-29",
            minimum_symbols=55,
            min_train_samples=1000,
        )
        cls.smoke_evaluator = UnifiedModelEvaluator(cls.smoke_config)
        cls.smoke_result = cls.smoke_evaluator.run(cls.dataset_path, cls.output_dir)
        cls.smoke_oof = pd.read_csv(
            cls.output_dir / "unified_oof_predictions.csv", encoding="utf-8-sig"
        )
        cls.smoke_daily = pd.read_csv(
            cls.output_dir / "daily_evaluation_by_date.csv", encoding="utf-8-sig"
        )
        cls.smoke_metadata = json.loads(
            (cls.output_dir / "unified_model_evaluation_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        cls.case_json = json.loads(
            (cls.output_dir / "cases" / "2026-07-06_pre_open.json").read_text(
                encoding="utf-8"
            )
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_01_oof_does_not_predict_initial_training_period(self):
        predictions = pd.to_datetime(self.full_oof["prediction_date"])
        self.assertTrue(predictions.gt(pd.Timestamp("2026-05-29")).all())

    def test_02_each_test_date_is_after_actual_train_end(self):
        predictions = pd.to_datetime(self.full_oof["prediction_date"])
        train_end = pd.to_datetime(self.full_oof["train_end_date"])
        self.assertTrue(predictions.gt(train_end).all())

    def test_03_immature_five_day_labels_are_purged(self):
        dates = pd.to_datetime(self.frame["as_of_date"])
        target = pd.to_numeric(self.frame["future_top30_5d"], errors="coerce")
        cutoff = pd.Timestamp("2026-05-29")
        mask = mature_training_mask(
            dates, target, "future_top30_5d", cutoff,
            max_sample_date=cutoff, trading_dates=self.calendar,
        )
        maturity = label_maturity_dates(dates.loc[mask], "future_top30_5d", self.calendar)
        self.assertTrue(maturity.le(cutoff).all())
        self.assertEqual(
            self.full_audit["leakage_check_summary"]["immature_training_label_count"], 0
        )

    def test_04_pre_open_uses_previous_trading_day_cutoff(self):
        oof = self.smoke_oof.copy()
        for prediction_date, feature_cutoff in oof[[
            "prediction_date", "feature_cutoff_date"
        ]].drop_duplicates().itertuples(index=False):
            position = self.calendar.get_loc(pd.Timestamp(prediction_date))
            self.assertEqual(pd.Timestamp(feature_cutoff), self.calendar[position - 1])

    def test_05_july_six_pre_open_excludes_same_day_features(self):
        self.assertEqual(self.case_json["actual_prediction_date"], "2026-07-06")
        self.assertEqual(self.case_json["feature_cutoff_date"], "2026-07-03")
        case = self.smoke_oof.loc[self.smoke_oof["prediction_date"].eq("2026-07-06")]
        self.assertTrue(case["as_of_date"].eq("2026-07-03").all())

    def test_05b_july_six_pre_open_labels_use_prediction_date_rows(self):
        case = self.smoke_oof.loc[
            self.smoke_oof["prediction_date"].eq("2026-07-06")
        ].set_index("symbol")
        prediction_rows = self.smoke_frame.loc[
            self.smoke_frame["as_of_date"].eq("2026-07-06")
        ].set_index("symbol")
        feature_rows = self.smoke_frame.loc[
            self.smoke_frame["as_of_date"].eq("2026-07-03")
        ].set_index("symbol")
        symbol = case.index[0]
        differs_from_feature = False
        for horizon in (1, 3, 5, 10):
            column = f"future_return_{horizon}d"
            self.assertAlmostEqual(
                float(case.loc[symbol, column]),
                float(prediction_rows.loc[symbol, column]),
                places=12,
            )
            differs_from_feature = differs_from_feature or not np.isclose(
                float(case.loc[symbol, column]), float(feature_rows.loc[symbol, column])
            )
        self.assertTrue(differs_from_feature)

    def test_05c_pre_open_daily_cohort_uses_prediction_date(self):
        row = self.smoke_daily.loc[
            self.smoke_daily["prediction_date"].eq("2026-07-06")
        ].iloc[0]
        self.assertEqual(row["prediction_date"], "2026-07-06")
        self.assertEqual(row["feature_cutoff_date"], "2026-07-03")
        self.assertEqual(row["as_of_date"], "2026-07-03")

    def test_05d_case_json_records_all_anchor_semantics(self):
        self.assertEqual(self.case_json["feature_anchor_date"], "2026-07-03")
        self.assertEqual(self.case_json["prediction_date"], "2026-07-06")
        self.assertEqual(self.case_json["evaluation_anchor_date"], "2026-07-06")
        self.assertEqual(self.case_json["evaluation_anchor_type"], "prediction_date_close")
        self.assertFalse(self.case_json["executable_open_return_available"])

    def test_05e_pre_open_without_open_has_explicit_warning(self):
        warning = (
            "input dataset has no open price; pre_open executable return is unavailable; "
            "reported horizon returns begin at prediction-date close"
        )
        self.assertIn(warning, self.case_json["warnings"])
        self.assertIn(warning, self.smoke_result["summary"]["warnings"])

    def test_06_top_buckets_are_cumulative(self):
        group = self.full_oof.loc[
            self.full_oof["as_of_date"].eq(self.full_oof["as_of_date"].min())
        ]
        self.assertEqual(int(group["top10_flag"].sum()), 10)
        self.assertEqual(int(group["top20_flag"].sum()), 20)
        self.assertEqual(int(group["top50_flag"].sum()), 50)
        self.assertTrue(group.loc[group["top10_flag"].eq(1), "top20_flag"].eq(1).all())
        self.assertTrue(group.loc[group["top20_flag"].eq(1), "top50_flag"].eq(1).all())

    def test_07_outside_top50_is_rank_greater_than_fifty(self):
        group = self.full_oof.loc[
            self.full_oof["as_of_date"].eq(self.full_oof["as_of_date"].min())
        ]
        self.assertTrue(group["outside_top50_flag"].eq(group["rank"].gt(50).astype(int)).all())
        self.assertEqual(int(group["outside_top50_flag"].sum()), 10)

    def test_08_daily_spearman_is_computed_within_date(self):
        date = self.daily["as_of_date"].iloc[0]
        group = self.full_oof.loc[self.full_oof["as_of_date"].eq(date)]
        expected = group["model_score"].corr(group["future_return_5d"], method="spearman")
        actual = self.daily.loc[self.daily["as_of_date"].eq(date), "daily_spearman_5d"].iloc[0]
        self.assertAlmostEqual(float(actual), float(expected), places=12)

    def test_09_each_date_is_one_daily_sample(self):
        self.assertEqual(len(self.daily), self.daily["prediction_date"].nunique())

    def test_10_week_end_is_actual_last_trading_day(self):
        for row in self.weekly.itertuples(index=False):
            week_end = pd.Timestamp(row.week_end_date)
            period_dates = self.calendar[self.calendar.to_period("W-SUN") == week_end.to_period("W-SUN")]
            self.assertEqual(week_end, period_dates.max())

    def test_11_weekly_evaluation_windows_do_not_overlap(self):
        periods = pd.to_datetime(self.weekly["next_week_first_date"]).dt.to_period("W-SUN")
        self.assertEqual(len(periods), periods.nunique())

    def test_12_full_and_short_weeks_are_classified(self):
        self.assertIn("full_week", set(self.weekly["week_type"]))
        self.assertIn("short_week", set(self.weekly["week_type"]))
        expected = np.where(
            self.weekly["next_week_trade_day_count"].eq(5), "full_week", "short_week"
        )
        self.assertTrue(self.weekly["week_type"].eq(expected).all())

    def test_13_open_to_close_uses_next_week_first_open(self):
        row = self.weekly.iloc[0]
        ranking = self.full_oof.loc[
            self.full_oof["as_of_date"].eq(row["week_end_date"])
        ].nsmallest(10, "rank")
        top_symbols = set(ranking["symbol"])
        first = self.frame.loc[
            self.frame["as_of_date"].eq(row["next_week_first_date"])
            & self.frame["symbol"].isin(top_symbols), ["symbol", "open"]
        ]
        last = self.frame.loc[
            self.frame["as_of_date"].eq(row["next_week_last_date"])
            & self.frame["symbol"].isin(top_symbols), ["symbol", "current_price"]
        ]
        expected = last.merge(first, on="symbol")
        value = (expected["current_price"] / expected["open"] - 1.0).mean()
        self.assertAlmostEqual(float(row["top10_open_to_close_return"]), float(value), places=12)

    def test_14_close_to_close_uses_week_end_close(self):
        row = self.weekly.iloc[0]
        ranking = self.full_oof.loc[
            self.full_oof["as_of_date"].eq(row["week_end_date"])
        ].nsmallest(10, "rank")
        top_symbols = set(ranking["symbol"])
        base = self.frame.loc[
            self.frame["as_of_date"].eq(row["week_end_date"])
            & self.frame["symbol"].isin(top_symbols), ["symbol", "current_price"]
        ].rename(columns={"current_price": "base"})
        last = self.frame.loc[
            self.frame["as_of_date"].eq(row["next_week_last_date"])
            & self.frame["symbol"].isin(top_symbols), ["symbol", "current_price"]
        ].rename(columns={"current_price": "last"})
        expected = last.merge(base, on="symbol")
        value = (expected["last"] / expected["base"] - 1.0).mean()
        self.assertAlmostEqual(float(row["top10_close_to_close_return"]), float(value), places=12)

    def test_15_prediction_keys_are_unique(self):
        duplicate_count = self.full_oof.duplicated(
            ["prediction_date", "symbol", "prediction_timing"]
        ).sum()
        self.assertEqual(int(duplicate_count), 0)

    def test_16_same_input_and_seed_are_deterministic(self):
        repeated, _ = self.smoke_evaluator.build_oof_predictions(self.smoke_frame)
        expected = self.smoke_oof.sort_values(["prediction_date", "symbol"])["model_score"].to_numpy()
        actual = repeated.sort_values(["prediction_date", "symbol"])["model_score"].to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test_17_fixed_universe_warning_is_written(self):
        summary = self.smoke_result["summary"]
        self.assertEqual(summary["universe_mode"], "fixed_liquid500")
        self.assertFalse(summary["point_in_time_universe"])
        for warning in UNIVERSE_WARNINGS:
            self.assertIn(warning, summary["warnings"])

    def test_18_historical_replay_is_isolated_from_business_outputs(self):
        self.assertEqual(self.case_json["evaluation_source"], "historical_replay")
        self.assertTrue(all(value == 0 for value in self.case_json["leakage_checks"].values()))
        names = {path.name for path in self.output_dir.rglob("*") if path.is_file()}
        forbidden = {
            "ml_shadow_history.csv", "recommendation_tracking", "signal_feedback",
            "positions", "candidate_pool",
        }
        self.assertTrue(names.isdisjoint(forbidden))
        required = {
            "unified_model_evaluation_summary.json",
            "unified_model_evaluation_metadata.json",
            "unified_oof_predictions.csv",
            "daily_evaluation_by_date.csv",
            "weekly_evaluation_by_week.csv",
            "horizon_comparison.csv",
            "regime_comparison.csv",
            "2026-07-06_pre_open.json",
            "2026-07-06_pre_open.csv",
        }
        self.assertTrue(required.issubset(names))
        self.assertEqual(self.smoke_result["oof_date_count"], 3)
        self.assertEqual(self.smoke_result["oof_rows"], 180)

    def test_19_missing_open_leaves_executable_weekly_returns_empty(self):
        without_open = self.frame.drop(columns=["open"])
        weekly, skipped = self.full_evaluator.weekly_evaluation(self.full_oof, without_open)
        self.assertTrue(weekly["top10_open_to_close_return"].isna().all())
        self.assertIn("weekly_open_to_close: input dataset has no open column", skipped)

    def test_20_cli_accepts_required_unified_options(self):
        args = build_parser().parse_args([
            "--dataset", "synthetic.csv",
            "--target", "future_top30_5d",
            "--output-dir", "evaluation",
            "--mode", "smoke",
            "--case-date", "2026-07-06",
            "--prediction-timing", "pre_open",
            "--top-k", "10", "20", "50",
            "--minimum-symbols", "55",
            "--random-seed", "42",
            "--reuse-oof",
            "--overwrite",
        ])
        self.assertEqual(args.mode, "smoke")
        self.assertEqual(args.top_k, [10, 20, 50])
        self.assertTrue(args.reuse_oof)
        self.assertTrue(args.overwrite)

    def test_21_cli_smoke_runs_end_to_end(self):
        cli_output = Path(self.temp.name) / "cli_evaluation"
        result = subprocess.run(
            [
                sys.executable,
                "-m", "scripts.run_unified_model_evaluation",
                "--dataset", str(self.dataset_path),
                "--output-dir", str(cli_output),
                "--mode", "smoke",
                "--case-date", "2026-07-06",
                "--prediction-timing", "pre_open",
                "--initial-train-end", "2026-05-29",
                "--min-train-samples", "1000",
                "--minimum-symbols", "55",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("oof_dates: 3", result.stdout)
        self.assertIn("oof_rows: 180", result.stdout)
        self.assertTrue((cli_output / "unified_model_evaluation_summary.json").exists())

    def test_22_reuse_rejects_changed_dataset_hash(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            dataset, output = self._copy_reuse_fixture(Path(directory))
            changed = pd.read_csv(dataset, encoding="utf-8-sig")
            changed.loc[0, "feature_alpha"] = float(changed.loc[0, "feature_alpha"]) + 0.5
            changed.to_csv(dataset, index=False, encoding="utf-8-sig")
            with self.assertRaisesRegex(
                ValueError, r"dataset_signature\.dataset_hash.*without --reuse-oof"
            ):
                self.smoke_evaluator.run(dataset, output, reuse_oof=True)

    def test_23_reuse_rejects_changed_initial_train_end(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            dataset, output = self._copy_reuse_fixture(Path(directory))
            evaluator = UnifiedModelEvaluator(replace(
                self.smoke_config, initial_train_end="2026-05-28"
            ))
            with self.assertRaisesRegex(
                ValueError, r"oof_config\.initial_train_end.*without --reuse-oof"
            ):
                evaluator.run(dataset, output, reuse_oof=True)

    def test_24_reuse_rejects_changed_prediction_timing(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            dataset, output = self._copy_reuse_fixture(Path(directory))
            evaluator = UnifiedModelEvaluator(replace(
                self.smoke_config, prediction_timing="after_close"
            ))
            with self.assertRaisesRegex(
                ValueError, r"oof_config\.prediction_timing.*without --reuse-oof"
            ):
                evaluator.run(dataset, output, reuse_oof=True)

    def test_25_after_close_keeps_same_feature_and_evaluation_anchor(self):
        row = self.full_oof.iloc[0]
        self.assertEqual(row["feature_cutoff_date"], row["prediction_date"])
        self.assertEqual(row["evaluation_anchor_date"], row["prediction_date"])
        source = self.frame.loc[
            self.frame["as_of_date"].eq(row["prediction_date"])
            & self.frame["symbol"].eq(row["symbol"])
        ].iloc[0]
        for horizon in (1, 3, 5, 10):
            column = f"future_return_{horizon}d"
            self.assertAlmostEqual(float(row[column]), float(source[column]), places=12)

    def test_26_matching_oof_metadata_can_be_reused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            dataset, output = self._copy_reuse_fixture(Path(directory))
            result = self.smoke_evaluator.run(dataset, output, reuse_oof=True)
            self.assertEqual(result["oof_date_count"], 3)
            self.assertEqual(result["oof_rows"], 180)

    def test_27_metadata_contains_reuse_signature_fields(self):
        self.assertIn("dataset_signature", self.smoke_metadata)
        self.assertIn("oof_config", self.smoke_metadata)
        self.assertIn("purge_version", self.smoke_metadata)
        expected = {
            "target", "prediction_timing", "start_date", "end_date",
            "initial_train_end", "min_train_samples", "minimum_symbols", "top_k",
            "purge_method", "purge_version", "feature_columns", "feature_count",
        }
        self.assertTrue(expected.issubset(self.smoke_metadata["oof_config"]))

    def test_28_trained_windows_record_ordered_features_and_full_model_parameters(self):
        trained = [
            window
            for window in self.full_audit["walk_forward_windows"]
            if window.get("status") == "trained"
        ]
        self.assertGreater(len(trained), 0)
        for window in trained:
            self.assertEqual(window["model_type"], "logistic")
            self.assertEqual(window["feature_count"], len(window["feature_columns"]))
            self.assertGreater(window["feature_count"], 0)
            self.assertEqual(len(window["feature_columns"]), len(set(window["feature_columns"])))
            parameters = window["model_parameters"]
            for key in ("C", "class_weight", "max_iter", "random_state", "solver"):
                self.assertIn(key, parameters)

    def test_29_atomic_failure_preserves_existing_oof_summary_and_metadata(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            dataset, output = self._copy_reuse_fixture(Path(directory))
            protected = {
                name: output / name
                for name in (
                    "unified_oof_predictions.csv",
                    "unified_model_evaluation_summary.json",
                    "unified_model_evaluation_metadata.json",
                )
            }
            before = {name: path.read_bytes() for name, path in protected.items()}
            with patch(
                "src.ml.shadow_manifest.os.replace", side_effect=OSError("replace failed")
            ):
                with self.assertRaises(OSError):
                    self.smoke_evaluator.run(dataset, output)
            for name, path in protected.items():
                self.assertEqual(path.read_bytes(), before[name])
            self.assertEqual(list(output.rglob("*.tmp")), [])

    def test_30_atomic_outputs_keep_bom_columns_rows_and_numeric_values(self):
        csv_names = (
            "unified_oof_predictions.csv",
            "daily_evaluation_by_date.csv",
            "weekly_evaluation_by_week.csv",
            "horizon_comparison.csv",
            "regime_comparison.csv",
        )
        for name in csv_names:
            path = self.output_dir / name
            content = path.read_bytes()
            self.assertTrue(content.startswith(b"\xef\xbb\xbf"))
            if content[3:].strip():
                frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
                self.assertGreater(len(frame.columns), 0)
        self.assertEqual(
            self.smoke_oof["rank"].tolist(),
            pd.to_numeric(self.smoke_oof["rank"], errors="raise").tolist(),
        )
        self.assertEqual(list(self.output_dir.rglob("*.tmp")), [])

    def _copy_reuse_fixture(self, directory: Path) -> tuple[Path, Path]:
        dataset = directory / "synthetic.csv"
        output = directory / "evaluation"
        shutil.copy2(self.dataset_path, dataset)
        shutil.copytree(self.output_dir, output)
        return dataset, output


if __name__ == "__main__":
    unittest.main()
