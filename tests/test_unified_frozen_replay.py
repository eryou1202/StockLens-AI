from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.ml.unified_failure_diagnostics import MonthlyModelArtifact
from src.ml.unified_frozen_replay import (
    FrozenCoefficientJulyReplay,
    FrozenCoefficientReplayConfig,
)


class FakeModel:
    def __init__(self, coefficients: list[float]) -> None:
        self.coef_ = np.asarray([coefficients], dtype=float)
        self.intercept_ = np.asarray([0.0])

    @staticmethod
    def get_params(deep: bool = False) -> dict[str, object]:
        del deep
        return {"max_iter": 2000, "class_weight": "balanced", "random_state": 42}


class FakeTransformer:
    def __init__(
        self,
        *,
        fill_value: float = 0.0,
        offset: float = 0.0,
        multiplier: float = 1.0,
    ) -> None:
        self.fill_value = fill_value
        self.offset = offset
        self.multiplier = multiplier
        self.seen_matrices: list[np.ndarray] = []

    def transform(self, features: object) -> np.ndarray:
        if isinstance(features, pd.DataFrame):
            values = features.fillna(self.fill_value).to_numpy(float)
        else:
            values = np.nan_to_num(
                np.asarray(features, dtype=float), nan=self.fill_value
            )
        self.seen_matrices.append(values.copy())
        return (values + self.offset) * self.multiplier


class FakePipeline:
    def __init__(
        self,
        coefficients: list[float],
        *,
        imputer_fill: float = 0.0,
        imputer_offset: float = 0.0,
        scaler_offset: float = 0.0,
        scaler_multiplier: float = 1.0,
    ) -> None:
        self.named_steps = {
            "imputer": FakeTransformer(
                fill_value=imputer_fill, offset=imputer_offset
            ),
            "scaler": FakeTransformer(
                offset=scaler_offset, multiplier=scaler_multiplier
            ),
            "model": FakeModel(coefficients),
        }
        self.raw_inputs: list[pd.DataFrame] = []

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "FakePipeline":
        del target
        if self.named_steps["model"].coef_.shape[1] != features.shape[1]:
            self.named_steps["model"].coef_ = np.ones((1, features.shape[1]), dtype=float)
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        self.raw_inputs.append(features.copy(deep=True))
        values = self.named_steps["imputer"].transform(features)
        values = self.named_steps["scaler"].transform(values)
        coefficients = self.named_steps["model"].coef_[0]
        logits = values @ coefficients + self.named_steps["model"].intercept_[0]
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - probabilities, probabilities])


def replay_inputs() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    dates = pd.bdate_range("2026-07-01", "2026-07-20")
    symbols = [f"{index:06d}.SZ" for index in range(1, 61)]
    dataset_rows: list[dict[str, object]] = []
    oof_rows: list[dict[str, object]] = []
    for date_position, date in enumerate(dates):
        mature = date_position < 9
        for symbol_position, symbol in enumerate(symbols):
            alpha = (59 - symbol_position) / 10.0 - 3.0
            beta = ((symbol_position * 7 + date_position) % 17) / 10.0 - 0.8
            future_return = alpha / 100.0 if mature else np.nan
            dataset_rows.append({
                "as_of_date": date.date().isoformat(),
                "symbol": symbol,
                "alpha": alpha,
                "beta": beta,
                "future_top30_5d": float(symbol_position < 18) if mature else np.nan,
                "future_return_5d": future_return,
                "label_error": None,
            })
            oof_rows.append({
                "as_of_date": date.date().isoformat(),
                "prediction_date": date.date().isoformat(),
                "prediction_timing": "after_close",
                "symbol": symbol,
                "rank": symbol_position + 1,
                "model_score": 1.0 - symbol_position / 100.0,
                "future_return_5d": future_return,
                "future_excess_return_5d": future_return,
            })
    return pd.DataFrame(dataset_rows), pd.DataFrame(oof_rows), ["alpha", "beta"]


def training_dataset() -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-02", "2026-07-20")
    symbols = [f"{index:06d}.SZ" for index in range(1, 61)]
    rows: list[dict[str, object]] = []
    for date_position, date in enumerate(dates):
        for symbol_position, symbol in enumerate(symbols):
            row = {
                "as_of_date": date.date().isoformat(),
                "symbol": symbol,
                "alpha": float(symbol_position + date_position / 100.0),
                "future_top30_5d": float(symbol_position < 18),
            }
            for horizon in (1, 3, 5, 10):
                row[f"future_return_{horizon}d"] = float(symbol_position) / 1000.0
            rows.append(row)
    return pd.DataFrame(rows)


def artifact(
    month: str,
    coefficients: list[float],
    features: list[str],
    **pipeline_kwargs: float,
) -> MonthlyModelArtifact:
    cutoff = "2026-05-29" if month == "2026-06" else "2026-06-30"
    train_end = "2026-05-22" if month == "2026-06" else "2026-06-23"
    return MonthlyModelArtifact(
        month=month,
        pipeline=FakePipeline(coefficients, **pipeline_kwargs),
        feature_columns=list(features),
        metadata={
            "model_month": month,
            "train_start_date": "2026-01-02",
            "train_end_date": train_end,
            "label_maturity_cutoff": cutoff,
            "purge_method": "trading-calendar label maturity",
            "purge_version": "v1",
            "feature_columns": list(features),
            "logistic_parameters": {"random_state": 42},
            "dataset_hash": "synthetic",
        },
    )


class FrozenCoefficientReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset, cls.oof, cls.features = replay_inputs()
        cls.replay = FrozenCoefficientJulyReplay(FrozenCoefficientReplayConfig())

    def _models(
        self,
        june_coefficients: list[float] | None = None,
        july_coefficients: list[float] | None = None,
    ) -> tuple[MonthlyModelArtifact, MonthlyModelArtifact]:
        return (
            artifact("2026-06", june_coefficients or [1.0, 0.0], self.features),
            artifact("2026-07", july_coefficients or [0.8, 0.2], self.features),
        )

    def test_01_both_models_receive_identical_locked_july_matrix(self) -> None:
        june, july = self._models()
        result = self.replay.analyze(self.oof, self.dataset, june, july)
        audit = result["summary"]["locked_sample_audit"]
        self.assertTrue(audit["same_raw_feature_matrix_used_by_both_models"])
        self.assertTrue(audit["same_feature_column_order"])
        self.assertTrue(audit["same_prediction_rows"])
        self.assertEqual(
            audit["june_raw_feature_matrix_hash"],
            audit["july_raw_feature_matrix_hash"],
        )
        self.assertEqual(
            audit["june_prediction_row_order_hash"],
            audit["july_prediction_row_order_hash"],
        )
        self.assertEqual(
            audit["june_raw_feature_row_count"],
            audit["july_raw_feature_row_count"],
        )
        assert_frame_equal(june.pipeline.raw_inputs[0], july.pipeline.raw_inputs[0])
        self.assertEqual(len(june.pipeline.named_steps["imputer"].seen_matrices), 1)
        self.assertEqual(len(june.pipeline.named_steps["scaler"].seen_matrices), 1)
        self.assertEqual(len(july.pipeline.named_steps["imputer"].seen_matrices), 1)
        self.assertEqual(len(july.pipeline.named_steps["scaler"].seen_matrices), 1)
        self.assertIsNot(
            june.pipeline.named_steps["imputer"], july.pipeline.named_steps["imputer"]
        )
        self.assertIsNot(
            june.pipeline.named_steps["scaler"], july.pipeline.named_steps["scaler"]
        )
        self.assertEqual(
            result["summary"]["comparison_type"],
            "full_monthly_pipeline_counterfactual",
        )
        self.assertNotIn("common_standardized_matrix_hash", audit)

    def test_02_june_window_boundaries_come_from_walk_forward(self) -> None:
        models = self.replay.rebuild_models(
            training_dataset(),
            {
                "target": "future_top30_5d",
                "prediction_timing": "after_close",
                "oof_config": {
                    "initial_train_end": "2026-05-15",
                    "min_train_samples": 100,
                    "minimum_symbols": 60,
                },
            },
            pipeline_factory=lambda: FakePipeline([1.0]),
            dataset_hash="synthetic",
        )
        metadata = models["2026-06"].metadata
        self.assertEqual(metadata["first_prediction_date"], "2026-06-01")
        self.assertEqual(metadata["label_maturity_cutoff"], "2026-05-29")
        self.assertEqual(metadata["train_end_date"], "2026-05-22")

    def test_03_july_window_boundaries_come_from_walk_forward(self) -> None:
        models = self.replay.rebuild_models(
            training_dataset(),
            {
                "target": "future_top30_5d",
                "prediction_timing": "after_close",
                "oof_config": {
                    "initial_train_end": "2026-05-15",
                    "min_train_samples": 100,
                    "minimum_symbols": 60,
                },
            },
            pipeline_factory=lambda: FakePipeline([1.0]),
            dataset_hash="synthetic",
        )
        metadata = models["2026-07"].metadata
        self.assertEqual(metadata["first_prediction_date"], "2026-07-01")
        self.assertEqual(metadata["label_maturity_cutoff"], "2026-06-30")
        self.assertEqual(metadata["train_end_date"], "2026-06-23")

    def test_04_models_use_same_label_maturity_purge(self) -> None:
        models = self.replay.rebuild_models(
            training_dataset(),
            {
                "target": "future_top30_5d",
                "prediction_timing": "after_close",
                "oof_config": {
                    "initial_train_end": "2026-05-15",
                    "min_train_samples": 100,
                    "minimum_symbols": 60,
                },
            },
            pipeline_factory=lambda: FakePipeline([1.0]),
        )
        june = models["2026-06"].metadata
        july = models["2026-07"].metadata
        self.assertEqual(june["purge_method"], july["purge_method"])
        self.assertEqual(june["purge_version"], july["purge_version"])
        self.assertLessEqual(
            june["maximum_training_label_maturity_date"], june["label_maturity_cutoff"]
        )
        self.assertLessEqual(
            july["maximum_training_label_maturity_date"], july["label_maturity_cutoff"]
        )

    def test_05_model_feature_column_order_is_identical(self) -> None:
        june, july = self._models()
        self.assertEqual(june.feature_columns, july.feature_columns)
        mismatched = artifact("2026-07", [1.0, 0.0], list(reversed(self.features)))
        with self.assertRaisesRegex(ValueError, "order differs"):
            self.replay.analyze(self.oof, self.dataset, june, mismatched)

    def test_06_topk_groups_are_cumulative_and_correct(self) -> None:
        june, july = self._models()
        predictions = self.replay.analyze(
            self.oof, self.dataset, june, july
        )["predictions"]
        first_date = predictions["prediction_date"].min()
        group = predictions.loc[predictions["prediction_date"].eq(first_date)]
        for prefix in ("june", "july"):
            self.assertEqual(group[f"{prefix}_top10_flag"].sum(), 10)
            self.assertEqual(group[f"{prefix}_top20_flag"].sum(), 20)
            self.assertEqual(group[f"{prefix}_top50_flag"].sum(), 50)

    def test_07_rank_spearman_and_jaccard_are_correct(self) -> None:
        june, july = self._models([1.0, 0.0], [1.0, 0.0])
        by_date = self.replay.analyze(self.oof, self.dataset, june, july)["by_date"]
        self.assertTrue(np.allclose(by_date["rank_spearman_june_vs_july"], 1.0))
        self.assertTrue(np.allclose(by_date["top20_jaccard"], 1.0))
        self.assertTrue((by_date["top20_overlap_count"] == 20).all())

    def test_08_only_mature_dates_enter_return_summary(self) -> None:
        june, july = self._models()
        result = self.replay.analyze(self.oof, self.dataset, june, july)
        self.assertEqual(result["summary"]["all_mature_dates"]["valid_date_count"], 9)
        self.assertEqual(result["by_date"]["valid_5d_label"].sum(), 9)

    def test_09_non_overlapping_cohorts_use_positions_zero_five_ten(self) -> None:
        june, july = self._models()
        result = self.replay.analyze(self.oof, self.dataset, june, july)
        selected = result["by_date"].index[
            result["by_date"]["non_overlapping_cohort"]
        ].tolist()
        self.assertEqual(selected, [0, 5, 10])
        self.assertEqual(
            result["summary"]["non_overlapping_dates"]["valid_date_count"], 2
        )

    def test_10_identical_pipelines_produce_identical_rankings(self) -> None:
        june, july = self._models([0.7, -0.2], [0.7, -0.2])
        predictions = self.replay.analyze(
            self.oof, self.dataset, june, july
        )["predictions"]
        self.assertTrue(
            predictions["june_model_rank"].equals(predictions["july_model_rank"])
        )
        self.assertTrue(np.allclose(
            predictions["june_model_score"], predictions["july_model_score"]
        ))

    def test_11_retraining_effect_rules_classify_expected_cases(self) -> None:
        base = {
            "valid_date_count": 5,
            "avg_rank_spearman": 0.95,
            "avg_top20_jaccard": 0.80,
            "june_top20_avg_excess": -0.03,
            "july_top20_avg_excess": -0.035,
            "aggregate_top20_direction_consistent": True,
        }
        negligible = self.replay.classify_retraining_effect(base, base)
        self.assertEqual(negligible["retraining_effect"], "negligible")
        harmful_all = {
            **base,
            "avg_rank_spearman": 0.70,
            "avg_top20_jaccard": 0.40,
            "june_top20_avg_excess": 0.03,
            "july_top20_avg_excess": -0.01,
        }
        harmful = self.replay.classify_retraining_effect(harmful_all, harmful_all)
        self.assertEqual(harmful["retraining_effect"], "harmful")
        helpful_all = {
            **harmful_all,
            "june_top20_avg_excess": -0.02,
            "july_top20_avg_excess": 0.03,
        }
        helpful = self.replay.classify_retraining_effect(helpful_all, helpful_all)
        self.assertEqual(helpful["retraining_effect"], "helpful_but_insufficient")

    def test_12_replay_does_not_modify_oof_shadow_database_or_dataset(self) -> None:
        june, july = self._models()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            files = {
                "dataset": root / "dataset.csv",
                "oof": root / "oof.csv",
                "shadow": root / "shadow.csv",
                "database": root / "formal.db",
            }
            self.dataset.to_csv(files["dataset"], index=False, encoding="utf-8-sig")
            self.oof.to_csv(files["oof"], index=False, encoding="utf-8-sig")
            files["shadow"].write_bytes(b"shadow-history\n")
            files["database"].write_bytes(b"sqlite-placeholder\n")
            before = {name: path.read_bytes() for name, path in files.items()}
            analysis = self.replay.analyze(self.oof, self.dataset, june, july)
            self.replay.write_outputs(root / "replay", analysis)
            for name, path in files.items():
                self.assertEqual(before[name], path.read_bytes())

    def test_13_identical_inputs_are_deterministic(self) -> None:
        june_a, july_a = self._models()
        june_b, july_b = self._models()
        first = self.replay.analyze(self.oof, self.dataset, june_a, july_a)
        second = self.replay.analyze(self.oof, self.dataset, june_b, july_b)
        assert_frame_equal(first["by_date"], second["by_date"])
        assert_frame_equal(first["predictions"], second["predictions"])
        self.assertEqual(first["summary"], second["summary"])

    def test_14_each_model_score_uses_its_own_fitted_preprocessing(self) -> None:
        dataset = self.dataset.copy(deep=True)
        dataset.loc[dataset.index[0], "beta"] = np.nan
        june_kwargs = {
            "imputer_fill": 2.5,
            "imputer_offset": 0.3,
            "scaler_offset": -0.4,
            "scaler_multiplier": 1.7,
        }
        july_kwargs = {
            "imputer_fill": -3.0,
            "imputer_offset": -0.2,
            "scaler_offset": 0.6,
            "scaler_multiplier": 0.25,
        }
        coefficients = [0.2, -0.1]
        june = artifact("2026-06", coefficients, self.features, **june_kwargs)
        july = artifact("2026-07", coefficients, self.features, **july_kwargs)
        locked = self.replay.prepare_locked_july_rows(
            self.oof, dataset, self.features
        )
        raw_features = self.replay.preprocessor.numeric_frame(locked, self.features)
        expected_june_pipeline = FakePipeline(coefficients, **june_kwargs)
        expected_june_scores = expected_june_pipeline.predict_proba(
            raw_features.copy(deep=True)
        )[:, 1]
        expected_july_pipeline = FakePipeline(coefficients, **july_kwargs)
        expected_july_scores = expected_july_pipeline.predict_proba(
            raw_features.copy(deep=True)
        )[:, 1]
        shared_july_space_pipeline = FakePipeline(coefficients, **july_kwargs)
        wrong_shared_space_scores = shared_july_space_pipeline.predict_proba(
            raw_features.copy(deep=True)
        )[:, 1]

        predictions = self.replay.analyze(
            self.oof, dataset, june, july
        )["predictions"]
        expected = locked[["prediction_date", "symbol"]].copy()
        expected["prediction_date"] = pd.to_datetime(
            expected["prediction_date"]
        ).dt.date.astype(str)
        expected["expected_june_score"] = expected_june_scores
        expected["expected_july_score"] = expected_july_scores
        expected["wrong_shared_space_score"] = wrong_shared_space_scores
        compared = predictions.merge(
            expected, on=["prediction_date", "symbol"], validate="one_to_one"
        )

        self.assertTrue(np.allclose(
            compared["june_model_score"], compared["expected_june_score"]
        ))
        self.assertTrue(np.allclose(
            compared["july_model_score"], compared["expected_july_score"]
        ))
        self.assertFalse(np.allclose(
            compared["june_model_score"], compared["wrong_shared_space_score"]
        ))


if __name__ == "__main__":
    unittest.main()
