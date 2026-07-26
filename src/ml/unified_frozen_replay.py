from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.ml.ml_preprocess import MLPreprocessor
from src.ml.shadow_manifest import file_sha256
from src.ml.unified_failure_diagnostics import (
    FailureDiagnosticsConfig,
    MonthlyModelArtifact,
    UnifiedFailureDiagnostics,
)
from src.ml.unified_model_evaluation import UnifiedModelEvaluator


@dataclass(frozen=True)
class FrozenCoefficientReplayConfig:
    failure_start: str = "2026-07-01"
    failure_end: str = "2026-07-20"
    reference_model_month: str = "2026-06"
    failure_model_month: str = "2026-07"
    top_k: tuple[int, ...] = (10, 20, 50)

    def validate(self) -> None:
        if pd.Timestamp(self.failure_start) > pd.Timestamp(self.failure_end):
            raise ValueError("failure_start must not be after failure_end")
        if self.reference_model_month == self.failure_model_month:
            raise ValueError("reference and failure model months must differ")
        if tuple(sorted(set(self.top_k))) != (10, 20, 50):
            raise ValueError("top_k must contain cumulative thresholds 10, 20, and 50")


class FrozenCoefficientJulyReplay:
    OUTPUT_NAMES = {
        "by_date": "frozen_coefficient_replay_by_date.csv",
        "predictions": "frozen_coefficient_replay_predictions.csv",
        "summary": "frozen_coefficient_replay_summary.json",
    }

    def __init__(self, config: FrozenCoefficientReplayConfig | None = None) -> None:
        self.config = config or FrozenCoefficientReplayConfig()
        self.config.validate()
        self.preprocessor = MLPreprocessor()
        self.diagnostics = UnifiedFailureDiagnostics(FailureDiagnosticsConfig(
            failure_start=self.config.failure_start,
            failure_end=self.config.failure_end,
        ))

    @staticmethod
    def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
        if column not in frame.columns:
            return pd.Series(np.nan, index=frame.index, dtype=float)
        return pd.to_numeric(frame[column], errors="coerce")

    @staticmethod
    def _mean(values: pd.Series) -> float | None:
        valid = pd.to_numeric(values, errors="coerce").dropna()
        return None if valid.empty else float(valid.mean())

    @staticmethod
    def _positive_rate(values: pd.Series) -> float | None:
        valid = pd.to_numeric(values, errors="coerce").dropna()
        return None if valid.empty else float(valid.gt(0).mean())

    @staticmethod
    def _correlation(left: pd.Series, right: pd.Series) -> float | None:
        paired = pd.DataFrame({
            "left": pd.to_numeric(left, errors="coerce"),
            "right": pd.to_numeric(right, errors="coerce"),
        }).dropna()
        if len(paired) < 2 or paired["left"].nunique() < 2 or paired["right"].nunique() < 2:
            return None
        value = paired["left"].corr(paired["right"])
        return None if pd.isna(value) else float(value)

    @staticmethod
    def _spearman(left: pd.Series, right: pd.Series) -> float | None:
        paired = pd.DataFrame({
            "left": pd.to_numeric(left, errors="coerce"),
            "right": pd.to_numeric(right, errors="coerce"),
        }).dropna()
        if len(paired) < 2:
            return None
        return FrozenCoefficientJulyReplay._correlation(
            paired["left"].rank(method="average"),
            paired["right"].rank(method="average"),
        )

    @staticmethod
    def _json_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): FrozenCoefficientJulyReplay._json_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [FrozenCoefficientJulyReplay._json_value(item) for item in value]
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return None if np.isnan(value) else float(value)
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        if value is None:
            return None
        if not isinstance(value, (str, bytes)) and pd.isna(value):
            return None
        return value

    @classmethod
    def _write_json(cls, path: Path, payload: dict[str, Any]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(cls._json_value(payload), handle, ensure_ascii=False, indent=2)

    @staticmethod
    def _matrix_hash(frame: pd.DataFrame) -> str:
        hashes = pd.util.hash_pandas_object(frame, index=True).to_numpy(np.uint64)
        return hashlib.sha256(hashes.tobytes()).hexdigest()

    def rebuild_models(
        self,
        dataset: pd.DataFrame,
        metadata: dict[str, Any],
        *,
        pipeline_factory: Callable[[], Any] | None = None,
        dataset_hash: str | None = None,
    ) -> dict[str, MonthlyModelArtifact]:
        return self.diagnostics.rebuild_monthly_models(
            dataset,
            metadata,
            months=(self.config.reference_model_month, self.config.failure_model_month),
            pipeline_factory=pipeline_factory,
            dataset_hash=dataset_hash,
        )

    def prepare_locked_july_rows(
        self,
        oof: pd.DataFrame,
        dataset: pd.DataFrame,
        feature_columns: list[str],
    ) -> pd.DataFrame:
        joined, safe_features = self.diagnostics.prepare_analysis_frame(
            oof, dataset, feature_columns
        )
        if safe_features != feature_columns:
            missing = [feature for feature in feature_columns if feature not in safe_features]
            raise ValueError(f"locked feature columns unavailable or unsafe: {missing}")
        dates = pd.to_datetime(joined["prediction_date"], errors="coerce").dt.normalize()
        locked = joined.loc[dates.between(
            pd.Timestamp(self.config.failure_start),
            pd.Timestamp(self.config.failure_end),
        )].copy()
        if locked.empty:
            raise ValueError("no locked July feature rows in requested replay range")
        if "prediction_timing" in locked.columns:
            timing = set(locked["prediction_timing"].dropna().astype(str))
            if timing and timing != {"after_close"}:
                raise ValueError(f"frozen replay requires after_close feature rows, found {timing}")
        duplicate_count = int(locked.duplicated(["prediction_date", "symbol"]).sum())
        if duplicate_count:
            raise ValueError(f"locked replay rows contain {duplicate_count} duplicate keys")
        return locked.sort_values(["prediction_date", "symbol"], kind="stable").reset_index(drop=True)

    @staticmethod
    def _assign_ranks(frame: pd.DataFrame, score_column: str, prefix: str) -> None:
        ordered = frame.sort_values(
            ["prediction_date", score_column, "symbol"],
            ascending=[True, False, True],
            kind="stable",
        )
        ranks = ordered.groupby("prediction_date", sort=False).cumcount() + 1
        frame.loc[ordered.index, f"{prefix}_model_rank"] = ranks.to_numpy(int)
        frame[f"{prefix}_model_rank"] = frame[f"{prefix}_model_rank"].astype(int)
        for top_k in (10, 20, 50):
            frame[f"{prefix}_top{top_k}_flag"] = frame[
                f"{prefix}_model_rank"
            ].le(top_k).astype(int)

    def score_locked_rows(
        self,
        locked: pd.DataFrame,
        june_model: MonthlyModelArtifact,
        july_model: MonthlyModelArtifact,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        if june_model.feature_columns != july_model.feature_columns:
            raise ValueError("June and July feature column order differs")
        features = list(june_model.feature_columns)
        missing = [feature for feature in features if feature not in locked.columns]
        if missing:
            raise ValueError(f"locked July rows are missing model features: {missing}")
        matrix = self.preprocessor.numeric_frame(locked, features)
        june_input = matrix.copy(deep=True)
        july_input = matrix.copy(deep=True)
        june_matrix_hash = self._matrix_hash(june_input)
        july_matrix_hash = self._matrix_hash(july_input)
        same_feature_matrix = bool(
            june_input.columns.equals(july_input.columns)
            and june_input.index.equals(july_input.index)
            and june_matrix_hash == july_matrix_hash
        )
        if not same_feature_matrix:
            raise ValueError("June and July pipelines did not receive the same raw feature matrix")

        june_prediction_rows = locked[["prediction_date", "symbol"]].copy()
        july_prediction_rows = locked[["prediction_date", "symbol"]].copy()
        for prediction_rows in (june_prediction_rows, july_prediction_rows):
            prediction_rows["prediction_date"] = pd.to_datetime(
                prediction_rows["prediction_date"], errors="coerce"
            ).dt.date.astype(str)
        june_prediction_row_hash = self._matrix_hash(june_prediction_rows)
        july_prediction_row_hash = self._matrix_hash(july_prediction_rows)
        same_prediction_rows = bool(
            june_prediction_rows.equals(july_prediction_rows)
            and june_prediction_row_hash == july_prediction_row_hash
        )
        if not same_prediction_rows:
            raise ValueError("June and July pipelines did not receive the same prediction rows")

        def pipeline_score(artifact: MonthlyModelArtifact, raw_features: pd.DataFrame) -> np.ndarray:
            steps = getattr(artifact.pipeline, "named_steps", {})
            if not {"imputer", "scaler", "model"}.issubset(steps):
                raise ValueError(
                    f"{artifact.month} model pipeline must contain imputer, scaler, and model steps"
                )
            probabilities = np.asarray(
                artifact.pipeline.predict_proba(raw_features), dtype=float
            )
            if probabilities.ndim != 2 or probabilities.shape != (len(raw_features), 2):
                raise ValueError(
                    f"{artifact.month} model predict_proba returned an unexpected shape"
                )
            return probabilities[:, 1]

        result = locked[[
            "prediction_date", "symbol", "future_return_5d", "future_excess_return_5d"
        ]].copy()
        result["june_model_score"] = pipeline_score(june_model, june_input)
        result["july_model_score"] = pipeline_score(july_model, july_input)
        self._assign_ranks(result, "june_model_score", "june")
        self._assign_ranks(result, "july_model_score", "july")
        result["prediction_date"] = pd.to_datetime(
            result["prediction_date"], errors="coerce"
        ).dt.date.astype(str)
        result = result.sort_values(
            ["prediction_date", "june_model_rank", "symbol"], kind="stable"
        ).reset_index(drop=True)
        duplicate_count = int(result.duplicated(["prediction_date", "symbol"]).sum())
        if duplicate_count:
            raise ValueError(f"frozen replay predictions contain {duplicate_count} duplicate keys")
        return result, {
            "locked_feature_row_count": int(len(matrix)),
            "june_raw_feature_row_count": int(len(june_input)),
            "july_raw_feature_row_count": int(len(july_input)),
            "locked_feature_count": int(len(features)),
            "locked_feature_columns": features,
            "locked_feature_matrix_hash": june_matrix_hash,
            "june_raw_feature_matrix_hash": june_matrix_hash,
            "july_raw_feature_matrix_hash": july_matrix_hash,
            "prediction_row_order_hash": june_prediction_row_hash,
            "june_prediction_row_order_hash": june_prediction_row_hash,
            "july_prediction_row_order_hash": july_prediction_row_hash,
            "same_raw_feature_matrix_used_by_both_models": same_feature_matrix,
            "same_feature_column_order": True,
            "same_prediction_rows": same_prediction_rows,
            "each_model_uses_own_fitted_imputer": True,
            "each_model_uses_own_fitted_scaler": True,
            "comparison_type": "full_monthly_pipeline_counterfactual",
            "only_input_difference": "none",
            "model_difference": "independently fitted monthly preprocessing and Logistic head",
            "duplicate_key_count": duplicate_count,
        }

    def _arm_return_metrics(
        self,
        frame: pd.DataFrame,
        prefix: str,
    ) -> dict[str, Any]:
        returns = self._numeric(frame, "future_return_5d")
        ranks = self._numeric(frame, f"{prefix}_model_rank")
        outside_return = self._mean(returns.loc[ranks.gt(50)])
        metrics: dict[str, Any] = {
            f"{prefix}_model_outside_top50_return_5d": outside_return,
        }
        for top_k in (10, 20, 50):
            top_return = self._mean(returns.loc[ranks.le(top_k)])
            metrics[f"{prefix}_model_top{top_k}_return_5d"] = top_return
            metrics[f"{prefix}_model_top{top_k}_excess_5d"] = (
                None if top_return is None or outside_return is None
                else float(top_return - outside_return)
            )
        universe_size = int(len(frame))
        bottom_return = self._mean(returns.loc[ranks.gt(max(0, universe_size - 10))])
        top10_return = metrics[f"{prefix}_model_top10_return_5d"]
        metrics[f"{prefix}_model_top_bottom_spread_5d"] = (
            None if top10_return is None or bottom_return is None
            else float(top10_return - bottom_return)
        )
        return metrics

    def build_by_date(self, predictions: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for position, (date, group) in enumerate(
            predictions.groupby("prediction_date", sort=True)
        ):
            returns = self._numeric(group, "future_return_5d")
            row: dict[str, Any] = {
                "prediction_date": str(date),
                "valid_5d_label": bool(returns.notna().any()),
                "valid_5d_label_count": int(returns.notna().sum()),
                "non_overlapping_cohort": bool(position % 5 == 0),
                "non_overlapping_cohort_id": (
                    f"cohort_{position // 5 + 1:02d}" if position % 5 == 0 else None
                ),
            }
            row.update(self._arm_return_metrics(group, "june"))
            row.update(self._arm_return_metrics(group, "july"))
            row["rank_spearman_june_vs_july"] = self._spearman(
                group["june_model_rank"], group["july_model_rank"]
            )
            row["score_correlation_june_vs_july"] = self._correlation(
                group["june_model_score"], group["july_model_score"]
            )
            for top_k in (10, 20, 50):
                june_symbols = set(group.loc[
                    group[f"june_top{top_k}_flag"].eq(1), "symbol"
                ].astype(str))
                july_symbols = set(group.loc[
                    group[f"july_top{top_k}_flag"].eq(1), "symbol"
                ].astype(str))
                overlap = june_symbols.intersection(july_symbols)
                union = june_symbols.union(july_symbols)
                row[f"top{top_k}_overlap_count"] = int(len(overlap))
                row[f"top{top_k}_jaccard"] = (
                    None if not union else float(len(overlap) / len(union))
                )
            row["june_score_std"] = float(
                self._numeric(group, "june_model_score").std(ddof=0)
            )
            row["july_score_std"] = float(
                self._numeric(group, "july_model_score").std(ddof=0)
            )
            for prefix in ("june", "july"):
                scores = self._numeric(group, f"{prefix}_model_score")
                ranks = self._numeric(group, f"{prefix}_model_rank")
                top20 = self._mean(scores.loc[ranks.le(20)])
                outside = self._mean(scores.loc[ranks.gt(50)])
                row[f"{prefix}_top20_score_gap"] = (
                    None if top20 is None or outside is None else float(top20 - outside)
                )
            rows.append(row)
        return pd.DataFrame(rows)

    def _group_summary(self, frame: pd.DataFrame) -> dict[str, Any]:
        result: dict[str, Any] = {"valid_date_count": int(len(frame))}
        for prefix in ("june", "july"):
            for top_k in (10, 20, 50):
                values = self._numeric(frame, f"{prefix}_model_top{top_k}_excess_5d")
                result[f"{prefix}_top{top_k}_avg_excess"] = self._mean(values)
                result[f"{prefix}_top{top_k}_positive_excess_rate"] = self._positive_rate(values)
            result[f"{prefix}_avg_top_bottom_spread"] = self._mean(
                self._numeric(frame, f"{prefix}_model_top_bottom_spread_5d")
            )
        result["avg_rank_spearman"] = self._mean(
            self._numeric(frame, "rank_spearman_june_vs_july")
        )
        result["avg_score_correlation"] = self._mean(
            self._numeric(frame, "score_correlation_june_vs_july")
        )
        for top_k in (10, 20, 50):
            result[f"avg_top{top_k}_jaccard"] = self._mean(
                self._numeric(frame, f"top{top_k}_jaccard")
            )
        june = self._numeric(frame, "june_model_top20_excess_5d")
        july = self._numeric(frame, "july_model_top20_excess_5d")
        valid = june.notna() & july.notna()
        result["top20_direction_agreement_rate"] = (
            None if not valid.any()
            else float((np.sign(june.loc[valid]) == np.sign(july.loc[valid])).mean())
        )
        june_mean = result.get("june_top20_avg_excess")
        july_mean = result.get("july_top20_avg_excess")
        result["aggregate_top20_direction_consistent"] = bool(
            june_mean is not None
            and july_mean is not None
            and (
                (june_mean == 0 and july_mean == 0)
                or np.sign(june_mean) == np.sign(july_mean)
            )
        )
        return result

    @staticmethod
    def classify_retraining_effect(
        all_mature: dict[str, Any],
        non_overlapping: dict[str, Any],
    ) -> dict[str, Any]:
        rank_spearman = all_mature.get("avg_rank_spearman")
        top20_jaccard = all_mature.get("avg_top20_jaccard")
        june_excess = all_mature.get("june_top20_avg_excess")
        july_excess = all_mature.get("july_top20_avg_excess")
        excess_difference = (
            None if june_excess is None or july_excess is None
            else float(june_excess - july_excess)
        )
        independent_count = int(non_overlapping.get("valid_date_count") or 0)
        independent_sufficient = independent_count >= 3
        directions_same = bool(
            non_overlapping.get("aggregate_top20_direction_consistent", False)
        )
        rankings_similar = bool(
            rank_spearman is not None
            and top20_jaccard is not None
            and rank_spearman >= 0.90
            and top20_jaccard >= 0.70
        )
        negligible = bool(
            rankings_similar
            and excess_difference is not None
            and abs(excess_difference) < 0.01
            and directions_same
        )
        rank_difference_significant = bool(
            rank_spearman is not None
            and top20_jaccard is not None
            and (rank_spearman < 0.90 or top20_jaccard < 0.70)
        )
        june_direction_advantage = bool(
            non_overlapping.get("june_top20_avg_excess") is not None
            and non_overlapping.get("july_top20_avg_excess") is not None
            and non_overlapping["june_top20_avg_excess"] > 0
            and non_overlapping["july_top20_avg_excess"] < 0
        )
        july_direction_advantage = bool(
            non_overlapping.get("june_top20_avg_excess") is not None
            and non_overlapping.get("july_top20_avg_excess") is not None
            and non_overlapping["july_top20_avg_excess"] > 0
            and non_overlapping["june_top20_avg_excess"] < 0
        )
        harmful = bool(
            rank_difference_significant
            and (
                (excess_difference is not None and excess_difference >= 0.02)
                or june_direction_advantage
            )
        )
        helpful = bool(
            rank_difference_significant
            and (
                (excess_difference is not None and excess_difference <= -0.02)
                or july_direction_advantage
            )
        )
        warnings: list[str] = []
        if not independent_sufficient:
            warnings.append(
                "fewer than 3 mature non-overlapping 5D cohorts; no definitive long-term conclusion"
            )
        if negligible:
            retraining_primary_cause: bool | str = False
            retraining_effect = "negligible"
            conclusion = (
                "July failure is not explained by monthly retraining; the July market state "
                "and historical feature-return relationships are the more likely source."
            )
        elif harmful:
            retraining_primary_cause = "possible"
            retraining_effect = "harmful"
            conclusion = "The complete July fitted pipeline may have harmed ranking performance versus the complete June fitted pipeline."
        elif helpful:
            retraining_primary_cause = False
            retraining_effect = "helpful_but_insufficient"
            conclusion = "July retraining improved the counterfactual ranking but did not fully offset July weakness."
        else:
            retraining_primary_cause = "undetermined"
            retraining_effect = "mixed_or_inconclusive"
            conclusion = "The full monthly pipeline replay does not isolate a material retraining effect."
        return {
            "retraining_primary_cause": retraining_primary_cause,
            "retraining_effect": retraining_effect,
            "independent_cohort_evidence_sufficient": independent_sufficient,
            "primary_conclusion": conclusion,
            "warnings": warnings,
            "recommended_next_step": (
                "Repeat the locked-feature replay after at least 3 mature non-overlapping July cohorts; "
                "do not change the model or Guard based on this replay alone."
                if not independent_sufficient
                else "Compare the same locked-feature replay across later independent monthly regimes."
            ),
            "rule_inputs": {
                "avg_rank_spearman": rank_spearman,
                "avg_top20_jaccard": top20_jaccard,
                "june_minus_july_top20_avg_excess": excess_difference,
                "non_overlapping_direction_consistent": directions_same,
                "rank_difference_significant": rank_difference_significant,
            },
            "classification_thresholds": {
                "negligible_rank_spearman": 0.90,
                "negligible_top20_jaccard": 0.70,
                "negligible_top20_excess_difference": 0.01,
                "material_top20_excess_advantage": 0.02,
                "minimum_independent_cohorts": 3,
            },
        }

    def analyze(
        self,
        oof: pd.DataFrame,
        dataset: pd.DataFrame,
        june_model: MonthlyModelArtifact,
        july_model: MonthlyModelArtifact,
    ) -> dict[str, Any]:
        if june_model.month != self.config.reference_model_month:
            raise ValueError("reference model artifact month mismatch")
        if july_model.month != self.config.failure_model_month:
            raise ValueError("failure model artifact month mismatch")
        if june_model.feature_columns != july_model.feature_columns:
            raise ValueError("June and July feature column order differs")
        locked = self.prepare_locked_july_rows(
            oof, dataset, june_model.feature_columns
        )
        predictions, lock_audit = self.score_locked_rows(locked, june_model, july_model)
        by_date = self.build_by_date(predictions)
        mature = by_date.loc[by_date["valid_5d_label"]].copy()
        non_overlapping = mature.loc[mature["non_overlapping_cohort"]].copy()
        all_summary = self._group_summary(mature)
        non_overlapping_summary = self._group_summary(non_overlapping)

        coefficients = pd.concat([
            self.diagnostics.extract_standardized_coefficients(
                june_model.pipeline,
                june_model.feature_columns,
                june_model.month,
            ),
            self.diagnostics.extract_standardized_coefficients(
                july_model.pipeline,
                july_model.feature_columns,
                july_model.month,
            ),
        ], ignore_index=True)
        _, coefficient_summary = self.diagnostics.compare_model_coefficients(
            coefficients,
            june=self.config.reference_model_month,
            july=self.config.failure_model_month,
        )
        classification = self.classify_retraining_effect(
            all_summary, non_overlapping_summary
        )
        summary = {
            "comparison_type": "full_monthly_pipeline_counterfactual",
            "experiment_semantics": (
                "This experiment compares the complete June and July fitted pipelines "
                "on the same July raw feature rows."
            ),
            "retraining_effect_semantics": (
                "Total monthly pipeline retraining effect, including fitted imputation statistics, "
                "scaling statistics, Logistic coefficients, and intercept."
            ),
            "evaluation_range": {
                "start_date": self.config.failure_start,
                "end_date": self.config.failure_end,
                "prediction_date_count": int(by_date["prediction_date"].nunique()),
            },
            "all_mature_dates": all_summary,
            "non_overlapping_dates": non_overlapping_summary,
            "june_model_metadata": june_model.metadata,
            "july_model_metadata": july_model.metadata,
            "coefficient_cosine_similarity": coefficient_summary[
                "coefficient_cosine_similarity"
            ],
            "coefficient_rank_correlation": coefficient_summary[
                "coefficient_rank_correlation"
            ],
            "locked_sample_audit": lock_audit,
            "duplicate_key_count": lock_audit["duplicate_key_count"],
            "experimental_controls": {
                "same_universe": True,
                "same_raw_feature_rows": True,
                "same_feature_column_order": True,
                "same_prediction_rows": True,
                "same_future_labels": True,
                "each_model_uses_own_fitted_imputer": True,
                "each_model_uses_own_fitted_scaler": True,
                "comparison_type": "full_monthly_pipeline_counterfactual",
                "only_input_difference": "none",
                "model_difference": "independently fitted monthly preprocessing and Logistic head",
                "transaction_cost": "not deducted from daily gross historical returns in either arm",
            },
            "metric_definitions": {
                "topk": "cumulative model ranks 1..K",
                "outside_top50": "model rank > 50",
                "excess_5d": "TopK mean future_return_5d - Outside Top50 mean future_return_5d",
                "top_bottom_spread_5d": "Top10 mean future_return_5d - Bottom10 mean future_return_5d",
            },
            "score_contribution_diagnostics": "skipped; optional analysis not required for causal classification",
            **classification,
            "full_oof_rebuilt": False,
            "research_only": True,
            "model_or_guard_modified": False,
        }
        prediction_columns = [
            "prediction_date", "symbol", "future_return_5d", "future_excess_return_5d",
            "june_model_score", "june_model_rank", "june_top10_flag",
            "june_top20_flag", "june_top50_flag", "july_model_score",
            "july_model_rank", "july_top10_flag", "july_top20_flag", "july_top50_flag",
        ]
        return {
            "by_date": by_date,
            "predictions": predictions.reindex(columns=prediction_columns),
            "summary": self._json_value(summary),
        }

    def write_outputs(
        self,
        output_dir: str | Path,
        analysis: dict[str, Any],
    ) -> dict[str, str]:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        paths = {key: str(output / name) for key, name in self.OUTPUT_NAMES.items()}
        analysis["by_date"].to_csv(paths["by_date"], index=False, encoding="utf-8-sig")
        analysis["predictions"].to_csv(
            paths["predictions"], index=False, encoding="utf-8-sig"
        )
        self._write_json(Path(paths["summary"]), analysis["summary"])
        return paths

    def run_existing(
        self,
        dataset_path: str | Path,
        output_dir: str | Path,
        *,
        replay_dir: str | Path | None = None,
        pipeline_factory: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        dataset_file = Path(dataset_path)
        output = Path(output_dir)
        required = {
            "oof": output / "unified_oof_predictions.csv",
            "metadata": output / "unified_model_evaluation_metadata.json",
        }
        missing = [str(path) for path in [dataset_file, *required.values()] if not path.exists()]
        if missing:
            raise FileNotFoundError(f"frozen replay inputs missing: {missing}")
        protected_paths = {"dataset": dataset_file, **required}
        protected_hashes = {
            name: file_sha256(path) for name, path in protected_paths.items()
        }
        dataset = UnifiedModelEvaluator.read_research_csv(dataset_file)
        oof = pd.read_csv(required["oof"], encoding="utf-8-sig", low_memory=False)
        metadata = json.loads(required["metadata"].read_text(encoding="utf-8"))
        models = self.rebuild_models(
            dataset,
            metadata,
            pipeline_factory=pipeline_factory,
            dataset_hash=protected_hashes["dataset"],
        )
        analysis = self.analyze(
            oof,
            dataset,
            models[self.config.reference_model_month],
            models[self.config.failure_model_month],
        )
        paths = self.write_outputs(
            replay_dir or output / "failure_diagnostics" / "frozen_replay",
            analysis,
        )
        changed = [
            name for name, path in protected_paths.items()
            if file_sha256(path) != protected_hashes[name]
        ]
        if changed:
            raise RuntimeError(f"frozen replay modified protected inputs: {changed}")
        return {
            "summary": analysis["summary"],
            "output_files": paths,
            "models_rebuilt": [
                self.config.reference_model_month,
                self.config.failure_model_month,
            ],
            "full_oof_rebuilt": False,
        }
