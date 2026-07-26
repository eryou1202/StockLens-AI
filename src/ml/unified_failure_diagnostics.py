from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from src.ml.ml_preprocess import MLPreprocessor
from src.ml.shadow_manifest import file_sha256, pipeline_model_parameters
from src.ml.unified_model_evaluation import (
    PURGE_METHOD,
    PURGE_VERSION,
    UnifiedEvaluationConfig,
    UnifiedModelEvaluator,
)
from src.ml.walk_forward import (
    label_maturity_dates,
    mature_training_mask,
    normalized_trading_dates,
)


KEY_EXPOSURE_FEATURES = (
    "risk_score",
    "overheat_score",
    "volatility_20d",
    "volatility_5d",
    "rsi_14",
    "momentum_score",
    "trend_score",
    "volume_score",
    "amount_ratio_5d",
    "amount_ratio_20d",
    "quant_score",
    "quant_decision_encoded",
)
CATEGORICAL_EXPOSURES = ("industry", "board", "market_cap", "asset_type")
COEFFICIENT_MONTHS = ("2026-06", "2026-07")


@dataclass(frozen=True)
class FailureDiagnosticsConfig:
    reference_full_start: str = "2025-10-09"
    reference_start: str = "2026-04-01"
    reference_end: str = "2026-06-30"
    failure_start: str = "2026-07-01"
    failure_end: str | None = None
    recent_trading_days: int = 20
    min_concept_rows: int = 30
    psi_bins: int = 10

    def validate(self) -> None:
        reference_start = pd.Timestamp(self.reference_start)
        reference_end = pd.Timestamp(self.reference_end)
        failure_start = pd.Timestamp(self.failure_start)
        if reference_start > reference_end:
            raise ValueError("reference_start must not be after reference_end")
        if failure_start <= reference_end:
            raise ValueError("failure_start must be after reference_end")
        if self.failure_end and pd.Timestamp(self.failure_end) < failure_start:
            raise ValueError("failure_end must not be before failure_start")
        if self.recent_trading_days <= 0 or self.min_concept_rows <= 1:
            raise ValueError("recent_trading_days and min_concept_rows must be positive")
        if self.psi_bins < 2:
            raise ValueError("psi_bins must be at least 2")


@dataclass
class MonthlyModelArtifact:
    month: str
    pipeline: Any
    feature_columns: list[str]
    metadata: dict[str, Any]


class UnifiedFailureDiagnostics:
    OUTPUT_NAMES = {
        "feature_drift_all": "feature_drift_all.csv",
        "feature_drift_top20": "feature_drift_top20.csv",
        "top20_exposure_shift": "top20_exposure_shift.csv",
        "feature_concept_drift": "feature_concept_drift.csv",
        "monthly_model_coefficients": "monthly_model_coefficients.csv",
        "model_coefficient_change": "model_coefficient_change.csv",
        "score_distribution_shift": "score_distribution_shift.csv",
        "top20_failure_exposure": "top20_failure_exposure.csv",
        "july_failure_by_date": "july_failure_by_date.csv",
        "failure_diagnostics_summary": "failure_diagnostics_summary.json",
    }

    def __init__(self, config: FailureDiagnosticsConfig | None = None) -> None:
        self.config = config or FailureDiagnosticsConfig()
        self.config.validate()
        self.preprocessor = MLPreprocessor()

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
    def _std(values: pd.Series) -> float | None:
        valid = pd.to_numeric(values, errors="coerce").dropna()
        return None if valid.empty else float(valid.std(ddof=0))

    @staticmethod
    def _median(values: pd.Series) -> float | None:
        valid = pd.to_numeric(values, errors="coerce").dropna()
        return None if valid.empty else float(valid.median())

    @staticmethod
    def _spearman(left: pd.Series, right: pd.Series) -> float | None:
        paired = pd.DataFrame({
            "left": pd.to_numeric(left, errors="coerce"),
            "right": pd.to_numeric(right, errors="coerce"),
        }).dropna()
        if len(paired) < 2 or paired["left"].nunique() < 2 or paired["right"].nunique() < 2:
            return None
        value = paired["left"].rank(method="average").corr(
            paired["right"].rank(method="average")
        )
        return None if pd.isna(value) else float(value)

    @staticmethod
    def standardized_mean_difference(
        reference: pd.Series,
        failure: pd.Series,
    ) -> float | None:
        ref = pd.to_numeric(reference, errors="coerce").dropna()
        fail = pd.to_numeric(failure, errors="coerce").dropna()
        if ref.empty or fail.empty:
            return None
        difference = float(fail.mean() - ref.mean())
        pooled = math.sqrt((float(ref.var(ddof=0)) + float(fail.var(ddof=0))) / 2.0)
        if pooled <= 1e-12:
            return 0.0 if abs(difference) <= 1e-12 else None
        return difference / pooled

    @staticmethod
    def ks_statistic(reference: pd.Series, failure: pd.Series) -> float | None:
        ref = np.sort(pd.to_numeric(reference, errors="coerce").dropna().to_numpy(float))
        fail = np.sort(pd.to_numeric(failure, errors="coerce").dropna().to_numpy(float))
        if len(ref) == 0 or len(fail) == 0:
            return None
        support = np.unique(np.concatenate([ref, fail]))
        ref_cdf = np.searchsorted(ref, support, side="right") / len(ref)
        fail_cdf = np.searchsorted(fail, support, side="right") / len(fail)
        return float(np.max(np.abs(ref_cdf - fail_cdf)))

    def population_stability_index(
        self,
        reference: pd.Series,
        failure: pd.Series,
    ) -> float | None:
        ref_all = pd.to_numeric(reference, errors="coerce")
        fail_all = pd.to_numeric(failure, errors="coerce")
        ref = ref_all.dropna().to_numpy(float)
        fail = fail_all.dropna().to_numpy(float)
        if len(ref) == 0 or len(fail) == 0:
            return None
        quantiles = np.quantile(ref, np.linspace(0.0, 1.0, self.config.psi_bins + 1))
        inner = np.unique(quantiles[1:-1])
        edges = np.concatenate(([-np.inf], inner, [np.inf]))
        ref_counts, _ = np.histogram(ref, bins=edges)
        fail_counts, _ = np.histogram(fail, bins=edges)
        ref_distribution = list(ref_counts / max(len(ref_all), 1))
        fail_distribution = list(fail_counts / max(len(fail_all), 1))
        ref_distribution.append(float(ref_all.isna().mean()))
        fail_distribution.append(float(fail_all.isna().mean()))
        epsilon = 1e-6
        psi = 0.0
        for ref_share, fail_share in zip(ref_distribution, fail_distribution):
            ref_safe = max(float(ref_share), epsilon)
            fail_safe = max(float(fail_share), epsilon)
            psi += (fail_safe - ref_safe) * math.log(fail_safe / ref_safe)
        return float(psi)

    @staticmethod
    def _json_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): UnifiedFailureDiagnostics._json_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [UnifiedFailureDiagnostics._json_value(item) for item in value]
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

    def safe_feature_columns(
        self,
        dataset: pd.DataFrame,
        feature_columns: Iterable[str] | None = None,
        target: str = "future_top30_5d",
    ) -> list[str]:
        if feature_columns is None:
            candidates = self.preprocessor.select_features(dataset, target)
        else:
            candidates = [str(column) for column in feature_columns]
        excluded = self.preprocessor.EXCLUDED_COLUMNS
        prefixes = self.preprocessor.EXCLUDED_PREFIXES
        return [
            column for column in candidates
            if column in dataset.columns
            and column not in excluded
            and column != target
            and not column.startswith(prefixes)
            and pd.to_numeric(dataset[column], errors="coerce").notna().any()
        ]

    def prepare_analysis_frame(
        self,
        oof: pd.DataFrame,
        dataset: pd.DataFrame,
        feature_columns: Iterable[str],
    ) -> tuple[pd.DataFrame, list[str]]:
        required_oof = {"prediction_date", "as_of_date", "symbol", "rank", "model_score"}
        required_dataset = {"as_of_date", "symbol"}
        missing_oof = sorted(required_oof.difference(oof.columns))
        missing_dataset = sorted(required_dataset.difference(dataset.columns))
        if missing_oof or missing_dataset:
            raise ValueError(
                f"diagnostic join columns missing: oof={missing_oof}, dataset={missing_dataset}"
            )
        features = self.safe_feature_columns(dataset, feature_columns)
        source_columns = ["as_of_date", "symbol", *features]
        for optional in CATEGORICAL_EXPOSURES:
            if optional in dataset.columns and optional not in source_columns:
                source_columns.append(optional)
        feature_rows = dataset[source_columns].copy()
        feature_rows["as_of_date"] = pd.to_datetime(
            feature_rows["as_of_date"], errors="coerce"
        ).dt.normalize()
        feature_rows["symbol"] = feature_rows["symbol"].astype(str)
        feature_rows = feature_rows.sort_values(["as_of_date", "symbol"], kind="stable")
        feature_rows = feature_rows.drop_duplicates(["as_of_date", "symbol"], keep="last")

        work = oof.copy()
        work["prediction_date"] = pd.to_datetime(
            work["prediction_date"], errors="coerce"
        ).dt.normalize()
        work["as_of_date"] = pd.to_datetime(work["as_of_date"], errors="coerce").dt.normalize()
        work["symbol"] = work["symbol"].astype(str)
        overlap = [column for column in features if column in work.columns]
        work = work.drop(columns=overlap, errors="ignore").merge(
            feature_rows,
            on=["as_of_date", "symbol"],
            how="left",
            validate="many_to_one",
        )
        return work.sort_values(["prediction_date", "rank", "symbol"], kind="stable"), features

    def _period_masks(self, frame: pd.DataFrame) -> dict[str, pd.Series]:
        dates = pd.to_datetime(frame["prediction_date"], errors="coerce").dt.normalize()
        failure_end = (
            pd.Timestamp(self.config.failure_end).normalize()
            if self.config.failure_end else dates.max()
        )
        unique_dates = pd.DatetimeIndex(dates.dropna().drop_duplicates().sort_values())
        recent_dates = set(unique_dates[-self.config.recent_trading_days:])
        return {
            "reference_period_full": dates.between(
                pd.Timestamp(self.config.reference_full_start),
                pd.Timestamp(self.config.reference_end),
            ),
            "reference_period_q2": dates.between(
                pd.Timestamp(self.config.reference_start),
                pd.Timestamp(self.config.reference_end),
            ),
            "failure_period": dates.between(
                pd.Timestamp(self.config.failure_start), failure_end
            ),
            "recent_20": dates.isin(recent_dates),
        }

    def feature_drift_table(
        self,
        reference: pd.DataFrame,
        failure: pd.DataFrame,
        features: Iterable[str],
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for feature in features:
            ref = self._numeric(reference, feature)
            fail = self._numeric(failure, feature)
            rows.append({
                "feature": feature,
                "reference_count": int(ref.notna().sum()),
                "failure_count": int(fail.notna().sum()),
                "reference_mean": self._mean(ref),
                "failure_mean": self._mean(fail),
                "reference_std": self._std(ref),
                "failure_std": self._std(fail),
                "standardized_mean_difference": self.standardized_mean_difference(ref, fail),
                "median_shift": (
                    None if self._median(ref) is None or self._median(fail) is None
                    else float(self._median(fail) - self._median(ref))
                ),
                "psi": self.population_stability_index(ref, fail),
                "ks_statistic": self.ks_statistic(ref, fail),
                "missing_rate_reference": float(ref.isna().mean()) if len(ref) else None,
                "missing_rate_failure": float(fail.isna().mean()) if len(fail) else None,
                "status": "ok" if ref.notna().any() and fail.notna().any() else "insufficient",
            })
        return pd.DataFrame(rows)

    def top20_exposure_shift(
        self,
        reference: pd.DataFrame,
        failure: pd.DataFrame,
        features: Iterable[str],
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for feature in features:
            ref_top = self._numeric(reference.loc[self._numeric(reference, "rank").le(20)], feature)
            ref_out = self._numeric(reference.loc[self._numeric(reference, "rank").gt(50)], feature)
            fail_top = self._numeric(failure.loc[self._numeric(failure, "rank").le(20)], feature)
            fail_out = self._numeric(failure.loc[self._numeric(failure, "rank").gt(50)], feature)
            ref_difference = (
                None if self._mean(ref_top) is None or self._mean(ref_out) is None
                else float(self._mean(ref_top) - self._mean(ref_out))
            )
            fail_difference = (
                None if self._mean(fail_top) is None or self._mean(fail_out) is None
                else float(self._mean(fail_top) - self._mean(fail_out))
            )
            rows.append({
                "feature": feature,
                "reference_top20_count": int(ref_top.notna().sum()),
                "reference_outside_top50_count": int(ref_out.notna().sum()),
                "failure_top20_count": int(fail_top.notna().sum()),
                "failure_outside_top50_count": int(fail_out.notna().sum()),
                "reference_top20_mean": self._mean(ref_top),
                "reference_outside_top50_mean": self._mean(ref_out),
                "reference_exposure_difference": ref_difference,
                "failure_top20_mean": self._mean(fail_top),
                "failure_outside_top50_mean": self._mean(fail_out),
                "failure_exposure_difference": fail_difference,
                "exposure_shift": (
                    None if ref_difference is None or fail_difference is None
                    else float(fail_difference - ref_difference)
                ),
                "failure_standardized_exposure_difference": self.standardized_mean_difference(
                    fail_out, fail_top
                ),
            })
        return pd.DataFrame(rows)

    def _concept_period_stats(self, frame: pd.DataFrame, feature: str) -> dict[str, Any]:
        values = self._numeric(frame, feature)
        returns = self._numeric(frame, "future_return_5d")
        excess = self._numeric(frame, "future_excess_return_5d")
        valid = pd.DataFrame({"feature": values, "return": returns}).dropna()
        valid_excess = pd.DataFrame({"feature": values, "excess": excess}).dropna()
        date_count = int(frame.loc[returns.notna(), "prediction_date"].nunique())
        sufficient = (
            len(valid) >= self.config.min_concept_rows
            and valid["feature"].nunique() >= 2
            and valid["return"].nunique() >= 2
        )
        if not sufficient:
            return {
                "status": "insufficient",
                "valid_rows": int(len(valid)),
                "valid_return_date_count": date_count,
                "spearman": None,
                "excess_spearman": None,
                "top_decile_return": None,
                "bottom_decile_return": None,
                "top_bottom_spread": None,
                "relation_sign": "insufficient",
            }
        ordered = valid.sort_values(["feature"], kind="stable")
        count = max(1, int(math.floor(len(ordered) * 0.10)))
        bottom_return = float(ordered.head(count)["return"].mean())
        top_return = float(ordered.tail(count)["return"].mean())
        spearman = self._spearman(valid["feature"], valid["return"])
        relation_sign = "zero"
        if spearman is not None and spearman > 0:
            relation_sign = "positive"
        elif spearman is not None and spearman < 0:
            relation_sign = "negative"
        return {
            "status": "ok",
            "valid_rows": int(len(valid)),
            "valid_return_date_count": date_count,
            "spearman": spearman,
            "excess_spearman": self._spearman(
                valid_excess["feature"], valid_excess["excess"]
            ),
            "top_decile_return": top_return,
            "bottom_decile_return": bottom_return,
            "top_bottom_spread": top_return - bottom_return,
            "relation_sign": relation_sign,
        }

    def feature_concept_drift(
        self,
        reference: pd.DataFrame,
        failure: pd.DataFrame,
        features: Iterable[str],
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for feature in features:
            ref = self._concept_period_stats(reference, feature)
            fail = self._concept_period_stats(failure, feature)
            sign_flipped = bool(
                ref["status"] == "ok"
                and fail["status"] == "ok"
                and {ref["relation_sign"], fail["relation_sign"]} == {"positive", "negative"}
            )
            rows.append({
                "feature": feature,
                "reference_spearman": ref["spearman"],
                "failure_spearman": fail["spearman"],
                "spearman_change": (
                    None if ref["spearman"] is None or fail["spearman"] is None
                    else float(fail["spearman"] - ref["spearman"])
                ),
                "reference_excess_spearman": ref["excess_spearman"],
                "failure_excess_spearman": fail["excess_spearman"],
                "reference_top_decile_return": ref["top_decile_return"],
                "reference_bottom_decile_return": ref["bottom_decile_return"],
                "failure_top_decile_return": fail["top_decile_return"],
                "failure_bottom_decile_return": fail["bottom_decile_return"],
                "reference_top_bottom_spread": ref["top_bottom_spread"],
                "failure_top_bottom_spread": fail["top_bottom_spread"],
                "spread_change": (
                    None if ref["top_bottom_spread"] is None or fail["top_bottom_spread"] is None
                    else float(fail["top_bottom_spread"] - ref["top_bottom_spread"])
                ),
                "reference_relation_sign": ref["relation_sign"],
                "failure_relation_sign": fail["relation_sign"],
                "sign_flipped": sign_flipped,
                "reference_valid_rows": ref["valid_rows"],
                "failure_valid_rows": fail["valid_rows"],
                "reference_valid_return_date_count": ref["valid_return_date_count"],
                "failure_valid_return_date_count": fail["valid_return_date_count"],
                "status": "ok" if ref["status"] == fail["status"] == "ok" else "insufficient",
            })
        return pd.DataFrame(rows)

    @staticmethod
    def extract_standardized_coefficients(
        pipeline: Any,
        features: list[str],
        month: str,
        training_metadata: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        named_steps = getattr(pipeline, "named_steps", {})
        if "scaler" not in named_steps or "model" not in named_steps:
            raise ValueError("coefficient extraction requires scaler and model pipeline steps")
        coefficients = np.asarray(getattr(named_steps["model"], "coef_", []), dtype=float)
        if coefficients.ndim != 2 or coefficients.shape[0] != 1:
            raise ValueError("binary Logistic coefficient matrix must have shape (1, feature_count)")
        if coefficients.shape[1] != len(features):
            raise ValueError("Logistic coefficient order does not match feature columns")
        frame = pd.DataFrame({
            "month": month,
            "feature": list(features),
            "coefficient": coefficients[0],
        })
        frame["absolute_coefficient"] = frame["coefficient"].abs()
        frame["rank_by_absolute_coefficient"] = frame["absolute_coefficient"].rank(
            ascending=False, method="first"
        ).astype(int)
        frame["coefficient_space"] = "standardized_after_median_imputation_and_scaling"
        for key, value in (training_metadata or {}).items():
            frame[key] = value
        return frame.sort_values(
            ["month", "rank_by_absolute_coefficient", "feature"], kind="stable"
        ).reset_index(drop=True)

    def rebuild_monthly_models(
        self,
        dataset: pd.DataFrame,
        metadata: dict[str, Any],
        months: tuple[str, ...] = COEFFICIENT_MONTHS,
        pipeline_factory: Callable[[], Any] | None = None,
        dataset_hash: str | None = None,
    ) -> dict[str, MonthlyModelArtifact]:
        oof_config = metadata.get("oof_config", {})
        target = str(metadata.get("target") or oof_config.get("target") or "future_top30_5d")
        config = UnifiedEvaluationConfig(
            target=target,
            mode="full",
            prediction_timing=str(metadata.get("prediction_timing") or "after_close"),
            initial_train_end=str(oof_config.get("initial_train_end") or "2025-09-30"),
            min_train_samples=int(oof_config.get("min_train_samples") or 5000),
            minimum_symbols=int(oof_config.get("minimum_symbols") or 60),
            random_seed=int(oof_config.get("random_seed") or metadata.get("random_seed") or 42),
        )
        evaluator = UnifiedModelEvaluator(config)
        work, source_columns, _ = evaluator._prepare_frame(dataset)
        calendar = normalized_trading_dates(work["_as_of_date"])
        schedule = evaluator._prediction_schedule(calendar)
        target_values = pd.to_numeric(work[target], errors="coerce")
        artifacts: dict[str, MonthlyModelArtifact] = {}
        for month in months:
            month_schedule = schedule.loc[schedule["window_period"].eq(month)]
            if month_schedule.empty:
                raise ValueError(f"no monthly schedule for {month}")
            first_prediction = pd.Timestamp(month_schedule["prediction_date"].min())
            prior_dates = calendar[calendar < first_prediction]
            if prior_dates.empty:
                raise ValueError(f"no prior trading date for {month}")
            label_cutoff = pd.Timestamp(prior_dates.max())
            train_mask = mature_training_mask(
                work["_as_of_date"],
                target_values,
                target,
                label_cutoff,
                max_sample_date=label_cutoff,
                trading_dates=calendar,
            )
            train = work.loc[train_mask].copy()
            if len(train) < config.min_train_samples:
                raise ValueError(f"insufficient mature training rows for {month}: {len(train)}")
            features = self.preprocessor.select_features(train[source_columns], target)
            y_train = pd.to_numeric(train[target], errors="coerce").astype(int)
            pipeline = pipeline_factory() if pipeline_factory else self.preprocessor.build_pipeline("logistic")
            pipeline.fit(self.preprocessor.numeric_frame(train, features), y_train)
            maturity = label_maturity_dates(train["_as_of_date"], target, calendar)
            model_metadata = {
                "model_month": month,
                "model_type": "logistic",
                "target": target,
                "first_prediction_date": first_prediction.date().isoformat(),
                "train_start_date": pd.Timestamp(train["_as_of_date"].min()).date().isoformat(),
                "train_end_date": pd.Timestamp(train["_as_of_date"].max()).date().isoformat(),
                "label_maturity_cutoff": label_cutoff.date().isoformat(),
                "maximum_training_label_maturity_date": pd.Timestamp(maturity.max()).date().isoformat(),
                "training_rows": int(len(train)),
                "purge_method": PURGE_METHOD,
                "purge_version": PURGE_VERSION,
                "feature_count": int(len(features)),
                "feature_columns": list(features),
                "logistic_parameters": pipeline_model_parameters(pipeline),
                "dataset_hash": dataset_hash or metadata.get("dataset_hash"),
                "walk_forward_method": metadata.get("walk_forward_method")
                or "monthly expanding walk-forward",
            }
            artifacts[month] = MonthlyModelArtifact(
                month=month,
                pipeline=pipeline,
                feature_columns=list(features),
                metadata=model_metadata,
            )
        return artifacts

    def rebuild_monthly_coefficients(
        self,
        dataset: pd.DataFrame,
        metadata: dict[str, Any],
        months: tuple[str, ...] = COEFFICIENT_MONTHS,
        pipeline_factory: Callable[[], Any] | None = None,
        dataset_hash: str | None = None,
    ) -> pd.DataFrame:
        artifacts = self.rebuild_monthly_models(
            dataset,
            metadata,
            months=months,
            pipeline_factory=pipeline_factory,
            dataset_hash=dataset_hash,
        )
        outputs = [
            self.extract_standardized_coefficients(
                artifact.pipeline,
                artifact.feature_columns,
                month,
                {
                    "training_start_date": artifact.metadata["train_start_date"],
                    "training_end_date": artifact.metadata["train_end_date"],
                    "label_maturity_cutoff": artifact.metadata["label_maturity_cutoff"],
                    "maximum_training_label_maturity_date": artifact.metadata[
                        "maximum_training_label_maturity_date"
                    ],
                    "training_rows": artifact.metadata["training_rows"],
                    "purge_method": artifact.metadata["purge_method"],
                    "purge_version": artifact.metadata["purge_version"],
                },
            )
            for month, artifact in artifacts.items()
        ]
        return pd.concat(outputs, ignore_index=True)

    def compare_model_coefficients(
        self,
        coefficients: pd.DataFrame,
        june: str = "2026-06",
        july: str = "2026-07",
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        required = {"month", "feature", "coefficient", "rank_by_absolute_coefficient"}
        missing = sorted(required.difference(coefficients.columns))
        if missing:
            raise ValueError(f"coefficient columns missing: {missing}")
        left = coefficients.loc[coefficients["month"].eq(june), [
            "feature", "coefficient", "rank_by_absolute_coefficient"
        ]].rename(columns={
            "coefficient": "coefficient_june",
            "rank_by_absolute_coefficient": "rank_june",
        })
        right = coefficients.loc[coefficients["month"].eq(july), [
            "feature", "coefficient", "rank_by_absolute_coefficient"
        ]].rename(columns={
            "coefficient": "coefficient_july",
            "rank_by_absolute_coefficient": "rank_july",
        })
        change = left.merge(right, on="feature", how="outer", validate="one_to_one")
        change["absolute_change"] = (
            change["coefficient_july"] - change["coefficient_june"]
        ).abs()
        denominator = change["coefficient_june"].abs().where(
            change["coefficient_june"].abs().gt(1e-12)
        )
        change["relative_change"] = (
            change["coefficient_july"] - change["coefficient_june"]
        ) / denominator
        change["sign_changed"] = (
            np.sign(change["coefficient_june"])
            * np.sign(change["coefficient_july"])
        ).lt(0)
        change["rank_change"] = change["rank_july"] - change["rank_june"]
        complete = change.dropna(subset=["coefficient_june", "coefficient_july"])
        cosine = None
        if not complete.empty:
            june_vector = complete["coefficient_june"].to_numpy(float)
            july_vector = complete["coefficient_july"].to_numpy(float)
            denominator_cosine = np.linalg.norm(june_vector) * np.linalg.norm(july_vector)
            if denominator_cosine > 0:
                cosine = float(np.dot(june_vector, july_vector) / denominator_cosine)
        june_top = set(left.nsmallest(20, "rank_june")["feature"])
        july_top = set(right.nsmallest(20, "rank_july")["feature"])
        union = june_top.union(july_top)
        summary = {
            "coefficient_space": "standardized_after_median_imputation_and_scaling",
            "coefficient_cosine_similarity": cosine,
            "coefficient_rank_correlation": self._spearman(
                complete["rank_june"], complete["rank_july"]
            ),
            "coefficient_sign_change_count": int(complete["sign_changed"].sum()),
            "top20_coefficient_overlap_count": int(len(june_top.intersection(july_top))),
            "top20_coefficient_jaccard": (
                None if not union else float(len(june_top.intersection(july_top)) / len(union))
            ),
            "june_feature_count": int(len(left)),
            "july_feature_count": int(len(right)),
        }
        return change.sort_values(["absolute_change", "feature"], ascending=[False, True]), summary

    def _score_period_stats(self, frame: pd.DataFrame, period: str) -> dict[str, Any]:
        scores = self._numeric(frame, "model_score")
        valid = scores.dropna()
        row: dict[str, Any] = {
            "period": period,
            "row_count": int(len(frame)),
            "date_count": int(frame["prediction_date"].nunique()),
            "score_mean": self._mean(valid),
            "score_std": self._std(valid),
            "score_p10": None if valid.empty else float(valid.quantile(0.10)),
            "score_p50": None if valid.empty else float(valid.quantile(0.50)),
            "score_p90": None if valid.empty else float(valid.quantile(0.90)),
            "score_p99": None if valid.empty else float(valid.quantile(0.99)),
            "score_concentration": (
                None if valid.empty else float(valid.sub(valid.median()).abs().le(0.01).mean())
            ),
        }
        outside = frame.loc[self._numeric(frame, "rank").gt(50)]
        outside_mean = self._mean(self._numeric(outside, "model_score"))
        for top_k in (10, 20, 50):
            top = frame.loc[self._numeric(frame, "rank").le(top_k)]
            top_mean = self._mean(self._numeric(top, "model_score"))
            row[f"top{top_k}_score_mean"] = top_mean
            row[f"top{top_k}_vs_outside_score_gap"] = (
                None if top_mean is None or outside_mean is None else float(top_mean - outside_mean)
            )
            boundary_gaps: list[float] = []
            for _, group in frame.groupby("prediction_date", sort=True):
                ranked = group.sort_values("rank", kind="stable")
                inside = self._numeric(ranked.loc[self._numeric(ranked, "rank").eq(top_k)], "model_score")
                next_score = self._numeric(
                    ranked.loc[self._numeric(ranked, "rank").eq(top_k + 1)], "model_score"
                )
                if inside.notna().any() and next_score.notna().any():
                    boundary_gaps.append(float(inside.iloc[0] - next_score.iloc[0]))
            row[f"top{top_k}_boundary_score_gap"] = (
                None if not boundary_gaps else float(np.mean(boundary_gaps))
            )
        row["outside_top50_score_mean"] = outside_mean
        top20 = frame.loc[self._numeric(frame, "rank").le(20)]
        top20_return = self._mean(self._numeric(top20, "future_return_5d"))
        outside_return = self._mean(self._numeric(outside, "future_return_5d"))
        row["top20_future_return_5d"] = top20_return
        row["outside_top50_future_return_5d"] = outside_return
        row["top20_excess_return_5d"] = (
            None if top20_return is None or outside_return is None
            else float(top20_return - outside_return)
        )
        row["valid_return_date_count"] = int(
            frame.loc[
                self._numeric(frame, "future_return_5d").notna(), "prediction_date"
            ].nunique()
        )
        return row

    def score_distribution_shift(
        self,
        period_frames: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        result = pd.DataFrame([
            self._score_period_stats(period_frames[name], name)
            for name in ("reference_period_q2", "failure_period", "recent_20")
        ])
        reference = result.loc[result["period"].eq("reference_period_q2")]
        if reference.empty:
            result["score_collapsed_vs_reference"] = False
            result["top20_score_extreme_vs_reference"] = False
            result["confidence_up_outcome_worse"] = False
            result["rank_separation_declined"] = False
            return result
        baseline = reference.iloc[0]
        result["score_collapsed_vs_reference"] = (
            self._numeric(result, "score_std")
            < float(baseline["score_std"]) * 0.50
        ) if pd.notna(baseline["score_std"]) else False
        result["top20_score_extreme_vs_reference"] = (
            self._numeric(result, "top20_score_mean")
            > float(baseline["top20_score_mean"]) + 2.0 * float(baseline["score_std"])
        ) if pd.notna(baseline["top20_score_mean"]) and pd.notna(baseline["score_std"]) else False
        result["confidence_up_outcome_worse"] = (
            self._numeric(result, "top20_score_mean").gt(float(baseline["top20_score_mean"]))
            & self._numeric(result, "top20_excess_return_5d").lt(
                float(baseline["top20_excess_return_5d"])
            )
        ) if pd.notna(baseline["top20_score_mean"]) and pd.notna(
            baseline["top20_excess_return_5d"]
        ) else False
        result["rank_separation_declined"] = (
            self._numeric(result, "top20_vs_outside_score_gap")
            < float(baseline["top20_vs_outside_score_gap"]) * 0.50
        ) if pd.notna(baseline["top20_vs_outside_score_gap"]) else False
        return result

    def top20_failure_exposure(
        self,
        reference: pd.DataFrame,
        failure: pd.DataFrame,
        features: Iterable[str],
    ) -> pd.DataFrame:
        feature_list = list(features)
        context_features = [
            feature for feature in feature_list
            if feature.startswith(("market_", "breadth_", "style_", "context_"))
        ]
        selected = [
            feature for feature in (*KEY_EXPOSURE_FEATURES, *context_features)
            if feature in feature_list
        ]
        selected = list(dict.fromkeys(selected))
        groups = {
            "q2_top20": reference.loc[self._numeric(reference, "rank").le(20)],
            "july_top20": failure.loc[self._numeric(failure, "rank").le(20)],
            "july_outside_top50": failure.loc[self._numeric(failure, "rank").gt(50)],
        }
        rows: list[dict[str, Any]] = []
        for group_name, group in groups.items():
            for feature in selected:
                values = self._numeric(group, feature)
                rows.append({
                    "group": group_name,
                    "feature": feature,
                    "metric_type": "numeric_distribution",
                    "category": None,
                    "row_count": int(len(group)),
                    "valid_count": int(values.notna().sum()),
                    "mean": self._mean(values),
                    "median": self._median(values),
                    "std": self._std(values),
                    "missing_rate": float(values.isna().mean()) if len(values) else None,
                    "share": None,
                })
            for feature in CATEGORICAL_EXPOSURES:
                if feature not in group.columns:
                    continue
                values = group[feature].astype("string").fillna("missing")
                shares = values.value_counts(normalize=True, dropna=False).sort_index()
                for category, share in shares.items():
                    rows.append({
                        "group": group_name,
                        "feature": feature,
                        "metric_type": "categorical_share",
                        "category": str(category),
                        "row_count": int(len(group)),
                        "valid_count": int(values.ne("missing").sum()),
                        "mean": None,
                        "median": None,
                        "std": None,
                        "missing_rate": float(values.eq("missing").mean()),
                        "share": float(share),
                    })
        return pd.DataFrame(rows)

    def july_failure_by_date(
        self,
        daily: pd.DataFrame,
        failure: pd.DataFrame,
    ) -> pd.DataFrame:
        daily_work = daily.copy()
        daily_work["prediction_date"] = pd.to_datetime(
            daily_work["prediction_date"], errors="coerce"
        ).dt.normalize()
        failure_dates = pd.DatetimeIndex(
            failure["prediction_date"].dropna().drop_duplicates().sort_values()
        )
        rows: list[dict[str, Any]] = []
        for position, date in enumerate(failure_dates):
            oof_date = failure.loc[failure["prediction_date"].eq(date)]
            daily_date = daily_work.loc[daily_work["prediction_date"].eq(date)]
            daily_row = daily_date.iloc[0] if not daily_date.empty else pd.Series(dtype=object)
            top20 = oof_date.loc[self._numeric(oof_date, "rank").le(20)]
            returns = self._numeric(oof_date, "future_return_5d")
            market_column = next((column for column in (
                "market_hs300_return_5d", "market_return_5d"
            ) if column in oof_date.columns), None)
            breadth_column = next((column for column in (
                "breadth_up_ratio_5d", "market_breadth"
            ) if column in oof_date.columns), None)
            non_overlapping = position % 5 == 0
            rows.append({
                "prediction_date": date.date().isoformat(),
                "valid_5d_label": bool(returns.notna().any()),
                "valid_5d_label_count": int(returns.notna().sum()),
                "daily_spearman_5d": self._json_value(daily_row.get("daily_spearman_5d")),
                "top10_excess_vs_outside_5d": self._json_value(
                    daily_row.get("top10_excess_vs_outside_5d")
                ),
                "top20_excess_vs_outside_5d": self._json_value(
                    daily_row.get("top20_excess_vs_outside_5d")
                ),
                "top50_excess_vs_outside_5d": self._json_value(
                    daily_row.get("top50_excess_vs_outside_5d")
                ),
                "top_bottom_spread_5d": self._json_value(
                    daily_row.get("top_bottom_spread_5d")
                ),
                "score_std": self._std(self._numeric(oof_date, "model_score")),
                "top20_avg_risk_score": self._mean(self._numeric(top20, "risk_score")),
                "top20_avg_overheat_score": self._mean(self._numeric(top20, "overheat_score")),
                "top20_avg_volatility_20d": self._mean(
                    self._numeric(top20, "volatility_20d")
                ),
                "market_return_5d": (
                    None if market_column is None else self._mean(self._numeric(oof_date, market_column))
                ),
                "breadth_up_ratio_5d": (
                    None if breadth_column is None else self._mean(self._numeric(oof_date, breadth_column))
                ),
                "model_month": date.strftime("%Y-%m"),
                "train_end_date": self._single_value(oof_date, "train_end_date"),
                "label_maturity_cutoff": self._single_value(oof_date, "label_maturity_cutoff"),
                "non_overlapping_5d_cohort": non_overlapping,
                "non_overlapping_cohort_id": (
                    f"cohort_{position // 5 + 1:02d}" if non_overlapping else None
                ),
                "overlap_window_group": int(position // 5 + 1),
            })
        return pd.DataFrame(rows)

    @staticmethod
    def _single_value(frame: pd.DataFrame, column: str) -> Any:
        if column not in frame.columns:
            return None
        values = frame[column].dropna().astype(str).unique().tolist()
        return values[0] if len(values) == 1 else (None if not values else values[-1])

    def _classification_summary(
        self,
        drift: pd.DataFrame,
        concept: pd.DataFrame,
        exposure_shift: pd.DataFrame,
        score: pd.DataFrame,
        coefficient_summary: dict[str, Any],
        july_by_date: pd.DataFrame,
    ) -> dict[str, Any]:
        drift_hits = drift.loc[
            self._numeric(drift, "psi").ge(0.20)
            | self._numeric(drift, "standardized_mean_difference").abs().ge(0.50)
        ]
        data_drift = len(drift_hits) >= 5
        important = set(
            exposure_shift.assign(
                _importance=self._numeric(exposure_shift, "failure_standardized_exposure_difference").abs()
            ).nlargest(20, "_importance")["feature"]
        )
        concept_hits = concept.loc[
            concept["sign_flipped"].fillna(False)
            & concept["feature"].isin(important)
            & self._numeric(concept, "reference_spearman").abs().ge(0.05)
            & self._numeric(concept, "failure_spearman").abs().ge(0.05)
        ]
        concept_drift = len(concept_hits) >= 3
        cosine = coefficient_summary.get("coefficient_cosine_similarity")
        sign_changes = int(coefficient_summary.get("coefficient_sign_change_count") or 0)
        coefficient_instability = bool(
            (cosine is not None and cosine < 0.80) or sign_changes >= 10
        )
        reference_score = score.loc[score["period"].eq("reference_period_q2")]
        failure_score = score.loc[score["period"].eq("failure_period")]
        score_collapse = False
        if not reference_score.empty and not failure_score.empty:
            ref = reference_score.iloc[0]
            fail = failure_score.iloc[0]
            ref_std = ref.get("score_std")
            fail_std = fail.get("score_std")
            ref_gap = ref.get("top20_vs_outside_score_gap")
            fail_gap = fail.get("top20_vs_outside_score_gap")
            score_collapse = bool(
                (pd.notna(ref_std) and pd.notna(fail_std) and ref_std > 0 and fail_std < ref_std * 0.50)
                or (
                    pd.notna(ref_gap) and pd.notna(fail_gap)
                    and ref_gap > 0 and fail_gap < ref_gap * 0.50
                )
            )
        key_exposure_hits = exposure_shift.loc[
            exposure_shift["feature"].isin(KEY_EXPOSURE_FEATURES)
            & self._numeric(exposure_shift, "failure_standardized_exposure_difference").abs().ge(1.0)
        ]
        exposure_concentration = len(key_exposure_hits) >= 3
        overlapping_warning = bool(
            july_by_date["valid_5d_label"].sum()
            > july_by_date.loc[july_by_date["non_overlapping_5d_cohort"], "valid_5d_label"].sum()
        ) if not july_by_date.empty else False

        hypotheses: list[str] = []
        for detected, text in (
            (concept_drift, "feature-return relationships reversed in July"),
            (data_drift, "July feature distributions shifted from Q2"),
            (coefficient_instability, "June and July standardized Logistic coefficients were unstable"),
            (score_collapse, "model score separation collapsed in July"),
            (exposure_concentration, "July Top20 concentrated in extreme risk or technical exposures"),
        ):
            if detected:
                hypotheses.append(text)
        insufficient: list[str] = []
        if concept["status"].eq("ok").sum() < 10:
            insufficient.append("fewer than 10 features have sufficient mature July 5D labels")
        if not coefficient_summary:
            insufficient.append("June/July model coefficients were not rebuilt or supplied")
        evidence = {
            "drift_feature_count": int(len(drift_hits)),
            "drift_features": drift_hits["feature"].head(20).tolist(),
            "important_sign_flip_count": int(len(concept_hits)),
            "important_sign_flip_features": concept_hits["feature"].tolist(),
            "coefficient_cosine_similarity": cosine,
            "coefficient_sign_change_count": sign_changes,
            "score_collapse_rule": "July score std or Top20-vs-outside gap < 50% of Q2",
            "failure_score_collapsed": bool(
                failure_score.iloc[0].get("score_collapsed_vs_reference", False)
            ) if not failure_score.empty else False,
            "failure_top20_score_extreme": bool(
                failure_score.iloc[0].get("top20_score_extreme_vs_reference", False)
            ) if not failure_score.empty else False,
            "failure_confidence_up_outcome_worse": bool(
                failure_score.iloc[0].get("confidence_up_outcome_worse", False)
            ) if not failure_score.empty else False,
            "failure_rank_separation_declined": bool(
                failure_score.iloc[0].get("rank_separation_declined", False)
            ) if not failure_score.empty else False,
            "concentrated_key_exposure_count": int(len(key_exposure_hits)),
            "concentrated_key_exposures": key_exposure_hits["feature"].tolist(),
            "valid_return_date_count": int(july_by_date["valid_5d_label"].sum()) if not july_by_date.empty else 0,
            "non_overlapping_valid_return_date_count": int(
                july_by_date.loc[
                    july_by_date["non_overlapping_5d_cohort"], "valid_5d_label"
                ].sum()
            ) if not july_by_date.empty else 0,
        }
        primary = hypotheses[0] if hypotheses else "insufficient evidence for a single July failure cause"
        return {
            "data_drift_detected": data_drift,
            "model_coefficient_instability_detected": coefficient_instability,
            "concept_drift_detected": concept_drift,
            "score_collapse_detected": score_collapse,
            "top20_exposure_concentration_detected": exposure_concentration,
            "overlapping_window_warning": overlapping_warning,
            "primary_failure_hypothesis": primary,
            "secondary_failure_hypotheses": hypotheses[1:],
            "evidence": evidence,
            "insufficient_evidence": insufficient,
            "recommended_next_experiment": (
                "Run a locked-feature July replay with Q2 coefficients versus July coefficients; "
                "compare non-overlapping 5D cohorts without changing model or Guard rules."
            ),
            "classification_rules": {
                "data_drift": "at least 5 features with PSI >= 0.20 or |SMD| >= 0.50",
                "coefficient_instability": "cosine similarity < 0.80 or at least 10 sign changes",
                "concept_drift": "at least 3 important features flip sign with |Spearman| >= 0.05",
                "score_collapse": "July score std or Top20-vs-outside gap < 50% of Q2",
                "top20_exposure_concentration": "at least 3 key exposures have July |SMD| >= 1.0",
            },
        }

    def analyze(
        self,
        oof: pd.DataFrame,
        daily: pd.DataFrame,
        dataset: pd.DataFrame,
        feature_columns: Iterable[str],
        *,
        monthly_coefficients: pd.DataFrame | None = None,
        monthly_stability: pd.DataFrame | None = None,
        rolling_stability: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        joined, features = self.prepare_analysis_frame(oof, dataset, feature_columns)
        masks = self._period_masks(joined)
        periods = {name: joined.loc[mask].copy() for name, mask in masks.items()}
        reference = periods["reference_period_q2"]
        failure = periods["failure_period"]
        drift_all = self.feature_drift_table(reference, failure, features)
        drift_top20 = self.feature_drift_table(
            reference.loc[self._numeric(reference, "rank").le(20)],
            failure.loc[self._numeric(failure, "rank").le(20)],
            features,
        )
        exposure_shift = self.top20_exposure_shift(reference, failure, features)
        concept = self.feature_concept_drift(reference, failure, features)
        score = self.score_distribution_shift(periods)
        exposure = self.top20_failure_exposure(reference, failure, features)
        july_by_date = self.july_failure_by_date(daily, failure)

        coefficients = monthly_coefficients if monthly_coefficients is not None else pd.DataFrame()
        if coefficients.empty:
            coefficients = pd.DataFrame(columns=[
                "month", "feature", "coefficient", "absolute_coefficient",
                "rank_by_absolute_coefficient", "coefficient_space",
            ])
            coefficient_change = pd.DataFrame(columns=[
                "feature", "coefficient_june", "coefficient_july", "absolute_change",
                "relative_change", "sign_changed", "rank_change",
            ])
            coefficient_summary: dict[str, Any] = {}
        else:
            coefficient_change, coefficient_summary = self.compare_model_coefficients(coefficients)
        classification = self._classification_summary(
            drift_all,
            concept,
            exposure_shift,
            score,
            coefficient_summary,
            july_by_date,
        )
        period_summary = {
            name: {
                "start_date": None if frame.empty else frame["prediction_date"].min().date().isoformat(),
                "end_date": None if frame.empty else frame["prediction_date"].max().date().isoformat(),
                "prediction_date_count": int(frame["prediction_date"].nunique()),
                "row_count": int(len(frame)),
                "valid_return_date_count": int(
                    frame.loc[self._numeric(frame, "future_return_5d").notna(), "prediction_date"].nunique()
                ),
            }
            for name, frame in periods.items()
        }
        summary = {
            **classification,
            "periods": period_summary,
            "feature_count": int(len(features)),
            "feature_columns": features,
            "coefficient_comparison": coefficient_summary,
            "coefficient_semantics": (
                "Logistic coefficients are extracted in StandardScaler space after median imputation; "
                "magnitudes are comparable across standardized input features."
            ),
            "non_overlapping_cohort_definition": (
                "select prediction-date positions 0, 5, 10, ... within the failure period; "
                "each selected cohort begins after the prior selected 5D horizon"
            ),
            "temporal_context": {
                "monthly_stability_rows": int(
                    0 if monthly_stability is None else len(monthly_stability)
                ),
                "rolling_stability_rows": int(
                    0 if rolling_stability is None else len(rolling_stability)
                ),
            },
            "research_only": True,
            "model_or_guard_modified": False,
        }
        return {
            "feature_drift_all": drift_all,
            "feature_drift_top20": drift_top20,
            "top20_exposure_shift": exposure_shift,
            "feature_concept_drift": concept,
            "monthly_model_coefficients": coefficients,
            "model_coefficient_change": coefficient_change,
            "score_distribution_shift": score,
            "top20_failure_exposure": exposure,
            "july_failure_by_date": july_by_date,
            "failure_diagnostics_summary": self._json_value(summary),
        }

    def write_outputs(
        self,
        diagnostics_dir: str | Path,
        analysis: dict[str, Any],
    ) -> dict[str, str]:
        output = Path(diagnostics_dir)
        output.mkdir(parents=True, exist_ok=True)
        paths = {key: str(output / name) for key, name in self.OUTPUT_NAMES.items()}
        for key, path in paths.items():
            if key == "failure_diagnostics_summary":
                self._write_json(Path(path), analysis[key])
            else:
                analysis[key].to_csv(path, index=False, encoding="utf-8-sig")
        return paths

    def run_existing(
        self,
        dataset_path: str | Path,
        output_dir: str | Path,
        *,
        rebuild_coefficients: bool = True,
        diagnostics_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        dataset_file = Path(dataset_path)
        output = Path(output_dir)
        required = {
            "oof": output / "unified_oof_predictions.csv",
            "daily": output / "daily_evaluation_by_date.csv",
            "monthly": output / "monthly_stability.csv",
            "rolling": output / "rolling_stability.csv",
            "metadata": output / "unified_model_evaluation_metadata.json",
        }
        missing = [str(path) for path in [dataset_file, *required.values()] if not path.exists()]
        if missing:
            raise FileNotFoundError(f"failure diagnostic inputs missing: {missing}")
        protected_paths = {"dataset": dataset_file, **required}
        protected_hashes = {
            name: file_sha256(path) for name, path in protected_paths.items()
        }
        dataset = UnifiedModelEvaluator.read_research_csv(dataset_file)
        oof = pd.read_csv(required["oof"], encoding="utf-8-sig", low_memory=False)
        daily = pd.read_csv(required["daily"], encoding="utf-8-sig", low_memory=False)
        monthly = pd.read_csv(required["monthly"], encoding="utf-8-sig", low_memory=False)
        rolling = pd.read_csv(required["rolling"], encoding="utf-8-sig", low_memory=False)
        metadata = json.loads(required["metadata"].read_text(encoding="utf-8"))
        feature_columns = metadata.get("feature_columns") or metadata.get("oof_config", {}).get(
            "feature_columns", []
        )
        coefficients = (
            self.rebuild_monthly_coefficients(dataset, metadata)
            if rebuild_coefficients else pd.DataFrame()
        )
        analysis = self.analyze(
            oof,
            daily,
            dataset,
            feature_columns,
            monthly_coefficients=coefficients,
            monthly_stability=monthly,
            rolling_stability=rolling,
        )
        paths = self.write_outputs(
            diagnostics_dir or output / "failure_diagnostics",
            analysis,
        )
        changed_inputs = [
            name for name, path in protected_paths.items()
            if file_sha256(path) != protected_hashes[name]
        ]
        if changed_inputs:
            raise RuntimeError(f"failure diagnostics modified protected inputs: {changed_inputs}")
        return {
            "summary": analysis["failure_diagnostics_summary"],
            "output_files": paths,
            "coefficient_models_rebuilt": list(COEFFICIENT_MONTHS) if rebuild_coefficients else [],
        }
