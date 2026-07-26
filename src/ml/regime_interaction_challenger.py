from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from src.ml.ml_preprocess import MLPreprocessor
from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    feature_columns_sha256,
    file_sha256,
    pipeline_model_parameters,
)
from src.ml.unified_model_evaluation import (
    HORIZONS,
    PURGE_METHOD,
    PURGE_VERSION,
    REQUIRED_TOP_K,
    UnifiedEvaluationConfig,
    UnifiedModelEvaluator,
)
from src.ml.walk_forward import (
    label_maturity_dates,
    mature_training_mask,
    normalized_trading_dates,
)


CHALLENGER_VERSION = "regime_interaction_logistic_v1"
CHALLENGER_DESIGN_CUTOFF = "2026-07-24"
DIAGNOSTIC_PERIOD_START = "2026-07-01"
DIAGNOSTIC_PERIOD_END = "2026-07-24"
CONTEXT_CONSTANT_RATE = 0.99
STOCK_VARYING_RATE = 0.50

INTERACTION_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("momentum_score", "breadth_up_ratio_5d"),
    ("trend_score", "breadth_above_ma20_ratio"),
    ("risk_score", "breadth_up_ratio_5d"),
    ("risk_score", "market_hs300_max_drawdown_20d"),
    ("overheat_score", "market_cyb_volatility_20d"),
    ("volatility_20d", "market_hs300_volatility_20d"),
    ("volatility_20d", "market_cyb_volatility_20d"),
    ("volume_score", "breadth_positive_volume_ratio_5d"),
    ("amount_ratio_5d", "breadth_positive_volume_ratio_5d"),
    ("return_5d", "market_hs300_return_20d"),
    ("relative_to_hs300_return_5d", "market_hs300_ma5_ma20_gap"),
    ("relative_to_zz500_return_5d", "market_zz500_ma5_ma20_gap"),
    ("relative_to_breadth_median_return_5d", "breadth_up_ratio_5d"),
    ("max_drawdown_20d", "market_hs300_max_drawdown_20d"),
    ("rsi_14", "breadth_up_ratio_5d"),
    ("momentum_score", "style_momentum_spread_5d"),
    ("volatility_20d", "style_volatility_spread_5d"),
    ("amount_ratio_5d", "style_activity_spread_5d"),
)

ACCEPTANCE_THRESHOLDS = {
    "recent_top20_excess_improvement": 0.01,
    "diagnostic_july_minimum_non_overlapping_5d_cohorts": 3,
    "diagnostic_july_minimum_positive_improvement_dates": 2,
    "diagnostic_july_maximum_single_date_improvement_share": 0.80,
    "full_history_top20_excess_max_decline": 0.003,
    "weekly_net_return_max_decline": 0.002,
    "turnover_max_increase": 0.15,
    "max_drawdown_max_worsening": 0.03,
    "pre_design_top20_excess_max_decline": 0.003,
    "pre_design_weekly_net_return_max_decline": 0.002,
    "minimum_positive_improvement_dates": 2,
    "minimum_positive_improvement_months": 2,
    "maximum_single_month_improvement_share": 0.80,
}

KEY_COLUMNS = ("prediction_date", "symbol", "prediction_timing")
BASELINE_FILES = (
    "unified_oof_predictions.csv",
    "unified_model_evaluation_summary.json",
    "unified_model_evaluation_metadata.json",
)


@dataclass(frozen=True)
class RegimeInteractionConfig:
    mode: str = "smoke"
    target: str = "future_top30_5d"
    start_date: str | None = None
    end_date: str | None = None
    required_dataset_max_date: str | None = "2026-07-24"
    required_feature_count: int | None = 72
    required_initial_train_end: str | None = "2025-09-30"
    smoke_date_count: int = 3

    def validate(self) -> None:
        if self.mode not in {"smoke", "full"}:
            raise ValueError("mode must be smoke or full")
        if self.target != "future_top30_5d":
            raise ValueError("v1.0 requires target=future_top30_5d")
        if self.smoke_date_count not in {2, 3}:
            raise ValueError("smoke_date_count must be 2 or 3")
        if self.start_date and self.end_date:
            if pd.Timestamp(self.start_date) > pd.Timestamp(self.end_date):
                raise ValueError("start_date must not be after end_date")
        if self.mode == "full" and (self.start_date or self.end_date):
            raise ValueError(
                "full mode must use the complete aligned Baseline OOF window"
            )


@dataclass(frozen=True)
class InteractionDefinition:
    name: str
    stock_feature: str
    context_feature: str

    def as_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "stock_feature": self.stock_feature,
            "context_feature": self.context_feature,
        }


@dataclass
class BaselineBundle:
    oof: pd.DataFrame
    metadata: dict[str, Any]
    summary: dict[str, Any]
    feature_columns: list[str]
    model_parameters: dict[str, Any]
    contract: dict[str, Any]
    file_hashes: dict[str, str]


class BaselineContractError(ValueError):
    def __init__(self, mismatches: list[dict[str, Any]]) -> None:
        self.mismatches = mismatches
        fields = ", ".join(str(item["field"]) for item in mismatches)
        super().__init__(f"Baseline contract mismatch: {fields}")


class FixedInteractionTransformer:
    """Stateless ordered row-wise products for the frozen interaction spec."""

    def __init__(
        self,
        baseline_features: Sequence[str],
        interactions: Sequence[tuple[str, str, str]],
    ) -> None:
        self.baseline_features = tuple(str(value) for value in baseline_features)
        self.interactions = tuple(
            (str(name), str(left), str(right))
            for name, left, right in interactions
        )

    def fit(self, frame: pd.DataFrame, y: Any = None) -> "FixedInteractionTransformer":
        self._validate_columns(frame)
        self.feature_names_in_ = np.asarray(self.baseline_features, dtype=object)
        self.n_features_in_ = len(self.baseline_features)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        self._validate_columns(frame)
        result = frame.loc[:, list(self.baseline_features)].apply(
            pd.to_numeric, errors="coerce"
        )
        for name, left, right in self.interactions:
            result[name] = (
                pd.to_numeric(frame[left], errors="coerce")
                * pd.to_numeric(frame[right], errors="coerce")
            )
        infinite_columns = [
            column
            for column in result.columns
            if np.isinf(result[column].to_numpy(dtype=float, na_value=np.nan)).any()
        ]
        if infinite_columns:
            raise ValueError(
                "non-finite values found after interaction generation: "
                + ", ".join(infinite_columns)
            )
        return result

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        names = [
            *self.baseline_features,
            *(name for name, _, _ in self.interactions),
        ]
        return np.asarray(names, dtype=object)

    def _validate_columns(self, frame: pd.DataFrame) -> None:
        required = set(self.baseline_features)
        required.update(left for _, left, _ in self.interactions)
        required.update(right for _, _, right in self.interactions)
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"interaction input missing columns: {missing}")


class RegimeInteractionChallenger:
    OUTPUT_NAMES = {
        "context_audit_csv": "context_feature_audit.csv",
        "context_audit_json": "context_feature_audit.json",
        "interaction_spec": "interaction_spec.json",
        "acceptance_spec": "acceptance_spec.json",
        "config_hash": "challenger_config_hash.json",
        "oof": "challenger_oof_predictions.csv",
        "by_date": "baseline_vs_challenger_by_date.csv",
        "by_month": "baseline_vs_challenger_by_month.csv",
        "by_week": "baseline_vs_challenger_by_week.csv",
        "summary": "regime_interaction_summary.json",
        "metadata": "regime_interaction_metadata.json",
    }

    def __init__(self, config: RegimeInteractionConfig | None = None) -> None:
        self.config = config or RegimeInteractionConfig()
        self.config.validate()
        self.preprocessor = MLPreprocessor()

    @staticmethod
    def interaction_name(stock_feature: str, context_feature: str) -> str:
        return f"interaction__{stock_feature}__x__{context_feature}"

    def audit_context_features(
        self,
        frame: pd.DataFrame,
        feature_columns: Sequence[str],
    ) -> pd.DataFrame:
        if "as_of_date" not in frame.columns:
            raise ValueError("context audit requires as_of_date")
        dates = pd.to_datetime(frame["as_of_date"], errors="coerce").dt.normalize()
        rows: list[dict[str, Any]] = []
        for feature in feature_columns:
            if feature not in frame.columns:
                rows.append({
                    "feature": feature,
                    "date_count": 0,
                    "avg_unique_values_per_date": None,
                    "median_unique_values_per_date": None,
                    "max_unique_values_per_date": None,
                    "date_constant_rate": None,
                    "classification": "invalid",
                    "valid_value_count": 0,
                    "non_finite_value_count": 0,
                    "varying_date_count": 0,
                })
                continue
            numeric = pd.to_numeric(frame[feature], errors="coerce")
            values = numeric.to_numpy(dtype=float, na_value=np.nan)
            non_finite_count = int(np.isinf(values).sum())
            numeric = numeric.mask(np.isinf(values))
            valid = pd.DataFrame({"date": dates, "value": numeric}).dropna()
            unique_by_date = valid.groupby("date", sort=True)["value"].nunique()
            date_count = int(len(unique_by_date))
            constant_rate = (
                None
                if date_count == 0
                else float(unique_by_date.le(1).mean())
            )
            varying_count = int(unique_by_date.gt(1).sum())
            if date_count == 0 or non_finite_count:
                classification = "invalid"
            elif constant_rate is not None and constant_rate >= CONTEXT_CONSTANT_RATE:
                classification = "date_constant_context"
            elif (
                date_count >= 2
                and varying_count >= 2
                and varying_count / date_count >= STOCK_VARYING_RATE
            ):
                classification = "stock_varying"
            else:
                classification = "mixed"
            rows.append({
                "feature": feature,
                "date_count": date_count,
                "avg_unique_values_per_date": self._number(unique_by_date.mean()),
                "median_unique_values_per_date": self._number(unique_by_date.median()),
                "max_unique_values_per_date": self._number(unique_by_date.max()),
                "date_constant_rate": constant_rate,
                "classification": classification,
                "valid_value_count": int(numeric.notna().sum()),
                "non_finite_value_count": non_finite_count,
                "varying_date_count": varying_count,
            })
        return pd.DataFrame(rows)

    def select_interactions(
        self,
        audit: pd.DataFrame,
        feature_columns: Sequence[str],
    ) -> tuple[list[InteractionDefinition], list[dict[str, Any]]]:
        features = set(str(value) for value in feature_columns)
        lookup = (
            audit.set_index("feature").to_dict(orient="index")
            if not audit.empty
            else {}
        )
        selected: list[InteractionDefinition] = []
        skipped: list[dict[str, Any]] = []
        for stock, context in INTERACTION_CANDIDATES:
            name = self.interaction_name(stock, context)
            reason: str | None = None
            if self._unsafe_feature(stock) or self._unsafe_feature(context):
                reason = "label_or_future_feature_not_allowed"
            elif stock not in features:
                reason = "stock_feature_missing_from_baseline"
            elif context not in features:
                reason = "context_feature_missing_from_baseline"
            else:
                stock_audit = lookup.get(stock, {})
                context_audit = lookup.get(context, {})
                if stock_audit.get("classification") != "stock_varying":
                    reason = (
                        "stock_feature_not_stock_varying:"
                        f"{stock_audit.get('classification', 'missing_audit')}"
                    )
                elif (
                    context_audit.get("classification") != "date_constant_context"
                    or self._number(context_audit.get("date_constant_rate")) is None
                    or float(context_audit["date_constant_rate"])
                    < CONTEXT_CONSTANT_RATE
                ):
                    reason = (
                        "context_feature_not_date_constant_context:"
                        f"{context_audit.get('classification', 'missing_audit')}"
                    )
            if reason is None:
                selected.append(InteractionDefinition(name, stock, context))
            else:
                skipped.append({
                    "name": name,
                    "stock_feature": stock,
                    "context_feature": context,
                    "skipped_reason": reason,
                })
        return selected, skipped

    def build_pipeline(
        self,
        feature_columns: Sequence[str],
        interactions: Sequence[InteractionDefinition],
    ) -> Any:
        from sklearn.pipeline import Pipeline

        baseline = self.preprocessor.build_pipeline("logistic")
        transformer = FixedInteractionTransformer(
            feature_columns,
            tuple(
                (item.name, item.stock_feature, item.context_feature)
                for item in interactions
            ),
        )
        return Pipeline([
            ("interactions", transformer),
            *baseline.steps,
        ])

    def validate_baseline_contract(
        self,
        dataset_path: str | Path,
        baseline_oof_path: str | Path,
        baseline_metadata_path: str | Path,
        baseline_summary_path: str | Path,
    ) -> tuple[pd.DataFrame, BaselineBundle]:
        dataset = Path(dataset_path)
        oof_path = Path(baseline_oof_path)
        metadata_path = Path(baseline_metadata_path)
        summary_path = Path(baseline_summary_path)
        for path in (dataset, oof_path, metadata_path, summary_path):
            if not path.exists():
                raise FileNotFoundError(f"required input not found: {path}")

        hashes = {
            "baseline_oof_sha256": file_sha256(oof_path),
            "baseline_summary_sha256": file_sha256(summary_path),
            "baseline_metadata_sha256": file_sha256(metadata_path),
        }
        frame = UnifiedModelEvaluator.read_research_csv(dataset)
        oof = pd.read_csv(oof_path, encoding="utf-8-sig", low_memory=False)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        signature = self._dataset_signature(dataset, frame)
        mismatches: list[dict[str, Any]] = []
        checks: list[dict[str, Any]] = []

        def check(field: str, expected: Any, actual: Any, source: str) -> None:
            match = self._canonical(expected) == self._canonical(actual)
            item = {
                "field": field,
                "expected": expected,
                "actual": actual,
                "source": source,
                "match": match,
            }
            checks.append(item)
            if not match:
                mismatches.append(item)

        metadata_signature = metadata.get("dataset_signature") or {}
        for field in (
            "dataset_hash",
            "dataset_rows",
            "dataset_min_date",
            "dataset_max_date",
        ):
            check(
                field,
                metadata_signature.get(field),
                signature.get(field),
                "baseline_metadata.dataset_signature",
            )
        check(
            "dataset_hash_top_level",
            metadata.get("dataset_hash"),
            signature["dataset_hash"],
            "baseline_metadata.dataset_hash",
        )
        if self.config.required_dataset_max_date is not None:
            check(
                "required_dataset_max_date",
                self.config.required_dataset_max_date,
                signature["dataset_max_date"],
                "challenger_v1_formal_contract",
            )

        windows = [
            item
            for item in metadata.get("walk_forward_windows", [])
            if item.get("status") == "trained"
        ]
        feature_columns = list(windows[0].get("feature_columns", [])) if windows else []
        for index, window in enumerate(windows):
            check(
                f"walk_forward_windows[{index}].feature_columns",
                feature_columns,
                list(window.get("feature_columns", [])),
                "baseline_metadata.walk_forward_windows",
            )
        check(
            "feature_columns_set",
            sorted(metadata.get("feature_columns", [])),
            sorted(feature_columns),
            "derived_from_trained_window_feature_columns",
        )
        check(
            "feature_count",
            metadata.get("feature_count"),
            len(feature_columns),
            "derived_from_ordered_feature_columns",
        )
        if self.config.required_feature_count is not None:
            check(
                "required_feature_count",
                self.config.required_feature_count,
                len(feature_columns),
                "challenger_v1_formal_contract",
            )
        feature_hash = feature_columns_sha256(feature_columns)
        metadata_feature_hash = metadata.get("feature_columns_hash") or feature_hash
        check(
            "feature_columns_hash",
            metadata_feature_hash,
            feature_hash,
            (
                "baseline_metadata.feature_columns_hash"
                if metadata.get("feature_columns_hash")
                else "derived_from_ordered_feature_columns"
            ),
        )

        current_parameters = pipeline_model_parameters(
            self.preprocessor.build_pipeline("logistic")
        )
        window_parameters = (
            dict(windows[0].get("model_parameters") or {}) if windows else {}
        )
        check(
            "model_parameters",
            window_parameters,
            current_parameters,
            "complete trained-window parameters vs build_pipeline('logistic')",
        )
        for index, window in enumerate(windows):
            check(
                f"walk_forward_windows[{index}].model_parameters",
                window_parameters,
                window.get("model_parameters"),
                "baseline_metadata.walk_forward_windows",
            )

        oof_config = metadata.get("oof_config") or {}
        check("target", self.config.target, metadata.get("target"), "baseline_metadata")
        check(
            "oof_target",
            [self.config.target],
            sorted(oof.get("target", pd.Series(dtype=str)).dropna().astype(str).unique()),
            "baseline_oof",
        )
        check("model_type", "logistic", metadata.get("model_type"), "baseline_metadata")
        check(
            "oof_model_type",
            ["logistic"],
            sorted(oof.get("model_type", pd.Series(dtype=str)).dropna().astype(str).unique()),
            "baseline_oof",
        )
        if self.config.required_initial_train_end is not None:
            check(
                "initial_train_end",
                self.config.required_initial_train_end,
                oof_config.get("initial_train_end"),
                "baseline_metadata.oof_config",
            )
        elif not oof_config.get("initial_train_end"):
            check(
                "initial_train_end",
                "present",
                oof_config.get("initial_train_end"),
                "baseline_metadata.oof_config",
            )
        check(
            "walk_forward_schedule",
            "monthly expanding window; one Logistic model per prediction month",
            metadata.get("walk_forward_method"),
            "baseline_metadata",
        )
        check("purge_method", PURGE_METHOD, metadata.get("purge_method"), "baseline_metadata")
        check("purge_version", PURGE_VERSION, metadata.get("purge_version"), "baseline_metadata")
        check(
            "prediction_timing",
            "after_close",
            metadata.get("prediction_timing"),
            "baseline_metadata",
        )
        check("universe_mode", "fixed_liquid500", metadata.get("universe_mode"), "baseline_metadata")
        check("universe_size", 500, self._universe_size(metadata), "derived_from_universe_mode")
        check(
            "point_in_time_universe",
            False,
            metadata.get("point_in_time_universe"),
            "baseline_metadata",
        )
        check(
            "top_k_definition",
            {
                "top_k": list(REQUIRED_TOP_K),
                "semantics": "cumulative ranks 1..K; outside_top50 is rank > 50",
            },
            {
                "top_k": list(metadata.get("top_k", [])),
                "semantics": metadata.get("top_k_semantics"),
            },
            "derived_from_baseline_top_k_fields",
        )
        cost = metadata.get("transaction_cost_config") or {}
        transaction_cost = self._number(cost.get("transaction_cost_bps"))
        slippage = self._number(cost.get("slippage_bps"))
        expected_cost_rate = (
            None
            if transaction_cost is None or slippage is None
            else 2.0 * (transaction_cost + slippage) / 10000.0
        )
        check(
            "cost_definition",
            {
                "definition": "2 * (transaction_cost_bps + slippage_bps) / 10000",
                "round_trip_cost_rate": expected_cost_rate,
                "application": (
                    "full round-trip cost deducted from each non-overlapping "
                    "portfolio return"
                ),
            },
            {
                "definition": cost.get("definition"),
                "round_trip_cost_rate": cost.get("round_trip_cost_rate"),
                "application": metadata.get("transaction_cost_application"),
            },
            "derived_from_baseline_cost_fields",
        )

        duplicate_count = int(oof.duplicated(list(KEY_COLUMNS)).sum())
        check(
            "duplicate_key_count",
            0,
            duplicate_count,
            "baseline_oof",
        )
        self._validate_window_schedule(oof, windows, check)
        if mismatches:
            raise BaselineContractError(mismatches)

        contract = {
            "status": "matched",
            "checks": checks,
            "mismatch_fields": [],
            "dataset_signature": signature,
            "feature_columns_hash": feature_hash,
            "feature_columns_hash_source": (
                "baseline_metadata"
                if metadata.get("feature_columns_hash")
                else "derived_from_ordered_trained_window_feature_columns"
            ),
            "model_parameters": current_parameters,
            "walk_forward_schedule_hash": self._hash_payload([
                self._window_identity(item) for item in windows
            ]),
            "universe_size": 500,
            "top_k_definition": {
                "top_k": list(REQUIRED_TOP_K),
                "semantics": metadata.get("top_k_semantics"),
            },
            "cost_definition": {
                **cost,
                "application": metadata.get("transaction_cost_application"),
            },
        }
        return frame, BaselineBundle(
            oof=oof,
            metadata=metadata,
            summary=summary,
            feature_columns=feature_columns,
            model_parameters=current_parameters,
            contract=contract,
            file_hashes=hashes,
        )

    def build_challenger_oof(
        self,
        frame: pd.DataFrame,
        baseline: BaselineBundle,
        interactions: Sequence[InteractionDefinition],
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        evaluator = self._unified_evaluator(baseline.metadata)
        work, _, source_duplicate_count = evaluator._prepare_frame(frame)
        calendar = normalized_trading_dates(work["_as_of_date"])
        target_values = pd.to_numeric(work[self.config.target], errors="coerce")
        baseline_scope = self._baseline_scope(baseline.oof)
        windows_by_id = {
            item["walk_forward_window_id"]: item
            for item in baseline.metadata.get("walk_forward_windows", [])
            if item.get("status") == "trained"
        }
        prediction_features = self._prediction_feature_rows(
            baseline_scope, work, baseline.feature_columns
        )
        scores = pd.Series(np.nan, index=baseline_scope.index, dtype=float)
        window_audit: list[dict[str, Any]] = []

        for window_id, raw_rows in baseline_scope.groupby(
            "walk_forward_window_id", sort=False
        ):
            window = windows_by_id.get(str(window_id))
            if window is None:
                raise ValueError(f"Baseline window metadata missing: {window_id}")
            label_cutoff = pd.Timestamp(window["label_maturity_cutoff"]).normalize()
            train_mask = mature_training_mask(
                work["_as_of_date"],
                target_values,
                self.config.target,
                label_cutoff,
                max_sample_date=label_cutoff,
                trading_dates=calendar,
            )
            train = work.loc[train_mask].copy()
            train_dates = pd.to_datetime(train["_as_of_date"], errors="coerce")
            maturity = label_maturity_dates(
                train["_as_of_date"], self.config.target, calendar
            )
            training_rows = int(len(train))
            train_start = train_dates.min().date().isoformat()
            train_end = train_dates.max().date().isoformat()
            self._require_equal(
                f"{window_id}.training_rows",
                int(window["training_rows"]),
                training_rows,
            )
            self._require_equal(
                f"{window_id}.train_start_date",
                str(window["train_start_date"]),
                train_start,
            )
            self._require_equal(
                f"{window_id}.train_end_date",
                str(window["train_end_date"]),
                train_end,
            )
            immature_count = int(maturity.gt(label_cutoff).sum())
            if immature_count:
                raise ValueError(
                    f"{window_id} label maturity purge mismatch: {immature_count}"
                )
            y_train = pd.to_numeric(
                train[self.config.target], errors="coerce"
            ).astype(int)
            if y_train.nunique() < 2:
                raise ValueError(f"{window_id} training target has fewer than two classes")
            pipeline = self.build_pipeline(baseline.feature_columns, interactions)
            parameters = pipeline_model_parameters(pipeline)
            self._require_equal(
                f"{window_id}.model_parameters",
                baseline.model_parameters,
                parameters,
            )
            pipeline.fit(train[baseline.feature_columns], y_train)
            row_index = raw_rows.index
            predicted = pipeline.predict_proba(
                prediction_features.loc[row_index, baseline.feature_columns]
            )[:, 1]
            if not np.isfinite(predicted).all():
                raise ValueError(f"{window_id} produced non-finite model scores")
            scores.loc[row_index] = predicted
            window_audit.append({
                "walk_forward_window_id": str(window_id),
                "prediction_start_date": str(raw_rows["prediction_date"].min()),
                "prediction_end_date": str(raw_rows["prediction_date"].max()),
                "prediction_rows": int(len(raw_rows)),
                "training_rows": training_rows,
                "train_start_date": train_start,
                "train_end_date": train_end,
                "label_maturity_cutoff": label_cutoff.date().isoformat(),
                "immature_training_label_count": immature_count,
                "training_row_after_cutoff_count": int(
                    train_dates.gt(label_cutoff).sum()
                ),
                "baseline_feature_count": len(baseline.feature_columns),
                "interaction_feature_count": len(interactions),
                "total_feature_count": len(baseline.feature_columns) + len(interactions),
                "model_parameters": parameters,
                "fit_count": 1,
            })
        if scores.isna().any():
            raise ValueError(
                f"Challenger scoring missed {int(scores.isna().sum())} Baseline rows"
            )
        challenger = baseline_scope.copy()
        challenger["model_score"] = scores
        challenger = self._assign_ranks(challenger)
        challenger["feature_count"] = (
            len(baseline.feature_columns) + len(interactions)
        )
        challenger["model_type"] = CHALLENGER_VERSION
        challenger["evaluation_source"] = "historical_oof_challenger"
        audit = {
            "source_duplicate_count": source_duplicate_count,
            "prediction_rows": int(len(challenger)),
            "prediction_dates": sorted(
                challenger["prediction_date"].astype(str).unique().tolist()
            ),
            "walk_forward_method": baseline.metadata.get("walk_forward_method"),
            "purge_method": PURGE_METHOD,
            "purge_version": PURGE_VERSION,
            "walk_forward_windows": window_audit,
            "fit_count": len(window_audit),
            "fit_count_definition": "one fit per represented monthly Baseline window",
            "leakage_check_summary": {
                "training_row_after_cutoff_count": sum(
                    item["training_row_after_cutoff_count"]
                    for item in window_audit
                ),
                "immature_training_label_count": sum(
                    item["immature_training_label_count"]
                    for item in window_audit
                ),
            },
        }
        return challenger, audit

    def validate_row_alignment(
        self,
        baseline_oof: pd.DataFrame,
        challenger_oof: pd.DataFrame,
    ) -> dict[str, Any]:
        baseline_keys = self._key_series(baseline_oof)
        challenger_keys = self._key_series(challenger_oof)
        baseline_set = set(baseline_keys)
        challenger_set = set(challenger_keys)
        report = {
            "baseline_row_count": int(len(baseline_oof)),
            "challenger_row_count": int(len(challenger_oof)),
            "baseline_key_hash": self._hash_lines(baseline_keys),
            "challenger_key_hash": self._hash_lines(challenger_keys),
            "duplicate_key_count": int(
                challenger_oof.duplicated(list(KEY_COLUMNS)).sum()
            ),
            "baseline_duplicate_key_count": int(
                baseline_oof.duplicated(list(KEY_COLUMNS)).sum()
            ),
            "missing_baseline_key_count": len(challenger_set - baseline_set),
            "missing_challenger_key_count": len(baseline_set - challenger_set),
        }
        report["strictly_aligned"] = bool(
            report["baseline_row_count"] == report["challenger_row_count"]
            and report["baseline_key_hash"] == report["challenger_key_hash"]
            and report["duplicate_key_count"] == 0
            and report["baseline_duplicate_key_count"] == 0
            and report["missing_baseline_key_count"] == 0
            and report["missing_challenger_key_count"] == 0
        )
        if not report["strictly_aligned"]:
            raise ValueError(f"Baseline/Challenger row alignment failed: {report}")
        return report

    def comparison_by_date(
        self,
        baseline_oof: pd.DataFrame,
        challenger_oof: pd.DataFrame,
        evaluator: UnifiedModelEvaluator,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        self.validate_row_alignment(baseline_oof, challenger_oof)
        baseline_daily = evaluator.daily_evaluation(baseline_oof)
        challenger_daily = evaluator.daily_evaluation(challenger_oof)
        baseline_daily_lookup = baseline_daily.set_index(
            ["prediction_date", "prediction_timing"]
        )
        challenger_daily_lookup = challenger_daily.set_index(
            ["prediction_date", "prediction_timing"]
        )
        rows: list[dict[str, Any]] = []
        grouped = baseline_oof.groupby(
            ["prediction_date", "prediction_timing"], sort=True
        )
        for key, baseline_group in grouped:
            mask = (
                challenger_oof["prediction_date"].astype(str).eq(str(key[0]))
                & challenger_oof["prediction_timing"].astype(str).eq(str(key[1]))
            )
            challenger_group = challenger_oof.loc[mask]
            merged = baseline_group[[
                "symbol", "rank", "model_score"
            ]].merge(
                challenger_group[["symbol", "rank", "model_score"]],
                on="symbol",
                suffixes=("_baseline", "_challenger"),
                validate="one_to_one",
            )
            row: dict[str, Any] = {
                "prediction_date": str(key[0]),
                "prediction_timing": str(key[1]),
                "symbol_count": int(len(merged)),
                "rank_spearman": self._correlation(
                    merged["rank_baseline"],
                    merged["rank_challenger"],
                    method="spearman",
                ),
                "score_correlation": self._correlation(
                    merged["model_score_baseline"],
                    merged["model_score_challenger"],
                    method="pearson",
                ),
            }
            for top_k in REQUIRED_TOP_K:
                baseline_top = set(
                    merged.loc[merged["rank_baseline"].le(top_k), "symbol"]
                )
                challenger_top = set(
                    merged.loc[merged["rank_challenger"].le(top_k), "symbol"]
                )
                overlap = len(baseline_top & challenger_top)
                union = len(baseline_top | challenger_top)
                row[f"top{top_k}_overlap_count"] = overlap
                row[f"top{top_k}_jaccard"] = (
                    None if union == 0 else float(overlap / union)
                )
            baseline_row = baseline_daily_lookup.loc[key]
            challenger_row = challenger_daily_lookup.loc[key]
            for horizon in HORIZONS:
                column = f"daily_spearman_{horizon}d"
                row[f"baseline_{column}"] = self._number(baseline_row.get(column))
                row[f"challenger_{column}"] = self._number(
                    challenger_row.get(column)
                )
            for top_k in REQUIRED_TOP_K:
                for metric in ("avg_return", "excess_vs_outside"):
                    column = f"top{top_k}_{metric}_5d"
                    baseline_value = self._number(baseline_row.get(column))
                    challenger_value = self._number(challenger_row.get(column))
                    row[f"baseline_{column}"] = baseline_value
                    row[f"challenger_{column}"] = challenger_value
                    row[f"challenger_minus_baseline_{column}"] = self._difference(
                        challenger_value, baseline_value
                    )
            for column in ("top_bottom_spread_5d", "outside_top50_avg_return_5d"):
                row[f"baseline_{column}"] = self._number(baseline_row.get(column))
                row[f"challenger_{column}"] = self._number(
                    challenger_row.get(column)
                )
            rows.append(row)
        return pd.DataFrame(rows), baseline_daily, challenger_daily

    def comparison_by_month(self, by_date: pd.DataFrame) -> pd.DataFrame:
        if by_date.empty:
            return pd.DataFrame()
        work = by_date.copy()
        work["month"] = pd.to_datetime(
            work["prediction_date"], errors="coerce"
        ).dt.to_period("M").astype(str)
        rows: list[dict[str, Any]] = []
        for month, group in work.groupby("month", sort=True):
            row: dict[str, Any] = {
                "month": str(month),
                "date_count": int(group["prediction_date"].nunique()),
            }
            for column in work.columns:
                if column in {"prediction_date", "prediction_timing", "month"}:
                    continue
                if pd.api.types.is_numeric_dtype(work[column]):
                    row[column] = self._mean(group[column])
            rows.append(row)
        return pd.DataFrame(rows)

    def comparison_by_week(
        self,
        baseline_weekly: pd.DataFrame,
        challenger_weekly: pd.DataFrame,
    ) -> pd.DataFrame:
        keys = [
            "week_end_date",
            "next_week_first_date",
            "next_week_last_date",
            "week_type",
        ]
        self._validate_weekly_alignment(
            baseline_weekly, challenger_weekly, keys
        )
        if baseline_weekly.empty and challenger_weekly.empty:
            return pd.DataFrame(columns=keys)
        baseline_source = self._normalize_weekly_keys_for_merge(
            baseline_weekly, keys
        )
        challenger_source = self._normalize_weekly_keys_for_merge(
            challenger_weekly, keys
        )
        baseline = baseline_source.rename(
            columns={
                column: f"baseline_{column}"
                for column in baseline_source.columns
                if column not in keys
            }
        )
        challenger = challenger_source.rename(
            columns={
                column: f"challenger_{column}"
                for column in challenger_source.columns
                if column not in keys
            }
        )
        merged = baseline.merge(
            challenger, on=keys, how="outer", validate="one_to_one"
        ).sort_values("week_end_date", kind="stable")
        for top_k in REQUIRED_TOP_K:
            for metric in (
                "gross_return",
                "excess_vs_outside",
                "turnover",
                "transaction_cost",
                "net_return",
            ):
                baseline_column = f"baseline_top{top_k}_{metric}"
                challenger_column = f"challenger_top{top_k}_{metric}"
                if baseline_column in merged and challenger_column in merged:
                    merged[
                        f"challenger_minus_baseline_top{top_k}_{metric}"
                    ] = (
                        pd.to_numeric(merged[challenger_column], errors="coerce")
                        - pd.to_numeric(merged[baseline_column], errors="coerce")
                    )
        return merged.reset_index(drop=True)

    def period_comparison(
        self,
        baseline_daily: pd.DataFrame,
        challenger_daily: pd.DataFrame,
        baseline_weekly: pd.DataFrame,
        challenger_weekly: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        self._validate_weekly_alignment(
            baseline_weekly,
            challenger_weekly,
            [
                "week_end_date",
                "next_week_first_date",
                "next_week_last_date",
                "week_type",
            ],
        )
        dates = pd.DatetimeIndex(
            pd.to_datetime(
                baseline_daily["prediction_date"], errors="coerce"
            ).dropna().drop_duplicates().sort_values()
        )
        scopes = self._period_scopes(dates)
        rows: list[dict[str, Any]] = []
        for period, selected_dates in scopes.items():
            baseline_part = self._select_dates(baseline_daily, selected_dates)
            challenger_part = self._select_dates(challenger_daily, selected_dates)
            baseline_week = self._select_weekly(
                baseline_weekly, selected_dates, full_week=True
            )
            challenger_week = self._select_weekly(
                challenger_weekly, selected_dates, full_week=True
            )
            row = {
                "period": period,
                "date_count": int(len(selected_dates)),
                "start_date": (
                    None
                    if len(selected_dates) == 0
                    else selected_dates.min().date().isoformat()
                ),
                "end_date": (
                    None
                    if len(selected_dates) == 0
                    else selected_dates.max().date().isoformat()
                ),
                **self._prefixed_metrics(
                    "baseline", self._daily_metrics(baseline_part)
                ),
                **self._prefixed_metrics(
                    "challenger", self._daily_metrics(challenger_part)
                ),
                **self._prefixed_metrics(
                    "baseline_weekly", self._weekly_metrics(baseline_week)
                ),
                **self._prefixed_metrics(
                    "challenger_weekly", self._weekly_metrics(challenger_week)
                ),
            }
            self._add_period_deltas(row)
            rows.append(row)

        non_overlap_scopes = (
            ("non_overlapping_5d_cohorts", scopes["full_history"]),
            (
                "pre_design_non_overlapping_5d_cohorts",
                scopes["pre_design_history"],
            ),
            (
                "diagnostic_july_non_overlapping_5d_cohorts",
                scopes["diagnostic_july"],
            ),
            (
                "last_40_non_overlapping_5d_cohorts",
                scopes["last_40_trading_days"],
            ),
        )
        for period, scope_dates in non_overlap_scopes:
            rows.append(self._non_overlapping_period_row(
                period,
                baseline_daily,
                challenger_daily,
                scope_dates,
            ))

        baseline_full_week = baseline_weekly.loc[
            baseline_weekly.get(
                "week_type", pd.Series(index=baseline_weekly.index, dtype=str)
            ).eq("full_week")
        ]
        challenger_full_week = challenger_weekly.loc[
            challenger_weekly.get(
                "week_type", pd.Series(index=challenger_weekly.index, dtype=str)
            ).eq("full_week")
        ]
        full_week_row = {
            "period": "weekly_full_week",
            "date_count": int(len(baseline_full_week)),
            "start_date": self._edge_date(baseline_full_week, "week_end_date", "min"),
            "end_date": self._edge_date(baseline_full_week, "week_end_date", "max"),
            **self._prefixed_metrics(
                "baseline_weekly", self._weekly_metrics(baseline_full_week)
            ),
            **self._prefixed_metrics(
                "challenger_weekly", self._weekly_metrics(challenger_full_week)
            ),
        }
        self._add_period_deltas(full_week_row)
        rows.append(full_week_row)
        return rows

    def evaluate_acceptance(
        self,
        periods: Sequence[dict[str, Any]],
        by_date: pd.DataFrame,
        mode: str | None = None,
    ) -> dict[str, Any]:
        lookup = {str(item["period"]): item for item in periods}
        rules: list[dict[str, Any]] = []

        def add_rule(
            rule_id: str,
            observed: Any,
            passed: bool | None,
            threshold: str,
            reason: str,
        ) -> None:
            rules.append({
                "rule_id": rule_id,
                "observed": observed,
                "passed": passed,
                "threshold": threshold,
                "reason": reason,
            })

        q3 = lookup.get("2026_Q3_to_date", {})
        last40 = lookup.get("last_40_trading_days", {})
        recent_values = [
            self._number(q3.get("top20_excess_5d_delta")),
            self._number(last40.get("top20_excess_5d_delta")),
        ]
        recent_valid = [value for value in recent_values if value is not None]
        recent_best = max(recent_valid) if recent_valid else None
        add_rule(
            "recent_top20_excess_improvement",
            recent_best,
            None if recent_best is None else recent_best >= 0.01,
            "2026_Q3_to_date or last_40 Top20 excess delta >= 0.01",
            "recent ranking improvement",
        )

        non_overlap = lookup.get(
            "diagnostic_july_non_overlapping_5d_cohorts", {}
        )
        non_overlap_count = int(non_overlap.get("date_count") or 0)
        non_overlap_delta = self._number(
            non_overlap.get("top20_excess_5d_delta")
        )
        non_overlap_passed = (
            None
            if (
                non_overlap_count
                < ACCEPTANCE_THRESHOLDS[
                    "diagnostic_july_minimum_non_overlapping_5d_cohorts"
                ]
                or non_overlap_delta is None
            )
            else non_overlap_delta > 0
        )
        add_rule(
            "non_overlapping_5d_improvement",
            {
                "scope": "diagnostic_july_non_overlapping_5d_cohorts",
                "date_count": non_overlap_count,
                "selected_dates": non_overlap.get("selected_dates", []),
                "top20_excess_5d_delta": non_overlap_delta,
            },
            non_overlap_passed,
            "diagnostic July has at least 3 non-overlapping 5D cohorts "
            "and Top20 excess delta > 0",
            "diagnostic-period overlap-controlled improvement",
        )

        full = lookup.get("full_history", {})
        full_delta = self._number(full.get("top20_excess_5d_delta"))
        add_rule(
            "full_history_top20_excess_safety",
            full_delta,
            None if full_delta is None else full_delta >= -0.003,
            "full-history Top20 excess delta >= -0.003",
            "full-history degradation bound",
        )

        weekly = lookup.get("weekly_full_week", {})
        weekly_net_delta = self._number(
            weekly.get("top20_avg_net_return_delta")
        )
        add_rule(
            "weekly_full_week_net_return_safety",
            weekly_net_delta,
            None if weekly_net_delta is None else weekly_net_delta >= -0.002,
            "full-week Top20 average net return delta >= -0.002",
            "cost-after weekly return bound",
        )
        turnover_delta = self._number(
            weekly.get("top20_avg_turnover_delta")
        )
        add_rule(
            "turnover_safety",
            turnover_delta,
            None if turnover_delta is None else turnover_delta <= 0.15,
            "full-week Top20 average turnover increase <= 0.15",
            "turnover bound",
        )
        drawdown_delta = self._number(
            weekly.get("top20_max_drawdown_delta")
        )
        add_rule(
            "full_history_max_drawdown_safety",
            drawdown_delta,
            None if drawdown_delta is None else drawdown_delta >= -0.03,
            "full-week Top20 max drawdown delta >= -0.03",
            "drawdown worsening bound",
        )

        improvement = pd.to_numeric(
            by_date.get(
                "challenger_minus_baseline_top20_excess_vs_outside_5d",
                pd.Series(dtype=float),
            ),
            errors="coerce",
        )
        positive_mask = improvement.gt(0)
        positive_dates = int(positive_mask.sum())
        add_rule(
            "multi_date_improvement",
            positive_dates,
            positive_dates
            >= ACCEPTANCE_THRESHOLDS["minimum_positive_improvement_dates"],
            "at least 2 dates with positive Top20 excess delta",
            "improvement must not come from one date",
        )

        july_improvement = self._diagnostic_july_improvement(by_date)
        july_share = july_improvement[
            "diagnostic_july_largest_single_date_share"
        ]
        july_multi_date_passed = bool(
            july_improvement[
                "diagnostic_july_positive_improvement_date_count"
            ]
            >= ACCEPTANCE_THRESHOLDS[
                "diagnostic_july_minimum_positive_improvement_dates"
            ]
            and july_share is not None
            and july_share
            <= ACCEPTANCE_THRESHOLDS[
                "diagnostic_july_maximum_single_date_improvement_share"
            ]
        )
        add_rule(
            "diagnostic_july_multi_date_improvement",
            july_improvement,
            (
                None
                if july_improvement["diagnostic_july_mature_date_count"] == 0
                else july_multi_date_passed
            ),
            "diagnostic July has at least 2 positive improvement dates "
            "and largest single-date positive contribution share <= 0.80",
            "diagnostic July improvement must not come from one extreme date",
        )

        pre_design = lookup.get("pre_design_history", {})
        pre_delta = self._number(pre_design.get("top20_excess_5d_delta"))
        add_rule(
            "pre_design_top20_excess_safety",
            pre_delta,
            None if pre_delta is None else pre_delta >= -0.003,
            "pre-design Top20 excess delta >= -0.003",
            "pre-design history degradation bound",
        )
        pre_weekly_delta = self._number(
            pre_design.get("top20_avg_net_return_delta")
        )
        add_rule(
            "pre_design_weekly_net_return_safety",
            pre_weekly_delta,
            (
                None
                if pre_weekly_delta is None
                else pre_weekly_delta >= -0.002
            ),
            "pre-design full-week Top20 net return delta >= -0.002",
            "pre-design weekly cost-after bound",
        )

        concentration = self._improvement_concentration(by_date)
        concentration_passed = bool(
            concentration["positive_month_count"] >= 2
            and (
                concentration["largest_month_improvement_share"] is not None
                and concentration["largest_month_improvement_share"] <= 0.80
            )
        )
        add_rule(
            "multi_month_improvement",
            concentration,
            concentration_passed,
            "at least 2 positive months and largest month share <= 0.80",
            "improvement must not be concentrated in one month",
        )

        pass_count = sum(item["passed"] is True for item in rules)
        fail_ids = [
            item["rule_id"] for item in rules if item["passed"] is False
        ]
        insufficient_ids = [
            item["rule_id"] for item in rules if item["passed"] is None
        ]
        safety_ids = {
            "full_history_top20_excess_safety",
            "weekly_full_week_net_return_safety",
            "turnover_safety",
            "full_history_max_drawdown_safety",
            "pre_design_top20_excess_safety",
            "pre_design_weekly_net_return_safety",
        }
        core_ids = {
            "recent_top20_excess_improvement",
            "non_overlapping_5d_improvement",
        }
        concentration_ids = {
            "multi_date_improvement",
            "multi_month_improvement",
            "diagnostic_july_multi_date_improvement",
        }
        failed = set(fail_ids)
        if (mode or self.config.mode) != "full" or insufficient_ids:
            status = "inconclusive"
        elif failed & concentration_ids:
            status = "inconclusive"
        elif failed & (safety_ids | core_ids):
            status = "rejected"
        elif not failed:
            status = "research_candidate"
        else:
            status = "rejected"
        return {
            "challenger_status": status,
            "research_candidate_meaning": "eligible_for_dual_shadow_research",
            "post_design_live_evidence_required": True,
            "rules": rules,
            "rule_count": len(rules),
            "passed_rule_count": pass_count,
            "failed_rule_ids": fail_ids,
            "insufficient_rule_ids": insufficient_ids,
            "failure_reasons": [
                item["threshold"]
                for item in rules
                if item["passed"] is False
            ],
            **july_improvement,
            "improvement_concentration": concentration,
            "model_registry_write_allowed": False,
            "champion_replacement_allowed": False,
            "formal_recommendation_allowed": False,
        }

    def run(
        self,
        dataset_path: str | Path,
        baseline_oof_path: str | Path,
        output_dir: str | Path,
        *,
        baseline_metadata_path: str | Path | None = None,
        baseline_summary_path: str | Path | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        output = Path(output_dir)
        self._validate_output_path(output)
        oof_path = Path(baseline_oof_path)
        metadata_path = Path(
            baseline_metadata_path
            or oof_path.with_name("unified_model_evaluation_metadata.json")
        )
        summary_path = Path(
            baseline_summary_path
            or oof_path.with_name("unified_model_evaluation_summary.json")
        )
        paths = {
            key: output / name for key, name in self.OUTPUT_NAMES.items()
        }
        self._validate_existing_output(paths, overwrite)
        output.mkdir(parents=True, exist_ok=True)

        try:
            frame, baseline = self.validate_baseline_contract(
                dataset_path,
                oof_path,
                metadata_path,
                summary_path,
            )
        except BaselineContractError as exc:
            atomic_write_json(paths["metadata"], {
                "challenger_version": CHALLENGER_VERSION,
                "contract_status": "mismatch",
                "mismatch_fields": [
                    item["field"] for item in exc.mismatches
                ],
                "contract_mismatches": exc.mismatches,
                "effectiveness_conclusion_generated": False,
            })
            raise

        audit = self.audit_context_features(frame, baseline.feature_columns)
        interactions, skipped = self.select_interactions(
            audit, baseline.feature_columns
        )
        interaction_spec = self._interaction_spec(
            baseline.feature_columns, interactions, skipped
        )
        acceptance_spec = self._acceptance_spec()
        challenger_config_hash = self._hash_payload({
            "interaction_spec": interaction_spec,
            "acceptance_spec": acceptance_spec,
            "model_parameters": baseline.model_parameters,
            "evaluation_periods": self._evaluation_period_definitions(),
            "challenger_design_cutoff": CHALLENGER_DESIGN_CUTOFF,
        })
        self._freeze_specs(
            paths,
            interaction_spec,
            acceptance_spec,
            challenger_config_hash,
            overwrite,
        )
        atomic_write_csv(paths["context_audit_csv"], audit)
        atomic_write_json(paths["context_audit_json"], {
            "classification_rules": {
                "date_constant_context": (
                    f"date_constant_rate >= {CONTEXT_CONSTANT_RATE}"
                ),
                "stock_varying": (
                    f"at least 2 varying dates and varying_date_rate >= "
                    f"{STOCK_VARYING_RATE}"
                ),
                "mixed": "valid but neither context nor sufficiently stock-varying",
                "invalid": "no valid numeric dates or contains inf/-inf",
            },
            "linear_context_semantics": (
                "For an already-fitted linear model, a pure date-constant "
                "context feature contributes the same direct score shift to "
                "every stock on a prediction date, so it cannot directly "
                "change that date's cross-sectional ranking. It may still "
                "affect probability calibration, other fitted coefficients, "
                "and coefficient allocation under regularization."
            ),
            "challenger_objective": (
                "stock-varying feature x date context feature lets market "
                "state directly change relative stock scores"
            ),
            "features": self._records(audit),
        })

        challenger_oof, training_audit = self.build_challenger_oof(
            frame, baseline, interactions
        )
        baseline_scope = self._baseline_scope(baseline.oof)
        alignment = self.validate_row_alignment(
            baseline_scope, challenger_oof
        )
        self._verify_baseline_hashes(
            baseline.file_hashes, oof_path, summary_path, metadata_path
        )
        evaluator = self._unified_evaluator(baseline.metadata)
        by_date, baseline_daily, challenger_daily = self.comparison_by_date(
            baseline_scope, challenger_oof, evaluator
        )
        by_month = self.comparison_by_month(by_date)
        baseline_weekly, baseline_weekly_skipped = evaluator.weekly_evaluation(
            baseline_scope, frame
        )
        challenger_weekly, challenger_weekly_skipped = evaluator.weekly_evaluation(
            challenger_oof, frame
        )
        by_week = self.comparison_by_week(
            baseline_weekly, challenger_weekly
        )
        periods = self.period_comparison(
            baseline_daily,
            challenger_daily,
            baseline_weekly,
            challenger_weekly,
        )
        acceptance = self.evaluate_acceptance(
            periods, by_date, mode=self.config.mode
        )
        self._verify_baseline_hashes(
            baseline.file_hashes, oof_path, summary_path, metadata_path
        )

        atomic_write_csv(paths["oof"], challenger_oof)
        atomic_write_csv(paths["by_date"], by_date)
        atomic_write_csv(paths["by_month"], by_month)
        atomic_write_csv(paths["by_week"], by_week)
        baseline_hashes_after = self._baseline_hashes(
            oof_path, summary_path, metadata_path
        )
        if baseline_hashes_after != baseline.file_hashes:
            raise RuntimeError("Baseline files changed during Challenger output writing")

        classification_counts = {
            str(key): int(value)
            for key, value in audit["classification"].value_counts().items()
        }
        common = {
            "challenger_version": CHALLENGER_VERSION,
            "evaluation_mode": self.config.mode,
            "challenger_config_hash": challenger_config_hash,
            "target": self.config.target,
            "challenger_design_cutoff": CHALLENGER_DESIGN_CUTOFF,
            "diagnostic_period_start": DIAGNOSTIC_PERIOD_START,
            "diagnostic_period_end": DIAGNOSTIC_PERIOD_END,
            "diagnostic_period_is_independent_holdout": False,
            "post_design_live_evidence_required": True,
            "universe_mode": "fixed_liquid500",
            "point_in_time_universe": False,
            "survivorship_bias_warning": True,
            "universe_lookahead_warning": True,
            "baseline_is_read_only": True,
            "baseline_file_hashes_before": baseline.file_hashes,
            "baseline_file_hashes_after": baseline_hashes_after,
            "baseline_files_unchanged": baseline.file_hashes == baseline_hashes_after,
            "baseline_contract": baseline.contract,
            "row_alignment": alignment,
            "baseline_feature_columns": baseline.feature_columns,
            "baseline_feature_count": len(baseline.feature_columns),
            "baseline_feature_columns_hash": feature_columns_sha256(
                baseline.feature_columns
            ),
            "interaction_columns": [item.name for item in interactions],
            "interaction_count": len(interactions),
            "interaction_columns_hash": feature_columns_sha256(
                [item.name for item in interactions]
            ),
            "total_feature_columns_hash": feature_columns_sha256([
                *baseline.feature_columns,
                *(item.name for item in interactions),
            ]),
            "skipped_interactions": skipped,
            "context_classification_counts": classification_counts,
            "walk_forward_training_audit": training_audit,
            "prediction_rows": int(len(challenger_oof)),
            "prediction_date_count": int(
                challenger_oof["prediction_date"].nunique()
            ),
            "duplicate_key_count": alignment["duplicate_key_count"],
            "purge_method": PURGE_METHOD,
            "purge_version": PURGE_VERSION,
            "model_parameters": baseline.model_parameters,
            "output_files": {
                key: str(value) for key, value in paths.items()
            },
            "weekly_skipped_metrics": sorted(set(
                baseline_weekly_skipped + challenger_weekly_skipped
            )),
            "full_run_completed": self.config.mode == "full",
        }
        summary = {
            **common,
            "challenger_status": acceptance["challenger_status"],
            "acceptance": acceptance,
            **{
                key: acceptance[key]
                for key in (
                    "diagnostic_july_mature_date_count",
                    "diagnostic_july_positive_improvement_date_count",
                    "diagnostic_july_negative_improvement_date_count",
                    "diagnostic_july_avg_improvement",
                    "diagnostic_july_largest_single_date_improvement",
                    "diagnostic_july_largest_single_date_share",
                )
            },
            "period_comparison": periods,
            "design_evidence_interpretation": {
                "pre_design_history": "checks whether the Challenger degrades history before 2026-07-01",
                "diagnostic_july": "diagnostic improvement only; July informed the design",
                "future_evidence": "independent post-design dual Shadow evidence is not yet available",
            },
            "research_candidate_meaning": "eligible_for_dual_shadow_research",
            "warnings": [
                "fixed_liquid500 is not a point-in-time universe",
                "historical results have survivorship and universe look-ahead risk",
                "July 2026 is a diagnostic period, not an independent holdout",
                "no Champion replacement or formal recommendation is authorized",
            ],
        }
        metadata = {
            **common,
            "interaction_spec": interaction_spec,
            "acceptance_spec": acceptance_spec,
            "evaluation_period_definitions": self._evaluation_period_definitions(),
            "transformer_state": "stateless_fixed_column_definition",
            "imputer": "median",
            "scaler": "StandardScaler",
            "effectiveness_conclusion_generated": True,
        }
        atomic_write_json(paths["summary"], summary)
        atomic_write_json(paths["metadata"], metadata)
        return {
            "summary": summary,
            "metadata": metadata,
            "output_files": {
                key: str(value) for key, value in paths.items()
            },
        }

    def _interaction_spec(
        self,
        baseline_features: Sequence[str],
        interactions: Sequence[InteractionDefinition],
        skipped: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "challenger_version": CHALLENGER_VERSION,
            "ordered_candidate_pairs": [
                {
                    "stock_feature": stock,
                    "context_feature": context,
                    "name": self.interaction_name(stock, context),
                }
                for stock, context in INTERACTION_CANDIDATES
            ],
            "generated_interactions": [
                item.as_dict() for item in interactions
            ],
            "skipped_interactions": list(skipped),
            "skip_rules": {
                "stock_feature": "classification must equal stock_varying",
                "context_feature": (
                    "classification must equal date_constant_context and "
                    f"date_constant_rate >= {CONTEXT_CONSTANT_RATE}"
                ),
                "missing_columns": "skip with explicit reason",
                "future_or_label_columns": "always forbidden",
            },
            "baseline_feature_columns": list(baseline_features),
            "baseline_feature_columns_hash": feature_columns_sha256(
                baseline_features
            ),
            "interaction_columns_hash": feature_columns_sha256(
                [item.name for item in interactions]
            ),
            "all_pair_generation_enabled": False,
            "performance_based_selection_enabled": False,
            "transformer_state": "stateless",
        }

    @staticmethod
    def _acceptance_spec() -> dict[str, Any]:
        return {
            "allowed_statuses": [
                "rejected", "inconclusive", "research_candidate"
            ],
            "research_candidate_meaning": "eligible_for_dual_shadow_research",
            "thresholds": dict(ACCEPTANCE_THRESHOLDS),
            "diagnostic_july_is_independent_holdout": False,
            "post_design_live_evidence_required": True,
            "model_registry_write_allowed": False,
            "champion_replacement_allowed": False,
        }

    @staticmethod
    def _evaluation_period_definitions() -> dict[str, Any]:
        return {
            "full_history": "all aligned OOF prediction dates",
            "pre_design_history": "OOF start through 2026-06-30",
            "diagnostic_july": "2026-07-01 through 2026-07-24",
            "2025_Q4": "2025-10-01 through 2025-12-31",
            "2026_Q1": "2026-01-01 through 2026-03-31",
            "2026_Q2": "2026-04-01 through 2026-06-30",
            "2026_Q3_to_date": "2026-07-01 through 2026-07-24",
            "last_20_trading_days": "last 20 aligned prediction-date cohorts",
            "last_40_trading_days": "last 40 aligned prediction-date cohorts",
            "last_60_trading_days": "last 60 aligned prediction-date cohorts",
            "weekly_full_week": "Unified Evaluation full-week cohorts",
            "non_overlapping_5d_cohorts": (
                "every fifth shared mature prediction-date cohort across full "
                "history, restarting at full-history position 0"
            ),
            "pre_design_non_overlapping_5d_cohorts": (
                "every fifth shared mature cohort within pre-design history, "
                "restarting at that scope's position 0"
            ),
            "diagnostic_july_non_overlapping_5d_cohorts": (
                "every fifth shared mature cohort from 2026-07-01 through "
                "2026-07-24, restarting at July position 0"
            ),
            "last_40_non_overlapping_5d_cohorts": (
                "every fifth shared mature cohort within the last 40 aligned "
                "prediction dates, restarting at that scope's position 0"
            ),
        }

    def _unified_evaluator(
        self, metadata: dict[str, Any]
    ) -> UnifiedModelEvaluator:
        oof_config = metadata.get("oof_config") or {}
        cost = metadata.get("transaction_cost_config") or {}
        config = UnifiedEvaluationConfig(
            target=self.config.target,
            mode="full",
            prediction_timing=str(metadata["prediction_timing"]),
            top_k=tuple(int(value) for value in metadata["top_k"]),
            minimum_symbols=int(metadata["minimum_symbols_per_date"]),
            random_seed=int(metadata.get("random_seed", 42)),
            initial_train_end=str(oof_config["initial_train_end"]),
            min_train_samples=int(oof_config["min_train_samples"]),
            transaction_cost_bps=float(cost["transaction_cost_bps"]),
            slippage_bps=float(cost["slippage_bps"]),
        )
        return UnifiedModelEvaluator(config)

    def _baseline_scope(self, oof: pd.DataFrame) -> pd.DataFrame:
        scope = oof.copy()
        dates = pd.to_datetime(scope["prediction_date"], errors="coerce")
        if self.config.start_date:
            scope = scope.loc[
                dates.ge(pd.Timestamp(self.config.start_date).normalize())
            ].copy()
            dates = pd.to_datetime(scope["prediction_date"], errors="coerce")
        if self.config.end_date:
            scope = scope.loc[
                dates.le(pd.Timestamp(self.config.end_date).normalize())
            ].copy()
        if self.config.mode == "smoke":
            selected = (
                pd.to_datetime(scope["prediction_date"], errors="coerce")
                .dropna()
                .drop_duplicates()
                .sort_values()
                .tail(self.config.smoke_date_count)
            )
            scope_dates = pd.to_datetime(scope["prediction_date"], errors="coerce")
            scope = scope.loc[scope_dates.isin(selected)].copy()
        if scope.empty:
            raise ValueError("no Baseline OOF rows in requested Challenger scope")
        return scope

    @staticmethod
    def _prediction_feature_rows(
        baseline_scope: pd.DataFrame,
        work: pd.DataFrame,
        features: Sequence[str],
    ) -> pd.DataFrame:
        requests = baseline_scope[[
            "feature_cutoff_date", "symbol"
        ]].copy()
        requests["_row_index"] = requests.index
        requests["_feature_date"] = pd.to_datetime(
            requests["feature_cutoff_date"], errors="coerce"
        ).dt.normalize()
        source = work[["_as_of_date", "symbol", *features]].copy()
        merged = requests.merge(
            source,
            left_on=["_feature_date", "symbol"],
            right_on=["_as_of_date", "symbol"],
            how="left",
            validate="one_to_one",
        ).set_index("_row_index")
        if len(merged) != len(baseline_scope):
            raise ValueError("prediction feature row count does not match Baseline")
        missing_rows = int(merged[list(features)].isna().all(axis=1).sum())
        if missing_rows:
            raise ValueError(
                f"missing all Baseline features for {missing_rows} prediction rows"
            )
        return merged.reindex(baseline_scope.index)

    @staticmethod
    def _assign_ranks(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        result["rank"] = 0
        result["percentile_rank"] = 0.0
        grouped = result.groupby(
            ["prediction_date", "prediction_timing"], sort=False
        )
        for _, group in grouped:
            ordered = group.sort_values(
                ["model_score", "symbol"],
                ascending=[False, True],
                kind="stable",
            )
            count = len(ordered)
            ranks = pd.Series(
                np.arange(1, count + 1), index=ordered.index, dtype=int
            )
            result.loc[ordered.index, "rank"] = ranks
            result.loc[ordered.index, "percentile_rank"] = np.where(
                count > 1, 1.0 - (ranks - 1) / (count - 1), 1.0
            )
        result["rank"] = result["rank"].astype(int)
        for top_k in REQUIRED_TOP_K:
            result[f"top{top_k}_flag"] = result["rank"].le(top_k).astype(int)
        result["outside_top50_flag"] = result["rank"].gt(50).astype(int)
        return result

    @staticmethod
    def _daily_metrics(frame: pd.DataFrame) -> dict[str, Any]:
        result: dict[str, Any] = {
            "date_count": int(frame["prediction_date"].nunique())
            if not frame.empty
            else 0
        }
        for horizon in HORIZONS:
            result[f"avg_spearman_{horizon}d"] = RegimeInteractionChallenger._mean(
                frame.get(
                    f"daily_spearman_{horizon}d", pd.Series(dtype=float)
                )
            )
        for top_k in REQUIRED_TOP_K:
            returns = frame.get(
                f"top{top_k}_avg_return_5d", pd.Series(dtype=float)
            )
            excess = frame.get(
                f"top{top_k}_excess_vs_outside_5d", pd.Series(dtype=float)
            )
            result[f"top{top_k}_return_5d"] = (
                RegimeInteractionChallenger._mean(returns)
            )
            result[f"top{top_k}_excess_5d"] = (
                RegimeInteractionChallenger._mean(excess)
            )
            result[f"top{top_k}_positive_excess_rate_5d"] = (
                RegimeInteractionChallenger._positive_rate(excess)
            )
        result["top_bottom_spread_5d"] = RegimeInteractionChallenger._mean(
            frame.get("top_bottom_spread_5d", pd.Series(dtype=float))
        )
        return result

    @staticmethod
    def _weekly_metrics(frame: pd.DataFrame) -> dict[str, Any]:
        result: dict[str, Any] = {"week_count": int(len(frame))}
        for top_k in REQUIRED_TOP_K:
            prefix = f"top{top_k}"
            net = frame.get(f"{prefix}_net_return", pd.Series(dtype=float))
            result[f"{prefix}_avg_turnover"] = RegimeInteractionChallenger._mean(
                frame.get(f"{prefix}_turnover", pd.Series(dtype=float))
            )
            result[f"{prefix}_avg_transaction_cost"] = (
                RegimeInteractionChallenger._mean(
                    frame.get(
                        f"{prefix}_transaction_cost", pd.Series(dtype=float)
                    )
                )
            )
            result[f"{prefix}_avg_net_return"] = (
                RegimeInteractionChallenger._mean(net)
            )
            result[f"{prefix}_max_drawdown"] = (
                RegimeInteractionChallenger._max_drawdown_like(net)
            )
        return result

    @staticmethod
    def _add_period_deltas(row: dict[str, Any]) -> None:
        for top_k in REQUIRED_TOP_K:
            for metric in (
                "return_5d",
                "excess_5d",
                "positive_excess_rate_5d",
            ):
                row[f"top{top_k}_{metric}_delta"] = (
                    RegimeInteractionChallenger._difference(
                        RegimeInteractionChallenger._number(
                            row.get(f"challenger_top{top_k}_{metric}")
                        ),
                        RegimeInteractionChallenger._number(
                            row.get(f"baseline_top{top_k}_{metric}")
                        ),
                    )
                )
            for metric in (
                "avg_turnover",
                "avg_transaction_cost",
                "avg_net_return",
                "max_drawdown",
            ):
                row[f"top{top_k}_{metric}_delta"] = (
                    RegimeInteractionChallenger._difference(
                        RegimeInteractionChallenger._number(
                            row.get(
                                f"challenger_weekly_top{top_k}_{metric}"
                            )
                        ),
                        RegimeInteractionChallenger._number(
                            row.get(f"baseline_weekly_top{top_k}_{metric}")
                        ),
                    )
                )

    @staticmethod
    def _period_scopes(
        dates: pd.DatetimeIndex,
    ) -> dict[str, pd.DatetimeIndex]:
        def between(start: str, end: str) -> pd.DatetimeIndex:
            return dates[
                (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
            ]

        return {
            "full_history": dates,
            "pre_design_history": dates[dates <= pd.Timestamp("2026-06-30")],
            "diagnostic_july": between(
                DIAGNOSTIC_PERIOD_START, DIAGNOSTIC_PERIOD_END
            ),
            "2025_Q4": between("2025-10-01", "2025-12-31"),
            "2026_Q1": between("2026-01-01", "2026-03-31"),
            "2026_Q2": between("2026-04-01", "2026-06-30"),
            "2026_Q3_to_date": between("2026-07-01", "2026-07-24"),
            "last_20_trading_days": dates[-20:],
            "last_40_trading_days": dates[-40:],
            "last_60_trading_days": dates[-60:],
        }

    @staticmethod
    def _select_dates(
        frame: pd.DataFrame, dates: pd.DatetimeIndex
    ) -> pd.DataFrame:
        values = pd.to_datetime(
            frame.get("prediction_date"), errors="coerce"
        ).dt.normalize()
        return frame.loc[values.isin(dates)].copy()

    @staticmethod
    def _select_weekly(
        frame: pd.DataFrame,
        dates: pd.DatetimeIndex,
        *,
        full_week: bool,
    ) -> pd.DataFrame:
        if frame.empty or len(dates) == 0:
            return frame.iloc[0:0].copy()
        values = pd.to_datetime(frame["week_end_date"], errors="coerce")
        selected = frame.loc[
            values.ge(dates.min()) & values.le(dates.max())
        ].copy()
        if full_week:
            selected = selected.loc[selected["week_type"].eq("full_week")]
        return selected

    @staticmethod
    def _validate_weekly_alignment(
        baseline_weekly: pd.DataFrame,
        challenger_weekly: pd.DataFrame,
        keys: Sequence[str],
    ) -> None:
        if baseline_weekly.empty and challenger_weekly.empty:
            return

        def normalized_keys(
            frame: pd.DataFrame, label: str
        ) -> pd.DataFrame:
            if frame.empty:
                return pd.DataFrame(columns=list(keys))
            missing = [key for key in keys if key not in frame.columns]
            if missing:
                raise ValueError(
                    f"weekly key alignment failed: {label} is missing "
                    f"key columns {missing}"
                )
            result = frame.loc[:, list(keys)].copy()
            for column in (
                "week_end_date",
                "next_week_first_date",
                "next_week_last_date",
            ):
                parsed = pd.to_datetime(result[column], errors="coerce")
                if parsed.isna().any():
                    raise ValueError(
                        "weekly key alignment failed: "
                        f"{label} has invalid {column} values"
                    )
                result[column] = parsed.dt.normalize().dt.strftime("%Y-%m-%d")
            if result["week_type"].isna().any():
                raise ValueError(
                    "weekly key alignment failed: "
                    f"{label} has null week_type values"
                )
            result["week_type"] = result["week_type"].astype(str)
            duplicate_count = int(result.duplicated(list(keys)).sum())
            if duplicate_count:
                raise ValueError(
                    "weekly key alignment failed: "
                    f"{label} has {duplicate_count} duplicate key rows"
                )
            return result

        baseline_keys = normalized_keys(baseline_weekly, "baseline")
        challenger_keys = normalized_keys(challenger_weekly, "challenger")
        baseline_set = set(
            baseline_keys.itertuples(index=False, name=None)
        )
        challenger_set = set(
            challenger_keys.itertuples(index=False, name=None)
        )
        if baseline_set != challenger_set:
            missing_baseline = sorted(challenger_set - baseline_set)
            missing_challenger = sorted(baseline_set - challenger_set)
            raise ValueError(
                "weekly key alignment failed: key sets differ; "
                f"missing_baseline_key_count={len(missing_baseline)}, "
                f"missing_challenger_key_count={len(missing_challenger)}"
            )

    @staticmethod
    def _normalize_weekly_keys_for_merge(
        frame: pd.DataFrame, keys: Sequence[str]
    ) -> pd.DataFrame:
        result = frame.copy()
        if result.empty:
            return result
        for column in (
            "week_end_date",
            "next_week_first_date",
            "next_week_last_date",
        ):
            result[column] = (
                pd.to_datetime(result[column], errors="raise")
                .dt.normalize()
                .dt.strftime("%Y-%m-%d")
            )
        result["week_type"] = result["week_type"].astype(str)
        return result

    def _non_overlapping_period_row(
        self,
        period: str,
        baseline_daily: pd.DataFrame,
        challenger_daily: pd.DataFrame,
        scope_dates: pd.DatetimeIndex,
    ) -> dict[str, Any]:
        def mature_dates(frame: pd.DataFrame) -> pd.DatetimeIndex:
            selected = self._select_dates(frame, scope_dates)
            if (
                selected.empty
                or "top20_excess_vs_outside_5d" not in selected.columns
            ):
                return pd.DatetimeIndex([])
            mature = pd.to_numeric(
                selected["top20_excess_vs_outside_5d"], errors="coerce"
            ).notna()
            return pd.DatetimeIndex(
                pd.to_datetime(
                    selected.loc[mature, "prediction_date"], errors="coerce"
                ).dropna().dt.normalize().drop_duplicates().sort_values()
            )

        baseline_mature = mature_dates(baseline_daily)
        challenger_mature = mature_dates(challenger_daily)
        shared_mature = baseline_mature.intersection(
            challenger_mature, sort=True
        )
        selected_dates = shared_mature[::5]
        selected_iso = [
            value.date().isoformat() for value in selected_dates
        ]
        baseline_part = self._select_dates(baseline_daily, selected_dates)
        challenger_part = self._select_dates(challenger_daily, selected_dates)
        row = {
            "period": period,
            "scope_date_count": int(len(scope_dates)),
            "mature_date_count": int(len(shared_mature)),
            "date_count": int(len(selected_dates)),
            "selected_dates": selected_iso,
            "baseline_selected_dates": list(selected_iso),
            "challenger_selected_dates": list(selected_iso),
            "start_date": selected_iso[0] if selected_iso else None,
            "end_date": selected_iso[-1] if selected_iso else None,
            **self._prefixed_metrics(
                "baseline", self._daily_metrics(baseline_part)
            ),
            **self._prefixed_metrics(
                "challenger", self._daily_metrics(challenger_part)
            ),
        }
        self._add_period_deltas(row)
        return row

    @staticmethod
    def _prefixed_metrics(
        prefix: str, metrics: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            f"{prefix}_{key}": value for key, value in metrics.items()
        }

    @staticmethod
    def _improvement_concentration(by_date: pd.DataFrame) -> dict[str, Any]:
        if by_date.empty:
            return {
                "positive_date_count": 0,
                "positive_month_count": 0,
                "largest_month_improvement_share": None,
            }
        column = "challenger_minus_baseline_top20_excess_vs_outside_5d"
        values = pd.to_numeric(
            by_date.get(column, pd.Series(index=by_date.index, dtype=float)),
            errors="coerce",
        )
        work = by_date.loc[values.gt(0), ["prediction_date"]].copy()
        work["improvement"] = values.loc[values.gt(0)].to_numpy()
        if work.empty:
            return {
                "positive_date_count": 0,
                "positive_month_count": 0,
                "largest_month_improvement_share": None,
            }
        work["month"] = pd.to_datetime(
            work["prediction_date"], errors="coerce"
        ).dt.to_period("M").astype(str)
        monthly = work.groupby("month", sort=True)["improvement"].sum()
        total = float(monthly.sum())
        share = None if total <= 0 else float(monthly.max() / total)
        return {
            "positive_date_count": int(len(work)),
            "positive_month_count": int(monthly.gt(0).sum()),
            "largest_month_improvement_share": share,
        }

    @staticmethod
    def _diagnostic_july_improvement(
        by_date: pd.DataFrame,
    ) -> dict[str, Any]:
        names = {
            "mature": "diagnostic_july_mature_date_count",
            "positive": "diagnostic_july_positive_improvement_date_count",
            "negative": "diagnostic_july_negative_improvement_date_count",
            "average": "diagnostic_july_avg_improvement",
            "largest": "diagnostic_july_largest_single_date_improvement",
            "share": "diagnostic_july_largest_single_date_share",
        }
        empty = {
            names["mature"]: 0,
            names["positive"]: 0,
            names["negative"]: 0,
            names["average"]: None,
            names["largest"]: None,
            names["share"]: None,
        }
        if by_date.empty or "prediction_date" not in by_date.columns:
            return empty
        column = "challenger_minus_baseline_top20_excess_vs_outside_5d"
        values = pd.to_numeric(
            by_date.get(column, pd.Series(index=by_date.index, dtype=float)),
            errors="coerce",
        )
        dates = pd.to_datetime(
            by_date["prediction_date"], errors="coerce"
        ).dt.normalize()
        mask = (
            dates.ge(pd.Timestamp(DIAGNOSTIC_PERIOD_START))
            & dates.le(pd.Timestamp(DIAGNOSTIC_PERIOD_END))
            & values.notna()
        )
        if not mask.any():
            return empty
        work = pd.DataFrame({
            "prediction_date": dates.loc[mask],
            "improvement": values.loc[mask],
        })
        daily = work.groupby("prediction_date", sort=True)["improvement"].mean()
        positive = daily.loc[daily.gt(0)]
        positive_total = float(positive.sum())
        share = (
            None
            if positive_total <= 0
            else float(positive.max() / positive_total)
        )
        return {
            names["mature"]: int(len(daily)),
            names["positive"]: int(daily.gt(0).sum()),
            names["negative"]: int(daily.lt(0).sum()),
            names["average"]: RegimeInteractionChallenger._number(daily.mean()),
            names["largest"]: RegimeInteractionChallenger._number(daily.max()),
            names["share"]: share,
        }

    @staticmethod
    def _validate_window_schedule(
        oof: pd.DataFrame,
        windows: Sequence[dict[str, Any]],
        check: Any,
    ) -> None:
        for index, window in enumerate(windows):
            window_id = str(window.get("walk_forward_window_id"))
            rows = oof.loc[
                oof["walk_forward_window_id"].astype(str).eq(window_id)
            ]
            check(
                f"walk_forward_schedule[{index}].prediction_rows",
                int(window.get("prediction_rows", 0)),
                int(len(rows)),
                "baseline OOF vs metadata",
            )
            if rows.empty:
                continue
            checks = {
                "prediction_start_date": str(rows["prediction_date"].min()),
                "prediction_end_date": str(rows["prediction_date"].max()),
                "train_start_date": RegimeInteractionChallenger._single_value(
                    rows, "train_start_date"
                ),
                "train_end_date": RegimeInteractionChallenger._single_value(
                    rows, "train_end_date"
                ),
                "label_maturity_cutoff": RegimeInteractionChallenger._single_value(
                    rows, "label_maturity_cutoff"
                ),
            }
            for field, actual in checks.items():
                check(
                    f"walk_forward_schedule[{index}].{field}",
                    str(window.get(field)),
                    actual,
                    "baseline OOF vs metadata",
                )

    @staticmethod
    def _window_identity(window: dict[str, Any]) -> dict[str, Any]:
        return {
            field: window.get(field)
            for field in (
                "walk_forward_window_id",
                "prediction_start_date",
                "prediction_end_date",
                "train_start_date",
                "train_end_date",
                "label_maturity_cutoff",
                "training_rows",
                "prediction_rows",
            )
        }

    @staticmethod
    def _dataset_signature(
        dataset: Path, frame: pd.DataFrame
    ) -> dict[str, Any]:
        dates = pd.to_datetime(frame["as_of_date"], errors="coerce")
        return {
            "dataset_hash": file_sha256(dataset),
            "dataset_rows": int(len(frame)),
            "dataset_min_date": dates.min().date().isoformat(),
            "dataset_max_date": dates.max().date().isoformat(),
        }

    @staticmethod
    def _baseline_hashes(
        oof: Path, summary: Path, metadata: Path
    ) -> dict[str, str]:
        return {
            "baseline_oof_sha256": file_sha256(oof),
            "baseline_summary_sha256": file_sha256(summary),
            "baseline_metadata_sha256": file_sha256(metadata),
        }

    @classmethod
    def _verify_baseline_hashes(
        cls,
        expected: dict[str, str],
        oof: Path,
        summary: Path,
        metadata: Path,
    ) -> None:
        actual = cls._baseline_hashes(oof, summary, metadata)
        if actual != expected:
            raise RuntimeError(
                f"Baseline files changed during Challenger run: {actual}"
            )

    def _freeze_specs(
        self,
        paths: dict[str, Path],
        interaction_spec: dict[str, Any],
        acceptance_spec: dict[str, Any],
        config_hash: str,
        overwrite: bool,
    ) -> None:
        hash_payload = {"challenger_config_hash": config_hash}
        if paths["config_hash"].exists():
            existing = json.loads(
                paths["config_hash"].read_text(encoding="utf-8")
            )
            if existing != hash_payload:
                raise ValueError(
                    "frozen Challenger config differs; create a new version "
                    "and output directory"
                )
            if not overwrite:
                raise FileExistsError(
                    "frozen Challenger config exists; pass --overwrite for "
                    "a non-completed smoke rerun"
                )
        atomic_write_json(paths["interaction_spec"], interaction_spec)
        atomic_write_json(paths["acceptance_spec"], acceptance_spec)
        atomic_write_json(paths["config_hash"], hash_payload)

    def _validate_existing_output(
        self, paths: dict[str, Path], overwrite: bool
    ) -> None:
        metadata_path = paths["metadata"]
        if metadata_path.exists():
            prior = json.loads(metadata_path.read_text(encoding="utf-8"))
            if prior.get("full_run_completed"):
                raise FileExistsError(
                    "Regime Interaction v1 full OOF has already completed; "
                    "create a new Challenger version instead of overwriting it"
                )
            if not overwrite:
                raise FileExistsError(
                    "Challenger output exists; pass --overwrite to replace "
                    "an incomplete or smoke output"
                )

    @staticmethod
    def _validate_output_path(path: Path) -> None:
        resolved = path.resolve()
        challenger_root = Path(
            "data/ml/challengers/regime_interaction"
        ).resolve()
        temporary_root = Path(tempfile.gettempdir()).resolve()
        allowed = bool(
            resolved == challenger_root
            or challenger_root in resolved.parents
            or resolved == temporary_root
            or temporary_root in resolved.parents
        )
        if not allowed:
            raise ValueError(
                "Challenger output must be inside "
                "data/ml/challengers/regime_interaction or a system "
                f"temporary directory: {path}"
            )
        protected = [
            Path("data/ml/evaluation").resolve(),
            Path("data/ml/shadow_mode").resolve(),
            Path("data/tracking").resolve(),
        ]
        for root in protected:
            if resolved == root or root in resolved.parents:
                raise ValueError(f"Challenger output path is protected: {path}")
        if resolved.name == "signals.sqlite":
            raise ValueError("Challenger cannot write signals.sqlite")

    @staticmethod
    def _key_series(frame: pd.DataFrame) -> list[str]:
        missing = sorted(set(KEY_COLUMNS).difference(frame.columns))
        if missing:
            raise ValueError(f"OOF missing key columns: {missing}")
        return (
            frame.loc[:, list(KEY_COLUMNS)]
            .astype(str)
            .agg("|".join, axis=1)
            .tolist()
        )

    @staticmethod
    def _hash_lines(values: Sequence[str]) -> str:
        return hashlib.sha256(
            "\n".join(str(value) for value in values).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _hash_payload(value: Any) -> str:
        return hashlib.sha256(
            json.dumps(
                value,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _canonical(value: Any) -> str:
        return json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

    @staticmethod
    def _unsafe_feature(feature: str) -> bool:
        return feature.startswith((
            "future_",
            "hit_",
        ))

    @staticmethod
    def _universe_size(metadata: dict[str, Any]) -> int | None:
        if metadata.get("universe_size") is not None:
            return int(metadata["universe_size"])
        return 500 if metadata.get("universe_mode") == "fixed_liquid500" else None

    @staticmethod
    def _single_value(frame: pd.DataFrame, column: str) -> str | None:
        if column not in frame.columns:
            return None
        values = frame[column].dropna().astype(str).unique().tolist()
        return values[0] if len(values) == 1 else None

    @staticmethod
    def _require_equal(field: str, expected: Any, actual: Any) -> None:
        if RegimeInteractionChallenger._canonical(expected) != (
            RegimeInteractionChallenger._canonical(actual)
        ):
            raise ValueError(
                f"{field} mismatch: expected={expected!r}, actual={actual!r}"
            )

    @staticmethod
    def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return json.loads(
            frame.to_json(orient="records", date_format="iso")
        )

    @staticmethod
    def _correlation(
        left: pd.Series,
        right: pd.Series,
        *,
        method: str,
    ) -> float | None:
        x = pd.to_numeric(left, errors="coerce")
        y = pd.to_numeric(right, errors="coerce")
        valid = x.notna() & y.notna()
        if (
            int(valid.sum()) < 2
            or x.loc[valid].nunique() < 2
            or y.loc[valid].nunique() < 2
        ):
            return None
        value = x.loc[valid].corr(y.loc[valid], method=method)
        return None if pd.isna(value) else float(value)

    @staticmethod
    def _mean(values: pd.Series) -> float | None:
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.mean())

    @staticmethod
    def _positive_rate(values: pd.Series) -> float | None:
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.gt(0).mean())

    @staticmethod
    def _number(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if np.isfinite(number) else None

    @staticmethod
    def _difference(left: float | None, right: float | None) -> float | None:
        return None if left is None or right is None else float(left - right)

    @staticmethod
    def _max_drawdown_like(values: pd.Series) -> float | None:
        returns = pd.to_numeric(values, errors="coerce").dropna()
        if returns.empty:
            return None
        equity = 1.0 + returns.cumsum().to_numpy(dtype=float)
        running_max = np.maximum.accumulate(
            np.concatenate(([1.0], equity))
        )[1:]
        return float(np.min(equity / running_max - 1.0))

    @staticmethod
    def _edge_date(
        frame: pd.DataFrame, column: str, direction: str
    ) -> str | None:
        if frame.empty or column not in frame:
            return None
        values = pd.to_datetime(frame[column], errors="coerce").dropna()
        if values.empty:
            return None
        value = values.min() if direction == "min" else values.max()
        return value.date().isoformat()
