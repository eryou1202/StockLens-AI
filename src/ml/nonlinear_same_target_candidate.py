from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.ml.executable_evaluation import HORIZONS
from src.ml.executable_label_diagnostics import ExecutableLabelDiagnostics
from src.ml.regime_interaction_challenger import BaselineBundle
from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    feature_columns_sha256,
    file_sha256,
    pipeline_model_parameters,
)
from src.ml.training_memory_counterfactual import (
    ACCEPTANCE_THRESHOLDS,
    CHALLENGER_DESIGN_DATA_END,
    DIAGNOSTIC_JULY_END,
    DIAGNOSTIC_JULY_START,
    KEY_COLUMNS,
    TARGET,
    TrainingMemoryConfig,
    TrainingMemoryCounterfactual,
)
from src.ml.unified_model_evaluation import (
    PURGE_METHOD,
    PURGE_VERSION,
    REQUIRED_TOP_K,
)
from src.ml.walk_forward import (
    label_maturity_dates,
    mature_training_mask,
    normalized_trading_dates,
)


CANDIDATE_VERSION = "nonlinear_same_target_candidate_v1"
BASELINE_VARIANT = "baseline_expanding_equal_weight"
CANDIDATE_VARIANT = "hist_gradient_boosting_fixed"
VARIANTS = (BASELINE_VARIANT, CANDIDATE_VARIANT)
BASELINE_WALK_FORWARD_METHOD = (
    "monthly expanding window; one Logistic model per prediction month"
)
CANDIDATE_WALK_FORWARD_METHOD = (
    "monthly expanding window; one HistGradientBoostingClassifier "
    "per prediction month"
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORMAL_OUTPUT = Path("data/ml/challengers/nonlinear_same_target_v1")
FIXED_MODEL_PARAMETERS = {
    "loss": "log_loss",
    "learning_rate": 0.05,
    "max_iter": 200,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 50,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 42,
}
ALLOWED_STATUSES = (
    "rejected",
    "inconclusive",
    "eligible_for_future_dual_shadow",
)


@dataclass(frozen=True)
class NonlinearCandidateConfig:
    mode: str = "smoke"
    start_date: str | None = None
    end_date: str | None = None
    smoke_date_count: int = 3

    def validate(self) -> None:
        TrainingMemoryConfig(
            mode=self.mode,
            start_date=self.start_date,
            end_date=self.end_date,
            smoke_date_count=self.smoke_date_count,
        ).validate()


class NonlinearSameTargetCandidate(TrainingMemoryCounterfactual):
    OUTPUT_NAMES = {
        "candidate_spec": "nonlinear_candidate_spec.json",
        "acceptance_spec": "acceptance_spec.json",
        "config_hash": "config_hash.json",
        "outcome_parity": "executable_outcome_parity.json",
        "window_audit": "training_window_audit.csv",
        "candidate_oof": "hist_gradient_boosting_oof_predictions.csv",
        "by_date": "baseline_vs_candidate_by_date.csv",
        "by_month": "baseline_vs_candidate_by_month.csv",
        "by_week": "baseline_vs_candidate_by_week.csv",
        "by_period": "baseline_vs_candidate_by_period.csv",
        "summary": "nonlinear_same_target_summary.json",
        "metadata": "nonlinear_same_target_metadata.json",
    }

    def __init__(self, config: NonlinearCandidateConfig | None = None) -> None:
        self.candidate_config = config or NonlinearCandidateConfig()
        self.candidate_config.validate()
        super().__init__(TrainingMemoryConfig(
            mode=self.candidate_config.mode,
            start_date=self.candidate_config.start_date,
            end_date=self.candidate_config.end_date,
            smoke_date_count=self.candidate_config.smoke_date_count,
        ))

    @staticmethod
    def build_candidate_pipeline() -> Any:
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier
            from sklearn.impute import SimpleImputer
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            raise ImportError(
                "scikit-learn with HistGradientBoostingClassifier is required"
            ) from exc
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", HistGradientBoostingClassifier(
                **FIXED_MODEL_PARAMETERS
            )),
        ])

    @classmethod
    def validate_candidate_pipeline(cls, pipeline: Any) -> dict[str, Any]:
        steps = list(getattr(pipeline, "named_steps", {}))
        if steps != ["imputer", "scaler", "model"]:
            raise ValueError("candidate preprocessing pipeline order changed")
        model = pipeline.named_steps["model"]
        if type(model).__name__ != "HistGradientBoostingClassifier":
            raise ValueError("candidate model class changed")
        actual = pipeline_model_parameters(pipeline)
        mismatches = {
            name: {"expected": value, "actual": actual.get(name)}
            for name, value in FIXED_MODEL_PARAMETERS.items()
            if cls._canonical(actual.get(name)) != cls._canonical(value)
        }
        if mismatches:
            raise ValueError(
                f"fixed HistGradientBoosting parameters changed: {mismatches}"
            )
        return actual

    def run(
        self,
        *,
        dataset_path: str | Path,
        baseline_oof_path: str | Path,
        baseline_metadata_path: str | Path,
        baseline_summary_path: str | Path,
        executable_outcomes_path: str | Path,
        executable_metadata_path: str | Path,
        executable_audit_path: str | Path,
        executable_contract_manifest_path: str | Path,
        market_data_path: str | Path | None,
        output_dir: str | Path,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        output = Path(output_dir)
        self._validate_candidate_output_path(output)
        if self.config.mode == "full" and overwrite:
            raise ValueError("full mode cannot overwrite the frozen v1 result")
        paths = {key: output / name for key, name in self.OUTPUT_NAMES.items()}
        non_spec_paths = {
            key: path
            for key, path in paths.items()
            if key not in {"candidate_spec", "acceptance_spec", "config_hash"}
        }
        if self.config.mode == "full" and paths["summary"].exists():
            raise FileExistsError(
                "nonlinear_same_target_v1 full result already exists; "
                "create a new version instead of rerunning v1"
            )
        if not overwrite and any(path.exists() for path in non_spec_paths.values()):
            raise FileExistsError(f"candidate outputs already exist: {output}")

        protected_paths = [
            Path(dataset_path),
            Path(baseline_oof_path),
            Path(baseline_metadata_path),
            Path(baseline_summary_path),
            Path(executable_outcomes_path),
            Path(executable_metadata_path),
            Path(executable_audit_path),
            Path(executable_contract_manifest_path),
        ]
        hashes_before = self._existing_hashes(protected_paths)
        frame, baseline = self._load_baseline(
            dataset_path,
            baseline_oof_path,
            baseline_metadata_path,
            baseline_summary_path,
        )
        selected_features = self.preprocessor.select_features(frame, TARGET)
        if selected_features != baseline.feature_columns:
            raise ValueError(
                "MLPreprocessor.select_features differs from frozen Baseline "
                "feature order"
            )
        if len(baseline.feature_columns) != 72:
            raise ValueError(
                f"candidate requires the frozen 72 features; got "
                f"{len(baseline.feature_columns)}"
            )
        baseline_scope = self._baseline_scope(baseline.oof)

        diagnostics = ExecutableLabelDiagnostics()
        stored_outcomes = diagnostics._read_outcomes(Path(executable_outcomes_path))
        stored_scope = self._scope_outcomes(stored_outcomes, baseline_scope)
        replay = diagnostics._prepare_outcome_replay(
            oof=baseline_scope,
            stored_outcomes=stored_scope,
            baseline_oof_path=baseline_oof_path,
            executable_outcomes_path=executable_outcomes_path,
            executable_metadata_path=executable_metadata_path,
            executable_audit_path=executable_audit_path,
            executable_contract_manifest_path=executable_contract_manifest_path,
            market_data_path=market_data_path,
            require_frozen_contract=True,
        )
        parity = replay["report"]
        parity.update({
            "scope_mode": self.config.mode,
            "scope_prediction_date_count": int(
                baseline_scope["prediction_date"].nunique()
            ),
            "stored_outcomes_sha256": file_sha256(executable_outcomes_path),
            "baseline_oof_sha256": file_sha256(baseline_oof_path),
        })
        atomic_write_json(paths["outcome_parity"], parity)
        self.require_counterfactual_contract_gate(parity)
        self.executable_evaluator = replay["evaluator"]

        candidate_spec = self.candidate_spec(baseline)
        acceptance_spec = self.candidate_acceptance_spec()
        config_hash = self._hash_payload({
            "nonlinear_candidate_spec": candidate_spec,
            "acceptance_spec": acceptance_spec,
            "baseline_file_hashes": baseline.file_hashes,
            "protected_input_hashes": hashes_before,
        })
        self._freeze_candidate_specs(
            paths,
            candidate_spec,
            acceptance_spec,
            config_hash,
        )

        candidate_oof, window_audit = self.build_candidate_oof(
            frame,
            baseline,
            baseline_scope=baseline_scope,
        )
        alignment = self.validate_two_way_alignment(
            baseline_scope,
            candidate_oof,
        )
        oof_by_variant = {
            BASELINE_VARIANT: baseline_scope,
            CANDIDATE_VARIANT: candidate_oof,
        }
        outcomes_by_variant = {
            BASELINE_VARIANT: stored_scope,
            CANDIDATE_VARIANT: self.executable_evaluator.evaluate_symbol_outcomes(
                candidate_oof,
                replay["market"],
            ),
        }
        by_date = self.evaluate_candidate_by_date(
            oof_by_variant,
            outcomes_by_variant,
        )
        by_month = self.evaluate_by_month(by_date)
        by_week = self.evaluate_candidate_by_week(outcomes_by_variant)
        by_period = self.evaluate_candidate_by_period(
            by_date,
            by_week,
            outcomes_by_variant,
        )
        acceptance = self.evaluate_acceptance(
            CANDIDATE_VARIANT,
            by_date,
            by_period,
            outcome_contract_parity=parity["outcome_contract_parity"],
        )
        acceptance, evaluation_status = self.finalize_candidate_acceptance(
            acceptance
        )

        self._verify_hashes(hashes_before, protected_paths)
        atomic_write_csv(paths["window_audit"], window_audit)
        atomic_write_csv(paths["candidate_oof"], candidate_oof)
        atomic_write_csv(paths["by_date"], by_date)
        atomic_write_csv(paths["by_month"], by_month)
        atomic_write_csv(paths["by_week"], by_week)
        atomic_write_csv(paths["by_period"], by_period)
        hashes_after = self._existing_hashes(protected_paths)
        if hashes_after != hashes_before:
            raise RuntimeError("Baseline or Executable protected files changed")

        common = {
            "candidate_version": CANDIDATE_VERSION,
            "evaluation_mode": self.config.mode,
            "evaluation_status": evaluation_status,
            "candidate_status": acceptance["status"],
            "candidate_status_meaning": (
                "eligible_for_future_dual_shadow_only"
                if acceptance["status"]
                == "eligible_for_future_dual_shadow"
                else acceptance["status_meaning"]
            ),
            "config_hash": config_hash,
            "variants": list(VARIANTS),
            "target": TARGET,
            "feature_columns": baseline.feature_columns,
            "feature_columns_hash": feature_columns_sha256(
                baseline.feature_columns
            ),
            "feature_count": len(baseline.feature_columns),
            "baseline_score_source": "existing unified OOF; never rebuilt",
            "baseline_model_parameters": baseline.model_parameters,
            "candidate_model_parameters": dict(FIXED_MODEL_PARAMETERS),
            "candidate_full_model_parameters": self.validate_candidate_pipeline(
                self.build_candidate_pipeline()
            ),
            "walk_forward_method": CANDIDATE_WALK_FORWARD_METHOD,
            "baseline_walk_forward_method": (
                baseline.metadata.get("walk_forward_method")
                or BASELINE_WALK_FORWARD_METHOD
            ),
            "candidate_walk_forward_method": CANDIDATE_WALK_FORWARD_METHOD,
            "purge_method": PURGE_METHOD,
            "purge_version": PURGE_VERSION,
            "prediction_timing": "after_close",
            "universe_mode": "fixed_liquid500",
            "point_in_time_universe": False,
            "survivorship_bias_warning": True,
            "universe_lookahead_warning": True,
            "challenger_design_data_end": CHALLENGER_DESIGN_DATA_END,
            "diagnostic_july_start": DIAGNOSTIC_JULY_START,
            "diagnostic_july_end": DIAGNOSTIC_JULY_END,
            "baseline_date_contract": baseline.contract.get(
                "training_memory_date_contract"
            ),
            "row_alignment": alignment,
            "outcome_contract_parity": parity,
            "executable_contract": {
                "entry": "T+1 open",
                "tradability_tier": "validated_rule",
                "portfolio_policy": "no_replacement_cash",
                "permissive_used_for_acceptance": False,
                "cost_model": self.executable_evaluator.config.cost
                .portfolio_config().as_dict(),
            },
            "protected_file_hashes_before": hashes_before,
            "protected_file_hashes_after": hashes_after,
            "protected_files_unchanged": hashes_before == hashes_after,
        }
        summary = {
            **common,
            "acceptance": acceptance,
            "period_comparison": self._records(by_period),
            "champion_replacement_allowed": False,
            "formal_recommendation_allowed": False,
            "model_registry_write_allowed": False,
        }
        metadata = {
            **common,
            "nonlinear_candidate_spec": candidate_spec,
            "acceptance_spec": acceptance_spec,
            "training_window_count": int(
                window_audit["training_window_id"].nunique()
                if not window_audit.empty
                else 0
            ),
            "market_coverage": replay["coverage"],
            "output_files": {key: str(path) for key, path in paths.items()},
            "output_hashes": {
                key: file_sha256(path)
                for key, path in paths.items()
                if path.exists() and key not in {"summary", "metadata"}
            },
            "safety": {
                "baseline_modified": False,
                "new_features_added": False,
                "target_changed": False,
                "hyperparameter_search_performed": False,
                "training_memory_variants_used": False,
                "permissive_used_for_decision": False,
                "model_registry_write_allowed": False,
                "formal_recommendation_allowed": False,
                "live_shadow_write_allowed": False,
            },
        }
        atomic_write_json(paths["summary"], summary)
        atomic_write_json(paths["metadata"], metadata)
        return {
            "summary": summary,
            "metadata": metadata,
            "candidate_oof": candidate_oof,
            "training_window_audit": window_audit,
            "by_date": by_date,
            "by_month": by_month,
            "by_week": by_week,
            "by_period": by_period,
        }

    def build_candidate_oof(
        self,
        frame: pd.DataFrame,
        baseline: BaselineBundle,
        *,
        baseline_scope: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        scope = (
            baseline_scope.copy()
            if baseline_scope is not None
            else self._baseline_scope(baseline.oof)
        )
        evaluator = self._unified_evaluator(baseline.metadata)
        work, _, _ = evaluator._prepare_frame(frame)
        calendar = normalized_trading_dates(work["_as_of_date"])
        target_values = pd.to_numeric(work[TARGET], errors="coerce")
        prediction_features = self._prediction_feature_rows(
            scope,
            work,
            baseline.feature_columns,
        )
        windows = {
            str(item["walk_forward_window_id"]): item
            for item in baseline.metadata.get("walk_forward_windows", [])
            if item.get("status") == "trained"
        }
        scores = pd.Series(np.nan, index=scope.index, dtype=float)
        audit_rows: list[dict[str, Any]] = []
        for window_id, prediction_rows in scope.groupby(
            "walk_forward_window_id",
            sort=False,
        ):
            baseline_window = windows.get(str(window_id))
            if baseline_window is None:
                raise ValueError(f"Baseline window metadata missing: {window_id}")
            cutoff = pd.Timestamp(
                baseline_window["label_maturity_cutoff"]
            ).normalize()
            mature_mask = mature_training_mask(
                work["_as_of_date"],
                target_values,
                TARGET,
                cutoff,
                max_sample_date=cutoff,
                trading_dates=calendar,
            )
            mature = work.loc[mature_mask].copy()
            maturity = label_maturity_dates(
                mature["_as_of_date"],
                TARGET,
                calendar,
            )
            immature_count = int(maturity.gt(cutoff).sum())
            if immature_count:
                raise ValueError(
                    f"{window_id} maturity purge left {immature_count} rows"
                )
            if len(mature) != int(baseline_window["training_rows"]):
                raise ValueError(
                    f"{window_id} mature training rows do not match Baseline"
                )
            y_train = pd.to_numeric(mature[TARGET], errors="coerce").astype(int)
            if y_train.nunique() < 2:
                raise ValueError(f"{window_id} has fewer than two target classes")
            pipeline = self.build_candidate_pipeline()
            full_parameters = self.validate_candidate_pipeline(pipeline)
            pipeline.fit(
                self.preprocessor.numeric_frame(
                    mature,
                    baseline.feature_columns,
                ),
                y_train,
            )
            row_index = prediction_rows.index
            predicted = pipeline.predict_proba(
                self.preprocessor.numeric_frame(
                    prediction_features.loc[row_index],
                    baseline.feature_columns,
                )
            )[:, 1]
            if not np.isfinite(predicted).all():
                raise ValueError(f"{window_id} produced non-finite scores")
            scores.loc[row_index] = predicted
            mature_dates = pd.DatetimeIndex(
                mature["_as_of_date"].dropna().drop_duplicates().sort_values()
            )
            audit_rows.append({
                "training_window_id": str(window_id),
                "variant": CANDIDATE_VARIANT,
                "prediction_start_date": str(
                    prediction_rows["prediction_date"].min()
                ),
                "prediction_end_date": str(
                    prediction_rows["prediction_date"].max()
                ),
                "prediction_row_count": int(len(prediction_rows)),
                "training_cutoff": cutoff.date().isoformat(),
                "mature_training_date_count": int(len(mature_dates)),
                "selected_training_date_count": int(len(mature_dates)),
                "mature_training_row_count": int(len(mature)),
                "selected_training_row_count": int(len(mature)),
                "selected_start_date": (
                    mature_dates.min().date().isoformat()
                    if len(mature_dates)
                    else None
                ),
                "selected_end_date": (
                    mature_dates.max().date().isoformat()
                    if len(mature_dates)
                    else None
                ),
                "purged_row_count": int(self._purged_row_count(
                    work,
                    target_values,
                    cutoff,
                    mature_mask,
                )),
                "immature_training_label_count": immature_count,
                "expanding_equal_weight": True,
                "model_class": type(pipeline.named_steps["model"]).__name__,
                "model_parameters": json.dumps(
                    full_parameters,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                **self.ranking_comparison(prediction_rows, predicted),
            })
        if scores.isna().any():
            raise ValueError(
                f"candidate missed {int(scores.isna().sum())} OOF rows"
            )
        candidate = scope.copy()
        candidate["model_score"] = scores
        candidate = self._assign_ranks(candidate)
        candidate["model_type"] = "hist_gradient_boosting_classifier"
        candidate["evaluation_source"] = CANDIDATE_VERSION
        return candidate, pd.DataFrame(audit_rows)

    @staticmethod
    def validate_two_way_alignment(
        baseline: pd.DataFrame,
        candidate: pd.DataFrame,
    ) -> dict[str, Any]:
        frames = {"baseline": baseline, "candidate": candidate}
        keys = {
            name: TrainingMemoryCounterfactual._key_lines(frame)
            for name, frame in frames.items()
        }
        baseline_set = set(keys["baseline"])
        report: dict[str, Any] = {}
        for name, source in frames.items():
            report[f"{name}_row_count"] = int(len(source))
            report[f"{name}_duplicate_key_count"] = int(
                source.duplicated(list(KEY_COLUMNS)).sum()
            )
            report[f"{name}_key_hash"] = (
                TrainingMemoryCounterfactual._hash_lines(keys[name])
            )
            report[f"{name}_missing_key_count"] = int(
                len(baseline_set - set(keys[name]))
            )
            report[f"{name}_extra_key_count"] = int(
                len(set(keys[name]) - baseline_set)
            )
        report["strictly_aligned"] = bool(
            report["baseline_row_count"] == report["candidate_row_count"]
            and report["baseline_key_hash"] == report["candidate_key_hash"]
            and all(
                report[f"{name}_duplicate_key_count"] == 0
                and report[f"{name}_missing_key_count"] == 0
                and report[f"{name}_extra_key_count"] == 0
                for name in frames
            )
        )
        if not report["strictly_aligned"]:
            raise ValueError(f"Baseline/candidate OOF alignment failed: {report}")
        return report

    def evaluate_candidate_by_date(
        self,
        oof_by_variant: dict[str, pd.DataFrame],
        outcomes_by_variant: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        rows: list[pd.DataFrame] = []
        baseline = oof_by_variant[BASELINE_VARIANT]
        for variant in VARIANTS:
            close = self.close_metrics_by_date(oof_by_variant[variant])
            executable = self.executable_evaluator.evaluate_by_date(
                outcomes_by_variant[variant]
            )
            daily = close.merge(
                self._select_executable_daily(executable),
                on=["prediction_date", "horizon"],
                how="outer",
                validate="one_to_one",
            )
            daily = daily.merge(
                self.rank_comparison_by_date(
                    baseline,
                    oof_by_variant[variant],
                ),
                on="prediction_date",
                how="left",
                validate="many_to_one",
            )
            daily.insert(0, "variant", variant)
            rows.append(daily)
        return pd.concat(rows, ignore_index=True).sort_values(
            ["prediction_date", "horizon", "variant"],
            kind="stable",
        ).reset_index(drop=True)

    def evaluate_candidate_by_week(
        self,
        outcomes_by_variant: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        key_columns = ("week_end_date", "entry_date", "exit_date", "week_type")
        identity_columns = (
            "selection_date",
            "entry_date",
            "exit_date",
            "week_end_date",
            "week_type",
        )
        mapping = {
            "validated_rule_top20_gross_return": (
                "executable_top20_gross_return"
            ),
            "validated_rule_top20_net_return": "executable_top20_net_return",
            "validated_rule_outside_return": "executable_outside_return",
            "validated_rule_gross_excess_vs_outside": (
                "executable_top20_gross_excess_vs_outside"
            ),
            "validated_rule_net_excess_vs_outside": (
                "executable_top20_net_excess_vs_outside"
            ),
            "validated_rule_total_turnover": "executable_turnover",
            "validated_rule_total_transaction_cost": (
                "executable_transaction_cost"
            ),
            "validated_rule_cash_weight": "executable_cash_weight",
            "validated_rule_drawdown": "executable_drawdown",
            "validated_rule_equity": "executable_equity",
        }
        baseline_keys: set[tuple[str, ...]] | None = None
        for variant in VARIANTS:
            raw = self.executable_evaluator.evaluate_by_week(
                outcomes_by_variant[variant]
            )
            if not raw.empty:
                missing = sorted(set(identity_columns).difference(raw.columns))
                if missing:
                    raise ValueError(
                        f"{variant} weekly result missing columns: {missing}"
                    )
            raw = raw.reindex(columns=[*identity_columns, *mapping])
            if raw.duplicated(list(key_columns)).any():
                raise ValueError(f"{variant} weekly keys are duplicated")
            keys = {
                tuple(str(row[column]) for column in key_columns)
                for row in raw.to_dict(orient="records")
            }
            if baseline_keys is None:
                baseline_keys = keys
            elif keys != baseline_keys:
                raise ValueError(
                    f"{variant} weekly key set does not match Baseline"
                )
            selected = raw[list(identity_columns)].copy()
            for source, destination in mapping.items():
                selected[destination] = raw[source]
            selected.insert(0, "variant", variant)
            frames.append(selected)
        return pd.concat(frames, ignore_index=True).sort_values(
            ["week_end_date", "variant"],
            kind="stable",
        ).reset_index(drop=True)

    def evaluate_candidate_by_period(
        self,
        by_date: pd.DataFrame,
        by_week: pd.DataFrame,
        outcomes_by_variant: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        dates = pd.DatetimeIndex(
            pd.to_datetime(
                by_date["prediction_date"], errors="coerce"
            ).dropna().drop_duplicates().sort_values()
        )
        scopes = self.period_scopes(dates)
        mature = by_date.loc[
            by_date["horizon"].eq(5)
            & by_date["executable_top20_net_excess_vs_outside"].notna()
        ]
        mature_by_variant = {
            variant: set(
                mature.loc[
                    mature["variant"].eq(variant), "prediction_date"
                ].astype(str)
            )
            for variant in VARIANTS
        }
        common_mature = sorted(
            set.intersection(*mature_by_variant.values())
            if mature_by_variant
            else set()
        )
        mature_dates = pd.DatetimeIndex(pd.to_datetime(common_mature))
        scopes["non_overlapping_5d"] = mature_dates[::5]
        july_mature = mature_dates[
            (mature_dates >= DIAGNOSTIC_JULY_START)
            & (mature_dates <= DIAGNOSTIC_JULY_END)
        ]
        scopes["diagnostic_july_non_overlapping_5d"] = july_mature[::5]
        rows: list[dict[str, Any]] = []
        parsed = pd.to_datetime(by_date["prediction_date"], errors="coerce")
        non_overlap_periods = {
            "non_overlapping_5d",
            "diagnostic_july_non_overlapping_5d",
        }
        for period, selected_dates in scopes.items():
            part = by_date.loc[parsed.isin(selected_dates)].copy()
            if period in non_overlap_periods:
                part = self._replace_candidate_non_overlapping_metrics(
                    part,
                    selected_dates,
                    outcomes_by_variant,
                )
            for variant in VARIANTS:
                for horizon in HORIZONS:
                    if period in non_overlap_periods and horizon != 5:
                        continue
                    selected = part.loc[
                        part["variant"].eq(variant)
                        & part["horizon"].eq(horizon)
                    ]
                    rows.append(self._aggregate_period(
                        selected,
                        period,
                        variant,
                        horizon,
                    ))
        full_weeks = by_week.loc[by_week["week_type"].eq("full_week")]
        for variant in VARIANTS:
            selected = full_weeks.loc[full_weeks["variant"].eq(variant)]
            rows.append({
                "period": "weekly_full_week",
                "variant": variant,
                "horizon": 5,
                "date_count": int(len(selected)),
                "selected_dates": "|".join(
                    selected["week_end_date"].astype(str)
                ),
                "weekly_net_return": self._mean(
                    selected["executable_top20_net_return"]
                ),
                "weekly_net_excess": self._mean(
                    selected["executable_top20_net_excess_vs_outside"]
                ),
                "weekly_turnover": self._mean(
                    selected["executable_turnover"]
                ),
                "weekly_transaction_cost": self._mean(
                    selected["executable_transaction_cost"]
                ),
            })
        return pd.DataFrame(rows)

    def _replace_candidate_non_overlapping_metrics(
        self,
        part: pd.DataFrame,
        selected_dates: pd.DatetimeIndex,
        outcomes_by_variant: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        result = self._with_missing_executable_columns(part)
        if len(selected_dates) == 0:
            return result
        selected_text = {value.date().isoformat() for value in selected_dates}
        for variant in VARIANTS:
            outcomes = outcomes_by_variant[variant]
            subset = outcomes.loc[
                outcomes["prediction_date"].astype(str).isin(selected_text)
            ]
            completed = subset.get(
                "outcome_status",
                pd.Series(index=subset.index, dtype="string"),
            ).astype("string").eq("completed")
            validated = subset.get(
                "validated_rule_executable",
                pd.Series(False, index=subset.index, dtype=bool),
            ).fillna(False).astype(bool)
            rebalanced = self._empty_executable_daily()
            if not subset.empty and bool((completed & validated).any()):
                rebalanced = self._select_executable_daily(
                    self.executable_evaluator.evaluate_by_date(subset)
                )
            mask = result["variant"].eq(variant)
            close_columns = [
                column
                for column in result.columns
                if column.startswith("close_")
                or column in {
                    "variant",
                    "prediction_date",
                    "horizon",
                    "score_correlation_vs_baseline",
                    "rank_spearman_vs_baseline",
                    "top20_overlap_vs_baseline",
                    "top20_jaccard_vs_baseline",
                }
            ]
            replacement = result.loc[mask, close_columns].merge(
                rebalanced,
                on=["prediction_date", "horizon"],
                how="left",
                validate="one_to_one",
            )
            result = pd.concat(
                [result.loc[~mask], replacement],
                ignore_index=True,
                sort=False,
            )
        return result

    def candidate_spec(self, baseline: BaselineBundle) -> dict[str, Any]:
        date_contract = baseline.contract.get("training_memory_date_contract") or {}
        return {
            "candidate_version": CANDIDATE_VERSION,
            "formal_candidate_count": 1,
            "formal_full_oof_run_limit": 1,
            "baseline_score_source": "existing unified OOF; read-only",
            "candidate_model_type": "HistGradientBoostingClassifier",
            "candidate_model_parameters": dict(FIXED_MODEL_PARAMETERS),
            "candidate_full_model_parameters": self.validate_candidate_pipeline(
                self.build_candidate_pipeline()
            ),
            "preprocessing_steps": [
                "SimpleImputer(strategy=median)",
                "StandardScaler",
                "HistGradientBoostingClassifier",
            ],
            "feature_columns": list(baseline.feature_columns),
            "feature_columns_hash": feature_columns_sha256(
                baseline.feature_columns
            ),
            "feature_count": len(baseline.feature_columns),
            "target": TARGET,
            "training_memory_variants_used": False,
            "sample_weighting": "equal_weight",
            "training_window": "monthly expanding",
            "baseline_walk_forward_method": (
                baseline.metadata.get("walk_forward_method")
                or BASELINE_WALK_FORWARD_METHOD
            ),
            "candidate_walk_forward_method": CANDIDATE_WALK_FORWARD_METHOD,
            "walk_forward_schedule": baseline.metadata.get(
                "walk_forward_schedule"
            ),
            "purge_method": PURGE_METHOD,
            "purge_version": PURGE_VERSION,
            "prediction_timing": "after_close",
            "universe_mode": "fixed_liquid500",
            "top_k": list(REQUIRED_TOP_K),
            "executable_entry": "T+1 open",
            "executable_tradability_tier": "validated_rule",
            "portfolio_policy": "no_replacement_cash",
            "challenger_design_data_end": CHALLENGER_DESIGN_DATA_END,
            "diagnostic_july_start": DIAGNOSTIC_JULY_START,
            "diagnostic_july_end": DIAGNOSTIC_JULY_END,
            "baseline_dataset_max_date": date_contract.get(
                "baseline_dataset_max_date"
            ),
            "baseline_oof_max_prediction_date": date_contract.get(
                "baseline_oof_max_prediction_date"
            ),
            "configuration_selected_from_test_performance": False,
            "hyperparameter_search_allowed": False,
            "baseline_retraining_allowed": False,
            "champion_replacement_allowed": False,
        }

    @staticmethod
    def candidate_acceptance_spec() -> dict[str, Any]:
        return {
            "allowed_statuses": list(ALLOWED_STATUSES),
            "eligible_status_meaning": "eligible_for_future_dual_shadow_only",
            "thresholds": dict(ACCEPTANCE_THRESHOLDS),
            "source": "training_memory_v1_acceptance_contract",
            "decision_tradability_tier": "validated_rule",
            "decision_portfolio_policy": "no_replacement_cash",
            "permissive_allowed": False,
            "champion_replacement_allowed": False,
            "model_registry_write_allowed": False,
        }

    def _freeze_candidate_specs(
        self,
        paths: dict[str, Path],
        candidate_spec: dict[str, Any],
        acceptance_spec: dict[str, Any],
        config_hash: str,
    ) -> None:
        payloads = {
            "candidate_spec": candidate_spec,
            "acceptance_spec": acceptance_spec,
            "config_hash": {
                "config_hash": config_hash,
                "candidate_version": CANDIDATE_VERSION,
                "candidate_model_parameters": dict(FIXED_MODEL_PARAMETERS),
                "feature_columns_hash": candidate_spec[
                    "feature_columns_hash"
                ],
                "baseline_dataset_max_date": candidate_spec[
                    "baseline_dataset_max_date"
                ],
                "baseline_oof_max_prediction_date": candidate_spec[
                    "baseline_oof_max_prediction_date"
                ],
                "challenger_design_data_end": CHALLENGER_DESIGN_DATA_END,
                "diagnostic_july_start": DIAGNOSTIC_JULY_START,
                "diagnostic_july_end": DIAGNOSTIC_JULY_END,
            },
        }
        for key, payload in payloads.items():
            path = paths[key]
            if path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
                if self._canonical(existing) != self._canonical(payload):
                    raise ValueError(
                        f"frozen nonlinear v1 configuration conflicts with {path}"
                    )
            else:
                atomic_write_json(path, payload)

    @staticmethod
    def _normalize_candidate_status(result: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(result)
        status = normalized.get("status")
        if status == "eligible_for_dual_shadow_research":
            status = "eligible_for_future_dual_shadow"
        if status not in ALLOWED_STATUSES:
            raise ValueError(f"unsupported candidate status: {status}")
        normalized["status"] = status
        normalized["status_meaning"] = (
            "eligible_for_future_dual_shadow_only"
            if status == "eligible_for_future_dual_shadow"
            else status
        )
        return normalized

    def finalize_candidate_acceptance(
        self,
        result: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        normalized = self._normalize_candidate_status(result)
        if self.config.mode == "smoke":
            normalized["status"] = "inconclusive"
            normalized["status_meaning"] = "smoke_completed"
            normalized["smoke_only"] = True
            return normalized, "smoke_completed"
        return normalized, "completed"

    def _validate_candidate_output_path(self, path: Path) -> None:
        resolved = path.resolve()
        challenger_root = (PROJECT_ROOT / "data/ml/challengers").resolve()
        formal_root = (PROJECT_ROOT / FORMAL_OUTPUT).resolve()
        if self.config.mode == "full" and resolved != formal_root:
            raise ValueError(
                "full mode must write exactly to "
                "data/ml/challengers/nonlinear_same_target_v1"
            )
        if (
            self.config.mode == "smoke"
            and resolved != challenger_root
            and challenger_root not in resolved.parents
        ):
            raise ValueError("smoke output must remain under data/ml/challengers")
