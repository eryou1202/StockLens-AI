from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.ml.executable_evaluation import (
    ExecutableEvaluator,
    HORIZONS,
)
from src.ml.executable_label_diagnostics import (
    ExecutableLabelDiagnostics,
)
from src.ml.ml_preprocess import MLPreprocessor
from src.ml.regime_interaction_challenger import (
    BaselineContractError,
    BaselineBundle,
    RegimeInteractionChallenger,
    RegimeInteractionConfig,
)
from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    feature_columns_sha256,
    file_sha256,
    pipeline_model_parameters,
)
from src.ml.unified_model_evaluation import (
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


COUNTERFACTUAL_VERSION = "training_memory_sample_weighting_v1"
TARGET = "future_top30_5d"
KEY_COLUMNS = ("prediction_date", "symbol", "prediction_timing")
PRE_JULY_HISTORY_END = "2026-06-30"
DIAGNOSTIC_JULY_START = "2026-07-01"
DIAGNOSTIC_JULY_END = "2026-07-24"
CHALLENGER_DESIGN_DATA_END = "2026-07-24"
BASELINE_DATE_CONTRACT_VERSION = "training_memory_dynamic_baseline_v1"
ROLLING_TRADING_DAYS = 126
EXPONENTIAL_HALF_LIFE = 63
VARIANTS = (
    "baseline_expanding_equal_weight",
    "rolling_126_equal_weight",
    "expanding_exponential_half_life_63",
)
TRAINED_VARIANTS = VARIANTS[1:]
EXECUTABLE_DAILY_TOPK_METRICS = (
    "gross_return",
    "net_return",
    "gross_excess_vs_outside",
    "net_excess_vs_outside",
    "turnover",
    "transaction_cost",
    "cash_weight",
)
EXECUTABLE_DAILY_COLUMNS = (
    "prediction_date",
    "horizon",
    "executable_completed_count",
    "executable_pending_count",
    "executable_execution_rate",
    "executable_top_bottom_spread",
) + tuple(
    f"executable_top{top_k}_{metric}"
    for top_k in REQUIRED_TOP_K
    for metric in EXECUTABLE_DAILY_TOPK_METRICS
)

ACCEPTANCE_THRESHOLDS = {
    "diagnostic_july_top20_5d_net_excess_min_improvement": 0.010,
    "diagnostic_july_minimum_non_overlapping_5d_dates": 3,
    "diagnostic_july_minimum_positive_improvement_dates": 2,
    "diagnostic_july_maximum_single_date_improvement_share": 0.80,
    "pre_july_top20_5d_net_excess_max_decline": 0.003,
    "full_history_top20_5d_net_excess_max_decline": 0.003,
    "q2_top20_5d_net_excess_max_decline": 0.005,
    "weekly_net_return_max_decline": 0.002,
    "weekly_net_excess_max_decline": 0.002,
    "turnover_max_increase": 0.15,
    "non_overlapping_max_drawdown_max_worsening": 0.03,
}


@dataclass(frozen=True)
class TrainingMemoryConfig:
    mode: str = "smoke"
    start_date: str | None = None
    end_date: str | None = None
    smoke_date_count: int = 3

    def validate(self) -> None:
        if self.mode not in {"smoke", "full"}:
            raise ValueError("mode must be smoke or full")
        if self.smoke_date_count not in {2, 3}:
            raise ValueError("smoke_date_count must be 2 or 3")
        if self.start_date and self.end_date:
            if pd.Timestamp(self.start_date) > pd.Timestamp(self.end_date):
                raise ValueError("start_date must not be after end_date")
        if self.mode == "full" and (self.start_date or self.end_date):
            raise ValueError(
                "full mode must use the complete Baseline OOF window"
            )


class ExecutableDailyContractError(ValueError):
    """Raised when a non-empty executable daily result loses its key schema."""


class TrainingMemoryCounterfactual:
    OUTPUT_NAMES = {
        "training_spec": "training_memory_spec.json",
        "acceptance_spec": "acceptance_spec.json",
        "config_hash": "counterfactual_config_hash.json",
        "outcome_parity": "executable_outcome_parity.json",
        "window_audit": "training_window_audit.csv",
        "rolling_oof": "rolling_126_oof_predictions.csv",
        "exponential_oof": "exp_half_life_63_oof_predictions.csv",
        "by_date": "baseline_vs_variants_by_date.csv",
        "by_month": "baseline_vs_variants_by_month.csv",
        "by_week": "baseline_vs_variants_by_week.csv",
        "by_period": "baseline_vs_variants_by_period.csv",
        "summary": "training_memory_summary.json",
        "metadata": "training_memory_metadata.json",
    }

    def __init__(self, config: TrainingMemoryConfig | None = None) -> None:
        self.config = config or TrainingMemoryConfig()
        self.config.validate()
        self.preprocessor = MLPreprocessor()
        self.executable_evaluator = ExecutableEvaluator()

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
        self._validate_output_path(output)
        paths = {
            key: output / name for key, name in self.OUTPUT_NAMES.items()
        }
        if self.config.mode == "full" and paths["summary"].exists():
            existing_summary = json.loads(
                paths["summary"].read_text(encoding="utf-8")
            )
            if existing_summary.get("evaluation_mode") == "full":
                raise FileExistsError(
                    "training_memory_v1 full result already exists; create a "
                    "new version instead of rerunning or overwriting v1"
                )
            if not overwrite:
                raise FileExistsError(
                    "smoke outputs exist in the formal v1 directory; pass "
                    "--overwrite once to replace only those smoke outputs"
                )
        if (
            not overwrite
            and any(
                path.exists()
                for key, path in paths.items()
                if key not in {"training_spec", "acceptance_spec", "config_hash"}
            )
        ):
            raise FileExistsError(
                f"training-memory outputs already exist: {output}"
            )

        baseline_paths = (
            Path(baseline_oof_path),
            Path(baseline_summary_path),
            Path(baseline_metadata_path),
        )
        protected_paths = [
            *baseline_paths,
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
        baseline_scope = self._baseline_scope(baseline.oof)
        diagnostics = ExecutableLabelDiagnostics()
        stored_outcomes = diagnostics._read_outcomes(
            Path(executable_outcomes_path)
        )
        stored_scope = self._scope_outcomes(
            stored_outcomes,
            baseline_scope,
        )
        replay = diagnostics._prepare_outcome_replay(
            oof=baseline_scope,
            stored_outcomes=stored_scope,
            baseline_oof_path=baseline_oof_path,
            executable_outcomes_path=executable_outcomes_path,
            executable_metadata_path=executable_metadata_path,
            executable_audit_path=executable_audit_path,
            executable_contract_manifest_path=(
                executable_contract_manifest_path
            ),
            market_data_path=market_data_path,
            require_frozen_contract=True,
        )
        market = replay["market"]
        coverage = replay["coverage"]
        contract_evaluator = replay["evaluator"]
        parity = replay["report"]
        parity.update({
            "scope_mode": self.config.mode,
            "scope_prediction_date_count": int(
                baseline_scope["prediction_date"].nunique()
            ),
            "stored_outcomes_sha256": file_sha256(
                executable_outcomes_path
            ),
            "baseline_oof_sha256": file_sha256(baseline_oof_path),
        })
        atomic_write_json(paths["outcome_parity"], parity)
        self.require_counterfactual_contract_gate(parity)

        training_spec = self.training_memory_spec(baseline)
        acceptance_spec = self.acceptance_spec()
        config_hash = self._hash_payload({
            "training_memory_spec": training_spec,
            "acceptance_spec": acceptance_spec,
            "baseline_file_hashes": baseline.file_hashes,
        })
        self._freeze_specs(
            paths,
            training_spec,
            acceptance_spec,
            config_hash,
        )

        variant_oof, window_audit = self.build_variant_oof(
            frame,
            baseline,
            baseline_scope=baseline_scope,
        )
        rolling = variant_oof["rolling_126_equal_weight"]
        exponential = variant_oof[
            "expanding_exponential_half_life_63"
        ]
        alignment = self.validate_three_way_alignment(
            baseline_scope,
            rolling,
            exponential,
        )
        oof_by_variant = {
            "baseline_expanding_equal_weight": baseline_scope,
            "rolling_126_equal_weight": rolling,
            "expanding_exponential_half_life_63": exponential,
        }
        outcomes_by_variant = {
            "baseline_expanding_equal_weight": stored_scope,
            "rolling_126_equal_weight": (
                contract_evaluator.evaluate_symbol_outcomes(
                    rolling,
                    market,
                )
            ),
            "expanding_exponential_half_life_63": (
                contract_evaluator.evaluate_symbol_outcomes(
                    exponential,
                    market,
                )
            ),
        }
        by_date = self.evaluate_by_date(
            oof_by_variant,
            outcomes_by_variant,
        )
        by_month = self.evaluate_by_month(by_date)
        by_week = self.evaluate_by_week(outcomes_by_variant)
        by_period = self.evaluate_by_period(
            by_date,
            by_week,
            outcomes_by_variant,
        )
        acceptance = {
            variant: self.evaluate_acceptance(
                variant,
                by_date,
                by_period,
                outcome_contract_parity=parity[
                    "outcome_contract_parity"
                ],
            )
            for variant in TRAINED_VARIANTS
        }
        (
            acceptance,
            hypothesis_status,
            next_direction,
            evaluation_status,
        ) = self.finalize_evaluation_status(
            acceptance,
            by_date,
        )

        self._verify_hashes(hashes_before, protected_paths)
        atomic_write_csv(paths["window_audit"], window_audit)
        atomic_write_csv(paths["rolling_oof"], rolling)
        atomic_write_csv(paths["exponential_oof"], exponential)
        atomic_write_csv(paths["by_date"], by_date)
        atomic_write_csv(paths["by_month"], by_month)
        atomic_write_csv(paths["by_week"], by_week)
        atomic_write_csv(paths["by_period"], by_period)
        hashes_after = self._existing_hashes(protected_paths)
        if hashes_after != hashes_before:
            raise RuntimeError(
                "Baseline or Executable source files changed during run"
            )

        common = {
            "counterfactual_version": COUNTERFACTUAL_VERSION,
            "evaluation_mode": self.config.mode,
            "evaluation_status": evaluation_status,
            "counterfactual_config_hash": config_hash,
            "variants": list(VARIANTS),
            "target": TARGET,
            "pre_july_history_end": PRE_JULY_HISTORY_END,
            "diagnostic_july_start": DIAGNOSTIC_JULY_START,
            "diagnostic_july_end": DIAGNOSTIC_JULY_END,
            "challenger_design_data_end": CHALLENGER_DESIGN_DATA_END,
            "baseline_date_contract_version": training_spec[
                "baseline_date_contract_version"
            ],
            "baseline_dataset_max_date": training_spec[
                "baseline_dataset_max_date"
            ],
            "baseline_metadata_dataset_max_date": training_spec[
                "baseline_metadata_dataset_max_date"
            ],
            "baseline_oof_max_prediction_date": training_spec[
                "baseline_oof_max_prediction_date"
            ],
            "outcome_contract_parity": parity,
            "row_alignment": alignment,
            "baseline_contract": baseline.contract,
            "baseline_feature_columns": baseline.feature_columns,
            "baseline_feature_columns_hash": feature_columns_sha256(
                baseline.feature_columns
            ),
            "model_parameters": baseline.model_parameters,
            "walk_forward_method": baseline.metadata.get(
                "walk_forward_method"
            ),
            "purge_method": PURGE_METHOD,
            "purge_version": PURGE_VERSION,
            "prediction_timing": "after_close",
            "universe_mode": "fixed_liquid500",
            "point_in_time_universe": False,
            "survivorship_bias_warning": True,
            "universe_lookahead_warning": True,
            "executable_contract": {
                "entry": "T+1 open",
                "tradability_tier": "validated_rule",
                "portfolio_policy": "no_replacement_cash",
                "permissive_used_for_acceptance": False,
                "cost_model": (
                    contract_evaluator.config.cost.portfolio_config()
                    .as_dict()
                ),
            },
            "training_window_count": int(
                window_audit["training_window_id"].nunique()
                if not window_audit.empty
                else 0
            ),
            "protected_file_hashes_before": hashes_before,
            "protected_file_hashes_after": hashes_after,
            "protected_files_unchanged": hashes_before == hashes_after,
            "market_coverage": coverage,
        }
        summary = {
            **common,
            "variant_acceptance": acceptance,
            "training_memory_hypothesis_status": hypothesis_status,
            "next_research_direction": next_direction,
            "status_meaning": {
                "eligible_for_dual_shadow_research": (
                    "eligible_for_future_dual_shadow"
                ),
                "champion_replacement_allowed": False,
                "formal_recommendation_allowed": False,
            },
            "period_comparison": self._records(by_period),
        }
        metadata = {
            **common,
            "training_memory_spec": training_spec,
            "acceptance_spec": acceptance_spec,
            "weighted_scaler": False,
            "imputer_weighting": "unweighted median; existing behavior",
            "sample_weight_application": (
                "LogisticRegression model__sample_weight only"
            ),
            "baseline_score_source": "existing unified OOF; never rebuilt",
            "baseline_coefficient_reference": (
                "equal-weight expanding refit used only for coefficient "
                "comparison; never used as Baseline predictions"
            ),
            "output_files": {
                key: str(path) for key, path in paths.items()
            },
            "output_hashes": {
                key: file_sha256(path)
                for key, path in paths.items()
                if path.exists() and key not in {"summary", "metadata"}
            },
            "safety": {
                "model_registry_write_allowed": False,
                "formal_recommendation_allowed": False,
                "baseline_modified": False,
                "new_features_added": False,
                "target_changed": False,
                "permissive_used_for_decision": False,
            },
        }
        atomic_write_json(paths["summary"], summary)
        atomic_write_json(paths["metadata"], metadata)
        return {
            "summary": summary,
            "metadata": metadata,
            "rolling_oof": rolling,
            "exponential_oof": exponential,
            "training_window_audit": window_audit,
            "by_date": by_date,
            "by_month": by_month,
            "by_week": by_week,
            "by_period": by_period,
        }

    @staticmethod
    def require_counterfactual_contract_gate(
        parity: dict[str, Any],
    ) -> None:
        frozen = parity.get("frozen_contract_validation") or {}
        stored = parity.get("stored_contract") or {}
        replay_checks = stored.get("replay_checks") or {}
        market = parity.get("market_contract") or {}
        checks = {
            "outcome_contract_parity": (
                parity.get("outcome_contract_parity") == "passed"
            ),
            "frozen_outcomes_contract_valid": bool(
                frozen.get("frozen_outcomes_contract_valid")
            ),
            "market_data_hash_match": bool(
                market.get("market_data_hash_match")
            ),
            "baseline_oof_hash_match": bool(
                frozen.get("baseline_oof_hash_match")
            ),
            "tradability_rule_version_match": bool(
                replay_checks.get("tradability_rule_version_match")
                and frozen.get("tradability_rule_version_match")
            ),
            "cost_config_match": bool(
                replay_checks.get("cost_config_match")
                and frozen.get("cost_config_match")
            ),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise RuntimeError(
                "Training Memory Counterfactual blocked by Executable "
                "Outcome contract gate: " + ", ".join(failed)
            )

    def _load_baseline(
        self,
        dataset_path: str | Path,
        baseline_oof_path: str | Path,
        baseline_metadata_path: str | Path,
        baseline_summary_path: str | Path,
    ) -> tuple[pd.DataFrame, BaselineBundle]:
        validator = RegimeInteractionChallenger(
            RegimeInteractionConfig(
                mode=self.config.mode,
                start_date=self.config.start_date,
                end_date=self.config.end_date,
                required_dataset_max_date=None,
                smoke_date_count=self.config.smoke_date_count,
            )
        )
        frame, baseline = validator.validate_baseline_contract(
            dataset_path,
            baseline_oof_path,
            baseline_metadata_path,
            baseline_summary_path,
        )
        date_contract = self.validate_baseline_date_contract(baseline)
        baseline.contract = {
            **baseline.contract,
            "training_memory_date_contract": date_contract,
        }
        return frame, baseline

    @staticmethod
    def validate_baseline_date_contract(
        baseline: BaselineBundle,
    ) -> dict[str, Any]:
        actual_signature = dict(
            baseline.contract.get("dataset_signature") or {}
        )
        metadata_signature = dict(
            baseline.metadata.get("dataset_signature") or {}
        )
        checks: list[dict[str, Any]] = []
        mismatches: list[dict[str, Any]] = []

        def check(
            field: str,
            expected: Any,
            actual: Any,
            source: str,
        ) -> None:
            match = TrainingMemoryCounterfactual._canonical(
                expected
            ) == TrainingMemoryCounterfactual._canonical(actual)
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

        for field in (
            "dataset_hash",
            "dataset_rows",
            "dataset_min_date",
            "dataset_max_date",
        ):
            check(
                f"training_memory_{field}",
                actual_signature.get(field),
                metadata_signature.get(field),
                "actual_dataset_signature_vs_baseline_metadata",
            )
        check(
            "training_memory_dataset_hash_top_level",
            actual_signature.get("dataset_hash"),
            baseline.metadata.get("dataset_hash"),
            "actual_dataset_signature_vs_baseline_metadata_top_level",
        )

        oof_dates = pd.to_datetime(
            baseline.oof.get(
                "prediction_date", pd.Series(dtype="string")
            ),
            errors="coerce",
        ).dropna()
        oof_max = (
            None
            if oof_dates.empty
            else oof_dates.max().normalize().date().isoformat()
        )
        dataset_max = actual_signature.get("dataset_max_date")
        metadata_max = metadata_signature.get("dataset_max_date")
        check(
            "training_memory_oof_max_prediction_date",
            dataset_max,
            oof_max,
            "actual_dataset_signature_vs_full_baseline_oof",
        )
        if mismatches:
            raise BaselineContractError(mismatches)
        return {
            "status": "matched",
            "baseline_date_contract_version": (
                BASELINE_DATE_CONTRACT_VERSION
            ),
            "baseline_dataset_max_date": dataset_max,
            "baseline_metadata_dataset_max_date": metadata_max,
            "baseline_oof_max_prediction_date": oof_max,
            "challenger_design_data_end": CHALLENGER_DESIGN_DATA_END,
            "diagnostic_july_start": DIAGNOSTIC_JULY_START,
            "diagnostic_july_end": DIAGNOSTIC_JULY_END,
            "dataset_signature": actual_signature,
            "baseline_metadata_dataset_signature": metadata_signature,
            "checks": checks,
            "dataset_freshness_boundary_semantics": (
                "latest date shared by the research dataset and full "
                "Baseline OOF"
            ),
            "challenger_design_boundary_semantics": (
                "frozen counterfactual design and 5D acceptance boundary"
            ),
        }

    def build_variant_oof(
        self,
        frame: pd.DataFrame,
        baseline: BaselineBundle,
        *,
        baseline_scope: pd.DataFrame | None = None,
    ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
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
        score_map = {
            variant: pd.Series(np.nan, index=scope.index, dtype=float)
            for variant in TRAINED_VARIANTS
        }
        audit_rows: list[dict[str, Any]] = []

        for window_id, prediction_rows in scope.groupby(
            "walk_forward_window_id",
            sort=False,
        ):
            baseline_window = windows.get(str(window_id))
            if baseline_window is None:
                raise ValueError(
                    f"Baseline window metadata missing: {window_id}"
                )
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
            mature_dates = pd.DatetimeIndex(
                mature["_as_of_date"].dropna().drop_duplicates().sort_values()
            )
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
            if int(len(mature)) != int(baseline_window["training_rows"]):
                raise ValueError(
                    f"{window_id} mature training rows do not match Baseline"
                )
            y_mature = pd.to_numeric(
                mature[TARGET], errors="coerce"
            ).astype(int)
            baseline_reference = self.preprocessor.build_pipeline(
                "logistic"
            )
            self._validate_model_parameters(
                baseline_reference,
                baseline.model_parameters,
            )
            baseline_reference.fit(
                self.preprocessor.numeric_frame(
                    mature,
                    baseline.feature_columns,
                ),
                y_mature,
            )
            baseline_coefficients = self._coefficients(
                baseline_reference
            )

            for variant in TRAINED_VARIANTS:
                if variant == "rolling_126_equal_weight":
                    selected, selection = self.select_rolling_training_rows(
                        mature,
                        calendar,
                        cutoff,
                        window_size=ROLLING_TRADING_DAYS,
                    )
                    sample_weight = None
                    weight_stats = self.empty_weight_statistics()
                else:
                    selected = mature
                    selected_dates = pd.DatetimeIndex(
                        selected["_as_of_date"]
                        .dropna()
                        .drop_duplicates()
                        .sort_values()
                    )
                    selection = self.training_selection_audit(
                        mature,
                        selected,
                        cutoff,
                        selected_dates,
                    )
                    weights = self.exponential_time_weights(
                        selected["_as_of_date"],
                        calendar,
                        half_life=EXPONENTIAL_HALF_LIFE,
                        maximum_allowed_date=cutoff,
                    )
                    sample_weight = weights["sample_weight"]
                    weight_stats = weights["statistics"]

                y_train = pd.to_numeric(
                    selected[TARGET], errors="coerce"
                ).astype(int)
                if y_train.nunique() < 2:
                    raise ValueError(
                        f"{window_id}/{variant} has fewer than two classes"
                    )
                pipeline = self.preprocessor.build_pipeline("logistic")
                self._validate_model_parameters(
                    pipeline,
                    baseline.model_parameters,
                )
                fit_kwargs: dict[str, Any] = {}
                if sample_weight is not None:
                    fit_kwargs["model__sample_weight"] = (
                        sample_weight.to_numpy(dtype=float)
                    )
                pipeline.fit(
                    self.preprocessor.numeric_frame(
                        selected,
                        baseline.feature_columns,
                    ),
                    y_train,
                    **fit_kwargs,
                )
                row_index = prediction_rows.index
                predicted = pipeline.predict_proba(
                    self.preprocessor.numeric_frame(
                        prediction_features.loc[row_index],
                        baseline.feature_columns,
                    )
                )[:, 1]
                if not np.isfinite(predicted).all():
                    raise ValueError(
                        f"{window_id}/{variant} produced non-finite scores"
                    )
                score_map[variant].loc[row_index] = predicted
                coefficient_audit = self.coefficient_comparison(
                    baseline_coefficients,
                    self._coefficients(pipeline),
                )
                ranking_audit = self.ranking_comparison(
                    prediction_rows,
                    predicted,
                )
                audit_rows.append({
                    "training_window_id": str(window_id),
                    "variant": variant,
                    "prediction_start_date": str(
                        prediction_rows["prediction_date"].min()
                    ),
                    "prediction_end_date": str(
                        prediction_rows["prediction_date"].max()
                    ),
                    "prediction_row_count": int(len(prediction_rows)),
                    "training_cutoff": cutoff.date().isoformat(),
                    "mature_training_date_count": int(len(mature_dates)),
                    "mature_training_row_count": int(len(mature)),
                    "selected_training_date_count": int(
                        selection["selected_training_date_count"]
                    ),
                    "actual_training_date_count": int(
                        selection["selected_training_date_count"]
                    ),
                    "selected_training_row_count": int(len(selected)),
                    "selected_start_date": selection[
                        "selected_start_date"
                    ],
                    "selected_end_date": selection["selected_end_date"],
                    "purged_row_count": int(
                        self._purged_row_count(
                            work,
                            target_values,
                            cutoff,
                            mature_mask,
                        )
                    ),
                    "immature_training_label_count": immature_count,
                    "rolling_window_trading_days": (
                        ROLLING_TRADING_DAYS
                        if variant == "rolling_126_equal_weight"
                        else None
                    ),
                    "exponential_half_life_trading_days": (
                        EXPONENTIAL_HALF_LIFE
                        if variant
                        == "expanding_exponential_half_life_63"
                        else None
                    ),
                    "weighted_scaler": False,
                    **weight_stats,
                    **coefficient_audit,
                    **ranking_audit,
                })

        result: dict[str, pd.DataFrame] = {}
        for variant, scores in score_map.items():
            if scores.isna().any():
                raise ValueError(
                    f"{variant} missed {int(scores.isna().sum())} OOF rows"
                )
            oof = scope.copy()
            oof["model_score"] = scores
            oof = self._assign_ranks(oof)
            oof["model_type"] = variant
            oof["evaluation_source"] = "training_memory_counterfactual"
            result[variant] = oof
        return result, pd.DataFrame(audit_rows)

    @staticmethod
    def select_rolling_training_rows(
        mature: pd.DataFrame,
        calendar: pd.DatetimeIndex,
        cutoff: pd.Timestamp,
        *,
        window_size: int = ROLLING_TRADING_DAYS,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        del calendar
        dates = pd.DatetimeIndex(
            pd.to_datetime(
                mature["_as_of_date"], errors="coerce"
            ).dropna().drop_duplicates().sort_values()
        )
        selected_dates = dates[-window_size:]
        selected = mature.loc[
            pd.to_datetime(
                mature["_as_of_date"], errors="coerce"
            ).isin(selected_dates)
        ].copy()
        audit = TrainingMemoryCounterfactual.training_selection_audit(
            mature,
            selected,
            cutoff,
            selected_dates,
        )
        return selected, audit

    @staticmethod
    def training_selection_audit(
        mature: pd.DataFrame,
        selected: pd.DataFrame,
        cutoff: pd.Timestamp,
        selected_dates: pd.DatetimeIndex,
    ) -> dict[str, Any]:
        return {
            "training_cutoff": pd.Timestamp(cutoff).date().isoformat(),
            "mature_training_date_count": int(
                pd.to_datetime(
                    mature["_as_of_date"], errors="coerce"
                ).nunique()
            ),
            "selected_training_date_count": int(len(selected_dates)),
            "selected_training_row_count": int(len(selected)),
            "selected_start_date": (
                selected_dates.min().date().isoformat()
                if len(selected_dates)
                else None
            ),
            "selected_end_date": (
                selected_dates.max().date().isoformat()
                if len(selected_dates)
                else None
            ),
        }

    @staticmethod
    def exponential_time_weights(
        sample_dates: pd.Series,
        calendar: pd.DatetimeIndex,
        *,
        half_life: int = EXPONENTIAL_HALF_LIFE,
        maximum_allowed_date: pd.Timestamp | str | None = None,
    ) -> dict[str, Any]:
        dates = pd.to_datetime(sample_dates, errors="raise").dt.normalize()
        if (
            maximum_allowed_date is not None
            and dates.max()
            > pd.Timestamp(maximum_allowed_date).normalize()
        ):
            raise ValueError("sample weights include a future training date")
        normalized_calendar = pd.DatetimeIndex(
            calendar
        ).drop_duplicates().sort_values()
        positions = {
            pd.Timestamp(value).normalize(): index
            for index, value in enumerate(normalized_calendar)
        }
        unknown = sorted(
            {
                value.date().isoformat()
                for value in dates
                if value not in positions
            }
        )
        if unknown:
            raise ValueError(
                f"sample dates are absent from trading calendar: {unknown[:3]}"
            )
        reference_date = dates.max()
        reference_position = positions[reference_date]
        ages = dates.map(
            lambda value: reference_position - positions[value]
        ).astype(int)
        if ages.lt(0).any():
            raise ValueError("sample weights used a future training date")
        raw = pd.Series(
            np.power(0.5, ages.to_numpy(dtype=float) / half_life),
            index=sample_dates.index,
            dtype=float,
        )
        normalized = raw / raw.mean()
        effective_sample_size = float(
            normalized.sum() ** 2 / np.square(normalized).sum()
        )
        statistics = {
            "weight_reference_date": reference_date.date().isoformat(),
            "raw_weight_min": float(raw.min()),
            "raw_weight_max": float(raw.max()),
            "raw_weight_mean": float(raw.mean()),
            "raw_weight_median": float(raw.median()),
            "sample_weight_min": float(normalized.min()),
            "sample_weight_max": float(normalized.max()),
            "sample_weight_mean": float(normalized.mean()),
            "sample_weight_median": float(normalized.median()),
            "effective_sample_size": effective_sample_size,
            "maximum_age_in_trading_days": int(ages.max()),
        }
        return {
            "age_in_trading_days": ages,
            "raw_weight": raw,
            "sample_weight": normalized,
            "statistics": statistics,
        }

    @staticmethod
    def empty_weight_statistics() -> dict[str, Any]:
        return {
            "weight_reference_date": None,
            "raw_weight_min": None,
            "raw_weight_max": None,
            "raw_weight_mean": None,
            "raw_weight_median": None,
            "sample_weight_min": None,
            "sample_weight_max": None,
            "sample_weight_mean": None,
            "sample_weight_median": None,
            "effective_sample_size": None,
            "maximum_age_in_trading_days": None,
        }

    def evaluate_by_date(
        self,
        oof_by_variant: dict[str, pd.DataFrame],
        outcomes_by_variant: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        rows: list[pd.DataFrame] = []
        baseline = oof_by_variant["baseline_expanding_equal_weight"]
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
            ranking = self.rank_comparison_by_date(
                baseline,
                oof_by_variant[variant],
            )
            daily = daily.merge(
                ranking,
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

    @staticmethod
    def close_metrics_by_date(oof: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for prediction_date, group in oof.groupby(
            "prediction_date",
            sort=True,
        ):
            ordered = group.sort_values(["rank", "symbol"], kind="stable")
            outside = ordered.loc[ordered["rank"].gt(50)]
            bottom = ordered.tail(20)
            for horizon in HORIZONS:
                column = f"future_return_{horizon}d"
                returns = pd.to_numeric(
                    ordered[column], errors="coerce"
                )
                outside_return = pd.to_numeric(
                    outside[column], errors="coerce"
                ).mean()
                row: dict[str, Any] = {
                    "prediction_date": str(prediction_date),
                    "horizon": int(horizon),
                    "close_spearman": (
                        TrainingMemoryCounterfactual._correlation(
                            ordered["model_score"],
                            returns,
                            method="spearman",
                        )
                    ),
                    "close_outside_top50_return": (
                        None
                        if pd.isna(outside_return)
                        else float(outside_return)
                    ),
                }
                for top_k in REQUIRED_TOP_K:
                    top_return = pd.to_numeric(
                        ordered.head(top_k)[column],
                        errors="coerce",
                    ).mean()
                    excess = top_return - outside_return
                    row[f"close_top{top_k}_return"] = (
                        None if pd.isna(top_return) else float(top_return)
                    )
                    row[f"close_top{top_k}_excess_vs_outside"] = (
                        None if pd.isna(excess) else float(excess)
                    )
                bottom_return = pd.to_numeric(
                    bottom[column], errors="coerce"
                ).mean()
                row["close_top_bottom_spread"] = (
                    None
                    if pd.isna(bottom_return)
                    or pd.isna(row["close_top20_return"])
                    else float(row["close_top20_return"] - bottom_return)
                )
                rows.append(row)
        return pd.DataFrame(rows)

    @classmethod
    def _select_executable_daily(
        cls,
        frame: pd.DataFrame | None,
    ) -> pd.DataFrame:
        if frame is None or frame.empty:
            return cls._empty_executable_daily()
        required = {"prediction_date", "horizon"}
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ExecutableDailyContractError(
                "non-empty executable daily result is missing required "
                "columns: " + ", ".join(missing)
            )
        result = frame[["prediction_date", "horizon"]].copy()
        result["executable_completed_count"] = frame.get(
            "completed_count"
        )
        result["executable_pending_count"] = frame.get("pending_count")
        result["executable_execution_rate"] = frame.get(
            "validated_rule_execution_rate"
        )
        result["executable_top_bottom_spread"] = frame.get(
            "validated_rule_top_bottom_spread"
        )
        for top_k in REQUIRED_TOP_K:
            source = f"validated_rule_top{top_k}"
            for metric in (
                "gross_return",
                "net_return",
                "gross_excess_vs_outside",
                "net_excess_vs_outside",
                "turnover",
                "transaction_cost",
            ):
                result[f"executable_top{top_k}_{metric}"] = frame.get(
                    f"{source}_{metric}"
                )
            policy = (
                f"validated_rule_no_replacement_cash_top{top_k}"
            )
            result[f"executable_top{top_k}_cash_weight"] = frame.get(
                f"{policy}_cash_weight"
            )
        return result.reindex(columns=EXECUTABLE_DAILY_COLUMNS)

    @staticmethod
    def _empty_executable_daily() -> pd.DataFrame:
        data: dict[str, pd.Series] = {
            "prediction_date": pd.Series(dtype="string"),
            "horizon": pd.Series(dtype="Int64"),
            "executable_completed_count": pd.Series(dtype="Int64"),
            "executable_pending_count": pd.Series(dtype="Int64"),
        }
        for column in EXECUTABLE_DAILY_COLUMNS:
            data.setdefault(column, pd.Series(dtype="float64"))
        return pd.DataFrame(data, columns=EXECUTABLE_DAILY_COLUMNS)

    @staticmethod
    def _with_missing_executable_columns(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        for column in EXECUTABLE_DAILY_COLUMNS:
            if column not in {"prediction_date", "horizon"} and column not in result:
                result[column] = np.nan
        return result

    @staticmethod
    def rank_comparison_by_date(
        baseline: pd.DataFrame,
        variant: pd.DataFrame,
    ) -> pd.DataFrame:
        merged = baseline[
            ["prediction_date", "symbol", "model_score", "rank"]
        ].merge(
            variant[
                ["prediction_date", "symbol", "model_score", "rank"]
            ],
            on=["prediction_date", "symbol"],
            suffixes=("_baseline", "_variant"),
            validate="one_to_one",
        )
        rows = []
        for prediction_date, group in merged.groupby(
            "prediction_date",
            sort=True,
        ):
            baseline_top20 = set(
                group.loc[
                    group["rank_baseline"].le(20), "symbol"
                ].astype(str)
            )
            variant_top20 = set(
                group.loc[
                    group["rank_variant"].le(20), "symbol"
                ].astype(str)
            )
            overlap = len(baseline_top20 & variant_top20)
            union = len(baseline_top20 | variant_top20)
            rows.append({
                "prediction_date": str(prediction_date),
                "score_correlation_vs_baseline": (
                    TrainingMemoryCounterfactual._correlation(
                        group["model_score_baseline"],
                        group["model_score_variant"],
                        method="pearson",
                    )
                ),
                "rank_spearman_vs_baseline": (
                    TrainingMemoryCounterfactual._correlation(
                        group["rank_baseline"],
                        group["rank_variant"],
                        method="spearman",
                    )
                ),
                "top20_overlap_vs_baseline": int(overlap),
                "top20_jaccard_vs_baseline": (
                    float(overlap / union) if union else None
                ),
            })
        return pd.DataFrame(rows)

    @staticmethod
    def evaluate_by_month(by_date: pd.DataFrame) -> pd.DataFrame:
        work = by_date.copy()
        work["month"] = pd.to_datetime(
            work["prediction_date"], errors="coerce"
        ).dt.to_period("M").astype(str)
        numeric = [
            column
            for column in work.select_dtypes(include=[np.number]).columns
            if column != "horizon"
        ]
        result = work.groupby(
            ["variant", "month", "horizon"],
            sort=True,
        )[numeric].mean()
        result["date_count"] = work.groupby(
            ["variant", "month", "horizon"],
            sort=True,
        )["prediction_date"].nunique()
        return result.reset_index()

    def evaluate_by_week(
        self,
        outcomes_by_variant: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        key_columns = (
            "week_end_date",
            "entry_date",
            "exit_date",
            "week_type",
        )
        baseline_keys: set[tuple[str, ...]] | None = None
        for variant in VARIANTS:
            raw = self.executable_evaluator.evaluate_by_week(
                outcomes_by_variant[variant]
            )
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
            selected = raw[[
                "selection_date",
                "entry_date",
                "exit_date",
                "week_end_date",
                "week_type",
            ]].copy()
            mapping = {
                "validated_rule_top20_gross_return": (
                    "executable_top20_gross_return"
                ),
                "validated_rule_top20_net_return": (
                    "executable_top20_net_return"
                ),
                "validated_rule_outside_return": (
                    "executable_outside_return"
                ),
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
            for source, destination in mapping.items():
                selected[destination] = raw.get(source)
            selected.insert(0, "variant", variant)
            frames.append(selected)
        return pd.concat(frames, ignore_index=True).sort_values(
            ["week_end_date", "variant"], kind="stable"
        ).reset_index(drop=True)

    def evaluate_by_period(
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
        non_overlapping_dates = pd.DatetimeIndex(
            pd.to_datetime(common_mature)
        )[::5]
        scopes["non_overlapping_5d"] = non_overlapping_dates
        july_mature = pd.DatetimeIndex(
            pd.to_datetime(common_mature)
        )
        july_mature = july_mature[
            (july_mature >= DIAGNOSTIC_JULY_START)
            & (july_mature <= DIAGNOSTIC_JULY_END)
        ]
        scopes["diagnostic_july_non_overlapping_5d"] = (
            july_mature[::5]
        )
        rows: list[dict[str, Any]] = []
        parsed = pd.to_datetime(
            by_date["prediction_date"], errors="coerce"
        )
        for period, selected_dates in scopes.items():
            part = by_date.loc[parsed.isin(selected_dates)].copy()
            if period in {
                "non_overlapping_5d",
                "diagnostic_july_non_overlapping_5d",
            }:
                part = self._replace_non_overlapping_executable_metrics(
                    part,
                    selected_dates,
                    outcomes_by_variant,
                )
            for variant in VARIANTS:
                for horizon in HORIZONS:
                    selected = part.loc[
                        part["variant"].eq(variant)
                        & part["horizon"].eq(horizon)
                    ]
                    if (
                        period
                        in {
                            "non_overlapping_5d",
                            "diagnostic_july_non_overlapping_5d",
                        }
                        and horizon != 5
                    ):
                        continue
                    row = self._aggregate_period(
                        selected,
                        period,
                        variant,
                        horizon,
                    )
                    rows.append(row)

        full_weeks = by_week.loc[
            by_week["week_type"].eq("full_week")
        ]
        for variant in VARIANTS:
            selected = full_weeks.loc[
                full_weeks["variant"].eq(variant)
            ]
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
                    selected[
                        "executable_top20_net_excess_vs_outside"
                    ]
                ),
                "weekly_turnover": self._mean(
                    selected["executable_turnover"]
                ),
                "weekly_transaction_cost": self._mean(
                    selected["executable_transaction_cost"]
                ),
            })
        return pd.DataFrame(rows)

    def _replace_non_overlapping_executable_metrics(
        self,
        part: pd.DataFrame,
        selected_dates: pd.DatetimeIndex,
        outcomes_by_variant: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        result = self._with_missing_executable_columns(part)
        if len(selected_dates) == 0:
            return result
        selected_text = {
            value.date().isoformat() for value in selected_dates
        }
        for variant in VARIANTS:
            outcomes = outcomes_by_variant[variant]
            subset = outcomes.loc[
                outcomes["prediction_date"].astype(str).isin(selected_text)
            ]
            completed = subset.get(
                "outcome_status", pd.Series(index=subset.index, dtype="string")
            ).astype("string").eq("completed")
            validated = subset.get(
                "validated_rule_executable",
                pd.Series(False, index=subset.index, dtype=bool),
            ).fillna(False).astype(bool)
            if subset.empty or not bool((completed & validated).any()):
                rebalanced = self._empty_executable_daily()
            else:
                rebalanced = self._select_executable_daily(
                    self.executable_evaluator.evaluate_by_date(subset)
                )
            mask = result["variant"].eq(variant)
            close_columns = [
                column
                for column in result.columns
                if column.startswith("close_")
                or column
                in {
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

    @classmethod
    def _aggregate_period(
        cls,
        selected: pd.DataFrame,
        period: str,
        variant: str,
        horizon: int,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "period": period,
            "variant": variant,
            "horizon": int(horizon),
            "date_count": int(selected["prediction_date"].nunique()),
            "selected_dates": "|".join(
                sorted(selected["prediction_date"].astype(str).unique())
            ),
        }
        executable_values = pd.to_numeric(
            selected.get(
                "executable_top20_net_excess_vs_outside",
                pd.Series(dtype=float),
            ),
            errors="coerce",
        ).dropna()
        if period in {
            "non_overlapping_5d",
            "diagnostic_july_non_overlapping_5d",
        } and (row["date_count"] == 0 or executable_values.empty):
            row["evaluation_status"] = "insufficient_mature_outcomes"
        else:
            row["evaluation_status"] = "completed"
        metrics = (
            "close_spearman",
            "close_top_bottom_spread",
            "executable_execution_rate",
            "executable_top_bottom_spread",
            "score_correlation_vs_baseline",
            "rank_spearman_vs_baseline",
            "top20_overlap_vs_baseline",
            "top20_jaccard_vs_baseline",
        )
        for metric in metrics:
            row[metric] = cls._mean(
                selected.get(metric, pd.Series(dtype=float))
            )
        for top_k in REQUIRED_TOP_K:
            for prefix in ("close", "executable"):
                metric_names = (
                    ("return", "excess_vs_outside")
                    if prefix == "close"
                    else (
                        "gross_return",
                        "net_return",
                        "gross_excess_vs_outside",
                        "net_excess_vs_outside",
                        "turnover",
                        "transaction_cost",
                        "cash_weight",
                    )
                )
                for metric in metric_names:
                    column = f"{prefix}_top{top_k}_{metric}"
                    row[column] = cls._mean(
                        selected.get(column, pd.Series(dtype=float))
                    )
            excess = pd.to_numeric(
                selected.get(
                    f"executable_top{top_k}_net_excess_vs_outside",
                    pd.Series(dtype=float),
                ),
                errors="coerce",
            )
            row[
                f"executable_top{top_k}_positive_net_excess_rate"
            ] = (
                None
                if excess.dropna().empty
                else float(excess.dropna().gt(0).mean())
            )
        net = pd.to_numeric(
            selected.get(
                "executable_top20_net_return",
                pd.Series(dtype=float),
            ),
            errors="coerce",
        ).dropna()
        if (
            period
            in {
                "non_overlapping_5d",
                "diagnostic_july_non_overlapping_5d",
            }
            and horizon == 5
        ):
            equity = (1.0 + net).cumprod()
            row["non_overlapping_equity"] = (
                float(equity.iloc[-1]) if not equity.empty else None
            )
            row["non_overlapping_drawdown"] = (
                float((equity / equity.cummax() - 1.0).min())
                if not equity.empty
                else None
            )
        else:
            row["non_overlapping_equity"] = None
            row["non_overlapping_drawdown"] = None
        return row

    def evaluate_acceptance(
        self,
        variant: str,
        by_date: pd.DataFrame,
        by_period: pd.DataFrame,
        *,
        outcome_contract_parity: str,
    ) -> dict[str, Any]:
        def period_row(name: str, model: str) -> pd.Series | None:
            selected = by_period.loc[
                by_period["period"].eq(name)
                & by_period["variant"].eq(model)
                & by_period["horizon"].eq(5)
            ]
            return None if selected.empty else selected.iloc[0]

        def delta(
            period: str,
            column: str,
        ) -> float | None:
            baseline = period_row(
                period,
                "baseline_expanding_equal_weight",
            )
            challenger = period_row(period, variant)
            if baseline is None or challenger is None:
                return None
            left = self._number(challenger.get(column))
            right = self._number(baseline.get(column))
            return None if left is None or right is None else left - right

        net_excess_column = (
            "executable_top20_net_excess_vs_outside"
        )
        july_delta = delta("diagnostic_july", net_excess_column)
        non_overlap_delta = delta(
            "diagnostic_july_non_overlapping_5d",
            net_excess_column,
        )
        july_dates = by_date.loc[
            by_date["horizon"].eq(5)
            & by_date["prediction_date"].between(
                DIAGNOSTIC_JULY_START,
                DIAGNOSTIC_JULY_END,
            )
            & by_date["variant"].isin((
                "baseline_expanding_equal_weight",
                variant,
            ))
        ]
        pivot = july_dates.pivot(
            index="prediction_date",
            columns="variant",
            values=net_excess_column,
        ).dropna()
        improvements = (
            pivot[variant]
            - pivot["baseline_expanding_equal_weight"]
            if not pivot.empty
            else pd.Series(dtype=float)
        )
        positive = improvements.loc[improvements.gt(0)]
        positive_share = (
            None
            if positive.empty or positive.sum() <= 0
            else float(positive.max() / positive.sum())
        )
        non_overlap = period_row(
            "diagnostic_july_non_overlapping_5d",
            variant,
        )
        rules = [
            self._rule(
                "diagnostic_july_top20_5d_net_excess_improvement",
                july_delta,
                ACCEPTANCE_THRESHOLDS[
                    "diagnostic_july_top20_5d_net_excess_min_improvement"
                ],
                "ge",
            ),
            self._rule(
                "diagnostic_july_non_overlapping_5d_improvement",
                non_overlap_delta,
                0.0,
                "gt",
                sufficient=(
                    non_overlap is not None
                    and int(non_overlap.get("date_count", 0))
                    >= ACCEPTANCE_THRESHOLDS[
                        "diagnostic_july_minimum_non_overlapping_5d_dates"
                    ]
                ),
            ),
            self._rule(
                "diagnostic_july_multi_date_improvement",
                int(improvements.gt(0).sum()),
                ACCEPTANCE_THRESHOLDS[
                    "diagnostic_july_minimum_positive_improvement_dates"
                ],
                "ge",
            ),
            self._rule(
                "diagnostic_july_single_date_concentration",
                positive_share,
                ACCEPTANCE_THRESHOLDS[
                    "diagnostic_july_maximum_single_date_improvement_share"
                ],
                "le",
            ),
            self._rule(
                "pre_july_history_safety",
                delta("pre_july_history", net_excess_column),
                -ACCEPTANCE_THRESHOLDS[
                    "pre_july_top20_5d_net_excess_max_decline"
                ],
                "ge",
            ),
            self._rule(
                "full_history_safety",
                delta("full_history", net_excess_column),
                -ACCEPTANCE_THRESHOLDS[
                    "full_history_top20_5d_net_excess_max_decline"
                ],
                "ge",
            ),
            self._rule(
                "q2_safety",
                delta("2026_Q2", net_excess_column),
                -ACCEPTANCE_THRESHOLDS[
                    "q2_top20_5d_net_excess_max_decline"
                ],
                "ge",
            ),
            self._rule(
                "weekly_net_return_safety",
                delta("weekly_full_week", "weekly_net_return"),
                -ACCEPTANCE_THRESHOLDS[
                    "weekly_net_return_max_decline"
                ],
                "ge",
            ),
            self._rule(
                "weekly_net_excess_safety",
                delta("weekly_full_week", "weekly_net_excess"),
                -ACCEPTANCE_THRESHOLDS[
                    "weekly_net_excess_max_decline"
                ],
                "ge",
            ),
            self._rule(
                "turnover_safety",
                delta(
                    "full_history",
                    "executable_top20_turnover",
                ),
                ACCEPTANCE_THRESHOLDS["turnover_max_increase"],
                "le",
            ),
            self._rule(
                "non_overlapping_drawdown_safety",
                delta(
                    "non_overlapping_5d",
                    "non_overlapping_drawdown",
                ),
                -ACCEPTANCE_THRESHOLDS[
                    "non_overlapping_max_drawdown_max_worsening"
                ],
                "ge",
            ),
            {
                "name": "outcome_contract_parity",
                "value": outcome_contract_parity,
                "threshold": "passed",
                "operator": "eq",
                "passed": outcome_contract_parity == "passed",
            },
        ]
        passed = [rule["passed"] for rule in rules]
        if any(value is None for value in passed):
            status = "inconclusive"
        elif all(bool(value) for value in passed):
            status = "eligible_for_dual_shadow_research"
        else:
            status = "rejected"
        return {
            "variant": variant,
            "status": status,
            "status_meaning": (
                "eligible_for_future_dual_shadow"
                if status == "eligible_for_dual_shadow_research"
                else status
            ),
            "rules": rules,
            "passed_rule_count": int(sum(value is True for value in passed)),
            "failed_rule_count": int(sum(value is False for value in passed)),
            "inconclusive_rule_count": int(
                sum(value is None for value in passed)
            ),
            "diagnostic_july_mature_date_count": int(len(improvements)),
            "diagnostic_july_positive_improvement_date_count": int(
                improvements.gt(0).sum()
            ),
            "diagnostic_july_largest_single_date_share": positive_share,
            "permissive_used": False,
        }

    @staticmethod
    def determine_direction(
        acceptance: dict[str, dict[str, Any]],
        by_date: pd.DataFrame,
    ) -> tuple[str, str]:
        statuses = {
            value["status"] for value in acceptance.values()
        }
        if "eligible_for_dual_shadow_research" in statuses:
            return (
                "supported",
                "future_dual_shadow_for_weighted_logistic",
            )
        if "inconclusive" in statuses:
            return "inconclusive", "no_new_model_yet"
        july = by_date.loc[
            by_date["horizon"].eq(5)
            & by_date["prediction_date"].between(
                DIAGNOSTIC_JULY_START,
                DIAGNOSTIC_JULY_END,
            )
        ]
        if july.empty:
            return "inconclusive", "no_new_model_yet"
        pivot = july.pivot(
            index="prediction_date",
            columns="variant",
            values="executable_top20_net_excess_vs_outside",
        )
        baseline = pivot.get("baseline_expanding_equal_weight")
        if baseline is None:
            return "inconclusive", "no_new_model_yet"
        deltas = [
            (pivot.get(variant) - baseline).mean()
            for variant in TRAINED_VARIANTS
            if pivot.get(variant) is not None
        ]
        if deltas and all(pd.notna(value) and value <= 0 for value in deltas):
            return "not_supported", "nonlinear_same_target_candidate"
        return "partially_supported", "no_new_model_yet"

    def finalize_evaluation_status(
        self,
        acceptance: dict[str, dict[str, Any]],
        by_date: pd.DataFrame,
    ) -> tuple[
        dict[str, dict[str, Any]],
        str,
        str,
        str,
    ]:
        if self.config.mode == "smoke":
            for result in acceptance.values():
                result["status"] = "inconclusive"
                result["status_meaning"] = "smoke_completed"
                result["smoke_only"] = True
            return (
                acceptance,
                "inconclusive",
                "no_new_model_yet",
                "smoke_completed",
            )
        hypothesis_status, next_direction = self.determine_direction(
            acceptance,
            by_date,
        )
        return acceptance, hypothesis_status, next_direction, "completed"

    def training_memory_spec(
        self,
        baseline: BaselineBundle,
    ) -> dict[str, Any]:
        date_contract = baseline.contract.get(
            "training_memory_date_contract", {}
        )
        return {
            "counterfactual_version": COUNTERFACTUAL_VERSION,
            "variants": [
                {
                    "name": "baseline_expanding_equal_weight",
                    "training_memory": "all maturity-purged history",
                    "sample_weight": "equal",
                    "prediction_source": "existing unified OOF",
                },
                {
                    "name": "rolling_126_equal_weight",
                    "training_memory": "latest 126 mature trading dates",
                    "sample_weight": "equal",
                },
                {
                    "name": "expanding_exponential_half_life_63",
                    "training_memory": "all maturity-purged history",
                    "sample_weight": (
                        "0.5 ** (age_in_trading_days / 63), "
                        "normalized to row mean 1"
                    ),
                    "weighted_scaler": False,
                },
            ],
            "variant_count": 3,
            "additional_variants_allowed": False,
            "target": TARGET,
            "feature_columns": baseline.feature_columns,
            "feature_columns_hash": feature_columns_sha256(
                baseline.feature_columns
            ),
            "model_type": "logistic",
            "model_parameters": baseline.model_parameters,
            "prediction_timing": "after_close",
            "walk_forward": baseline.metadata.get("walk_forward_method"),
            "purge_method": PURGE_METHOD,
            "purge_version": PURGE_VERSION,
            "rolling_window_trading_days": ROLLING_TRADING_DAYS,
            "exponential_half_life_trading_days": EXPONENTIAL_HALF_LIFE,
            "pre_july_history_end": PRE_JULY_HISTORY_END,
            "diagnostic_july_start": DIAGNOSTIC_JULY_START,
            "diagnostic_july_end": DIAGNOSTIC_JULY_END,
            "challenger_design_data_end": CHALLENGER_DESIGN_DATA_END,
            "baseline_date_contract_version": date_contract.get(
                "baseline_date_contract_version",
                BASELINE_DATE_CONTRACT_VERSION,
            ),
            "baseline_dataset_max_date": date_contract.get(
                "baseline_dataset_max_date"
            ),
            "baseline_metadata_dataset_max_date": date_contract.get(
                "baseline_metadata_dataset_max_date"
            ),
            "baseline_oof_max_prediction_date": date_contract.get(
                "baseline_oof_max_prediction_date"
            ),
            "baseline_date_contract": date_contract,
            "configuration_selected_from_test_performance": False,
        }

    @staticmethod
    def acceptance_spec() -> dict[str, Any]:
        return {
            "allowed_statuses": [
                "rejected",
                "inconclusive",
                "eligible_for_dual_shadow_research",
            ],
            "eligible_status_meaning": (
                "eligible_for_future_dual_shadow"
            ),
            "thresholds": dict(ACCEPTANCE_THRESHOLDS),
            "decision_tradability_tier": "validated_rule",
            "decision_portfolio_policy": "no_replacement_cash",
            "permissive_allowed": False,
            "champion_replacement_allowed": False,
            "model_registry_write_allowed": False,
        }

    @staticmethod
    def period_scopes(
        dates: pd.DatetimeIndex,
    ) -> dict[str, pd.DatetimeIndex]:
        ordered = pd.DatetimeIndex(dates).drop_duplicates().sort_values()
        return {
            "full_history": ordered,
            "pre_july_history": ordered[
                ordered <= pd.Timestamp(PRE_JULY_HISTORY_END)
            ],
            "2025_Q4": ordered[
                (ordered >= "2025-10-01")
                & (ordered <= "2025-12-31")
            ],
            "2026_Q1": ordered[
                (ordered >= "2026-01-01")
                & (ordered <= "2026-03-31")
            ],
            "2026_Q2": ordered[
                (ordered >= "2026-04-01")
                & (ordered <= "2026-06-30")
            ],
            "diagnostic_july": ordered[
                (ordered >= DIAGNOSTIC_JULY_START)
                & (ordered <= DIAGNOSTIC_JULY_END)
            ],
            "last_20_trading_days": ordered[-20:],
            "last_40_trading_days": ordered[-40:],
            "last_60_trading_days": ordered[-60:],
        }

    def _baseline_scope(self, oof: pd.DataFrame) -> pd.DataFrame:
        result = oof.copy()
        dates = pd.to_datetime(
            result["prediction_date"], errors="raise"
        ).dt.normalize()
        if self.config.start_date:
            result = result.loc[
                dates.ge(pd.Timestamp(self.config.start_date).normalize())
            ].copy()
            dates = pd.to_datetime(
                result["prediction_date"], errors="raise"
            ).dt.normalize()
        if self.config.end_date:
            result = result.loc[
                dates.le(pd.Timestamp(self.config.end_date).normalize())
            ].copy()
        if self.config.mode == "smoke":
            selected_dates = sorted(
                result["prediction_date"].astype(str).unique()
            )[-self.config.smoke_date_count:]
            result = result.loc[
                result["prediction_date"].astype(str).isin(selected_dates)
            ].copy()
        if result.empty:
            raise ValueError("no Baseline OOF rows in requested scope")
        return result

    @staticmethod
    def _scope_outcomes(
        outcomes: pd.DataFrame,
        baseline_scope: pd.DataFrame,
    ) -> pd.DataFrame:
        keys = baseline_scope[
            ["prediction_date", "symbol", "prediction_timing"]
        ].copy()
        for column in keys:
            keys[column] = keys[column].astype(str)
        source = outcomes.copy()
        for column in keys:
            source[column] = source[column].astype(str)
        return source.merge(
            keys.drop_duplicates(),
            on=["prediction_date", "symbol", "prediction_timing"],
            how="inner",
            validate="many_to_one",
        )

    @staticmethod
    def validate_three_way_alignment(
        baseline: pd.DataFrame,
        rolling: pd.DataFrame,
        exponential: pd.DataFrame,
    ) -> dict[str, Any]:
        frames = {
            "baseline": baseline,
            "rolling_126": rolling,
            "exp_half_life_63": exponential,
        }
        keys = {
            name: TrainingMemoryCounterfactual._key_lines(frame)
            for name, frame in frames.items()
        }
        baseline_set = set(keys["baseline"])
        report: dict[str, Any] = {}
        for name, frame in frames.items():
            report[f"{name}_row_count"] = int(len(frame))
            report[f"{name}_duplicate_key_count"] = int(
                frame.duplicated(list(KEY_COLUMNS)).sum()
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
            len({report[f"{name}_row_count"] for name in frames}) == 1
            and len({report[f"{name}_key_hash"] for name in frames}) == 1
            and all(
                report[f"{name}_duplicate_key_count"] == 0
                and report[f"{name}_missing_key_count"] == 0
                and report[f"{name}_extra_key_count"] == 0
                for name in frames
            )
        )
        if not report["strictly_aligned"]:
            raise ValueError(f"three-way OOF alignment failed: {report}")
        return report

    @staticmethod
    def coefficient_comparison(
        baseline: np.ndarray,
        variant: np.ndarray,
    ) -> dict[str, Any]:
        if baseline.shape != variant.shape:
            raise ValueError("coefficient vectors do not have equal shape")
        denominator = np.linalg.norm(baseline) * np.linalg.norm(variant)
        cosine = (
            None
            if denominator == 0
            else float(np.dot(baseline, variant) / denominator)
        )
        rank = TrainingMemoryCounterfactual._correlation(
            pd.Series(np.abs(baseline)),
            pd.Series(np.abs(variant)),
            method="spearman",
        )
        baseline_top20 = set(
            np.argsort(np.abs(baseline))[-20:].tolist()
        )
        variant_top20 = set(
            np.argsort(np.abs(variant))[-20:].tolist()
        )
        return {
            "coefficient_cosine_vs_baseline": cosine,
            "coefficient_rank_correlation_vs_baseline": (
                rank
            ),
            "coefficient_sign_change_count": int(
                np.sign(baseline).ne(np.sign(variant)).sum()
                if isinstance(np.sign(baseline), pd.Series)
                else np.sum(np.sign(baseline) != np.sign(variant))
            ),
            "top20_coefficient_overlap": int(
                len(baseline_top20 & variant_top20)
            ),
        }

    @staticmethod
    def ranking_comparison(
        baseline_rows: pd.DataFrame,
        variant_scores: np.ndarray,
    ) -> dict[str, Any]:
        work = baseline_rows[[
            "prediction_date",
            "symbol",
            "model_score",
            "rank",
        ]].copy()
        work["variant_score"] = np.asarray(
            variant_scores,
            dtype=float,
        )
        score_correlations: list[float] = []
        rank_correlations: list[float] = []
        overlaps: list[int] = []
        jaccards: list[float] = []
        for _, group in work.groupby("prediction_date", sort=True):
            ordered = group.sort_values(
                ["variant_score", "symbol"],
                ascending=[False, True],
                kind="stable",
            )
            variant_rank = pd.Series(
                np.arange(1, len(ordered) + 1),
                index=ordered.index,
                dtype=int,
            ).reindex(group.index)
            score_value = TrainingMemoryCounterfactual._correlation(
                group["model_score"],
                group["variant_score"],
                method="pearson",
            )
            rank_value = TrainingMemoryCounterfactual._correlation(
                group["rank"],
                variant_rank,
                method="spearman",
            )
            if score_value is not None:
                score_correlations.append(score_value)
            if rank_value is not None:
                rank_correlations.append(rank_value)
            baseline_top20 = set(
                group.loc[
                    pd.to_numeric(
                        group["rank"], errors="coerce"
                    ).le(20),
                    "symbol",
                ].astype(str)
            )
            variant_top20 = set(
                group.loc[variant_rank.le(20), "symbol"].astype(str)
            )
            overlap = len(baseline_top20 & variant_top20)
            union = len(baseline_top20 | variant_top20)
            overlaps.append(overlap)
            if union:
                jaccards.append(overlap / union)
        return {
            "score_correlation_vs_baseline": (
                float(np.mean(score_correlations))
                if score_correlations
                else None
            ),
            "rank_spearman_vs_baseline": (
                float(np.mean(rank_correlations))
                if rank_correlations
                else None
            ),
            "top20_overlap_vs_baseline": (
                float(np.mean(overlaps)) if overlaps else None
            ),
            "top20_jaccard_vs_baseline": (
                float(np.mean(jaccards)) if jaccards else None
            ),
        }

    @staticmethod
    def _coefficients(pipeline: Any) -> np.ndarray:
        values = np.asarray(
            pipeline.named_steps["model"].coef_,
            dtype=float,
        )
        return values.reshape(-1)

    @staticmethod
    def _prediction_feature_rows(
        baseline_scope: pd.DataFrame,
        work: pd.DataFrame,
        features: Sequence[str],
    ) -> pd.DataFrame:
        requests = baseline_scope[[
            "feature_cutoff_date",
            "symbol",
        ]].copy()
        requests["_row_index"] = requests.index
        requests["_feature_date"] = pd.to_datetime(
            requests["feature_cutoff_date"], errors="raise"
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
            raise ValueError("prediction feature rows do not match Baseline")
        if merged[list(features)].isna().all(axis=1).any():
            raise ValueError("prediction rows are missing all Baseline features")
        return merged.reindex(baseline_scope.index)

    @staticmethod
    def _assign_ranks(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        result["rank"] = 0
        result["percentile_rank"] = 0.0
        for _, group in result.groupby(
            ["prediction_date", "prediction_timing"],
            sort=False,
        ):
            ordered = group.sort_values(
                ["model_score", "symbol"],
                ascending=[False, True],
                kind="stable",
            )
            ranks = pd.Series(
                np.arange(1, len(ordered) + 1),
                index=ordered.index,
                dtype=int,
            )
            result.loc[ordered.index, "rank"] = ranks
            result.loc[ordered.index, "percentile_rank"] = np.where(
                len(ordered) > 1,
                1.0 - (ranks - 1) / (len(ordered) - 1),
                1.0,
            )
        result["rank"] = result["rank"].astype(int)
        for top_k in REQUIRED_TOP_K:
            result[f"top{top_k}_flag"] = (
                result["rank"].le(top_k).astype(int)
            )
        result["outside_top50_flag"] = (
            result["rank"].gt(50).astype(int)
        )
        return result

    @staticmethod
    def _purged_row_count(
        work: pd.DataFrame,
        target_values: pd.Series,
        cutoff: pd.Timestamp,
        mature_mask: pd.Series,
    ) -> int:
        candidates = (
            pd.to_datetime(
                work["_as_of_date"], errors="coerce"
            ).le(cutoff)
            & target_values.notna()
        )
        return int(candidates.sum() - mature_mask.sum())

    @staticmethod
    def _validate_model_parameters(
        pipeline: Any,
        expected: dict[str, Any],
    ) -> None:
        actual = pipeline_model_parameters(pipeline)
        if TrainingMemoryCounterfactual._canonical(actual) != (
            TrainingMemoryCounterfactual._canonical(expected)
        ):
            raise ValueError("Logistic parameters differ from Baseline")

    @staticmethod
    def _rule(
        name: str,
        value: Any,
        threshold: Any,
        operator: str,
        *,
        sufficient: bool = True,
    ) -> dict[str, Any]:
        number = TrainingMemoryCounterfactual._number(value)
        if not sufficient or number is None:
            passed = None
        elif operator == "ge":
            passed = number >= float(threshold)
        elif operator == "gt":
            passed = number > float(threshold)
        elif operator == "le":
            passed = number <= float(threshold)
        else:
            raise ValueError(f"unsupported operator: {operator}")
        return {
            "name": name,
            "value": number,
            "threshold": threshold,
            "operator": operator,
            "passed": passed,
        }

    def _unified_evaluator(
        self,
        metadata: dict[str, Any],
    ) -> UnifiedModelEvaluator:
        oof_config = metadata.get("oof_config") or {}
        cost = metadata.get("transaction_cost_config") or {}
        return UnifiedModelEvaluator(UnifiedEvaluationConfig(
            target=TARGET,
            mode="full",
            prediction_timing="after_close",
            top_k=tuple(int(value) for value in metadata["top_k"]),
            minimum_symbols=int(metadata["minimum_symbols_per_date"]),
            random_seed=int(metadata.get("random_seed", 42)),
            initial_train_end=str(oof_config["initial_train_end"]),
            min_train_samples=int(oof_config["min_train_samples"]),
            transaction_cost_bps=float(cost["transaction_cost_bps"]),
            slippage_bps=float(cost["slippage_bps"]),
        ))

    def _freeze_specs(
        self,
        paths: dict[str, Path],
        training_spec: dict[str, Any],
        acceptance_spec: dict[str, Any],
        config_hash: str,
    ) -> None:
        payloads = {
            "training_spec": training_spec,
            "acceptance_spec": acceptance_spec,
            "config_hash": {
                "counterfactual_config_hash": config_hash,
                "counterfactual_version": COUNTERFACTUAL_VERSION,
                "baseline_date_contract_version": training_spec.get(
                    "baseline_date_contract_version"
                ),
                "baseline_dataset_max_date": training_spec.get(
                    "baseline_dataset_max_date"
                ),
                "baseline_metadata_dataset_max_date": training_spec.get(
                    "baseline_metadata_dataset_max_date"
                ),
                "baseline_oof_max_prediction_date": training_spec.get(
                    "baseline_oof_max_prediction_date"
                ),
                "challenger_design_data_end": training_spec.get(
                    "challenger_design_data_end"
                ),
                "diagnostic_july_start": training_spec.get(
                    "diagnostic_july_start"
                ),
                "diagnostic_july_end": training_spec.get(
                    "diagnostic_july_end"
                ),
            },
        }
        for key, payload in payloads.items():
            path = paths[key]
            if path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
                if self._canonical(existing) != self._canonical(payload):
                    raise ValueError(
                        f"frozen v1 configuration conflicts with {path}"
                    )
            else:
                atomic_write_json(path, payload)

    def _validate_output_path(self, path: Path) -> None:
        resolved = path.resolve()
        challenger_root = Path("data/ml/challengers").resolve()
        formal_root = (
            challenger_root / "training_memory_v1"
        ).resolve()
        if self.config.mode == "full" and resolved != formal_root:
            raise ValueError(
                "full mode must write exactly to "
                "data/ml/challengers/training_memory_v1"
            )
        if (
            self.config.mode == "smoke"
            and resolved != challenger_root
            and challenger_root not in resolved.parents
        ):
            raise ValueError(
                "smoke output must remain under data/ml/challengers"
            )
        protected = [
            Path("data/ml/evaluation").resolve(),
            Path("data/ml/shadow_mode").resolve(),
        ]
        if any(
            resolved == root or root in resolved.parents
            for root in protected
        ):
            raise ValueError(f"counterfactual output path is protected: {path}")

    @staticmethod
    def _existing_hashes(paths: Sequence[Path]) -> dict[str, str]:
        return {
            str(path): file_sha256(path)
            for path in paths
            if path.exists()
        }

    @classmethod
    def _verify_hashes(
        cls,
        expected: dict[str, str],
        paths: Sequence[Path],
    ) -> None:
        actual = cls._existing_hashes(paths)
        if actual != expected:
            raise RuntimeError(
                f"protected source files changed during run: {actual}"
            )

    @staticmethod
    def _key_lines(frame: pd.DataFrame) -> list[str]:
        return (
            frame.loc[:, list(KEY_COLUMNS)]
            .astype(str)
            .agg("|".join, axis=1)
            .tolist()
        )

    @staticmethod
    def _hash_lines(values: Sequence[str]) -> str:
        return hashlib.sha256(
            "\n".join(values).encode("utf-8")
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
    def _correlation(
        left: pd.Series,
        right: pd.Series,
        *,
        method: str,
    ) -> float | None:
        first = pd.to_numeric(left, errors="coerce")
        second = pd.to_numeric(right, errors="coerce")
        mask = first.notna() & second.notna()
        if mask.sum() < 2:
            return None
        first = first.loc[mask]
        second = second.loc[mask]
        if method == "spearman":
            first = first.rank(method="average")
            second = second.rank(method="average")
        elif method != "pearson":
            raise ValueError(f"unsupported correlation method: {method}")
        value = first.corr(second)
        return None if pd.isna(value) else float(value)

    @staticmethod
    def _mean(values: pd.Series) -> float | None:
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.mean())

    @staticmethod
    def _number(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if np.isfinite(number) else None

    @staticmethod
    def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return json.loads(frame.to_json(orient="records", date_format="iso"))
