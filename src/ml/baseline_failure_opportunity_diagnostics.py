from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.ml.executable_outcome_reconciliation import (
    build_evaluator_from_metadata,
    validate_frozen_contract_manifest,
)
from src.ml.shadow_manifest import atomic_write_csv, atomic_write_json, file_sha256


DIAGNOSTIC_VERSION = "baseline_failure_opportunity_diagnostics_v1_1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORMAL_OUTPUT = Path("data/ml/diagnostics/baseline_failure_opportunity_v1")
KEY_COLUMNS = ("prediction_date", "symbol", "prediction_timing")
DATASET_KEY_COLUMNS = ("as_of_date", "symbol")
HORIZONS = (1, 3, 5, 10)
TOP_K = 20
OUTSIDE_RANK = 50
PRE_JULY_END = "2026-06-30"
DIAGNOSTIC_JULY_START = "2026-07-01"
DIAGNOSTIC_JULY_END = "2026-07-24"

# These are all point-in-time fields in the existing research dataset. Future
# labels are deliberately excluded from context construction.
CONTEXT_SOURCE_COLUMNS = (
    "return_1d",
    "return_3d",
    "return_5d",
    "return_10d",
    "breadth_up_ratio_1d",
    "breadth_up_ratio_3d",
    "breadth_up_ratio_5d",
    "breadth_above_ma20_ratio",
    "breadth_positive_volume_ratio_5d",
    "market_hs300_return_1d",
    "market_hs300_return_5d",
    "market_hs300_volatility_20d",
    "market_hs300_max_drawdown_20d",
    "style_momentum_spread_5d",
    "style_volatility_spread_5d",
    "style_activity_spread_5d",
)
BUCKET_METRICS = (
    "context_universe_return_1d",
    "context_universe_return_3d",
    "context_universe_return_5d",
    "context_universe_return_10d",
    "context_breadth_up_ratio_5d",
    "context_breadth_above_ma20_ratio",
    "context_market_volatility_20d",
    "context_market_drawdown_20d",
    "context_style_dispersion",
    "score_dispersion",
    "top20_top50_score_gap",
    "top20_rank_stability",
    "top20_turnover",
    "validated_rule_execution_rate",
    "top20_cash_weight",
)
SIMILARITY_METRICS = (
    "context_universe_return_5d",
    "context_breadth_up_ratio_5d",
    "context_market_volatility_20d",
    "context_market_drawdown_20d",
    "context_style_dispersion",
    "score_dispersion",
    "top20_top50_score_gap",
)
CONCLUSION_STATUSES = (
    "market_and_ranking_failure_supported",
    "market_bad_but_ranking_still_useful",
    "ranking_failure_independent_of_market",
    "insufficient_opportunity_supported",
    "mixed_or_inconclusive",
)


@dataclass(frozen=True)
class BaselineFailureOpportunityConfig:
    primary_horizon: int = 5
    top_k: int = TOP_K
    pre_july_end: str = PRE_JULY_END
    diagnostic_july_start: str = DIAGNOSTIC_JULY_START
    diagnostic_july_end: str = DIAGNOSTIC_JULY_END
    historical_quantiles: tuple[float, float] = (1.0 / 3.0, 2.0 / 3.0)
    similarity_minimum_matching_metrics: int = 5
    supporting_date_rate: float = 0.5
    insufficient_opportunity_rate: float = 0.6

    def validate(self) -> None:
        if self.primary_horizon != 5:
            raise ValueError("v1 diagnostics are frozen to the 5D horizon")
        if self.top_k != TOP_K:
            raise ValueError("v1 diagnostics are frozen to Top20")
        if not 0 < self.historical_quantiles[0] < self.historical_quantiles[1] < 1:
            raise ValueError("historical quantiles must be ordered inside (0, 1)")
        if not 1 <= self.similarity_minimum_matching_metrics <= len(SIMILARITY_METRICS):
            raise ValueError("invalid historical similarity threshold")
        if not 0 < self.supporting_date_rate <= 1:
            raise ValueError("supporting date rate must be inside (0, 1]")
        if not 0 < self.insufficient_opportunity_rate <= 1:
            raise ValueError("insufficient opportunity rate must be inside (0, 1]")


class BaselineFailureOpportunityDiagnostics:
    OUTPUT_NAMES = {
        "spec": "diagnostic_spec.json",
        "daily": "daily_failure_classification.csv",
        "quadrants": "market_ranking_quadrants.csv",
        "opportunity": "opportunity_sufficiency.csv",
        "buckets": "context_bucket_performance.csv",
        "similarity": "historical_similarity.csv",
        "shift": "distribution_shift.csv",
        "non_overlapping": "non_overlapping_review.csv",
        "summary": "diagnostic_summary.json",
        "metadata": "diagnostic_metadata.json",
    }

    def __init__(
        self,
        config: BaselineFailureOpportunityConfig | None = None,
    ) -> None:
        self.config = config or BaselineFailureOpportunityConfig()
        self.config.validate()

    def run(
        self,
        *,
        dataset_path: str | Path,
        baseline_oof_path: str | Path,
        baseline_metadata_path: str | Path,
        baseline_summary_path: str | Path,
        executable_dir: str | Path,
        output_dir: str | Path,
    ) -> dict[str, Any]:
        output = Path(output_dir)
        expected_output = (PROJECT_ROOT / FORMAL_OUTPUT).resolve()
        if output.resolve() != expected_output:
            raise ValueError(
                "diagnostics must write exactly to "
                "data/ml/diagnostics/baseline_failure_opportunity_v1"
            )
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(
                "baseline failure opportunity diagnostic v1 already exists; "
                "do not overwrite"
            )

        executable_paths = self.executable_paths(Path(executable_dir))
        input_paths = {
            "dataset": Path(dataset_path),
            "baseline_oof": Path(baseline_oof_path),
            "baseline_metadata": Path(baseline_metadata_path),
            "baseline_summary": Path(baseline_summary_path),
            **executable_paths,
        }
        hashes_before = self.existing_hashes(input_paths.values())
        contract = self.validate_input_contract(input_paths)

        dataset = self.read_csv(input_paths["dataset"])
        baseline = self.read_csv(input_paths["baseline_oof"])
        outcomes = self.read_csv(input_paths["outcomes"])
        executable_metadata = self.read_json(input_paths["metadata"])
        daily = self.build_daily_frame(
            dataset=dataset,
            baseline=baseline,
            outcomes=outcomes,
            executable_metadata=executable_metadata,
        )
        thresholds = self.historical_bucket_thresholds(daily)
        classified = self.classify_daily(daily, thresholds)
        non_overlapping = self.non_overlapping_review(classified)
        quadrants = self.market_ranking_quadrants(classified, non_overlapping)
        opportunity = self.opportunity_sufficiency(classified, non_overlapping)
        buckets = self.context_bucket_performance(
            classified,
            thresholds,
            non_overlapping,
        )
        similarity = self.historical_similarity(classified, thresholds)
        shift = self.distribution_shift(classified)
        decision = self.decision_matrix(classified, opportunity)
        spec = self.diagnostic_spec()

        self.verify_hashes(hashes_before, input_paths.values())
        paths = {key: output / name for key, name in self.OUTPUT_NAMES.items()}
        atomic_write_json(paths["spec"], spec)
        atomic_write_csv(paths["daily"], classified)
        atomic_write_csv(paths["quadrants"], quadrants)
        atomic_write_csv(paths["opportunity"], opportunity)
        atomic_write_csv(paths["buckets"], buckets)
        atomic_write_csv(paths["similarity"], similarity)
        atomic_write_csv(paths["shift"], shift)
        atomic_write_csv(paths["non_overlapping"], non_overlapping)

        summary = {
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "diagnostic_status": "completed_read_only",
            "conclusion": decision["conclusion"],
            "conclusion_evidence": decision,
            "primary_horizon": self.config.primary_horizon,
            "mature_5d_date_count": int(classified["mature_5d"].sum()),
            "diagnostic_july_mature_5d_date_count": int(
                self.diagnostic_july_rows(classified)["mature_5d"].sum()
            ),
            "non_overlapping_5d_date_count": int(len(non_overlapping)),
            "market_ranking_quadrants": self.records(quadrants),
            "opportunity_sufficiency": self.records(opportunity),
            "historical_similarity_summary": {
                "diagnostic_july_date_count": int(len(similarity)),
                "july_dates_with_historical_similar_state": int(
                    similarity.get(
                        "historical_similar_date_count",
                        pd.Series(dtype=int),
                    ).gt(0).sum()
                ),
            },
            "distribution_shift_summary": {
                "feature_count": int(len(shift)),
                "out_of_pre_july_range_feature_count": int(
                    shift.get(
                        "july_out_of_pre_july_range_date_count",
                        pd.Series(dtype=int),
                    ).gt(0).sum()
                ),
            },
            "failure_mechanism_signal_counts": {
                column: int(classified[column].fillna(False).astype(bool).sum())
                for column in (
                    "market_level_failure_signal",
                    "ranking_failure_signal",
                    "execution_limited_signal",
                    "insufficient_opportunity_signal",
                    "no_failure_detected_signal",
                    "unknown_structural_change_signal",
                )
            },
            "independent_validation_boundary": {
                "diagnostic_july_is_design_diagnostic_period": True,
                "july_cannot_validate_any_future_opportunity_gate": True,
                "future_independent_evidence_required": (
                    "at least one independent mature 5D cohort or monthly data"
                ),
                "recommendation_count_change_allowed": False,
                "cash_weight_change_allowed": False,
            },
            "baseline_modified": False,
            "training_performed": False,
            "new_feature_created": False,
            "parameter_search_performed": False,
            "challenger_created": False,
            "production_change_allowed": False,
        }
        atomic_write_json(paths["summary"], summary)
        hashes_after = self.existing_hashes(input_paths.values())
        if hashes_after != hashes_before:
            raise RuntimeError("a protected diagnostic input changed")
        metadata = {
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "input_contract": contract,
            "diagnostic_spec": spec,
            "derived_historical_bucket_thresholds": thresholds,
            "input_hashes_before": hashes_before,
            "input_hashes_after": hashes_after,
            "protected_inputs_unchanged": hashes_before == hashes_after,
            "output_files": {key: str(path) for key, path in paths.items()},
            "output_hashes": {
                key: file_sha256(path)
                for key, path in paths.items()
                if key != "metadata" and path.exists()
            },
            "network_access_used": False,
            "training_code_called": False,
            "model_registry_write_allowed": False,
            "shadow_write_allowed": False,
            "recommendation_write_allowed": False,
        }
        atomic_write_json(paths["metadata"], metadata)
        return {
            "summary": summary,
            "metadata": metadata,
            "daily_failure_classification": classified,
            "market_ranking_quadrants": quadrants,
            "opportunity_sufficiency": opportunity,
            "context_bucket_performance": buckets,
            "historical_similarity": similarity,
            "distribution_shift": shift,
            "non_overlapping_review": non_overlapping,
        }

    def validate_input_contract(self, paths: dict[str, Path]) -> dict[str, Any]:
        missing = [name for name, path in paths.items() if not path.is_file()]
        if missing:
            raise FileNotFoundError("diagnostic inputs are missing: " + ", ".join(missing))
        dataset = self.read_csv(paths["dataset"])
        baseline = self.read_csv(paths["baseline_oof"])
        outcomes = self.read_csv(paths["outcomes"])
        baseline_metadata = self.read_json(paths["baseline_metadata"])
        executable_metadata = self.read_json(paths["metadata"])
        self.validate_dataset_oof_alignment(dataset, baseline)
        outcome_contract = self.validate_outcome_alignment(baseline, outcomes)
        feature_columns = baseline_metadata.get("feature_columns") or []
        if len(feature_columns) != 72:
            raise ValueError("Baseline metadata must retain exactly 72 features")
        missing_features = sorted(set(feature_columns).difference(dataset.columns))
        if missing_features:
            raise ValueError("Dataset lacks Baseline features: " + ", ".join(missing_features))
        frozen = validate_frozen_contract_manifest(
            paths["manifest"],
            outcomes_path=paths["outcomes"],
            metadata_path=paths["metadata"],
            audit_path=paths["audit"],
            baseline_oof_path=paths["baseline_oof"],
            current_market_data_hash=executable_metadata.get("market_data_hash"),
        )
        if not frozen.get("frozen_outcomes_contract_valid"):
            raise ValueError(
                "Frozen Executable contract is invalid: "
                + ", ".join(frozen.get("validation_errors") or [])
            )
        replay = build_evaluator_from_metadata(
            executable_metadata,
            allow_legacy_best_effort=False,
        )
        if not replay.report.get("stored_contract_replayable"):
            raise ValueError("Frozen Executable metadata is not exactly replayable")
        checks = {
            "baseline_prediction_timing_after_close": (
                baseline["prediction_timing"].astype(str).eq("after_close").all()
            ),
            "baseline_feature_count_72": len(feature_columns) == 72,
            "frozen_outcomes_contract_valid": True,
            "frozen_authoritative_tier_validated_rule": (
                executable_metadata.get("authoritative_research_execution_tier")
                == "validated_rule"
            ),
            "frozen_primary_policy_no_replacement_cash": (
                executable_metadata.get("primary_portfolio_policy")
                == "no_replacement_cash"
            ),
            "outcome_key_alignment": outcome_contract["strictly_aligned"],
            "dataset_oof_alignment": True,
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise ValueError("Baseline failure diagnostic contract failed: " + ", ".join(failed))
        return {
            "checks": checks,
            "baseline_feature_count": len(feature_columns),
            "dataset_oof_key_contract": {
                "dataset_key": list(DATASET_KEY_COLUMNS),
                "oof_key": list(KEY_COLUMNS),
            },
            "outcome_contract": outcome_contract,
            "frozen_evaluation_version": executable_metadata.get("evaluation_version"),
            "tradability_tier": executable_metadata.get(
                "authoritative_research_execution_tier"
            ),
            "portfolio_policy": executable_metadata.get("primary_portfolio_policy"),
            "cost_model": (executable_metadata.get("cost_config") or {}).get(
                "cost_model_version"
            ),
        }

    @classmethod
    def validate_dataset_oof_alignment(
        cls,
        dataset: pd.DataFrame,
        baseline: pd.DataFrame,
    ) -> None:
        cls.require_columns(dataset, (*DATASET_KEY_COLUMNS, *CONTEXT_SOURCE_COLUMNS), "Dataset")
        cls.require_columns(
            baseline,
            (
                *KEY_COLUMNS,
                "model_score",
                "rank",
                "feature_anchor_date",
                "future_return_5d",
            ),
            "Baseline OOF",
        )
        dataset_keys = dataset.loc[:, list(DATASET_KEY_COLUMNS)].copy()
        dataset_keys["as_of_date"] = cls.normalized_dates(dataset_keys["as_of_date"])
        if dataset_keys["as_of_date"].isna().any():
            raise ValueError("Dataset contains invalid as_of_date values")
        if dataset_keys.duplicated(list(DATASET_KEY_COLUMNS)).any():
            raise ValueError("Dataset has duplicate as_of_date + symbol keys")
        oof = baseline.loc[:, [*KEY_COLUMNS, "feature_anchor_date"]].copy()
        oof["prediction_date"] = cls.normalized_dates(oof["prediction_date"])
        anchors = cls.normalized_dates(oof["feature_anchor_date"])
        if oof["prediction_date"].isna().any() or anchors.isna().any():
            raise ValueError("Baseline OOF contains invalid prediction or feature dates")
        if not oof["prediction_date"].eq(anchors).all():
            raise ValueError(
                "after_close Baseline rows must use prediction_date as feature anchor"
            )
        if oof.duplicated(list(KEY_COLUMNS)).any():
            raise ValueError("Baseline OOF has duplicate prediction keys")
        oof_dataset = oof.rename(columns={"prediction_date": "as_of_date"})
        merged = oof_dataset.merge(
            dataset_keys,
            on=list(DATASET_KEY_COLUMNS),
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        if not merged["_merge"].eq("both").all():
            raise ValueError("Baseline OOF rows are missing Dataset as_of_date + symbol keys")

    @classmethod
    def validate_outcome_alignment(
        cls,
        baseline: pd.DataFrame,
        outcomes: pd.DataFrame,
    ) -> dict[str, Any]:
        cls.require_columns(baseline, (*KEY_COLUMNS, "model_score", "rank"), "Baseline OOF")
        cls.require_columns(
            outcomes,
            (*KEY_COLUMNS, "horizon", "score", "rank", "outcome_status", "validated_rule_executable"),
            "Frozen Executable Outcomes",
        )
        baseline_keys = cls.key_lines(baseline)
        reports: dict[str, Any] = {}
        for horizon in HORIZONS:
            part = outcomes.loc[pd.to_numeric(outcomes["horizon"], errors="coerce").eq(horizon)].copy()
            duplicate_count = int(part.duplicated(list(KEY_COLUMNS)).sum())
            keys = cls.key_lines(part)
            merged = baseline.loc[:, [*KEY_COLUMNS, "model_score", "rank"]].merge(
                part.loc[:, [*KEY_COLUMNS, "score", "rank"]],
                on=list(KEY_COLUMNS),
                how="outer",
                suffixes=("_baseline", "_outcome"),
                indicator=True,
            )
            scores_match = np.isclose(
                pd.to_numeric(merged["model_score"], errors="coerce"),
                pd.to_numeric(merged["score"], errors="coerce"),
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
            )
            ranks_match = pd.to_numeric(merged["rank_baseline"], errors="coerce").eq(
                pd.to_numeric(merged["rank_outcome"], errors="coerce")
            )
            reports[str(horizon)] = {
                "row_count": int(len(part)),
                "duplicate_key_count": duplicate_count,
                "key_order_match": keys == baseline_keys,
                "key_set_match": set(keys) == set(baseline_keys),
                "score_match": bool(np.asarray(scores_match).all()),
                "rank_match": bool(ranks_match.fillna(False).all()),
                "missing_key_count": int(merged["_merge"].ne("both").sum()),
            }
        strictly_aligned = all(
            report["row_count"] == len(baseline)
            and report["duplicate_key_count"] == 0
            and report["key_set_match"]
            and report["score_match"]
            and report["rank_match"]
            and report["missing_key_count"] == 0
            for report in reports.values()
        )
        if not strictly_aligned:
            raise ValueError("Frozen Outcomes do not strictly align to Baseline OOF")
        warnings = [
            f"horizon_{horizon}: physical_row_order_differs_but_keyed_alignment_passed"
            for horizon, report in reports.items()
            if not report["key_order_match"]
        ]
        return {
            "strictly_aligned": True,
            "alignment_semantics": (
                "strict keyed alignment; physical CSV row order is informational only"
            ),
            "warnings": warnings,
            "by_horizon": reports,
        }

    def build_daily_frame(
        self,
        *,
        dataset: pd.DataFrame,
        baseline: pd.DataFrame,
        outcomes: pd.DataFrame,
        executable_metadata: dict[str, Any],
    ) -> pd.DataFrame:
        self.validate_dataset_oof_alignment(dataset, baseline)
        self.validate_outcome_alignment(baseline, outcomes)
        oof = baseline.copy()
        oof["prediction_date"] = self.normalized_dates(oof["prediction_date"])
        oof["symbol"] = oof["symbol"].astype(str)
        source = dataset.loc[:, [*DATASET_KEY_COLUMNS, *CONTEXT_SOURCE_COLUMNS]].copy()
        source["as_of_date"] = self.normalized_dates(source["as_of_date"])
        source["symbol"] = source["symbol"].astype(str)
        joined = oof.merge(
            source.rename(columns={"as_of_date": "prediction_date"}),
            on=["prediction_date", "symbol"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        if not joined["_merge"].eq("both").all():
            raise ValueError("Baseline OOF could not join all Dataset context rows")
        joined = joined.drop(columns="_merge")
        model_daily = self.model_daily_metrics(joined)
        context_daily = self.context_daily_metrics(joined)
        replay = build_evaluator_from_metadata(
            executable_metadata,
            allow_legacy_best_effort=False,
        )
        executable_daily = replay.evaluator.evaluate_by_date(outcomes.copy())
        executable_daily = self.primary_executable_daily(executable_daily)
        hit_rate = self.top20_hit_rate(outcomes)
        daily = model_daily.merge(context_daily, on="prediction_date", how="inner")
        daily = daily.merge(executable_daily, on="prediction_date", how="left")
        daily = daily.merge(hit_rate, on="prediction_date", how="left")
        daily = daily.sort_values("prediction_date", kind="stable").reset_index(drop=True)
        daily["mature_5d"] = daily["top20_net_return"].notna()
        return daily

    def build_prediction_time_daily_context(
        self,
        *,
        dataset: pd.DataFrame,
        baseline: pd.DataFrame,
    ) -> pd.DataFrame:
        """Expose the existing daily context contract without realized labels."""

        self.validate_dataset_oof_alignment(dataset, baseline)
        oof = baseline.loc[:, [*KEY_COLUMNS, "model_score", "rank"]].copy()
        oof["prediction_date"] = self.normalized_dates(oof["prediction_date"])
        oof["symbol"] = oof["symbol"].astype(str)
        source = dataset.loc[
            :, [*DATASET_KEY_COLUMNS, *CONTEXT_SOURCE_COLUMNS]
        ].copy()
        source["as_of_date"] = self.normalized_dates(source["as_of_date"])
        source["symbol"] = source["symbol"].astype(str)
        joined = oof.merge(
            source.rename(columns={"as_of_date": "prediction_date"}),
            on=["prediction_date", "symbol"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        if not joined["_merge"].eq("both").all():
            raise ValueError("Baseline OOF could not join all Dataset context rows")
        joined = joined.drop(columns="_merge")
        context = self.context_daily_metrics(joined)
        model = self.model_daily_metrics(joined, include_realized=False).loc[
            :,
            [
                "prediction_date",
                "score_dispersion",
                "top20_top50_score_gap",
                "top20_rank_stability",
            ],
        ]
        return (
            context.merge(
                model,
                on="prediction_date",
                how="inner",
                validate="one_to_one",
            )
            .sort_values("prediction_date", kind="stable")
            .reset_index(drop=True)
        )

    def model_daily_metrics(
        self,
        joined: pd.DataFrame,
        *,
        include_realized: bool = True,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        previous_top20: set[str] | None = None
        for prediction_date, group in joined.groupby("prediction_date", sort=True):
            ordered = group.sort_values(["rank", "symbol"], kind="stable")
            top20 = ordered.loc[ordered["rank"].le(self.config.top_k)]
            upper_top50 = ordered.loc[
                ordered["rank"].gt(self.config.top_k)
                & ordered["rank"].le(OUTSIDE_RANK)
            ]
            bottom20 = ordered.tail(self.config.top_k)
            top20_symbols = set(top20["symbol"].astype(str))
            stability = (
                None
                if previous_top20 is None
                else self.jaccard(previous_top20, top20_symbols)
            )
            previous_top20 = top20_symbols
            scores = pd.to_numeric(ordered["model_score"], errors="coerce")
            label = (
                pd.to_numeric(ordered.get("future_return_5d"), errors="coerce")
                if include_realized
                else pd.Series(np.nan, index=ordered.index, dtype=float)
            )
            valid_labels = label.dropna()
            complete_fixed_universe_labels = len(valid_labels) == len(ordered)
            rows.append({
                "prediction_date": str(prediction_date),
                "symbol_count": int(len(ordered)),
                "realized_universe_symbol_count_5d": int(len(valid_labels)),
                "realized_universe_return_5d": (
                    self.optional_number(valid_labels.mean())
                    if complete_fixed_universe_labels
                    else None
                ),
                "realized_universe_up_ratio_5d": (
                    float(valid_labels.gt(0).mean())
                    if complete_fixed_universe_labels
                    else None
                ),
                "score_dispersion": self.optional_number(scores.std(ddof=0)),
                "top20_mean_score": self.mean_numeric(top20["model_score"]),
                "top20_top50_score_gap": self.subtract_optional(
                    self.mean_numeric(top20["model_score"]),
                    self.mean_numeric(upper_top50["model_score"]),
                ),
                "top20_rank_stability": stability,
                "daily_rank_spearman_5d": self.correlation(scores, label),
                "close_top20_bottom20_spread_5d": self.subtract_optional(
                    self.mean_numeric(top20.get("future_return_5d")),
                    self.mean_numeric(bottom20.get("future_return_5d")),
                ),
            })
        return pd.DataFrame(rows)

    def context_daily_metrics(self, joined: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for prediction_date, group in joined.groupby("prediction_date", sort=True):
            values = {
                column: self.median_numeric(group[column])
                for column in CONTEXT_SOURCE_COLUMNS
            }
            style_values = [
                values["style_momentum_spread_5d"],
                values["style_volatility_spread_5d"],
                values["style_activity_spread_5d"],
            ]
            valid_style = [abs(value) for value in style_values if value is not None]
            rows.append({
                "prediction_date": str(prediction_date),
                "context_universe_return_1d": values["return_1d"],
                "context_universe_return_3d": values["return_3d"],
                "context_universe_return_5d": values["return_5d"],
                "context_universe_return_10d": values["return_10d"],
                "context_breadth_up_ratio_1d": values["breadth_up_ratio_1d"],
                "context_breadth_up_ratio_3d": values["breadth_up_ratio_3d"],
                "context_breadth_up_ratio_5d": values["breadth_up_ratio_5d"],
                "context_breadth_above_ma20_ratio": values["breadth_above_ma20_ratio"],
                "context_breadth_positive_volume_ratio_5d": values[
                    "breadth_positive_volume_ratio_5d"
                ],
                "context_market_hs300_return_1d": values["market_hs300_return_1d"],
                "context_market_hs300_return_5d": values["market_hs300_return_5d"],
                "context_market_volatility_20d": values["market_hs300_volatility_20d"],
                "context_market_drawdown_20d": values["market_hs300_max_drawdown_20d"],
                "context_style_dispersion": (
                    float(np.mean(valid_style)) if valid_style else None
                ),
            })
        return pd.DataFrame(rows)

    def primary_executable_daily(self, daily: pd.DataFrame) -> pd.DataFrame:
        required = {
            "prediction_date",
            "horizon",
            "validated_rule_execution_rate",
            "validated_rule_top_bottom_spread",
        }
        prefix = "validated_rule_no_replacement_cash_top20"
        required.update({
            f"{prefix}_{name}"
            for name in (
                "gross_return",
                "net_return",
                "gross_excess_vs_outside",
                "net_excess_vs_outside",
                "total_turnover",
                "total_transaction_cost",
                "cash_weight",
            )
        })
        self.require_columns(daily, required, "Frozen Executable daily replay")
        part = daily.loc[pd.to_numeric(daily["horizon"], errors="coerce").eq(self.config.primary_horizon)].copy()
        rename = {
            f"{prefix}_gross_return": "top20_gross_return",
            f"{prefix}_net_return": "top20_net_return",
            f"{prefix}_gross_excess_vs_outside": "top20_gross_excess_vs_outside",
            f"{prefix}_net_excess_vs_outside": "top20_net_excess_vs_outside",
            f"{prefix}_total_turnover": "top20_turnover",
            f"{prefix}_total_transaction_cost": "top20_transaction_cost",
            f"{prefix}_cash_weight": "top20_cash_weight",
            "validated_rule_execution_rate": "validated_rule_execution_rate",
            "validated_rule_top_bottom_spread": "executable_top10_bottom10_net_spread",
        }
        result = part.loc[:, ["prediction_date", *rename]].rename(columns=rename)
        if result.duplicated("prediction_date").any():
            raise ValueError("Frozen Executable daily replay has duplicate 5D dates")
        return result

    def top20_hit_rate(self, outcomes: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        part = outcomes.loc[
            pd.to_numeric(outcomes["horizon"], errors="coerce").eq(
                self.config.primary_horizon
            )
        ].copy()
        for prediction_date, group in part.groupby("prediction_date", sort=True):
            top = group.loc[pd.to_numeric(group["rank"], errors="coerce").le(TOP_K)]
            mature = bool(top["outcome_status"].ne("pending").any())
            valid = (
                top["outcome_status"].eq("completed")
                & self.bool_series(top["validated_rule_executable"])
                & pd.to_numeric(top["gross_return"], errors="coerce").notna()
            )
            rows.append({
                "prediction_date": str(prediction_date),
                "top20_completed_validated_count": int(valid.sum()),
                "top20_validated_hit_rate": (
                    float(
                        pd.to_numeric(top.loc[valid, "gross_return"], errors="coerce")
                        .gt(0)
                        .sum()
                        / TOP_K
                    )
                    if mature
                    else None
                ),
            })
        return pd.DataFrame(rows)

    def classify_daily(
        self,
        daily: pd.DataFrame,
        thresholds: dict[str, dict[str, float | None]],
    ) -> pd.DataFrame:
        required = {
            "prediction_date",
            "context_universe_return_5d",
            "context_breadth_up_ratio_5d",
            "realized_universe_return_5d",
            "realized_universe_up_ratio_5d",
            "top20_net_excess_vs_outside",
            "daily_rank_spearman_5d",
            "top20_net_return",
            "mature_5d",
        }
        self.require_columns(daily, required, "daily Baseline diagnostic frame")
        result = daily.copy()
        realized_return = pd.to_numeric(
            result["realized_universe_return_5d"], errors="coerce"
        )
        realized_up_ratio = pd.to_numeric(
            result["realized_universe_up_ratio_5d"], errors="coerce"
        )
        result["market_good_realized_universe_return_5d"] = realized_return.gt(0).where(
            realized_return.notna(), pd.NA
        ).astype("boolean")
        result["market_good_realized_universe_up_ratio_50"] = (
            realized_up_ratio.gt(0.5).where(
                realized_up_ratio.notna(), pd.NA
            ).astype("boolean")
        )
        result["ranking_good_net_excess"] = (
            result["top20_net_excess_vs_outside"].gt(0).astype("boolean")
        )
        result["ranking_good_spearman"] = (
            result["daily_rank_spearman_5d"].gt(0).astype("boolean")
        )
        result.loc[~result["mature_5d"], [
            "market_good_realized_universe_return_5d",
            "market_good_realized_universe_up_ratio_50",
            "ranking_good_net_excess",
            "ranking_good_spearman",
        ]] = pd.NA
        result["primary_market_state"] = np.where(
            result["market_good_realized_universe_return_5d"].fillna(False),
            "market_good",
            "market_bad",
        )
        result["primary_ranking_state"] = np.where(
            result["ranking_good_net_excess"].fillna(False),
            "ranking_good",
            "ranking_bad",
        )
        result.loc[~result["mature_5d"], [
            "primary_market_state",
            "primary_ranking_state",
        ]] = "pending_no_5d_outcome"
        result["primary_failure_classification"] = self.quadrant_labels(
            result["market_good_realized_universe_return_5d"],
            result["ranking_good_net_excess"],
            result["mature_5d"],
        )
        result["breadth_spearman_quadrant"] = self.quadrant_labels(
            result["market_good_realized_universe_up_ratio_50"],
            result["ranking_good_spearman"],
            result["mature_5d"],
        )
        result["opportunity_classification"] = self.opportunity_labels(result)
        mature = result["mature_5d"].fillna(False).astype(bool)
        result["market_level_failure_signal"] = (
            mature
            & result["market_good_realized_universe_return_5d"].eq(False).fillna(False)
        )
        result["ranking_failure_signal"] = (
            mature & result["ranking_good_net_excess"].eq(False).fillna(False)
        )
        result["execution_limited_signal"] = (
            mature
            & pd.to_numeric(result["top20_cash_weight"], errors="coerce").gt(0)
        )
        result["insufficient_opportunity_signal"] = (
            mature
            & pd.to_numeric(result["top20_net_return"], errors="coerce").le(0)
        )
        result["no_failure_detected_signal"] = (
            mature
            & pd.to_numeric(result["top20_net_return"], errors="coerce").gt(0)
            & pd.to_numeric(
                result["top20_net_excess_vs_outside"], errors="coerce"
            ).gt(0)
        )
        negative_or_anomalous = (
            pd.to_numeric(result["top20_net_return"], errors="coerce").le(0)
            | pd.to_numeric(
                result["top20_net_excess_vs_outside"], errors="coerce"
            ).le(0)
            | pd.to_numeric(result["top20_net_return"], errors="coerce").isna()
            | pd.to_numeric(
                result["top20_net_excess_vs_outside"], errors="coerce"
            ).isna()
        )
        result["unknown_structural_change_signal"] = mature & negative_or_anomalous & ~(
            result["market_level_failure_signal"]
            | result["ranking_failure_signal"]
            | result["execution_limited_signal"]
            | result["insufficient_opportunity_signal"]
        )
        result["failure_mechanism_primary"] = np.select(
            [
                ~mature,
                result["no_failure_detected_signal"],
                result["market_level_failure_signal"]
                & result["ranking_failure_signal"],
                result["ranking_failure_signal"],
                result["market_level_failure_signal"],
                result["insufficient_opportunity_signal"],
                result["execution_limited_signal"],
                result["unknown_structural_change_signal"],
            ],
            [
                "pending_no_5d_outcome",
                "no_failure_detected",
                "market_and_ranking_failure",
                "ranking_failure",
                "market_level_failure",
                "insufficient_opportunity",
                "execution_limited",
                "unknown_structural_change",
            ],
            default="no_failure_detected",
        )
        for metric in BUCKET_METRICS:
            result[f"{metric}_historical_bucket"] = self.assign_bucket(
                result[metric],
                thresholds[metric],
            )
        return result

    @staticmethod
    def quadrant_labels(
        market_good: pd.Series,
        ranking_good: pd.Series,
        mature: pd.Series,
    ) -> pd.Series:
        labels = pd.Series("pending_no_5d_outcome", index=market_good.index, dtype="string")
        valid = mature.fillna(False).astype(bool)
        labels.loc[valid & market_good.fillna(False) & ranking_good.fillna(False)] = "market_good_ranking_good"
        labels.loc[valid & ~market_good.fillna(False) & ranking_good.fillna(False)] = "market_bad_ranking_good"
        labels.loc[valid & market_good.fillna(False) & ~ranking_good.fillna(False)] = "market_good_ranking_bad"
        labels.loc[valid & ~market_good.fillna(False) & ~ranking_good.fillna(False)] = "market_bad_ranking_bad"
        return labels

    @staticmethod
    def opportunity_labels(frame: pd.DataFrame) -> pd.Series:
        labels = pd.Series("pending_no_5d_outcome", index=frame.index, dtype="string")
        mature = frame["mature_5d"].fillna(False).astype(bool)
        absolute_positive = frame["top20_net_return"].gt(0)
        relative_positive = frame["top20_net_excess_vs_outside"].gt(0)
        labels.loc[mature & ~absolute_positive & relative_positive] = "absolute_nonpositive_relative_positive"
        labels.loc[mature & ~absolute_positive & ~relative_positive] = "absolute_nonpositive_relative_nonpositive"
        labels.loc[mature & absolute_positive & ~relative_positive] = "absolute_positive_relative_nonpositive"
        labels.loc[mature & absolute_positive & relative_positive] = "absolute_positive_relative_positive"
        return labels

    def market_ranking_quadrants(
        self,
        daily: pd.DataFrame,
        non_overlapping: pd.DataFrame,
    ) -> pd.DataFrame:
        definitions = (
            (
                "realized_universe_return_5d_gt_0",
                "top20_net_excess_gt_0",
                "primary_failure_classification",
            ),
            (
                "realized_universe_up_ratio_5d_gt_0_50",
                "daily_rank_spearman_gt_0",
                "breadth_spearman_quadrant",
            ),
        )
        rows: list[dict[str, Any]] = []
        for market_definition, ranking_definition, column in definitions:
            for quadrant, group in daily.loc[daily["mature_5d"]].groupby(column, sort=True):
                record = self.performance_record(group, non_overlapping)
                rows.append({
                    "market_definition": market_definition,
                    "ranking_definition": ranking_definition,
                    "quadrant": str(quadrant),
                    **record,
                })
        return pd.DataFrame(rows).sort_values(
            ["market_definition", "ranking_definition", "quadrant"],
            kind="stable",
        ).reset_index(drop=True)

    def opportunity_sufficiency(
        self,
        daily: pd.DataFrame,
        non_overlapping: pd.DataFrame,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        mature = daily.loc[daily["mature_5d"]]
        for label, group in mature.groupby("opportunity_classification", sort=True):
            rows.append({
                "opportunity_classification": str(label),
                **self.performance_record(group, non_overlapping),
                "market_good_date_rate": self.mean_numeric(
                    group["market_good_realized_universe_return_5d"]
                ),
                "ranking_good_date_rate": self.mean_numeric(
                    group["ranking_good_net_excess"]
                ),
                "mean_top20_top50_score_gap": self.mean_numeric(
                    group["top20_top50_score_gap"]
                ),
                "mean_validated_rule_execution_rate": self.mean_numeric(
                    group["validated_rule_execution_rate"]
                ),
                "mean_cash_weight": self.mean_numeric(group["top20_cash_weight"]),
            })
        return pd.DataFrame(rows).sort_values("opportunity_classification", kind="stable").reset_index(drop=True)

    def context_bucket_performance(
        self,
        daily: pd.DataFrame,
        thresholds: dict[str, dict[str, float | None]],
        non_overlapping: pd.DataFrame,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for metric in BUCKET_METRICS:
            bucket_column = f"{metric}_historical_bucket"
            for bucket, group in daily.groupby(bucket_column, dropna=False, sort=True):
                matured = group.loc[group["mature_5d"]]
                rows.append({
                    "context_metric": metric,
                    "bucket": str(bucket),
                    "bucket_lower_bound": thresholds[metric]["lower"],
                    "bucket_upper_bound": thresholds[metric]["upper"],
                    "context_date_count": int(len(group)),
                    **self.performance_record(matured, non_overlapping),
                })
        return pd.DataFrame(rows).sort_values(
            ["context_metric", "bucket"], kind="stable"
        ).reset_index(drop=True)

    def historical_similarity(
        self,
        daily: pd.DataFrame,
        thresholds: dict[str, dict[str, float | None]],
    ) -> pd.DataFrame:
        work = daily.copy()
        for metric in SIMILARITY_METRICS:
            work[f"{metric}_similarity_bucket"] = self.assign_bucket(
                work[metric], thresholds[metric]
            )
        pre = work.loc[
            work["mature_5d"]
            & pd.to_datetime(work["prediction_date"]).le(pd.Timestamp(self.config.pre_july_end))
        ].copy()
        july = self.diagnostic_july_rows(work)
        july = july.loc[july["mature_5d"]].copy()
        rows: list[dict[str, Any]] = []
        bucket_columns = [f"{metric}_similarity_bucket" for metric in SIMILARITY_METRICS]
        for _, row in july.iterrows():
            if pre.empty:
                matches = pre
            else:
                match_count = pd.Series(0, index=pre.index, dtype=int)
                for column in bucket_columns:
                    match_count = match_count + pre[column].eq(row[column]).astype(int)
                matches = pre.loc[match_count.ge(self.config.similarity_minimum_matching_metrics)]
            rows.append({
                "prediction_date": str(row["prediction_date"]),
                "primary_failure_classification": row["primary_failure_classification"],
                "opportunity_classification": row["opportunity_classification"],
                "historical_similarity_metric_count": len(SIMILARITY_METRICS),
                "historical_similarity_minimum_matching_metrics": self.config.similarity_minimum_matching_metrics,
                "historical_similar_date_count": int(len(matches)),
                "historical_similar_avg_top20_net_excess": self.mean_numeric(
                    matches.get("top20_net_excess_vs_outside")
                ),
                "historical_similar_positive_net_excess_rate": self.mean_numeric(
                    matches.get("ranking_good_net_excess")
                ),
                "historical_similar_market_bad_ranking_bad_count": int(
                    matches.get(
                        "primary_failure_classification",
                        pd.Series(dtype="string"),
                    ).eq("market_bad_ranking_bad").sum()
                ),
                "historical_state_seen": bool(len(matches) > 0),
            })
        return pd.DataFrame(rows)

    def distribution_shift(self, daily: pd.DataFrame) -> pd.DataFrame:
        pre = daily.loc[
            pd.to_datetime(daily["prediction_date"]).le(pd.Timestamp(self.config.pre_july_end))
        ]
        july = self.diagnostic_july_rows(daily)
        metrics = (*BUCKET_METRICS, "context_market_hs300_return_5d")
        self.require_columns(daily, metrics, "daily distribution-shift frame")
        rows: list[dict[str, Any]] = []
        for metric in metrics:
            historical = pd.to_numeric(pre[metric], errors="coerce").dropna()
            diagnostic = pd.to_numeric(july[metric], errors="coerce").dropna()
            historical_mean = self.optional_number(historical.mean())
            historical_std = self.optional_number(historical.std(ddof=0))
            july_mean = self.optional_number(diagnostic.mean())
            if historical.empty:
                low = high = None
                outside_count = 0
            else:
                low = self.optional_number(historical.min())
                high = self.optional_number(historical.max())
                outside_count = int(
                    diagnostic.lt(float(low)).sum() + diagnostic.gt(float(high)).sum()
                )
            mean_shift = (
                None
                if historical_mean is None or july_mean is None or not historical_std
                else float((july_mean - historical_mean) / historical_std)
            )
            rows.append({
                "context_metric": metric,
                "pre_july_date_count": int(len(historical)),
                "diagnostic_july_date_count": int(len(diagnostic)),
                "pre_july_mean": historical_mean,
                "pre_july_std": historical_std,
                "pre_july_min": low,
                "pre_july_max": high,
                "diagnostic_july_mean": july_mean,
                "mean_shift_in_pre_july_std": mean_shift,
                "july_out_of_pre_july_range_date_count": outside_count,
                "july_out_of_pre_july_range_rate": (
                    None if diagnostic.empty else float(outside_count / len(diagnostic))
                ),
                "distribution_shift_status": (
                    "outside_pre_july_range" if outside_count else "within_pre_july_range"
                ),
            })
        return pd.DataFrame(rows)

    def non_overlapping_review(self, daily: pd.DataFrame) -> pd.DataFrame:
        mature = daily.loc[daily["mature_5d"]].sort_values("prediction_date", kind="stable").copy()
        selected = mature.iloc[:: self.config.primary_horizon].copy()
        if selected.empty:
            selected["non_overlapping_index"] = pd.Series(dtype=int)
            selected["non_overlapping_equity"] = pd.Series(dtype=float)
            selected["non_overlapping_drawdown"] = pd.Series(dtype=float)
            return selected
        returns = pd.to_numeric(selected["top20_net_return"], errors="coerce")
        equity = (1.0 + returns).cumprod()
        selected["non_overlapping_index"] = np.arange(len(selected), dtype=int)
        selected["non_overlapping_equity"] = equity
        selected["non_overlapping_drawdown"] = equity.div(equity.cummax()).sub(1.0)
        return selected.reset_index(drop=True)

    def decision_matrix(
        self,
        daily: pd.DataFrame,
        opportunity: pd.DataFrame,
    ) -> dict[str, Any]:
        july = self.diagnostic_july_rows(daily)
        mature = july.loc[july["mature_5d"]].copy()
        if mature.empty:
            return {
                "conclusion": "mixed_or_inconclusive",
                "reason": "no_mature_diagnostic_july_5d_outcomes",
                "diagnostic_july_mature_date_count": 0,
                "production_change_allowed": False,
            }
        primary_counts = mature["primary_failure_classification"].value_counts()
        total = len(mature)
        both_bad_rate = float(primary_counts.get("market_bad_ranking_bad", 0) / total)
        market_bad_ranking_good_rate = float(primary_counts.get("market_bad_ranking_good", 0) / total)
        market_good_ranking_bad_rate = float(primary_counts.get("market_good_ranking_bad", 0) / total)
        insufficient_rate = float(mature["insufficient_opportunity_signal"].mean())
        if insufficient_rate >= self.config.insufficient_opportunity_rate:
            conclusion = "insufficient_opportunity_supported"
        elif both_bad_rate >= self.config.supporting_date_rate:
            conclusion = "market_and_ranking_failure_supported"
        elif market_bad_ranking_good_rate >= self.config.supporting_date_rate:
            conclusion = "market_bad_but_ranking_still_useful"
        elif market_good_ranking_bad_rate >= self.config.supporting_date_rate:
            conclusion = "ranking_failure_independent_of_market"
        else:
            conclusion = "mixed_or_inconclusive"
        if conclusion not in CONCLUSION_STATUSES:
            raise RuntimeError("invalid frozen conclusion")
        return {
            "conclusion": conclusion,
            "diagnostic_july_mature_date_count": int(total),
            "primary_quadrant_counts": {
                str(name): int(value) for name, value in primary_counts.items()
            },
            "market_bad_ranking_bad_rate": both_bad_rate,
            "market_bad_ranking_good_rate": market_bad_ranking_good_rate,
            "market_good_ranking_bad_rate": market_good_ranking_bad_rate,
            "insufficient_opportunity_rate": insufficient_rate,
            "supporting_date_rate": self.config.supporting_date_rate,
            "insufficient_opportunity_threshold": self.config.insufficient_opportunity_rate,
            "opportunity_rows": self.records(opportunity),
            "diagnostic_period_is_independent_holdout": False,
            "future_independent_evidence_required": True,
            "production_change_allowed": False,
        }

    def diagnostic_spec(self) -> dict[str, Any]:
        return {
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "input_contract": {
                "dataset_features": 72,
                "baseline_oof_key": list(KEY_COLUMNS),
                "dataset_key": list(DATASET_KEY_COLUMNS),
                "outcome_key": [*KEY_COLUMNS, "horizon"],
                "prediction_timing": "after_close",
                "universe": "fixed_liquid500",
                "entry": "T+1 open",
                "tradability_tier": "validated_rule",
                "portfolio_policy": "no_replacement_cash",
                "transaction_cost": "frozen shared Shadow Portfolio turnover contract",
            },
            "context_construction": {
                "source_columns": list(CONTEXT_SOURCE_COLUMNS),
                "future_label_columns_allowed": False,
                "future_label_columns_used_for_context": [],
                "daily_aggregation": "cross-sectional median of same prediction-date rows",
                "style_dispersion": "mean absolute value of three existing style spread fields",
                "context_market_fields": [
                    "context_universe_return_5d",
                    "context_breadth_up_ratio_5d",
                ],
                "context_use": (
                    "historical buckets, historical similarity, distribution shift, "
                    "and ex-ante environment-identifiability analysis only"
                ),
            },
            "realized_market_outcomes": {
                "realized_universe_return_5d": (
                    "equal-weight mean future_return_5d across all fixed-Universe "
                    "Baseline OOF rows for prediction_date; available only when the "
                    "date has complete labels"
                ),
                "realized_universe_up_ratio_5d": (
                    "share of all fixed-Universe Baseline OOF rows with "
                    "future_return_5d > 0 for prediction_date; available only when "
                    "the date has complete labels"
                ),
                "use": "post-hoc market/ranking quadrants and explanation only; never a live rule or feature",
            },
            "market_ranking_definitions": {
                "market_good_realized_universe_return": "realized_universe_return_5d > 0",
                "market_good_realized_universe_up_ratio": "realized_universe_up_ratio_5d > 0.50",
                "ranking_good_net_excess": "Top20 5D validated-rule net excess vs Outside Top50 > 0",
                "ranking_good_spearman": "daily Baseline score Spearman vs future_return_5d > 0",
                "purpose": "retrospective diagnostic only; never a live decision rule",
            },
            "opportunity_definitions": {
                "absolute_positive": "Top20 5D validated-rule net return > 0",
                "relative_positive": "Top20 5D validated-rule net excess vs Outside Top50 > 0",
                "zero_policy": "zero is nonpositive so the four groups remain mutually exclusive and complete",
                "insufficient_opportunity_signal": "mature 5D date with Top20 net return <= 0, including absolute_nonpositive_relative_positive",
            },
            "failure_mechanism_signals": {
                "market_level_failure": "mature 5D date with realized_universe_return_5d <= 0",
                "ranking_failure": "mature 5D date with Top20 net excess <= 0",
                "execution_limited": "mature 5D date with no_replacement_cash cash weight > 0",
                "insufficient_opportunity": "mature 5D date with Top20 net return <= 0",
                "no_failure_detected": "mature 5D date with Top20 net return > 0 and net excess > 0",
                "unknown_structural_change": "mature negative or anomalous date not captured by market, ranking, execution, or insufficient-opportunity signals; never assigned merely because failure signals are absent",
                "signals_are_diagnostic_only": True,
            },
            "historical_buckets": {
                "method": "full-OOF historical terciles before examining performance",
                "quantiles": list(self.config.historical_quantiles),
                "metrics": list(BUCKET_METRICS),
                "no_return_optimized_cutpoints": True,
            },
            "non_overlapping_5d": {
                "source": "all mature 5D dates",
                "selection": "sorted mature dates at positions 0, 5, 10, ...",
                "drawdown": "only this non-overlapping equity series is used",
            },
            "independent_validation_boundary": {
                "diagnostic_july_start": self.config.diagnostic_july_start,
                "diagnostic_july_end": self.config.diagnostic_july_end,
                "diagnostic_july_is_design_evidence": True,
                "future_independent_5d_or_monthly_evidence_required": True,
                "recommendation_count_change_allowed": False,
                "cash_weight_change_allowed": False,
            },
            "training_allowed": False,
            "new_model_allowed": False,
            "parameter_search_allowed": False,
            "production_change_allowed": False,
            "allowed_conclusions": list(CONCLUSION_STATUSES),
        }

    def historical_bucket_thresholds(
        self,
        daily: pd.DataFrame,
    ) -> dict[str, dict[str, float | None]]:
        thresholds: dict[str, dict[str, float | None]] = {}
        lower_quantile, upper_quantile = self.config.historical_quantiles
        for metric in BUCKET_METRICS:
            values = pd.to_numeric(daily[metric], errors="coerce").dropna()
            thresholds[metric] = {
                "lower": self.optional_number(values.quantile(lower_quantile)),
                "upper": self.optional_number(values.quantile(upper_quantile)),
            }
        return thresholds

    @staticmethod
    def assign_bucket(
        values: pd.Series,
        thresholds: dict[str, float | None],
    ) -> pd.Series:
        numeric = pd.to_numeric(values, errors="coerce")
        lower = thresholds.get("lower")
        upper = thresholds.get("upper")
        result = pd.Series(pd.NA, index=values.index, dtype="string")
        if lower is None or upper is None:
            return result
        if np.isclose(float(lower), float(upper), rtol=0.0, atol=1e-15):
            result.loc[numeric.notna()] = "constant"
            return result
        result.loc[numeric.le(float(lower))] = "low"
        result.loc[numeric.gt(float(lower)) & numeric.le(float(upper))] = "middle"
        result.loc[numeric.gt(float(upper))] = "high"
        return result

    def performance_record(
        self,
        group: pd.DataFrame,
        non_overlapping: pd.DataFrame,
    ) -> dict[str, Any]:
        dates = set(group["prediction_date"].astype(str))
        non_overlap = non_overlapping.loc[
            non_overlapping["prediction_date"].astype(str).isin(dates)
        ]
        return {
            "mature_date_count": int(len(group)),
            "avg_top20_gross_return": self.mean_numeric(group.get("top20_gross_return")),
            "avg_top20_net_return": self.mean_numeric(group.get("top20_net_return")),
            "avg_top20_gross_excess_vs_outside": self.mean_numeric(
                group.get("top20_gross_excess_vs_outside")
            ),
            "avg_top20_net_excess_vs_outside": self.mean_numeric(
                group.get("top20_net_excess_vs_outside")
            ),
            "avg_close_top20_bottom20_spread_5d": self.mean_numeric(
                group.get("close_top20_bottom20_spread_5d")
            ),
            "avg_executable_top10_bottom10_net_spread": self.mean_numeric(
                group.get("executable_top10_bottom10_net_spread")
            ),
            "avg_daily_rank_spearman_5d": self.mean_numeric(
                group.get("daily_rank_spearman_5d")
            ),
            "avg_top20_validated_hit_rate": self.mean_numeric(
                group.get("top20_validated_hit_rate")
            ),
            "avg_top20_turnover": self.mean_numeric(group.get("top20_turnover")),
            "avg_top20_transaction_cost": self.mean_numeric(
                group.get("top20_transaction_cost")
            ),
            "avg_validated_rule_execution_rate": self.mean_numeric(
                group.get("validated_rule_execution_rate")
            ),
            "avg_top20_cash_weight": self.mean_numeric(group.get("top20_cash_weight")),
            "non_overlapping_5d_count": int(len(non_overlap)),
            "non_overlapping_avg_net_return": self.mean_numeric(
                non_overlap.get("top20_net_return")
            ),
            "non_overlapping_max_drawdown": self.optional_number(
                pd.to_numeric(
                    non_overlap.get("non_overlapping_drawdown"), errors="coerce"
                ).min()
            ),
        }

    def diagnostic_july_rows(self, frame: pd.DataFrame) -> pd.DataFrame:
        dates = pd.to_datetime(frame["prediction_date"], errors="coerce")
        return frame.loc[
            dates.ge(pd.Timestamp(self.config.diagnostic_july_start))
            & dates.le(pd.Timestamp(self.config.diagnostic_july_end))
        ].copy()

    @staticmethod
    def executable_paths(root: Path) -> dict[str, Path]:
        return {
            "outcomes": root / "executable_symbol_outcomes.csv",
            "metadata": root / "executable_evaluation_metadata.json",
            "audit": root / "executable_data_audit.json",
            "manifest": root / "executable_contract_manifest.json",
            "market_source_manifest": root / "executable_market_source_manifest.csv",
        }

    @staticmethod
    def read_csv(path: str | Path) -> pd.DataFrame:
        return pd.read_csv(path, low_memory=False)

    @staticmethod
    def read_json(path: str | Path) -> dict[str, Any]:
        return json.loads(Path(path).read_text(encoding="utf-8"))

    @staticmethod
    def require_columns(
        frame: pd.DataFrame,
        columns: Iterable[str],
        label: str,
    ) -> None:
        missing = sorted(set(columns).difference(frame.columns))
        if missing:
            raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")

    @staticmethod
    def normalized_dates(values: pd.Series) -> pd.Series:
        return pd.to_datetime(values, errors="coerce").dt.normalize().dt.strftime("%Y-%m-%d").astype("string")

    @classmethod
    def key_lines(cls, frame: pd.DataFrame) -> list[str]:
        cls.require_columns(frame, KEY_COLUMNS, "key frame")
        result = frame.loc[:, list(KEY_COLUMNS)].copy()
        result["prediction_date"] = cls.normalized_dates(result["prediction_date"])
        return ["|".join(map(str, row)) for row in result.itertuples(index=False, name=None)]

    @staticmethod
    def bool_series(values: pd.Series) -> pd.Series:
        normalized = values.astype("string").str.strip().str.lower()
        return normalized.isin(("true", "1", "1.0", "yes")) | values.fillna(False).eq(True)

    @staticmethod
    def optional_number(value: Any) -> float | None:
        if value is None or pd.isna(value):
            return None
        return float(value)

    @classmethod
    def mean_numeric(cls, values: pd.Series | None) -> float | None:
        if values is None:
            return None
        return cls.optional_number(pd.to_numeric(values, errors="coerce").mean())

    @classmethod
    def median_numeric(cls, values: pd.Series | None) -> float | None:
        if values is None:
            return None
        return cls.optional_number(pd.to_numeric(values, errors="coerce").median())

    @classmethod
    def correlation(cls, left: pd.Series, right: pd.Series) -> float | None:
        paired = pd.concat([
            pd.to_numeric(left, errors="coerce"),
            pd.to_numeric(right, errors="coerce"),
        ], axis=1).dropna()
        if len(paired) < 2:
            return None
        return cls.optional_number(paired.iloc[:, 0].corr(paired.iloc[:, 1], method="spearman"))

    @staticmethod
    def subtract_optional(left: float | None, right: float | None) -> float | None:
        if left is None or right is None:
            return None
        return float(left - right)

    @staticmethod
    def jaccard(left: set[str], right: set[str]) -> float | None:
        union = left | right
        return None if not union else float(len(left & right) / len(union))

    @staticmethod
    def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        cleaned = frame.replace({np.nan: None, pd.NA: None})
        return cleaned.to_dict(orient="records")

    @staticmethod
    def existing_hashes(paths: Iterable[Path]) -> dict[str, str]:
        unique = sorted({Path(path) for path in paths}, key=lambda item: str(item))
        return {str(path): file_sha256(path) for path in unique if path.is_file()}

    @staticmethod
    def verify_hashes(expected: dict[str, str], paths: Iterable[Path]) -> None:
        current = BaselineFailureOpportunityDiagnostics.existing_hashes(paths)
        if current != expected:
            raise RuntimeError("a protected diagnostic input changed")
