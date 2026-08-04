from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from src.ml.executable_evaluation import (
    DIAGNOSTIC_END,
    DIAGNOSTIC_START,
    HORIZONS,
    ExecutableEvaluator,
    LocalMarketDataRepository,
)
from src.ml.executable_outcome_reconciliation import (
    FrozenOutcomeContractError,
    build_evaluator_from_metadata,
    build_market_snapshot_contract,
    compare_outcomes_detailed,
    validate_frozen_contract_manifest,
)
from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    file_sha256,
)


LABEL_DIAGNOSTICS_VERSION = "executable_label_alignment_v1"
TOP_K = (10, 20, 50)
OUTCOME_KEY_COLUMNS = (
    "prediction_date",
    "symbol",
    "prediction_timing",
    "horizon",
)
OUTCOME_PARITY_TEXT_FIELDS = (
    "outcome_status",
    "entry_date",
    "exit_date",
    "execution_reason",
)
OUTCOME_PARITY_PRICE_FIELDS = ("entry_price", "exit_price")
OUTCOME_PARITY_ABSOLUTE_TOLERANCE = 1e-10
PATH_COMPONENTS = (
    "overnight_return",
    "entry_day_intraday_return",
    "day2_incremental_return",
    "day3_incremental_return",
    "day4_incremental_return",
    "day5_incremental_return",
    "day6_to_day10_incremental_return",
    "open_to_close_1d",
    "open_to_close_2d",
    "open_to_close_3d",
    "open_to_close_4d",
    "open_to_close_5d",
    "open_to_close_10d",
)
FIVE_DAY_SEGMENTS = (
    "overnight_return",
    "entry_day_intraday_return",
    "day2_incremental_return",
    "day3_incremental_return",
    "day4_incremental_return",
    "day5_incremental_return",
)
STYLE_EXPOSURES = (
    "momentum_score",
    "volatility_20d",
    "amount_ratio_5d",
)
RISK_EXPOSURES = (
    "risk_score",
    "max_drawdown_20d",
    "volatility_20d",
)


@dataclass(frozen=True)
class ExecutableLabelDiagnosticsConfig:
    provider: str = "baostock"
    frequency: str = "1d"
    adjustment: str = "qfq"
    top30_rank_pct_cutoff: float = 0.70
    pre_july_history_end: str = "2026-06-30"
    diagnostic_july_start: str = "2026-07-01"
    diagnostic_july_end: str = "2026-07-24"
    challenger_design_data_end: str = "2026-07-24"

    def validate(self) -> None:
        if self.frequency != "1d":
            raise ValueError("label diagnostics require daily market data")
        if self.top30_rank_pct_cutoff != 0.70:
            raise ValueError("Top30 definition is frozen at top 30 percent")
        if pd.Timestamp(self.pre_july_history_end) >= pd.Timestamp(
            self.diagnostic_july_start
        ):
            raise ValueError("pre-July history must end before diagnostic July")


class OutcomeContractParityError(RuntimeError):
    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        super().__init__(
            "stored/recomputed executable outcome contract parity failed"
        )


class ExecutableLabelDiagnostics:
    OUTPUT_NAMES = {
        "label_dataset": "executable_label_dataset.csv",
        "label_metadata": "executable_label_metadata.json",
        "alignment_by_date": "label_alignment_by_date.csv",
        "alignment_by_period": "label_alignment_by_period.csv",
        "alignment_summary": "label_alignment_summary.json",
        "path_by_date": "return_path_by_date.csv",
        "path_by_period": "return_path_by_period.csv",
        "path_summary": "return_path_summary.json",
        "outcome_parity": "executable_outcome_parity.json",
    }

    def __init__(
        self,
        config: ExecutableLabelDiagnosticsConfig | None = None,
    ) -> None:
        self.config = config or ExecutableLabelDiagnosticsConfig()
        self.config.validate()

    def run(
        self,
        *,
        dataset_path: str | Path,
        baseline_oof_path: str | Path,
        executable_outcomes_path: str | Path,
        executable_metadata_path: str | Path,
        executable_audit_path: str | Path,
        executable_contract_manifest_path: str | Path,
        market_data_path: str | Path | None,
        output_dir: str | Path,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        if not executable_contract_manifest_path:
            raise FrozenOutcomeContractError(
                "formal label diagnostics require "
                "--executable-contract-manifest"
            )
        output = Path(output_dir)
        paths = {
            key: output / name for key, name in self.OUTPUT_NAMES.items()
        }
        if (
            output.exists()
            and not overwrite
            and any(path.exists() for path in paths.values())
        ):
            raise FileExistsError(
                f"label diagnostic outputs already exist: {output}"
            )

        oof_path = Path(baseline_oof_path)
        outcomes_path = Path(executable_outcomes_path)
        protected = list(dict.fromkeys([
            *self._protected_paths(oof_path, outcomes_path),
            Path(executable_metadata_path),
            Path(executable_audit_path),
            Path(executable_contract_manifest_path),
        ]))
        hashes_before = {
            str(path): file_sha256(path)
            for path in protected
            if path.exists()
        }

        oof = pd.read_csv(oof_path, low_memory=False)
        research = self._read_research_dataset(Path(dataset_path))
        stored_outcomes = self._read_outcomes(outcomes_path)
        replay = self._prepare_outcome_replay(
            oof=oof,
            stored_outcomes=stored_outcomes,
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
        outcome_parity = replay["report"]
        atomic_write_json(paths["outcome_parity"], outcome_parity)
        self.require_outcome_contract_parity(outcome_parity)
        outcomes = stored_outcomes

        labels = self.build_executable_label_dataset(
            oof,
            research,
            outcomes,
        )
        alignment_by_date = self.build_alignment_by_date(labels)
        alignment_by_period = self.build_alignment_by_period(
            alignment_by_date
        )
        path_frame = self.build_return_path_frame(
            oof,
            outcomes,
            market,
            research,
        )
        path_by_date = self.build_return_path_by_date(path_frame)
        path_by_period = self.build_return_path_by_period(path_by_date)

        alignment_status = self.determine_label_alignment_status(
            alignment_by_period
        )
        failure_status = self.determine_failure_path_status(
            path_by_date,
            path_by_period,
        )
        next_direction = self.choose_research_direction(
            label_alignment_status=alignment_status,
            failure_path_status=failure_status,
            alignment_by_period=alignment_by_period,
            path_by_period=path_by_period,
        )
        alignment_summary = self.build_alignment_summary(
            labels,
            alignment_by_date,
            alignment_by_period,
            label_alignment_status=alignment_status,
            failure_path_status=failure_status,
            next_research_direction=next_direction,
        )
        path_summary = self.build_return_path_summary(
            path_by_date,
            path_by_period,
            label_alignment_status=alignment_status,
            failure_path_status=failure_status,
            next_research_direction=next_direction,
        )

        atomic_write_csv(paths["label_dataset"], labels)
        atomic_write_csv(paths["alignment_by_date"], alignment_by_date)
        atomic_write_csv(paths["alignment_by_period"], alignment_by_period)
        atomic_write_json(paths["alignment_summary"], alignment_summary)
        atomic_write_csv(paths["path_by_date"], path_by_date)
        atomic_write_csv(paths["path_by_period"], path_by_period)
        atomic_write_json(paths["path_summary"], path_summary)

        hashes_after = {
            str(path): file_sha256(path)
            for path in protected
            if path.exists()
        }
        if hashes_before != hashes_after:
            raise RuntimeError(
                "Baseline or Executable source artifacts changed during "
                "label diagnostics"
            )

        metadata = {
            "diagnostics_version": LABEL_DIAGNOSTICS_VERSION,
            "label_semantics": {
                "prediction_date": "T after-close",
                "entry": "T+1 open",
                "exit_by_horizon": {
                    "1": "T+1 close",
                    "3": "T+3 close",
                    "5": "T+5 close",
                    "10": "T+10 close",
                },
                "eligible_label_rows": (
                    "outcome_status=completed and "
                    "validated_rule_executable=true"
                ),
                "non_executable_policy": (
                    "status retained; executable labels remain null"
                ),
                "pending_policy": "status retained; labels remain null",
                "top30_definition": (
                    "executable cross-sectional rank percentile >= 0.70 "
                    "within each prediction_date and horizon"
                ),
                "outside_definition": "model rank greater than 50",
            },
            "path_semantics": {
                "incremental_contribution_denominator": "T+1 open",
                "five_day_reconstruction": (
                    "entry-day plus day2/day3/day4/day5 incremental "
                    "contributions equals open-to-close 5D"
                ),
                "overnight": "T close to T+1 open",
                "portfolio_policy": "no_replacement_cash",
            },
            "row_counts": {
                "oof": int(len(oof)),
                "outcomes": int(len(outcomes)),
                "labels": int(len(labels)),
                "path_symbols": int(len(path_frame)),
            },
            "outcomes_source": {
                "mode": "stored_after_recomputed_contract_parity",
                "stored_executable_outcomes_used_for_labels": True,
                "recomputed_outcomes_used_for_parity_only": True,
                "stored_executable_outcomes_protected_hash": (
                    hashes_after.get(str(outcomes_path))
                ),
            },
            "outcome_contract_parity": outcome_parity,
            "time_range_semantics": {
                "pre_july_history_end": self.config.pre_july_history_end,
                "diagnostic_july_start": self.config.diagnostic_july_start,
                "diagnostic_july_end": self.config.diagnostic_july_end,
                "challenger_design_data_end": (
                    self.config.challenger_design_data_end
                ),
                "pre_design_history_alias": (
                    "deprecated compatibility alias for pre_july_history"
                ),
            },
            "duplicate_key_count": int(
                labels.duplicated(
                    ["prediction_date", "symbol", "horizon"]
                ).sum()
            ),
            "outcome_status_counts": dict(sorted(
                Counter(labels["outcome_status"].astype(str)).items()
            )),
            "coverage": coverage,
            "label_alignment_status": alignment_status,
            "failure_path_status": failure_status,
            "next_research_direction": next_direction,
            "protected_file_hashes": hashes_after,
            "input_hashes": {
                str(Path(dataset_path)): file_sha256(dataset_path),
                str(oof_path): file_sha256(oof_path),
                str(outcomes_path): file_sha256(outcomes_path),
                str(Path(executable_metadata_path)): file_sha256(
                    executable_metadata_path
                ),
                str(Path(executable_audit_path)): file_sha256(
                    executable_audit_path
                ),
                str(Path(executable_contract_manifest_path)): file_sha256(
                    executable_contract_manifest_path
                ),
            },
            "output_hashes": {
                str(path): file_sha256(path)
                for key, path in paths.items()
                if key != "label_metadata" and path.exists()
            },
            "safety": {
                "future_labels_used_as_features": False,
                "model_training_performed": False,
                "baseline_modified": False,
                "executable_source_modified": False,
                "network_required": False,
            },
        }
        atomic_write_json(paths["label_metadata"], metadata)
        return {
            "labels": labels,
            "alignment_by_date": alignment_by_date,
            "alignment_by_period": alignment_by_period,
            "alignment_summary": alignment_summary,
            "path_by_date": path_by_date,
            "path_by_period": path_by_period,
            "path_summary": path_summary,
            "metadata": metadata,
        }

    def check_outcome_parity(
        self,
        *,
        baseline_oof_path: str | Path,
        executable_outcomes_path: str | Path,
        executable_metadata_path: str | Path,
        executable_audit_path: str | Path,
        executable_contract_manifest_path: str | Path | None,
        market_data_path: str | Path | None,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        oof = pd.read_csv(baseline_oof_path, low_memory=False)
        stored = self._read_outcomes(Path(executable_outcomes_path))
        replay = self._prepare_outcome_replay(
            oof=oof,
            stored_outcomes=stored,
            baseline_oof_path=baseline_oof_path,
            executable_outcomes_path=executable_outcomes_path,
            executable_metadata_path=executable_metadata_path,
            executable_audit_path=executable_audit_path,
            executable_contract_manifest_path=(
                executable_contract_manifest_path
            ),
            market_data_path=market_data_path,
            require_frozen_contract=False,
        )
        report = replay["report"]
        if output_path is not None:
            atomic_write_json(output_path, report)
        return report

    def _prepare_outcome_replay(
        self,
        *,
        oof: pd.DataFrame,
        stored_outcomes: pd.DataFrame,
        baseline_oof_path: str | Path,
        executable_outcomes_path: str | Path,
        executable_metadata_path: str | Path,
        executable_audit_path: str | Path,
        executable_contract_manifest_path: str | Path | None,
        market_data_path: str | Path | None,
        require_frozen_contract: bool,
    ) -> dict[str, Any]:
        metadata = json.loads(
            Path(executable_metadata_path).read_text(encoding="utf-8")
        )
        replay = build_evaluator_from_metadata(metadata)
        market, _, market_contract, coverage = (
            build_market_snapshot_contract(
                oof,
                (
                    market_data_path
                    if market_data_path is not None
                    else replay.market_source_roots or None
                ),
                provider=replay.provider,
                frequency=replay.frequency,
                adjustment=replay.adjustment,
                stored_market_data_hash=metadata.get("market_data_hash"),
            )
        )
        recomputed = replay.evaluator.evaluate_symbol_outcomes(oof, market)
        parity, _ = compare_outcomes_detailed(
            stored_outcomes,
            recomputed,
            context={
                "market_data_hash_match": market_contract[
                    "market_data_hash_match"
                ],
                "tradability_rule_version_match": replay.report[
                    "replay_checks"
                ]["tradability_rule_version_match"],
                "evaluator_config_match": replay.report[
                    "stored_contract_replayable"
                ],
            },
        )
        manifest = validate_frozen_contract_manifest(
            executable_contract_manifest_path,
            outcomes_path=executable_outcomes_path,
            metadata_path=executable_metadata_path,
            audit_path=executable_audit_path,
            baseline_oof_path=baseline_oof_path,
            current_market_data_hash=market_contract[
                "current_market_data_hash"
            ],
        )
        formal_pass = bool(
            parity["outcome_contract_parity"] == "passed"
            and replay.report["stored_contract_replayable"]
            and manifest["frozen_outcomes_contract_valid"]
        )
        parity.update({
            "outcome_contract_parity": (
                "passed" if formal_pass else "failed"
            ),
            "stored_contract": replay.report,
            "market_contract": market_contract,
            "frozen_contract_validation": manifest,
            "legacy_audit_only": not manifest["contract_manifest_present"],
            "stored_outcomes_sha256": file_sha256(
                executable_outcomes_path
            ),
            "stored_metadata_sha256": file_sha256(
                executable_metadata_path
            ),
            "stored_audit_sha256": file_sha256(executable_audit_path),
            "baseline_oof_sha256": file_sha256(baseline_oof_path),
        })
        if require_frozen_contract and not manifest[
            "frozen_outcomes_contract_valid"
        ]:
            raise FrozenOutcomeContractError(
                "formal label diagnostics require a valid frozen Executable "
                "Outcome contract manifest"
            )
        return {
            "report": parity,
            "market": market,
            "coverage": coverage,
            "recomputed": recomputed,
            "evaluator": replay.evaluator,
        }

    @classmethod
    def compare_outcome_contract(
        cls,
        stored: pd.DataFrame,
        recomputed: pd.DataFrame,
        *,
        absolute_tolerance: float = OUTCOME_PARITY_ABSOLUTE_TOLERANCE,
    ) -> dict[str, Any]:
        required = {
            *OUTCOME_KEY_COLUMNS,
            *OUTCOME_PARITY_TEXT_FIELDS,
            *OUTCOME_PARITY_PRICE_FIELDS,
            "validated_rule_executable",
            "gross_return",
        }
        missing_stored_columns = sorted(required.difference(stored.columns))
        missing_recomputed_columns = sorted(
            required.difference(recomputed.columns)
        )
        report: dict[str, Any] = {
            "stored_outcome_row_count": int(len(stored)),
            "recomputed_outcome_row_count": int(len(recomputed)),
            "absolute_tolerance": float(absolute_tolerance),
            "missing_stored_columns": missing_stored_columns,
            "missing_recomputed_columns": missing_recomputed_columns,
            "stored_duplicate_key_count": 0,
            "recomputed_duplicate_key_count": 0,
            "key_match": False,
            "missing_stored_key_count": 0,
            "missing_recomputed_key_count": 0,
            "status_mismatch_count": 0,
            "tradability_mismatch_count": 0,
            "entry_date_mismatch_count": 0,
            "exit_date_mismatch_count": 0,
            "price_mismatch_count": 0,
            "gross_return_mismatch_count": 0,
            "execution_reason_mismatch_count": 0,
            "outcome_contract_parity": "failed",
        }
        if missing_stored_columns or missing_recomputed_columns:
            return report

        left = cls._normalize_outcome_contract(stored)
        right = cls._normalize_outcome_contract(recomputed)
        report["stored_duplicate_key_count"] = int(
            left.duplicated(list(OUTCOME_KEY_COLUMNS)).sum()
        )
        report["recomputed_duplicate_key_count"] = int(
            right.duplicated(list(OUTCOME_KEY_COLUMNS)).sum()
        )
        if (
            report["stored_duplicate_key_count"]
            or report["recomputed_duplicate_key_count"]
        ):
            return report

        comparison = left.merge(
            right,
            on=list(OUTCOME_KEY_COLUMNS),
            how="outer",
            suffixes=("_stored", "_recomputed"),
            indicator=True,
            validate="one_to_one",
        )
        report["missing_stored_key_count"] = int(
            comparison["_merge"].eq("right_only").sum()
        )
        report["missing_recomputed_key_count"] = int(
            comparison["_merge"].eq("left_only").sum()
        )
        report["key_match"] = bool(
            report["missing_stored_key_count"] == 0
            and report["missing_recomputed_key_count"] == 0
            and len(left) == len(right)
        )
        common = comparison.loc[comparison["_merge"].eq("both")].copy()

        def text_mismatches(field: str) -> int:
            return int(
                common[f"{field}_stored"].fillna("").astype(str).ne(
                    common[f"{field}_recomputed"].fillna("").astype(str)
                ).sum()
            )

        report["status_mismatch_count"] = text_mismatches(
            "outcome_status"
        )
        report["tradability_mismatch_count"] = int(
            cls._boolean(
                common["validated_rule_executable_stored"]
            ).ne(
                cls._boolean(
                    common["validated_rule_executable_recomputed"]
                )
            ).sum()
        )
        report["entry_date_mismatch_count"] = text_mismatches("entry_date")
        report["exit_date_mismatch_count"] = text_mismatches("exit_date")
        report["execution_reason_mismatch_count"] = text_mismatches(
            "execution_reason"
        )
        price_mismatch = pd.Series(False, index=common.index)
        for field in OUTCOME_PARITY_PRICE_FIELDS:
            price_mismatch |= cls._numeric_mismatch(
                common[f"{field}_stored"],
                common[f"{field}_recomputed"],
                absolute_tolerance,
            )
        report["price_mismatch_count"] = int(price_mismatch.sum())
        report["gross_return_mismatch_count"] = int(
            cls._numeric_mismatch(
                common["gross_return_stored"],
                common["gross_return_recomputed"],
                absolute_tolerance,
            ).sum()
        )
        blocking_counts = (
            "missing_stored_key_count",
            "missing_recomputed_key_count",
            "status_mismatch_count",
            "tradability_mismatch_count",
            "entry_date_mismatch_count",
            "exit_date_mismatch_count",
            "price_mismatch_count",
            "gross_return_mismatch_count",
            "execution_reason_mismatch_count",
            "stored_duplicate_key_count",
            "recomputed_duplicate_key_count",
        )
        if report["key_match"] and not any(
            int(report[name]) for name in blocking_counts
        ):
            report["outcome_contract_parity"] = "passed"
        return report

    @staticmethod
    def require_outcome_contract_parity(
        report: dict[str, Any],
    ) -> None:
        if report.get("outcome_contract_parity") != "passed":
            raise OutcomeContractParityError(report)

    @classmethod
    def _normalize_outcome_contract(
        cls,
        frame: pd.DataFrame,
    ) -> pd.DataFrame:
        result = frame.loc[
            :,
            [
                *OUTCOME_KEY_COLUMNS,
                *OUTCOME_PARITY_TEXT_FIELDS,
                *OUTCOME_PARITY_PRICE_FIELDS,
                "validated_rule_executable",
                "gross_return",
            ],
        ].copy()
        result["prediction_date"] = cls._date_text(
            result["prediction_date"]
        )
        result["symbol"] = result["symbol"].astype(str).str.upper()
        result["prediction_timing"] = (
            result["prediction_timing"].fillna("").astype(str)
        )
        result["horizon"] = pd.to_numeric(
            result["horizon"], errors="raise"
        ).astype(int)
        for field in ("entry_date", "exit_date"):
            parsed = pd.to_datetime(result[field], errors="coerce")
            result[field] = parsed.dt.strftime("%Y-%m-%d").where(
                parsed.notna(), ""
            )
        for field in OUTCOME_PARITY_PRICE_FIELDS + ("gross_return",):
            result[field] = pd.to_numeric(result[field], errors="coerce")
        result["validated_rule_executable"] = cls._boolean(
            result["validated_rule_executable"]
        )
        return result.sort_values(
            list(OUTCOME_KEY_COLUMNS), kind="stable"
        ).reset_index(drop=True)

    @staticmethod
    def _numeric_mismatch(
        left: pd.Series,
        right: pd.Series,
        tolerance: float,
    ) -> pd.Series:
        left_numeric = pd.to_numeric(left, errors="coerce")
        right_numeric = pd.to_numeric(right, errors="coerce")
        both_missing = left_numeric.isna() & right_numeric.isna()
        both_present = left_numeric.notna() & right_numeric.notna()
        close = (
            (left_numeric - right_numeric).abs().le(tolerance)
            & both_present
        )
        return ~(both_missing | close)

    def build_executable_label_dataset(
        self,
        oof: pd.DataFrame,
        research: pd.DataFrame,
        outcomes: pd.DataFrame,
    ) -> pd.DataFrame:
        self._validate_oof(oof)
        self._validate_outcomes(outcomes)
        base = outcomes.copy()
        base["prediction_date"] = self._date_text(base["prediction_date"])
        base["symbol"] = base["symbol"].astype(str).str.upper()
        base["horizon"] = pd.to_numeric(
            base["horizon"], errors="raise"
        ).astype(int)

        original_returns = self._stack_horizon_columns(
            oof,
            date_column="prediction_date",
            value_prefix="future_return_",
            output_column="original_return",
        )
        original_top30 = self._stack_horizon_columns(
            research,
            date_column="as_of_date",
            value_prefix="future_top30_",
            output_column="original_top30",
        )
        result = base.merge(
            original_returns,
            on=["prediction_date", "symbol", "horizon"],
            how="left",
            validate="one_to_one",
        ).merge(
            original_top30,
            on=["prediction_date", "symbol", "horizon"],
            how="left",
            validate="one_to_one",
        )
        result["original_return"] = pd.to_numeric(
            result["original_return"], errors="coerce"
        )
        result["original_top30"] = pd.to_numeric(
            result["original_top30"], errors="coerce"
        )
        eligible = (
            result["outcome_status"].eq("completed")
            & self._boolean(result["validated_rule_executable"])
        )
        result["executable_label_eligible"] = eligible
        result["executable_return"] = pd.to_numeric(
            result["gross_return"], errors="coerce"
        ).where(eligible)

        outside = (
            result.loc[
                eligible & pd.to_numeric(result["rank"], errors="coerce").gt(50)
            ]
            .groupby(["prediction_date", "horizon"], sort=True)[
                "executable_return"
            ]
            .mean()
            .rename("outside_top50_executable_return")
            .reset_index()
        )
        result = result.merge(
            outside,
            on=["prediction_date", "horizon"],
            how="left",
            validate="many_to_one",
        )
        result["executable_relative_return_vs_outside"] = (
            result["executable_return"]
            - result["outside_top50_executable_return"]
        )

        result["executable_cross_section_rank"] = np.nan
        ranked = (
            result.loc[
                eligible,
                [
                    "prediction_date",
                    "horizon",
                    "symbol",
                    "executable_return",
                ],
            ]
            .assign(_row_index=lambda frame: frame.index)
            .sort_values(
                [
                    "prediction_date",
                    "horizon",
                    "executable_return",
                    "symbol",
                ],
                ascending=[True, True, False, True],
                kind="stable",
            )
        )
        ranked["_rank"] = (
            ranked.groupby(
                ["prediction_date", "horizon"], sort=False
            ).cumcount()
            + 1
        )
        ascending_rank = ranked.groupby(
            ["prediction_date", "horizon"], sort=False
        )["executable_return"].rank(method="average")
        group_count = ranked.groupby(
            ["prediction_date", "horizon"], sort=False
        )["executable_return"].transform("count")
        ranked["_rank_pct"] = (
            (ascending_rank - 1.0) / (group_count - 1.0)
        ).where(group_count > 1, 0.5)
        result.loc[
            ranked["_row_index"],
            "executable_cross_section_rank",
        ] = ranked["_rank"].to_numpy(dtype=float)
        result["executable_rank_pct"] = np.nan
        result.loc[
            ranked["_row_index"],
            "executable_rank_pct",
        ] = ranked["_rank_pct"].to_numpy(dtype=float)

        for horizon in HORIZONS:
            suffix = f"{horizon}d"
            horizon_mask = result["horizon"].eq(horizon)
            result[f"executable_return_{suffix}"] = result[
                "executable_return"
            ].where(horizon_mask)
            result[f"executable_top30_{suffix}"] = np.where(
                horizon_mask & eligible,
                result["executable_rank_pct"].ge(
                    self.config.top30_rank_pct_cutoff
                ).astype(float),
                np.nan,
            )
        result["executable_top30"] = np.where(
            eligible,
            result["executable_rank_pct"].ge(
                self.config.top30_rank_pct_cutoff
            ).astype(float),
            np.nan,
        )
        result["label_semantics"] = "T+1_open_to_T+N_close"
        result["data_version"] = LABEL_DIAGNOSTICS_VERSION
        result = result.sort_values(
            ["prediction_date", "symbol", "horizon"],
            kind="stable",
        ).reset_index(drop=True)
        duplicate_count = int(
            result.duplicated(
                ["prediction_date", "symbol", "horizon"]
            ).sum()
        )
        if duplicate_count:
            raise ValueError(
                f"executable label duplicate key count: {duplicate_count}"
            )
        return result

    def build_alignment_by_date(
        self,
        labels: pd.DataFrame,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for (prediction_date, horizon), raw in labels.groupby(
            ["prediction_date", "horizon"],
            sort=True,
        ):
            group = raw.loc[
                raw["executable_label_eligible"]
                & pd.to_numeric(
                    raw["original_return"], errors="coerce"
                ).notna()
                & pd.to_numeric(
                    raw["original_top30"], errors="coerce"
                ).notna()
            ].copy()
            if group.empty:
                continue
            original = pd.to_numeric(
                group["original_return"], errors="coerce"
            )
            executable = pd.to_numeric(
                group["executable_return"], errors="coerce"
            )
            original_flag = group["original_top30"].eq(1)
            executable_flag = group["executable_top30"].eq(1)
            overlap = int((original_flag & executable_flag).sum())
            union = int((original_flag | executable_flag).sum())
            original_count = int(original_flag.sum())
            executable_count = int(executable_flag.sum())
            rows.append({
                "prediction_date": str(prediction_date),
                "horizon": int(horizon),
                "aligned_symbol_count": int(len(group)),
                "return_rank_spearman": self._rank_correlation(
                    original,
                    executable,
                ),
                "original_top30_count": original_count,
                "executable_top30_count": executable_count,
                "top30_overlap_count": overlap,
                "top30_jaccard": (
                    None if union == 0 else float(overlap / union)
                ),
                "top30_precision": (
                    None
                    if executable_count == 0
                    else float(overlap / executable_count)
                ),
                "top30_recall": (
                    None
                    if original_count == 0
                    else float(overlap / original_count)
                ),
                "top30_label_flip_count": int(
                    original_flag.ne(executable_flag).sum()
                ),
                "positive_to_negative_count": int(
                    ((original > 0) & (executable < 0)).sum()
                ),
                "negative_to_positive_count": int(
                    ((original < 0) & (executable > 0)).sum()
                ),
            })
        result = pd.DataFrame(rows)
        if result.empty:
            return pd.DataFrame(columns=[
                "prediction_date",
                "horizon",
                "aligned_symbol_count",
                "return_rank_spearman",
                "original_top30_count",
                "executable_top30_count",
                "top30_overlap_count",
                "top30_jaccard",
                "top30_precision",
                "top30_recall",
                "top30_label_flip_count",
                "positive_to_negative_count",
                "negative_to_positive_count",
            ])
        return result.sort_values(
            ["prediction_date", "horizon"],
            kind="stable",
        ).reset_index(drop=True)

    def build_alignment_by_period(
        self,
        by_date: pd.DataFrame,
    ) -> pd.DataFrame:
        if by_date.empty:
            return pd.DataFrame()
        parsed = pd.to_datetime(by_date["prediction_date"], errors="coerce")
        scopes = self.period_scopes(
            pd.DatetimeIndex(parsed.dropna().drop_duplicates().sort_values())
        )
        rows: list[dict[str, Any]] = []
        for period, selected in scopes.items():
            selected_set = set(selected)
            part = by_date.loc[parsed.isin(selected_set)]
            for horizon in HORIZONS:
                group = part.loc[part["horizon"].eq(horizon)]
                rows.append({
                    "period": period,
                    "horizon": horizon,
                    "date_count": int(
                        group["prediction_date"].nunique()
                    ),
                    "selected_dates": "|".join(
                        sorted(group["prediction_date"].astype(str).unique())
                    ),
                    "avg_return_rank_spearman": self._mean(
                        group["return_rank_spearman"]
                    ),
                    "avg_top30_overlap_count": self._mean(
                        group["top30_overlap_count"]
                    ),
                    "avg_top30_jaccard": self._mean(
                        group["top30_jaccard"]
                    ),
                    "avg_top30_precision": self._mean(
                        group["top30_precision"]
                    ),
                    "avg_top30_recall": self._mean(
                        group["top30_recall"]
                    ),
                    "top30_label_flip_count": int(
                        pd.to_numeric(
                            group["top30_label_flip_count"],
                            errors="coerce",
                        ).fillna(0).sum()
                    ),
                    "positive_to_negative_count": int(
                        pd.to_numeric(
                            group["positive_to_negative_count"],
                            errors="coerce",
                        ).fillna(0).sum()
                    ),
                    "negative_to_positive_count": int(
                        pd.to_numeric(
                            group["negative_to_positive_count"],
                            errors="coerce",
                        ).fillna(0).sum()
                    ),
                })
        return pd.DataFrame(rows)

    def build_return_path_frame(
        self,
        oof: pd.DataFrame,
        outcomes: pd.DataFrame,
        market: pd.DataFrame,
        research: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        self._validate_oof(oof)
        self._validate_outcomes(outcomes)
        base_columns = [
            "prediction_date",
            "symbol",
            "prediction_timing",
            "model_score",
            "rank",
        ]
        optional = [
            value
            for value in ("risk_level", "market_regime", "risk_regime")
            if value in oof.columns
        ]
        paths = oof[base_columns + optional].copy()
        paths["prediction_date"] = self._date_text(
            paths["prediction_date"]
        )
        paths["symbol"] = paths["symbol"].astype(str).str.upper()
        if paths.duplicated(["prediction_date", "symbol"]).any():
            raise ValueError("OOF has duplicate prediction_date + symbol rows")

        outcome_columns = [
            "prediction_date",
            "symbol",
            "outcome_status",
            "validated_rule_executable",
            "gross_return",
            "entry_date",
            "exit_date",
            "entry_price",
            "exit_price",
            "execution_reason",
        ]
        for horizon in HORIZONS:
            part = outcomes.loc[
                pd.to_numeric(
                    outcomes["horizon"], errors="coerce"
                ).eq(horizon),
                outcome_columns,
            ].copy()
            part["prediction_date"] = self._date_text(
                part["prediction_date"]
            )
            part["symbol"] = part["symbol"].astype(str).str.upper()
            part = part.rename(columns={
                column: f"{column}_{horizon}d"
                for column in outcome_columns
                if column not in {"prediction_date", "symbol"}
            })
            paths = paths.merge(
                part,
                on=["prediction_date", "symbol"],
                how="left",
                validate="one_to_one",
            )
            paths[f"validated_{horizon}d"] = (
                paths[f"outcome_status_{horizon}d"].eq("completed")
                & self._boolean(
                    paths[f"validated_rule_executable_{horizon}d"]
                )
            )

        normalized_market = LocalMarketDataRepository.normalize_market_frame(
            market
        )
        normalized_market["symbol"] = (
            normalized_market["symbol"].astype(str).str.upper()
        )
        normalized_market = (
            normalized_market.sort_values(
                ["symbol", "trade_date"], kind="stable"
            )
            .drop_duplicates(["symbol", "trade_date"], keep="last")
        )
        calendar = pd.DatetimeIndex(
            normalized_market["trade_date"]
            .dropna()
            .drop_duplicates()
            .sort_values()
        )
        prediction_timestamps = pd.to_datetime(
            paths["prediction_date"], errors="raise"
        ).dt.normalize()
        paths["_prediction_timestamp"] = prediction_timestamps
        offset_maps = self._future_date_maps(
            pd.DatetimeIndex(prediction_timestamps.unique()),
            calendar,
            max_offset=10,
        )
        for offset in range(0, 11):
            date_column = (
                "signal_date" if offset == 0 else f"day{offset}_date"
            )
            paths[date_column] = prediction_timestamps.map(
                offset_maps[offset]
            )
            price_columns = ["symbol", "trade_date", "close"]
            rename = {"trade_date": date_column, "close": f"close_{offset}"}
            if offset == 1:
                price_columns.append("open")
                rename["open"] = "entry_open"
            prices = normalized_market[price_columns].rename(columns=rename)
            paths = paths.merge(
                prices,
                on=["symbol", date_column],
                how="left",
                validate="many_to_one",
            )

        entry = pd.to_numeric(paths["entry_open"], errors="coerce")
        signal_close = pd.to_numeric(paths["close_0"], errors="coerce")
        closes = {
            offset: pd.to_numeric(
                paths[f"close_{offset}"], errors="coerce"
            )
            for offset in range(1, 11)
        }
        valid_prices = entry.gt(0)
        paths["overnight_return"] = (
            entry / signal_close - 1.0
        ).where(valid_prices & signal_close.gt(0))
        paths["entry_day_intraday_return"] = (
            closes[1] / entry - 1.0
        ).where(valid_prices & closes[1].gt(0))
        for offset in range(2, 6):
            paths[f"day{offset}_incremental_return"] = (
                (closes[offset] - closes[offset - 1]) / entry
            ).where(
                valid_prices
                & closes[offset].gt(0)
                & closes[offset - 1].gt(0)
            )
        paths["day6_to_day10_incremental_return"] = (
            (closes[10] - closes[5]) / entry
        ).where(valid_prices & closes[10].gt(0) & closes[5].gt(0))
        for offset in (1, 2, 3, 4, 5, 10):
            paths[f"open_to_close_{offset}d"] = (
                closes[offset] / entry - 1.0
            ).where(valid_prices & closes[offset].gt(0))
        paths["five_day_reconstruction_error"] = (
            paths[
                [
                    "entry_day_intraday_return",
                    "day2_incremental_return",
                    "day3_incremental_return",
                    "day4_incremental_return",
                    "day5_incremental_return",
                ]
            ].sum(axis=1, min_count=5)
            - paths["open_to_close_5d"]
        )

        if research is not None and not research.empty:
            paths = self._attach_exposures(paths, research)
        paths = paths.drop(columns=["_prediction_timestamp"])
        return paths.sort_values(
            ["prediction_date", "symbol"], kind="stable"
        ).reset_index(drop=True)

    def build_return_path_by_date(
        self,
        path_frame: pd.DataFrame,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for prediction_date, group in path_frame.groupby(
            "prediction_date", sort=True
        ):
            rank = pd.to_numeric(group["rank"], errors="coerce")
            row: dict[str, Any] = {
                "prediction_date": str(prediction_date),
                "symbol_count": int(group["symbol"].nunique()),
                "top20_execution_count": int(
                    (
                        rank.le(20)
                        & self._boolean(group["validated_5d"])
                    ).sum()
                ),
                "cash_weight": float(
                    1.0
                    - (
                        rank.le(20)
                        & self._boolean(group["validated_5d"])
                    ).sum()
                    / 20.0
                ),
            }
            for component in PATH_COMPONENTS:
                eligible = self._component_eligibility(group, component)
                component_available = bool(eligible.any())
                bucket_values: dict[str, float | None] = {}
                for bucket, mask in self._bucket_masks(group).items():
                    selected = group.loc[mask]
                    selected_eligible = eligible.loc[selected.index]
                    value = (
                        None
                        if not component_available or selected.empty
                        else float(
                            pd.to_numeric(
                                selected[component], errors="coerce"
                            )
                            .where(selected_eligible, 0.0)
                            .fillna(0.0)
                            .mean()
                        )
                    )
                    bucket_values[bucket] = value
                    row[f"{bucket}_{component}"] = value
                outside = bucket_values["outside_top50"]
                for bucket in ("top10", "top20", "top50", "bottom20"):
                    row[f"{bucket}_{component}_excess_vs_outside"] = (
                        self._difference(bucket_values[bucket], outside)
                    )

            row.update(self._failure_diagnostics_for_date(group, row))
            row["sector_exposure_summary"] = self._sector_summary(group)
            row["style_exposure_summary"] = self._numeric_exposure_summary(
                group,
                STYLE_EXPOSURES,
            )
            row["risk_exposure_summary"] = self._numeric_exposure_summary(
                group,
                RISK_EXPOSURES,
            )
            rows.append(row)
        return pd.DataFrame(rows).sort_values(
            "prediction_date", kind="stable"
        ).reset_index(drop=True)

    def build_return_path_by_period(
        self,
        by_date: pd.DataFrame,
    ) -> pd.DataFrame:
        if by_date.empty:
            return pd.DataFrame()
        parsed = pd.to_datetime(by_date["prediction_date"], errors="coerce")
        all_scopes = self.period_scopes(
            pd.DatetimeIndex(parsed.dropna().drop_duplicates().sort_values())
        )
        scopes = {
            key: all_scopes[key]
            for key in (
                "full_history",
                "2026_Q2",
                "diagnostic_july",
                "last_40_trading_days",
            )
        }
        rows: list[dict[str, Any]] = []
        for period, selected in scopes.items():
            part = by_date.loc[parsed.isin(set(selected))]
            for component in PATH_COMPONENTS:
                bottom_column = f"bottom20_{component}"
                for bucket in (
                    "top10",
                    "top20",
                    "top50",
                    "outside_top50",
                    "bottom20",
                ):
                    return_column = f"{bucket}_{component}"
                    excess_column = (
                        f"{bucket}_{component}_excess_vs_outside"
                    )
                    returns = pd.to_numeric(
                        part.get(
                            return_column,
                            pd.Series(dtype=float),
                        ),
                        errors="coerce",
                    )
                    excess = (
                        pd.Series(0.0, index=part.index)
                        if bucket == "outside_top50"
                        else pd.to_numeric(
                            part.get(
                                excess_column,
                                pd.Series(dtype=float),
                            ),
                            errors="coerce",
                        )
                    )
                    bottom = pd.to_numeric(
                        part.get(
                            bottom_column,
                            pd.Series(dtype=float),
                        ),
                        errors="coerce",
                    )
                    spread = returns - bottom
                    rows.append({
                        "period": period,
                        "component": component,
                        "bucket": bucket,
                        "date_count": int(returns.notna().sum()),
                        "average_return": self._mean(returns),
                        "excess_vs_outside": self._mean(excess),
                        "positive_excess_rate": self._positive_rate(excess),
                        "top_bottom_spread": self._mean(spread),
                    })
        return pd.DataFrame(rows)

    def build_alignment_summary(
        self,
        labels: pd.DataFrame,
        by_date: pd.DataFrame,
        by_period: pd.DataFrame,
        *,
        label_alignment_status: str,
        failure_path_status: str,
        next_research_direction: str,
    ) -> dict[str, Any]:
        period_metrics = {
            period: self._period_alignment_record(by_period, period, 5)
            for period in (
                "full_history",
                "pre_july_history",
                "pre_design_history",
                "2025_Q4",
                "2026_Q1",
                "2026_Q2",
                "diagnostic_july",
                "last_20_trading_days",
                "last_40_trading_days",
                "last_60_trading_days",
            )
        }
        eligible = self._boolean(labels["executable_label_eligible"])
        return {
            "diagnostics_version": LABEL_DIAGNOSTICS_VERSION,
            "label_alignment_status": label_alignment_status,
            "failure_path_status": failure_path_status,
            "next_research_direction": next_research_direction,
            "eligible_for_model_training": False,
            "label_row_count": int(len(labels)),
            "eligible_label_row_count": int(eligible.sum()),
            "pending_label_row_count": int(
                labels["outcome_status"].eq("pending").sum()
            ),
            "not_executable_label_row_count": int(
                labels["outcome_status"].eq("not_executable").sum()
            ),
            "unknown_tradability_label_row_count": int(
                labels["outcome_status"].eq(
                    "unknown_tradability"
                ).sum()
            ),
            "duplicate_key_count": int(
                labels.duplicated(
                    ["prediction_date", "symbol", "horizon"]
                ).sum()
            ),
            "period_metrics_5d": period_metrics,
            "alignment_rules": {
                "high": "full 5D Spearman >= 0.80 and Jaccard >= 0.65",
                "moderate": (
                    "full 5D Spearman >= 0.50 and Jaccard >= 0.40"
                ),
                "low": "full 5D Spearman < 0.30 or Jaccard < 0.25",
                "regime_dependent": (
                    "full alignment is moderate/high but July Spearman or "
                    "Jaccard falls by at least 0.20"
                ),
                "inconclusive": (
                    "fewer than 20 full-history or 3 July aligned dates"
                ),
            },
            "daily_alignment_row_count": int(len(by_date)),
            "warning": (
                "This is label and outcome diagnostics only; future labels "
                "must not enter model features."
            ),
        }

    def build_return_path_summary(
        self,
        by_date: pd.DataFrame,
        by_period: pd.DataFrame,
        *,
        label_alignment_status: str,
        failure_path_status: str,
        next_research_direction: str,
    ) -> dict[str, Any]:
        parsed = pd.to_datetime(by_date["prediction_date"], errors="coerce")
        july = by_date.loc[
            parsed.between(DIAGNOSTIC_START, DIAGNOSTIC_END)
            & pd.to_numeric(
                by_date["top20_execution_count"], errors="coerce"
            ).gt(0)
        ].copy()
        july_excess = pd.to_numeric(
            july.get(
                "top20_open_to_close_5d_excess_vs_outside",
                pd.Series(dtype=float),
            ),
            errors="coerce",
        )
        absolute = july_excess.abs()
        absolute_sum = float(absolute.sum())
        largest_date = None
        largest_date_share = None
        top3_date_share = None
        if absolute.notna().any():
            largest_index = absolute.idxmax()
            largest_date = str(july.loc[largest_index, "prediction_date"])
            if absolute_sum > 0:
                largest_date_share = float(
                    absolute.loc[largest_index] / absolute_sum
                )
                top3_date_share = float(
                    absolute.nlargest(3).sum() / absolute_sum
                )
        return {
            "diagnostics_version": LABEL_DIAGNOSTICS_VERSION,
            "label_alignment_status": label_alignment_status,
            "failure_path_status": failure_path_status,
            "next_research_direction": next_research_direction,
            "diagnostic_july_mature_5d_date_count": int(
                july["prediction_date"].nunique()
            ),
            "diagnostic_july_dates": (
                july[
                    [
                        "prediction_date",
                        "top20_execution_count",
                        "cash_weight",
                        "top20_overnight_return_excess_vs_outside",
                        (
                            "top20_entry_day_intraday_return_"
                            "excess_vs_outside"
                        ),
                        (
                            "top20_day2_incremental_return_"
                            "excess_vs_outside"
                        ),
                        (
                            "top20_day3_incremental_return_"
                            "excess_vs_outside"
                        ),
                        (
                            "top20_day4_incremental_return_"
                            "excess_vs_outside"
                        ),
                        (
                            "top20_day5_incremental_return_"
                            "excess_vs_outside"
                        ),
                        "top20_open_to_close_1d_excess_vs_outside",
                        "top20_open_to_close_3d_excess_vs_outside",
                        "top20_open_to_close_5d_excess_vs_outside",
                        "failure_stage",
                        "failure_start_stage",
                        "failure_expands_during_holding",
                    ]
                ].to_dict(orient="records")
                if not july.empty
                else []
            ),
            "failure_stage_distribution": dict(sorted(
                Counter(july.get(
                    "failure_stage", pd.Series(dtype=str)
                ).dropna().astype(str)).items()
            )),
            "failure_start_stage_distribution": dict(sorted(
                Counter(july.get(
                    "failure_start_stage", pd.Series(dtype=str)
                ).dropna().astype(str)).items()
            )),
            "failure_expansion_date_count": int(
                self._boolean(
                    july.get(
                        "failure_expands_during_holding",
                        pd.Series(dtype=bool),
                    )
                ).sum()
            ),
            "average_positive_contribution_share": self._mean(
                july.get(
                    "positive_contribution_share",
                    pd.Series(dtype=float),
                )
            ),
            "average_negative_contribution_share": self._mean(
                july.get(
                    "negative_contribution_share",
                    pd.Series(dtype=float),
                )
            ),
            "largest_absolute_date": largest_date,
            "largest_absolute_date_share": largest_date_share,
            "top3_absolute_date_share": top3_date_share,
            "few_dates_driven": (
                None
                if top3_date_share is None
                else bool(top3_date_share >= 0.60)
            ),
            "extreme_few_stocks_driven_date_count": int(
                self._boolean(
                    july.get(
                        "extreme_few_stocks_driven",
                        pd.Series(dtype=bool),
                    )
                ).sum()
            ),
            "period_top20_path": {
                period: self._period_path_record(by_period, period)
                for period in (
                    "full_history",
                    "2026_Q2",
                    "diagnostic_july",
                    "last_40_trading_days",
                )
            },
            "research_constraint": (
                "No model is trained or selected by this diagnostic."
            ),
        }

    @classmethod
    def determine_label_alignment_status(
        cls,
        by_period: pd.DataFrame,
    ) -> str:
        full = cls._period_alignment_record(
            by_period, "full_history", 5
        )
        july = cls._period_alignment_record(
            by_period, "diagnostic_july", 5
        )
        if (
            int(full.get("date_count") or 0) < 20
            or int(july.get("date_count") or 0) < 3
        ):
            return "inconclusive"
        full_spearman = cls._number(
            full.get("avg_return_rank_spearman")
        )
        full_jaccard = cls._number(full.get("avg_top30_jaccard"))
        july_spearman = cls._number(
            july.get("avg_return_rank_spearman")
        )
        july_jaccard = cls._number(july.get("avg_top30_jaccard"))
        if full_spearman is None or full_jaccard is None:
            return "inconclusive"
        base = (
            "high"
            if full_spearman >= 0.80 and full_jaccard >= 0.65
            else "moderate"
            if full_spearman >= 0.50 and full_jaccard >= 0.40
            else "low"
            if full_spearman < 0.30 or full_jaccard < 0.25
            else "moderate"
        )
        if (
            base in {"high", "moderate"}
            and july_spearman is not None
            and july_jaccard is not None
            and (
                full_spearman - july_spearman >= 0.20
                or full_jaccard - july_jaccard >= 0.20
            )
        ):
            return "regime_dependent"
        return base

    @classmethod
    def determine_failure_path_status(
        cls,
        by_date: pd.DataFrame,
        by_period: pd.DataFrame,
    ) -> str:
        parsed = pd.to_datetime(by_date["prediction_date"], errors="coerce")
        july = by_date.loc[
            parsed.between(DIAGNOSTIC_START, DIAGNOSTIC_END)
            & pd.to_numeric(
                by_date.get(
                    "top20_execution_count",
                    pd.Series(dtype=float),
                ),
                errors="coerce",
            ).gt(0)
        ]
        if july["prediction_date"].nunique() < 3:
            return "inconclusive"
        cumulative = [
            cls._period_path_value(
                by_period,
                "diagnostic_july",
                f"open_to_close_{horizon}d",
                "top20",
                "excess_vs_outside",
            )
            for horizon in HORIZONS
        ]
        if (
            all(value is not None and value < 0 for value in cumulative)
            and cumulative[2] < cumulative[0]
            and cumulative[3] < cumulative[2]
        ):
            return "persistent_across_horizon"

        overnight = cls._period_path_value(
            by_period,
            "diagnostic_july",
            "overnight_return",
            "top20",
            "excess_vs_outside",
        )
        entry = cls._period_path_value(
            by_period,
            "diagnostic_july",
            "entry_day_intraday_return",
            "top20",
            "excess_vs_outside",
        )
        early = cls._sum_numbers([
            cls._period_path_value(
                by_period,
                "diagnostic_july",
                "day2_incremental_return",
                "top20",
                "excess_vs_outside",
            ),
            cls._period_path_value(
                by_period,
                "diagnostic_july",
                "day3_incremental_return",
                "top20",
                "excess_vs_outside",
            ),
        ])
        late = cls._sum_numbers([
            cls._period_path_value(
                by_period,
                "diagnostic_july",
                "day4_incremental_return",
                "top20",
                "excess_vs_outside",
            ),
            cls._period_path_value(
                by_period,
                "diagnostic_july",
                "day5_incremental_return",
                "top20",
                "excess_vs_outside",
            ),
        ])
        phases = {
            "overnight": overnight,
            "entry": entry,
            "early": early,
            "late": late,
        }
        negatives = {
            key: abs(value)
            for key, value in phases.items()
            if value is not None and value < 0
        }
        total_negative = sum(negatives.values())
        if total_negative <= 0:
            return "mixed"
        if negatives.get("overnight", 0.0) / total_negative >= 0.50:
            return "overnight_dominated"
        if negatives.get("late", 0.0) / total_negative >= 0.50:
            return "holding_period_concentrated"
        post_entry = sum(
            negatives.get(key, 0.0)
            for key in ("entry", "early", "late")
        )
        if post_entry / total_negative >= 0.65:
            return "post_entry_dominated"
        return "mixed"

    @classmethod
    def choose_research_direction(
        cls,
        *,
        label_alignment_status: str,
        failure_path_status: str,
        alignment_by_period: pd.DataFrame,
        path_by_period: pd.DataFrame,
    ) -> str:
        if (
            label_alignment_status == "inconclusive"
            or failure_path_status == "inconclusive"
        ):
            return "no_new_model_yet"
        if (
            label_alignment_status == "low"
            or failure_path_status == "overnight_dominated"
        ):
            return "executable_label_challenger"
        if failure_path_status == "holding_period_concentrated":
            return "holding_period_and_exit_research"
        if failure_path_status == "persistent_across_horizon":
            return "regime_or_sample_weighting_research"
        full = cls._period_alignment_record(
            alignment_by_period, "full_history", 5
        )
        if (
            label_alignment_status == "high"
            and cls._number(full.get("avg_return_rank_spearman")) is not None
        ):
            return "nonlinear_same_target_candidate"
        if label_alignment_status == "regime_dependent":
            return "regime_or_sample_weighting_research"
        return "no_new_model_yet"

    @staticmethod
    def classify_failure_stage(
        phase_excess: dict[str, float | None],
    ) -> str:
        phases = {
            key: value
            for key, value in phase_excess.items()
            if value is not None and np.isfinite(value)
        }
        if not phases:
            return "mixed"
        if all(phases.get(key, 0.0) < 0 for key in (
            "overnight",
            "entry_day",
            "early_holding",
            "late_holding",
        )):
            return "persistent_failure"
        negatives = {
            key: abs(value)
            for key, value in phases.items()
            if value < 0
        }
        if not negatives:
            return "mixed"
        dominant = max(negatives, key=negatives.get)
        share = negatives[dominant] / sum(negatives.values())
        if share < 0.50:
            return "mixed"
        return {
            "overnight": "overnight_gap_failure",
            "entry_day": "entry_day_failure",
            "early_holding": "early_holding_failure",
            "late_holding": "late_holding_failure",
        }[dominant]

    def _failure_diagnostics_for_date(
        self,
        group: pd.DataFrame,
        row: dict[str, Any],
    ) -> dict[str, Any]:
        def excess(component: str) -> float | None:
            return self._number(
                row.get(f"top20_{component}_excess_vs_outside")
            )

        segments = {
            "overnight": excess("overnight_return"),
            "entry_day": excess("entry_day_intraday_return"),
            "early_holding": self._sum_numbers([
                excess("day2_incremental_return"),
                excess("day3_incremental_return"),
            ]),
            "late_holding": self._sum_numbers([
                excess("day4_incremental_return"),
                excess("day5_incremental_return"),
            ]),
        }
        ordered = [
            ("overnight", segments["overnight"]),
            ("entry_day", segments["entry_day"]),
            ("day2", excess("day2_incremental_return")),
            ("day3", excess("day3_incremental_return")),
            ("day4", excess("day4_incremental_return")),
            ("day5", excess("day5_incremental_return")),
        ]
        running = 0.0
        failure_start = None
        contributions: list[float] = []
        for name, value in ordered:
            if value is None:
                continue
            contributions.append(value)
            running += value
            if failure_start is None and running < 0:
                failure_start = name
        absolute_total = sum(abs(value) for value in contributions)
        positive_share = (
            None
            if absolute_total == 0
            else float(
                sum(value for value in contributions if value > 0)
                / absolute_total
            )
        )
        negative_share = (
            None
            if absolute_total == 0
            else float(
                sum(abs(value) for value in contributions if value < 0)
                / absolute_total
            )
        )

        rank = pd.to_numeric(group["rank"], errors="coerce")
        valid5 = self._boolean(group["validated_5d"])
        top20 = group.loc[rank.le(20)].copy()
        top20_values = pd.to_numeric(
            top20["open_to_close_5d"], errors="coerce"
        ).where(valid5.loc[top20.index], 0.0).fillna(0.0)
        stock_contributions = (top20_values / 20.0).abs()
        largest_symbol = None
        largest_contribution = None
        largest_share = None
        top3_share = None
        contribution_total = float(stock_contributions.sum())
        if not stock_contributions.empty:
            largest_index = stock_contributions.idxmax()
            largest_symbol = str(group.loc[largest_index, "symbol"])
            signed = float(top20_values.loc[largest_index] / 20.0)
            largest_contribution = signed
            if contribution_total > 0:
                largest_share = float(
                    stock_contributions.loc[largest_index]
                    / contribution_total
                )
                top3_share = float(
                    stock_contributions.nlargest(3).sum()
                    / contribution_total
                )
        one_day = excess("open_to_close_1d")
        five_day = excess("open_to_close_5d")
        return {
            "failure_stage": self.classify_failure_stage(segments),
            "failure_start_stage": failure_start,
            "failure_expands_during_holding": (
                None
                if one_day is None or five_day is None
                else bool(five_day < one_day)
            ),
            "positive_contribution_share": positive_share,
            "negative_contribution_share": negative_share,
            "largest_single_stock_symbol": largest_symbol,
            "largest_single_stock_contribution": largest_contribution,
            "largest_single_stock_abs_share": largest_share,
            "top3_single_stock_abs_share": top3_share,
            "extreme_few_stocks_driven": (
                None if top3_share is None else bool(top3_share >= 0.50)
            ),
        }

    def _attach_exposures(
        self,
        paths: pd.DataFrame,
        research: pd.DataFrame,
    ) -> pd.DataFrame:
        date_column = (
            "as_of_date"
            if "as_of_date" in research.columns
            else "prediction_date"
        )
        candidates = list(dict.fromkeys([
            *STYLE_EXPOSURES,
            *RISK_EXPOSURES,
            "sector",
            "industry",
            "sw_industry",
            "sector_name",
        ]))
        columns = [
            date_column,
            "symbol",
            *[value for value in candidates if value in research.columns],
        ]
        exposures = research[columns].copy()
        exposures = exposures.rename(
            columns={date_column: "prediction_date"}
        )
        exposures["prediction_date"] = self._date_text(
            exposures["prediction_date"]
        )
        exposures["symbol"] = exposures["symbol"].astype(str).str.upper()
        exposures = exposures.drop_duplicates(
            ["prediction_date", "symbol"], keep="last"
        )
        return paths.merge(
            exposures,
            on=["prediction_date", "symbol"],
            how="left",
            validate="one_to_one",
        )

    def _sector_summary(self, group: pd.DataFrame) -> str:
        sector_column = next(
            (
                value
                for value in (
                    "sector",
                    "industry",
                    "sw_industry",
                    "sector_name",
                )
                if value in group.columns
            ),
            None,
        )
        if sector_column is None:
            return self._json_text({
                "status": "unavailable",
                "reason": "input dataset has no sector field",
            })
        rank = pd.to_numeric(group["rank"], errors="coerce")
        valid = self._boolean(group["validated_5d"])
        selected = (
            group.loc[rank.le(20) & valid, sector_column]
            .dropna()
            .astype(str)
            .value_counts()
            .sort_index()
        )
        return self._json_text({
            "status": "available",
            "field": sector_column,
            "top20_counts": selected.to_dict(),
        })

    def _numeric_exposure_summary(
        self,
        group: pd.DataFrame,
        columns: Sequence[str],
    ) -> str:
        rank = pd.to_numeric(group["rank"], errors="coerce")
        valid = self._boolean(group["validated_5d"])
        top = group.loc[rank.le(20) & valid]
        outside = group.loc[rank.gt(50) & valid]
        payload: dict[str, Any] = {}
        for column in columns:
            if column not in group.columns:
                continue
            top_mean = self._mean(top[column])
            outside_mean = self._mean(outside[column])
            payload[column] = {
                "top20_mean": top_mean,
                "outside_top50_mean": outside_mean,
                "difference": self._difference(
                    top_mean,
                    outside_mean,
                ),
            }
        return self._json_text({
            "status": "available" if payload else "unavailable",
            "metrics": payload,
        })

    def _component_eligibility(
        self,
        group: pd.DataFrame,
        component: str,
    ) -> pd.Series:
        if component in FIVE_DAY_SEGMENTS:
            return self._boolean(group["validated_5d"])
        if component == "day6_to_day10_incremental_return":
            return self._boolean(group["validated_10d"])
        if component == "open_to_close_1d":
            return self._boolean(group["validated_1d"])
        if component in {"open_to_close_2d", "open_to_close_3d"}:
            return self._boolean(group["validated_3d"])
        if component in {"open_to_close_4d", "open_to_close_5d"}:
            return self._boolean(group["validated_5d"])
        if component == "open_to_close_10d":
            return self._boolean(group["validated_10d"])
        return pd.Series(False, index=group.index, dtype=bool)

    @staticmethod
    def _bucket_masks(group: pd.DataFrame) -> dict[str, pd.Series]:
        rank = pd.to_numeric(group["rank"], errors="coerce")
        maximum = rank.max()
        return {
            "top10": rank.le(10),
            "top20": rank.le(20),
            "top50": rank.le(50),
            "outside_top50": rank.gt(50),
            "bottom20": rank.gt(maximum - 20),
        }

    def _read_research_dataset(self, path: Path) -> pd.DataFrame:
        header = pd.read_csv(path, nrows=0)
        required = {
            "as_of_date",
            "symbol",
            *[
                f"future_top30_{horizon}d"
                for horizon in HORIZONS
            ],
        }
        missing = sorted(required.difference(header.columns))
        if missing:
            raise ValueError(
                f"research dataset missing label columns: {missing}"
            )
        optional = {
            *STYLE_EXPOSURES,
            *RISK_EXPOSURES,
            "sector",
            "industry",
            "sw_industry",
            "sector_name",
        }
        usecols = [
            value
            for value in header.columns
            if value in required or value in optional
        ]
        return pd.read_csv(path, usecols=usecols, low_memory=False)

    @staticmethod
    def _read_outcomes(path: Path) -> pd.DataFrame:
        columns = [
            "prediction_date",
            "symbol",
            "prediction_timing",
            "score",
            "rank",
            "bucket",
            "horizon",
            "entry_date",
            "entry_price",
            "exit_date",
            "exit_price",
            "gross_return",
            "outcome_status",
            "validated_rule_executable",
            "tradability_status",
            "tradability_tier",
            "execution_status",
            "execution_reason",
        ]
        return pd.read_csv(path, usecols=columns, low_memory=False)

    def _load_market(
        self,
        oof: pd.DataFrame,
        market_data_path: Path,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        symbols = sorted(oof["symbol"].astype(str).str.upper().unique())
        dates = pd.DatetimeIndex(
            pd.to_datetime(
                oof["prediction_date"], errors="raise"
            ).dt.normalize().unique()
        ).sort_values()
        repository = LocalMarketDataRepository(
            market_data_path,
            provider=self.config.provider,
            frequency=self.config.frequency,
            adjustment=self.config.adjustment,
        )
        coverage_index, coverage_summary = repository.build_coverage_index(
            symbols,
            start_date=dates.min().date().isoformat(),
            end_date=dates.max().date().isoformat(),
            expected_trading_dates=[
                value.date().isoformat() for value in dates
            ],
        )
        market = repository.load_combined(
            symbols,
            dates.min().date().isoformat(),
            dates.max().date().isoformat(),
        )
        return market, {
            "requested_symbol_count": len(symbols),
            "coverage_index_row_count": int(len(coverage_index)),
            "reader_contract_valid_count": int(
                coverage_index.get(
                    "reader_contract_valid",
                    pd.Series(dtype=bool),
                ).fillna(False).sum()
            ),
            "manifest_available_count": int(
                coverage_index.get(
                    "manifest_status",
                    pd.Series(dtype=str),
                ).eq("available").sum()
            ),
            "loaded_row_count": int(len(market)),
            "loaded_symbol_count": int(
                market["symbol"].nunique() if not market.empty else 0
            ),
            "combined_covered_symbol_count": int(
                coverage_summary["combined_source_coverage"][
                    "covered_symbol_count"
                ]
            ),
        }

    @staticmethod
    def _protected_paths(
        oof_path: Path,
        outcomes_path: Path,
    ) -> list[Path]:
        return [
            oof_path,
            oof_path.with_name("unified_model_evaluation_summary.json"),
            oof_path.with_name("unified_model_evaluation_metadata.json"),
            outcomes_path,
            outcomes_path.with_name("executable_evaluation_summary.json"),
            outcomes_path.with_name("executable_evaluation_metadata.json"),
            outcomes_path.with_name("executable_data_audit.json"),
        ]

    @staticmethod
    def _validate_oof(oof: pd.DataFrame) -> None:
        required = {
            "prediction_date",
            "symbol",
            "prediction_timing",
            "model_score",
            "rank",
            *[f"future_return_{horizon}d" for horizon in HORIZONS],
        }
        missing = sorted(required.difference(oof.columns))
        if missing:
            raise ValueError(f"OOF missing required columns: {missing}")
        if oof.duplicated(["prediction_date", "symbol"]).any():
            raise ValueError("OOF prediction_date + symbol keys are not unique")

    @staticmethod
    def _validate_outcomes(outcomes: pd.DataFrame) -> None:
        required = {
            "prediction_date",
            "symbol",
            "horizon",
            "rank",
            "gross_return",
            "outcome_status",
            "validated_rule_executable",
        }
        missing = sorted(required.difference(outcomes.columns))
        if missing:
            raise ValueError(
                f"Executable outcomes missing required columns: {missing}"
            )
        if outcomes.duplicated(
            ["prediction_date", "symbol", "horizon"]
        ).any():
            raise ValueError("Executable outcome keys are not unique")

    @classmethod
    def _stack_horizon_columns(
        cls,
        frame: pd.DataFrame,
        *,
        date_column: str,
        value_prefix: str,
        output_column: str,
    ) -> pd.DataFrame:
        source = frame.copy()
        source[date_column] = cls._date_text(source[date_column])
        source["symbol"] = source["symbol"].astype(str).str.upper()
        if source.duplicated([date_column, "symbol"]).any():
            raise ValueError(
                f"duplicate source label key: {date_column} + symbol"
            )
        rows = []
        for horizon in HORIZONS:
            column = f"{value_prefix}{horizon}d"
            if column not in source.columns:
                raise ValueError(f"missing source label column: {column}")
            part = source[[date_column, "symbol", column]].copy()
            part = part.rename(columns={
                date_column: "prediction_date",
                column: output_column,
            })
            part["horizon"] = horizon
            rows.append(part)
        return pd.concat(rows, ignore_index=True)

    @staticmethod
    def _future_date_maps(
        prediction_dates: pd.DatetimeIndex,
        calendar: pd.DatetimeIndex,
        *,
        max_offset: int,
    ) -> dict[int, dict[pd.Timestamp, pd.Timestamp]]:
        normalized_calendar = pd.DatetimeIndex(calendar).normalize()
        maps: dict[int, dict[pd.Timestamp, pd.Timestamp]] = {
            offset: {} for offset in range(max_offset + 1)
        }
        for raw_date in prediction_dates:
            prediction_date = pd.Timestamp(raw_date).normalize()
            maps[0][prediction_date] = prediction_date
            start = int(
                normalized_calendar.searchsorted(
                    prediction_date,
                    side="right",
                )
            )
            for offset in range(1, max_offset + 1):
                position = start + offset - 1
                maps[offset][prediction_date] = (
                    normalized_calendar[position]
                    if position < len(normalized_calendar)
                    else pd.NaT
                )
        return maps

    def period_scopes(
        self,
        dates: pd.DatetimeIndex,
    ) -> dict[str, pd.DatetimeIndex]:
        ordered = pd.DatetimeIndex(dates).drop_duplicates().sort_values()
        pre_july = ordered[
            ordered <= pd.Timestamp(self.config.pre_july_history_end)
        ]
        scopes = {
            "full_history": ordered,
            "pre_july_history": pre_july,
            "pre_design_history": pre_july,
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
                (
                    ordered
                    >= pd.Timestamp(self.config.diagnostic_july_start)
                )
                & (
                    ordered
                    <= pd.Timestamp(self.config.diagnostic_july_end)
                )
            ],
            "last_20_trading_days": ordered[-20:],
            "last_40_trading_days": ordered[-40:],
            "last_60_trading_days": ordered[-60:],
        }
        return scopes

    @staticmethod
    def _period_alignment_record(
        frame: pd.DataFrame,
        period: str,
        horizon: int,
    ) -> dict[str, Any]:
        if frame.empty:
            return {}
        selected = frame.loc[
            frame["period"].eq(period)
            & pd.to_numeric(
                frame["horizon"], errors="coerce"
            ).eq(horizon)
        ]
        return {} if selected.empty else selected.iloc[0].to_dict()

    @classmethod
    def _period_path_record(
        cls,
        frame: pd.DataFrame,
        period: str,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for component in PATH_COMPONENTS:
            result[component] = {
                "date_count": cls._period_path_value(
                    frame,
                    period,
                    component,
                    "top20",
                    "date_count",
                ),
                "top20_average_return": cls._period_path_value(
                    frame,
                    period,
                    component,
                    "top20",
                    "average_return",
                ),
                "top20_excess_vs_outside": cls._period_path_value(
                    frame,
                    period,
                    component,
                    "top20",
                    "excess_vs_outside",
                ),
                "positive_excess_rate": cls._period_path_value(
                    frame,
                    period,
                    component,
                    "top20",
                    "positive_excess_rate",
                ),
                "top_bottom_spread": cls._period_path_value(
                    frame,
                    period,
                    component,
                    "top20",
                    "top_bottom_spread",
                ),
            }
        return result

    @staticmethod
    def _period_path_value(
        frame: pd.DataFrame,
        period: str,
        component: str,
        bucket: str,
        field: str,
    ) -> float | int | None:
        if frame.empty:
            return None
        selected = frame.loc[
            frame["period"].eq(period)
            & frame["component"].eq(component)
            & frame["bucket"].eq(bucket)
        ]
        if selected.empty:
            return None
        value = selected.iloc[0].get(field)
        if field == "date_count":
            return int(value)
        return ExecutableLabelDiagnostics._number(value)

    @staticmethod
    def _rank_correlation(
        left: pd.Series,
        right: pd.Series,
    ) -> float | None:
        valid = pd.to_numeric(left, errors="coerce").notna() & pd.to_numeric(
            right, errors="coerce"
        ).notna()
        if int(valid.sum()) < 2:
            return None
        left_rank = pd.to_numeric(left.loc[valid], errors="coerce").rank(
            method="average"
        )
        right_rank = pd.to_numeric(right.loc[valid], errors="coerce").rank(
            method="average"
        )
        value = left_rank.corr(right_rank)
        return None if pd.isna(value) else float(value)

    @staticmethod
    def _date_text(series: pd.Series) -> pd.Series:
        return pd.to_datetime(series, errors="raise").dt.strftime("%Y-%m-%d")

    @staticmethod
    def _boolean(series: pd.Series) -> pd.Series:
        if series.empty:
            return pd.Series(False, index=series.index, dtype=bool)
        text = series.astype(str).str.strip().str.lower()
        return text.isin({"true", "1", "1.0", "yes"})

    @staticmethod
    def _number(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return None if not np.isfinite(number) else number

    @classmethod
    def _mean(cls, values: Iterable[Any]) -> float | None:
        source = (
            values
            if isinstance(values, pd.Series)
            else pd.Series(list(values))
        )
        numeric = pd.to_numeric(source, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.mean())

    @classmethod
    def _positive_rate(cls, values: Iterable[Any]) -> float | None:
        source = (
            values
            if isinstance(values, pd.Series)
            else pd.Series(list(values))
        )
        numeric = pd.to_numeric(source, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.gt(0).mean())

    @staticmethod
    def _difference(
        left: float | None,
        right: float | None,
    ) -> float | None:
        return (
            None
            if left is None or right is None
            else float(left - right)
        )

    @classmethod
    def _sum_numbers(
        cls,
        values: Iterable[Any],
    ) -> float | None:
        numbers = [cls._number(value) for value in values]
        valid = [value for value in numbers if value is not None]
        return None if not valid else float(sum(valid))

    @staticmethod
    def _json_text(payload: dict[str, Any]) -> str:
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
