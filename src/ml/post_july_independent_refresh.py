"""Versioned, research-only extension of the frozen July Baseline.

The July 2026 Baseline is an immutable historical segment.  This module never
refits or rewrites that segment: it copies a verified daily working dataset to
a versioned snapshot, checks frozen keyed parity by direct reference, and fits
only prediction months after the frozen OOF boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.ml.baseline_failure_opportunity_diagnostics import (
    CONTEXT_SOURCE_COLUMNS,
    BaselineFailureOpportunityDiagnostics,
)
from src.ml.daily_dataset_refresh import (
    DailyDatasetRefreshError,
    inspect_label_maturity,
    label_columns_for_frame,
    label_transition_audit,
    merge_daily_dataset_segments,
)
from src.ml.executable_evaluation import HORIZONS
from src.ml.executable_outcome_reconciliation import (
    build_evaluator_from_metadata,
    build_market_snapshot_contract,
    validate_frozen_contract_manifest,
)
from src.ml.ml_preprocess import MLPreprocessor
from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    feature_columns_sha256,
    file_sha256,
    pipeline_model_parameters,
)
from src.ml.unified_model_evaluation import (
    REQUIRED_TOP_K,
    UnifiedEvaluationConfig,
    UnifiedModelEvaluator,
)
from src.ml.walk_forward import mature_training_mask, normalized_trading_dates


POST_JULY_REFRESH_VERSION = "post_july_independent_refresh_v1"
FROZEN_DATASET_SHA256 = (
    "33e0876431beb10cfc94d22f1f73c2ff79352aada28029f21dde9662083f550f"
)
FROZEN_BASELINE_OOF_SHA256 = (
    "ce6b1c3eb917a7d491c9260efed2d57d72d30f2130cf690dd5ffb7cc67f07575"
)
DEFAULT_TARGET_DATE = "2026-08-14"
DEFAULT_WORKING_DATASET = (
    "data/ml/daily_refresh/"
    "ml_research_dataset_liquid500_context_relative_daily_20260814.csv"
)
DEFAULT_FROZEN_DATASET = (
    "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv"
)
DEFAULT_FROZEN_OOF = "data/ml/evaluation/unified_oof_predictions.csv"
DEFAULT_FROZEN_METADATA = (
    "data/ml/evaluation/unified_model_evaluation_metadata.json"
)
DEFAULT_FROZEN_SUMMARY = (
    "data/ml/evaluation/unified_model_evaluation_summary.json"
)
DEFAULT_EXECUTABLE_DIR = (
    "data/ml/executable_evaluation_runs/month_end_20260731_contract_a"
)
DEFAULT_CACHE_DIR = "data/ml/cache/baostock/1d/qfq"
DEFAULT_JULY_ARCHIVE_MANIFEST = (
    "data/research_state/july_2026_research_archive_manifest.json"
)
DEFAULT_GATE_CLOSEOUT_MANIFEST = (
    "data/research_state/opportunity_gate_v1_closeout_manifest.json"
)
DEFAULT_GATE_RESULT_DIR = "data/ml/exposure_research/opportunity_gate_v1"
DEFAULT_GATE_FAILURE_DIAGNOSTIC_DIR = (
    "data/ml/exposure_research/opportunity_gate_v1_failure_diagnostics"
)
MINIMUM_MATURE_5D_DATES_FOR_STABILITY_REVIEW = 10
OOF_KEY_COLUMNS = ("prediction_date", "symbol", "prediction_timing")


class PostJulyIndependentRefreshError(RuntimeError):
    """Raised when the frozen or post-July extension contract is not met."""


@dataclass(frozen=True)
class PostJulyIndependentRefreshConfig:
    target_date: str = DEFAULT_TARGET_DATE
    working_dataset_path: str | Path = DEFAULT_WORKING_DATASET
    frozen_dataset_path: str | Path = DEFAULT_FROZEN_DATASET
    frozen_oof_path: str | Path = DEFAULT_FROZEN_OOF
    frozen_metadata_path: str | Path = DEFAULT_FROZEN_METADATA
    frozen_summary_path: str | Path = DEFAULT_FROZEN_SUMMARY
    executable_contract_dir: str | Path = DEFAULT_EXECUTABLE_DIR
    canonical_cache_dir: str | Path = DEFAULT_CACHE_DIR
    output_dir: str | Path | None = None
    expected_frozen_dataset_sha256: str | None = FROZEN_DATASET_SHA256
    expected_frozen_oof_sha256: str | None = FROZEN_BASELINE_OOF_SHA256
    expected_feature_count: int = 72
    minimum_symbols: int = 60

    @property
    def resolved_output_dir(self) -> Path:
        if self.output_dir is not None:
            return Path(self.output_dir)
        stamp = pd.Timestamp(self.target_date).strftime("%Y%m%d")
        return Path("data/ml/post_july_refresh") / stamp

    def validate(self) -> None:
        try:
            pd.Timestamp(self.target_date)
        except (TypeError, ValueError) as exc:
            raise PostJulyIndependentRefreshError(
                "target_date must be a valid YYYY-MM-DD date"
            ) from exc
        if self.expected_feature_count <= 0:
            raise PostJulyIndependentRefreshError(
                "expected_feature_count must be positive"
            )
        if self.minimum_symbols <= 0:
            raise PostJulyIndependentRefreshError(
                "minimum_symbols must be positive"
            )


class PostJulyIndependentRefresh:
    """Build one isolated post-July Baseline extension from frozen contracts."""

    PROTECTED_ARTIFACT_PATHS = (
        Path(DEFAULT_JULY_ARCHIVE_MANIFEST),
        Path(DEFAULT_GATE_CLOSEOUT_MANIFEST),
        Path(DEFAULT_GATE_RESULT_DIR),
        Path(DEFAULT_GATE_FAILURE_DIAGNOSTIC_DIR),
    )

    OUTPUT_NAMES = {
        "dataset": (
            "dataset/ml_research_dataset_post_july_{stamp}.csv"
        ),
        "dataset_manifest": "dataset/dataset_manifest.json",
        "oof": "baseline/post_july_oof_predictions.csv",
        "overlap_parity": "baseline/overlap_parity_report.json",
        "historical_training_input_parity": (
            "baseline/historical_training_input_parity.json"
        ),
        "baseline_metadata": "baseline/baseline_extension_metadata.json",
        "outcomes": "executable/executable_outcomes.csv",
        "executable_parity": "executable/executable_parity_report.json",
        "executable_metadata": "executable/executable_metadata.json",
        "daily_metrics": "analysis/post_july_daily_metrics.csv",
        "topk_summary": "analysis/post_july_topk_summary.csv",
        "market_opportunity": "analysis/post_july_market_opportunity.csv",
        "comparison": "analysis/july_vs_post_july_descriptive.csv",
        "maturity": "analysis/maturity_summary.json",
        "spec": "post_july_independent_refresh_spec.json",
        "summary": "post_july_independent_refresh_summary.json",
        "metadata": "post_july_independent_refresh_metadata.json",
    }

    def __init__(
        self,
        config: PostJulyIndependentRefreshConfig | None = None,
    ) -> None:
        self.config = config or PostJulyIndependentRefreshConfig()
        self.config.validate()
        self.preprocessor = MLPreprocessor()

    def run(self) -> dict[str, Any]:
        output = self.config.resolved_output_dir
        if output.exists():
            raise FileExistsError(
                "post-July refresh output directory already exists; create a "
                "new versioned target directory instead of overwriting it"
            )

        staging = self._create_staging_directory(output)
        paths = self._paths(staging)
        committed = False
        try:
            input_paths = self._input_paths()
            self._require_files(input_paths)
            archive_boundaries = self._validate_archived_research_boundaries()
            protected_paths = self._protected_paths(input_paths)
            protected_before = self._hashes(protected_paths)

            frozen_dataset = UnifiedModelEvaluator.read_research_csv(
                input_paths["frozen_dataset"]
            )
            frozen_oof = pd.read_csv(input_paths["frozen_oof"], low_memory=False)
            frozen_metadata = self._read_json(input_paths["frozen_metadata"])
            frozen_summary = self._read_json(input_paths["frozen_summary"])
            working_metadata = self._read_json(
                input_paths["working_dataset_metadata"]
            )
            frozen = self._validate_frozen_contract(
                frozen_dataset,
                frozen_oof,
                frozen_metadata,
                frozen_summary,
                protected_before,
            )

            working = UnifiedModelEvaluator.read_research_csv(
                input_paths["working_dataset"]
            )
            snapshot = self._snapshot_contract(working, frozen, working_metadata)
            authoritative_training, training_input_parity = (
                self._authoritative_training_frame(working, frozen)
            )
            post_oof, window_audit = self._build_post_july_oof(
                working,
                frozen,
                authoritative_training,
            )
            overlap_parity = self._frozen_oof_reference(frozen_oof, frozen)
            if not overlap_parity["frozen_oof_integrity_passed"]:
                raise PostJulyIndependentRefreshError(
                    "frozen OOF direct-reference integrity failed; post-July "
                    "performance is blocked"
                )

            executable = self._build_executable_extension(
                post_oof,
                frozen,
                input_paths,
            )
            maturity = self._maturity_summary(
                post_oof,
                frozen["symbols"],
                maximum_mature_dates=snapshot["safe_label_frontier_by_horizon"],
            )
            combined_outcomes = pd.concat(
                [frozen["frozen_outcomes"], executable["outcomes"]],
                ignore_index=True,
                sort=False,
            )
            continuous_executable = frozen["contract_evaluator"].evaluate_by_date(
                combined_outcomes.copy()
            )
            daily = self._post_daily_metrics(post_oof, maturity, frozen)
            daily = self._merge_executable_daily(
                daily,
                continuous_executable,
                post_dates=set(post_oof["prediction_date"].astype(str)),
            )
            maturity["executable_by_horizon"] = executable["maturity_by_horizon"]
            topk = self._topk_summary(daily)
            market = self._market_opportunity(working, post_oof, maturity)
            comparison = self._july_comparison(
                frozen_oof,
                post_oof,
                continuous_executable,
                frozen,
                maturity,
            )

            checkpoint_status = "early_independent_checkpoint"
            formal_allowed = False
            spec = self._spec(frozen, snapshot)
            summary = {
            "refresh_version": POST_JULY_REFRESH_VERSION,
            "research_only": True,
            "checkpoint_status": checkpoint_status,
            "mature_5d_date_count": maturity["by_horizon"]["5"][
                "mature_date_count"
            ],
            "minimum_mature_5d_dates_for_stability_review": (
                MINIMUM_MATURE_5D_DATES_FOR_STABILITY_REVIEW
            ),
            "formal_stability_decision_allowed": formal_allowed,
            "sample_size_warning": True,
            "frozen_oof_integrity_passed": overlap_parity[
                "frozen_oof_integrity_passed"
            ],
            "historical_training_input_parity_passed": training_input_parity[
                "parity_passed"
            ],
            "feature_parity_passed": training_input_parity[
                "feature_parity_passed"
            ],
            "committed_label_transition_passed": training_input_parity[
                "committed_label_transition_passed"
            ],
            "candidate_label_source_drift_detected": training_input_parity[
                "candidate_label_source_drift_detected"
            ],
            "target_maturity_audit": training_input_parity[
                "target_maturity_audit"
            ],
            "executable_contract_a_static_integrity_passed": executable[
                "parity_report"
            ]["historical_contract_a_static_integrity_passed"],
            "post_july_prediction_date_count": int(
                post_oof["prediction_date"].nunique()
            ),
            "post_july_prediction_date_min": self._date_min(post_oof),
            "post_july_prediction_date_max": self._date_max(post_oof),
            "maturity_summary": maturity,
            "july_vs_post_july_descriptive": self._records(comparison),
            "archived_research_boundaries_validated": archive_boundaries,
            "model_change_performed": False,
            "feature_change_performed": False,
            "target_change_performed": False,
            "gate_change_performed": False,
            "challenger_created": False,
            "registry_write_performed": False,
            "production_write_performed": False,
            "recommendation_write_performed": False,
            "position_write_performed": False,
            "network_access_used": False,
            }
            baseline_metadata = {
            "refresh_version": POST_JULY_REFRESH_VERSION,
            "extension_method": (
                "immutable frozen historical OOF plus new monthly expanding "
                "Logistic windows after the frozen prediction-date boundary"
            ),
            "frozen_historical_oof_reference": overlap_parity,
            "historical_training_input_parity": training_input_parity,
            "baseline_contract": frozen["contract"],
            "post_july_window_audit": window_audit,
            "post_july_oof_row_count": int(len(post_oof)),
            "post_july_oof_duplicate_key_count": int(
                post_oof.duplicated(list(OOF_KEY_COLUMNS)).sum()
            ),
            "model_change_performed": False,
            "feature_change_performed": False,
            "target_change_performed": False,
            "research_only": True,
            }
            executable_metadata = {
            "refresh_version": POST_JULY_REFRESH_VERSION,
            "reference_contract_a": executable["parity_report"],
            "extension_market_contract": executable["market_contract"],
            "provider": frozen["executable_metadata"].get("provider"),
            "frequency": frozen["executable_metadata"].get("frequency"),
            "adjustment": frozen["executable_metadata"].get("adjustment"),
            "cost_config": frozen["executable_metadata"].get("cost_config"),
            "tradability_rule_version": frozen["executable_metadata"].get(
                "tradability_rule_version"
            ),
            "authoritative_research_execution_tier": frozen[
                "executable_metadata"
            ].get("authoritative_research_execution_tier"),
            "primary_portfolio_policy": frozen["executable_metadata"].get(
                "primary_portfolio_policy"
            ),
            "outcome_maturity_by_horizon": executable["maturity_by_horizon"],
            "research_only": True,
            }
            metadata = {
            "refresh_version": POST_JULY_REFRESH_VERSION,
            "input_hashes_before": protected_before,
            "archived_research_boundaries_validated": archive_boundaries,
            "snapshot": snapshot,
            "baseline_extension": baseline_metadata,
            "executable_extension": executable_metadata,
            "output_files": {
                key: str(path) for key, path in self._paths().items()
            },
            "research_only": True,
            "network_access_used": False,
            "model_training_scope": "post_july_prediction_dates_only",
            "historical_oof_refit_performed": False,
            "registry_write_performed": False,
            "production_write_performed": False,
            "recommendation_write_performed": False,
            "position_write_performed": False,
            }

            self._write_snapshot(input_paths["working_dataset"], paths["dataset"])
            if file_sha256(paths["dataset"]) != snapshot["output_sha256"]:
                raise PostJulyIndependentRefreshError(
                    "versioned Dataset snapshot SHA256 does not match its source"
                )
            atomic_write_json(paths["dataset_manifest"], snapshot)
            atomic_write_csv(paths["oof"], post_oof)
            atomic_write_json(paths["overlap_parity"], overlap_parity)
            atomic_write_json(
                paths["historical_training_input_parity"], training_input_parity
            )
            atomic_write_json(paths["baseline_metadata"], baseline_metadata)
            atomic_write_csv(paths["outcomes"], executable["outcomes"])
            atomic_write_json(paths["executable_parity"], executable["parity_report"])
            atomic_write_json(paths["executable_metadata"], executable_metadata)
            atomic_write_csv(paths["daily_metrics"], daily)
            atomic_write_csv(paths["topk_summary"], topk)
            atomic_write_csv(paths["market_opportunity"], market)
            atomic_write_csv(paths["comparison"], comparison)
            atomic_write_json(paths["maturity"], maturity)
            atomic_write_json(paths["spec"], spec)
            atomic_write_json(paths["summary"], summary)

            protected_after = self._hashes(protected_paths)
            if protected_before != protected_after:
                raise PostJulyIndependentRefreshError(
                    "a frozen input changed during the post-July refresh"
                )
            metadata["input_hashes_after"] = protected_after
            metadata["protected_inputs_unchanged"] = True
            metadata["output_hashes"] = {
                key: file_sha256(path)
                for key, path in paths.items()
                if key != "metadata" and path.is_file()
            }
            atomic_write_json(paths["metadata"], metadata)
            self._validate_staged_output(paths, snapshot["output_sha256"])
            self._commit_staging_directory(staging, output)
            committed = True
            return {
                "summary": summary,
                "metadata": metadata,
                "paths": self._paths(),
                "post_oof": post_oof,
                "outcomes": executable["outcomes"],
            }
        finally:
            if not committed and staging.exists():
                shutil.rmtree(staging)

    def _paths(self, output: Path | None = None) -> dict[str, Path]:
        output = output or self.config.resolved_output_dir
        stamp = pd.Timestamp(self.config.target_date).strftime("%Y%m%d")
        return {
            key: output / name.format(stamp=stamp)
            for key, name in self.OUTPUT_NAMES.items()
        }

    @staticmethod
    def _create_staging_directory(output: Path) -> Path:
        output.parent.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(
            prefix=f".{output.name}.staging_",
            dir=output.parent,
        ))

    @staticmethod
    def _commit_staging_directory(staging: Path, output: Path) -> None:
        if output.exists():
            raise FileExistsError(
                "post-July refresh output directory appeared during execution; "
                "refusing to overwrite it"
            )
        os.replace(staging, output)

    @staticmethod
    def _validate_staged_output(
        paths: dict[str, Path],
        expected_dataset_sha256: str,
    ) -> None:
        missing = sorted(key for key, path in paths.items() if not path.is_file())
        if missing:
            raise PostJulyIndependentRefreshError(
                "staged output is incomplete: " + ", ".join(missing)
            )
        if file_sha256(paths["dataset"]) != expected_dataset_sha256:
            raise PostJulyIndependentRefreshError(
                "staged Dataset snapshot SHA256 does not match its source"
            )
        oof = pd.read_csv(paths["oof"], low_memory=False)
        if oof.duplicated(list(OOF_KEY_COLUMNS)).any():
            raise PostJulyIndependentRefreshError(
                "staged post-July OOF contains duplicate prediction keys"
            )
        metadata = PostJulyIndependentRefresh._read_json(paths["metadata"])
        declared = dict(metadata.get("output_hashes") or {})
        for key, expected in declared.items():
            if key not in paths or not isinstance(expected, str):
                raise PostJulyIndependentRefreshError(
                    "staged output metadata has an invalid output hash record"
                )
            if file_sha256(paths[key]) != expected:
                raise PostJulyIndependentRefreshError(
                    "staged output hash does not match metadata: " + key
                )

    def _input_paths(self) -> dict[str, Path]:
        executable = Path(self.config.executable_contract_dir)
        working_dataset = Path(self.config.working_dataset_path)
        return {
            "working_dataset": working_dataset,
            "working_dataset_metadata": Path(str(working_dataset) + ".meta.json"),
            "frozen_dataset": Path(self.config.frozen_dataset_path),
            "frozen_oof": Path(self.config.frozen_oof_path),
            "frozen_metadata": Path(self.config.frozen_metadata_path),
            "frozen_summary": Path(self.config.frozen_summary_path),
            "frozen_outcomes": executable / "executable_symbol_outcomes.csv",
            "executable_metadata": executable / "executable_evaluation_metadata.json",
            "executable_audit": executable / "executable_data_audit.json",
            "executable_manifest": executable / "executable_contract_manifest.json",
            "market_source_manifest": executable / "executable_market_source_manifest.csv",
        }

    def _protected_paths(self, input_paths: dict[str, Path]) -> list[Path]:
        """Hash inputs plus frozen archive and closed Gate evidence.

        ``current_research_state.md`` is intentionally absent: the July archive
        names it a mutable live reference.  The archive manifest, Gate closeout,
        and every file under the two formal Gate directories are immutable for
        this extension and must remain byte-identical during a run.
        """
        protected = set(input_paths.values())
        for path in self.PROTECTED_ARTIFACT_PATHS:
            if path.is_file():
                protected.add(path)
                if path.name == "july_2026_research_archive_manifest.json":
                    protected.update(self._archive_immutable_paths(path))
            elif path.is_dir():
                protected.update(item for item in path.rglob("*") if item.is_file())
            else:
                raise FileNotFoundError(
                    "protected artifact is missing: " + str(path)
                )
        return sorted(protected, key=lambda item: str(item))

    def _validate_archived_research_boundaries(self) -> dict[str, Any]:
        """Require the existing read-only archive and Gate closeout checks."""
        reports: dict[str, Any] = {}
        for path in self.PROTECTED_ARTIFACT_PATHS:
            if path.name == "july_2026_research_archive_manifest.json":
                from src.research.july_research_archive import (
                    verify_july_2026_research_archive,
                )

                report = verify_july_2026_research_archive(path)
                reports["july_archive"] = report
                if not report.get("archive_ready"):
                    raise PostJulyIndependentRefreshError(
                        "July 2026 research archive validation failed"
                    )
            elif path.name == "opportunity_gate_v1_closeout_manifest.json":
                from src.research.opportunity_gate_closeout import (
                    verify_opportunity_gate_v1_closeout,
                )

                report = verify_opportunity_gate_v1_closeout(path)
                reports["opportunity_gate_closeout"] = report
                if not report.get("closeout_ready"):
                    raise PostJulyIndependentRefreshError(
                        "Opportunity Gate v1 closeout validation failed"
                    )
        return reports

    @staticmethod
    def _archive_immutable_paths(manifest_path: Path) -> set[Path]:
        """Extract immutable file records without changing archive semantics."""
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PostJulyIndependentRefreshError(
                "cannot read July archive protected-artifact manifest"
            ) from exc
        paths: set[Path] = set()

        def visit(value: Any) -> None:
            if isinstance(value, dict):
                is_mutable = bool(
                    value.get("mutable_reference")
                    or value.get("live_reference")
                    or value.get("reference_type") == "mutable_reference"
                )
                candidate = value.get("path")
                if (
                    not is_mutable
                    and isinstance(candidate, str)
                    and isinstance(value.get("sha256"), str)
                ):
                    paths.add(Path(candidate))
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        visit(manifest)
        missing = sorted(str(path) for path in paths if not path.is_file())
        if missing:
            raise FileNotFoundError(
                "July archive immutable artifact is missing: " + ", ".join(missing)
            )
        return paths

    @staticmethod
    def _require_files(paths: dict[str, Path]) -> None:
        missing = sorted(key for key, path in paths.items() if not path.is_file())
        if missing:
            raise FileNotFoundError(
                "post-July refresh inputs are missing: " + ", ".join(missing)
            )

    def _validate_frozen_contract(
        self,
        frozen_dataset: pd.DataFrame,
        frozen_oof: pd.DataFrame,
        metadata: dict[str, Any],
        summary: dict[str, Any],
        hashes: dict[str, str],
    ) -> dict[str, Any]:
        dataset_path = Path(self.config.frozen_dataset_path)
        oof_path = Path(self.config.frozen_oof_path)
        if (
            self.config.expected_frozen_dataset_sha256 is not None
            and hashes[str(dataset_path)] != self.config.expected_frozen_dataset_sha256
        ):
            raise PostJulyIndependentRefreshError("frozen Dataset SHA256 mismatch")
        if (
            self.config.expected_frozen_oof_sha256 is not None
            and hashes[str(oof_path)] != self.config.expected_frozen_oof_sha256
        ):
            raise PostJulyIndependentRefreshError("frozen Baseline OOF SHA256 mismatch")
        required_oof = {
            *OOF_KEY_COLUMNS,
            "model_score",
            "rank",
            "feature_cutoff_date",
            "walk_forward_window_id",
            "target",
            "model_type",
        }
        missing = sorted(required_oof.difference(frozen_oof.columns))
        if missing:
            raise PostJulyIndependentRefreshError(
                "frozen OOF missing required columns: " + ", ".join(missing)
            )
        if frozen_oof.duplicated(list(OOF_KEY_COLUMNS)).any():
            raise PostJulyIndependentRefreshError(
                "frozen OOF has duplicate prediction keys"
            )
        dataset_dates = pd.to_datetime(
            frozen_dataset["as_of_date"], errors="coerce"
        ).dropna()
        oof_dates = pd.to_datetime(
            frozen_oof["prediction_date"], errors="coerce"
        ).dropna()
        if dataset_dates.empty or oof_dates.empty:
            raise PostJulyIndependentRefreshError(
                "frozen Dataset or OOF has no valid dates"
            )
        dataset_max = dataset_dates.max().date().isoformat()
        oof_max = oof_dates.max().date().isoformat()
        signature = dict(metadata.get("dataset_signature") or {})
        checks = {
            "dataset_max_matches_metadata": (
                dataset_max == signature.get("dataset_max_date")
            ),
            "dataset_max_matches_oof_max": dataset_max == oof_max,
            "dataset_hash_matches_metadata": (
                hashes[str(dataset_path)] == signature.get("dataset_hash")
            ),
            "target_matches": metadata.get("target") == "future_top30_5d",
            "model_type_matches": metadata.get("model_type") == "logistic",
            "prediction_timing_matches": (
                metadata.get("prediction_timing") == "after_close"
            ),
            "feature_count_matches": (
                int(metadata.get("feature_count", -1))
                == self.config.expected_feature_count
            ),
            "summary_is_research_only": bool(summary.get("research_only")),
        }
        failed = sorted(name for name, passed in checks.items() if not passed)
        if failed:
            raise PostJulyIndependentRefreshError(
                "frozen Baseline contract mismatch: " + ", ".join(failed)
            )
        symbols = tuple(sorted(frozen_oof["symbol"].astype(str).str.upper().unique()))
        if not symbols:
            raise PostJulyIndependentRefreshError("frozen OOF has no symbols")
        features = self._ordered_features(metadata)
        if len(features) != self.config.expected_feature_count:
            raise PostJulyIndependentRefreshError(
                "frozen ordered feature contract does not match expected feature count"
            )
        if frozen_oof["target"].dropna().astype(str).nunique() != 1:
            raise PostJulyIndependentRefreshError("frozen OOF target is not unique")
        if set(frozen_oof["target"].dropna().astype(str)) != {"future_top30_5d"}:
            raise PostJulyIndependentRefreshError("frozen OOF target mismatch")
        if set(frozen_oof["model_type"].dropna().astype(str)) != {"logistic"}:
            raise PostJulyIndependentRefreshError("frozen OOF model type mismatch")

        executable_metadata = self._read_json(
            Path(self.config.executable_contract_dir)
            / "executable_evaluation_metadata.json"
        )
        manifest = self._read_json(
            Path(self.config.executable_contract_dir)
            / "executable_contract_manifest.json"
        )
        # This validates the immutable Contract A files and their declared market
        # hash. It intentionally does not claim that a later cache snapshot is
        # the historical July market snapshot.
        frozen_contract = validate_frozen_contract_manifest(
            Path(self.config.executable_contract_dir)
            / "executable_contract_manifest.json",
            outcomes_path=Path(self.config.executable_contract_dir)
            / "executable_symbol_outcomes.csv",
            metadata_path=Path(self.config.executable_contract_dir)
            / "executable_evaluation_metadata.json",
            audit_path=Path(self.config.executable_contract_dir)
            / "executable_data_audit.json",
            baseline_oof_path=oof_path,
            current_market_data_hash=manifest.get("market_data_hash"),
        )
        if not frozen_contract["frozen_outcomes_contract_valid"]:
            raise PostJulyIndependentRefreshError(
                "Frozen Executable Contract A immutable integrity failed: "
                + ", ".join(frozen_contract["validation_errors"])
            )
        replay = build_evaluator_from_metadata(
            executable_metadata,
            allow_legacy_best_effort=False,
        )
        if not replay.report["stored_contract_replayable"]:
            raise PostJulyIndependentRefreshError(
                "Frozen Executable Contract A metadata is not replayable"
            )
        outcomes = pd.read_csv(
            Path(self.config.executable_contract_dir)
            / "executable_symbol_outcomes.csv",
            low_memory=False,
        )
        frozen_alignment = BaselineFailureOpportunityDiagnostics.validate_outcome_alignment(
            frozen_oof,
            outcomes,
        )
        return {
            "dataset_max_date": dataset_max,
            "oof_max_prediction_date": oof_max,
            "frozen_dataset": frozen_dataset,
            "frozen_oof_sha256": hashes[str(oof_path)],
            "symbols": symbols,
            "fixed_universe_hash": self._stable_list_hash(symbols),
            "feature_columns": features,
            "feature_columns_hash": feature_columns_sha256(features),
            "metadata": metadata,
            "summary": summary,
            "contract": {
                "target": "future_top30_5d",
                "model_type": "logistic",
                "prediction_timing": "after_close",
                "feature_count": len(features),
                "feature_columns": features,
                "initial_train_end": (metadata.get("oof_config") or {}).get(
                    "initial_train_end"
                ),
                "min_train_samples": (metadata.get("oof_config") or {}).get(
                    "min_train_samples"
                ),
                "minimum_symbols": (metadata.get("oof_config") or {}).get(
                    "minimum_symbols"
                ),
                "purge_method": metadata.get("purge_method"),
                "purge_version": metadata.get("purge_version"),
                "logistic_parameters": self._frozen_model_parameters(metadata),
            },
            "frozen_outcomes": outcomes,
            "frozen_outcome_alignment": frozen_alignment,
            "frozen_contract": frozen_contract,
            "executable_metadata": executable_metadata,
            "contract_evaluator": replay.evaluator,
            "replay_bundle": replay,
        }

    @staticmethod
    def _ordered_features(metadata: dict[str, Any]) -> list[str]:
        windows = [
            item for item in (metadata.get("walk_forward_windows") or [])
            if item.get("status") == "trained"
        ]
        window_features = [
            [str(value) for value in item.get("feature_columns") or []]
            for item in windows
            if item.get("feature_columns")
        ]
        if window_features:
            expected = window_features[0]
            if any(values != expected for values in window_features[1:]):
                raise PostJulyIndependentRefreshError(
                    "frozen walk-forward windows do not share one ordered feature list"
                )
            return expected
        return [str(value) for value in metadata.get("feature_columns") or []]

    @staticmethod
    def _frozen_model_parameters(metadata: dict[str, Any]) -> dict[str, Any]:
        windows = [
            item for item in (metadata.get("walk_forward_windows") or [])
            if item.get("status") == "trained" and item.get("model_parameters")
        ]
        return dict(windows[-1].get("model_parameters") or {}) if windows else dict(
            metadata.get("logistic_parameters") or {}
        )

    def _snapshot_contract(
        self,
        working: pd.DataFrame,
        frozen: dict[str, Any],
        working_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        required = {"as_of_date", "symbol", "future_top30_5d", *HORIZONS}
        missing = sorted(
            column
            for column in required
            if isinstance(column, str) and column not in working.columns
        )
        # Horizon values are converted to their actual Dataset columns below.
        horizon_missing = [
            f"future_return_{horizon}d"
            for horizon in HORIZONS
            if f"future_return_{horizon}d" not in working.columns
        ]
        missing = sorted(set(missing + horizon_missing))
        if missing:
            raise PostJulyIndependentRefreshError(
                "working Dataset missing required columns: " + ", ".join(missing)
            )
        dates = pd.to_datetime(working["as_of_date"], errors="coerce").dt.normalize()
        if dates.isna().any():
            raise PostJulyIndependentRefreshError(
                "working Dataset contains invalid as_of_date values"
            )
        if working.duplicated(["as_of_date", "symbol"]).any():
            raise PostJulyIndependentRefreshError(
                "working Dataset has duplicate as_of_date + symbol keys"
            )
        target = pd.Timestamp(self.config.target_date).normalize()
        feature_end = dates.max()
        if feature_end != target:
            raise PostJulyIndependentRefreshError(
                "working Dataset feature_data_end_date does not match target_date"
            )
        target_symbols = tuple(sorted(
            working.loc[dates.eq(target), "symbol"].astype(str).str.upper().unique()
        ))
        if target_symbols != frozen["symbols"]:
            raise PostJulyIndependentRefreshError(
                "working Dataset target universe differs from the frozen universe"
            )
        for date, group in working.groupby(dates, sort=True):
            if date <= pd.Timestamp(frozen["oof_max_prediction_date"]):
                continue
            symbols = tuple(sorted(group["symbol"].astype(str).str.upper().unique()))
            if symbols != frozen["symbols"] or len(group) != len(frozen["symbols"]):
                raise PostJulyIndependentRefreshError(
                    "working Dataset post-July universe differs from the frozen universe"
                )
        cache_dates = self._cache_common_dates(frozen["symbols"])
        if not cache_dates:
            raise PostJulyIndependentRefreshError(
                "canonical cache has no common trading dates for the frozen universe"
            )
        observation_cutoff = cache_dates[-1]
        maturity = inspect_label_maturity(
            working,
            observation_cutoff,
            cache_dates,
            expected_symbols=set(frozen["symbols"]),
            expected_symbol_count=len(frozen["symbols"]),
        )
        feature_columns = self._ordered_working_features(working)
        if feature_columns != frozen["feature_columns"]:
            raise PostJulyIndependentRefreshError(
                "working Dataset feature order differs from the frozen Baseline"
            )
        label_columns = label_columns_for_frame(working, include_metadata=False)
        daily_ops_provenance = self._validate_daily_ops_metadata(
            working_metadata,
            feature_end=feature_end,
            target=target,
            feature_columns=feature_columns,
            label_columns=label_columns,
            fixed_symbol_count=len(frozen["symbols"]),
        )
        return {
            "snapshot_version": POST_JULY_REFRESH_VERSION,
            "source_working_dataset": str(Path(self.config.working_dataset_path)),
            "source_sha256": file_sha256(self.config.working_dataset_path),
            "output_dataset_path": str(self._paths()["dataset"]),
            # The snapshot is a byte-preserving copy, so this is both the
            # expected post-copy digest and a verifiable output contract.
            "output_sha256": file_sha256(self.config.working_dataset_path),
            "rows": int(len(working)),
            "symbols": int(working["symbol"].nunique()),
            "feature_count": len(feature_columns),
            "feature_columns": feature_columns,
            "feature_columns_hash": feature_columns_sha256(feature_columns),
            "label_columns": label_columns,
            "min_as_of_date": dates.min().date().isoformat(),
            "max_as_of_date": feature_end.date().isoformat(),
            "feature_data_end_date": feature_end.date().isoformat(),
            "signal_target_date": target.date().isoformat(),
            "label_observation_cutoff_date": observation_cutoff,
            "cache_latest_common_date": observation_cutoff,
            "actual_label_frontier_by_horizon": maturity[
                "actual_frontier_by_horizon"
            ],
            "expected_label_frontier_by_horizon": maturity[
                "expected_frontier_by_horizon"
            ],
            "safe_label_frontier_by_horizon": {
                key: self._earlier_date(
                    maturity["actual_frontier_by_horizon"].get(key),
                    maturity["expected_frontier_by_horizon"].get(key),
                )
                for key in sorted(maturity["actual_frontier_by_horizon"], key=int)
            },
            "future_top30_5d_frontier": maturity[
                "future_top30_5d_actual_frontier"
            ],
            "duplicate_key_count": int(
                working.duplicated(["as_of_date", "symbol"]).sum()
            ),
            "fixed_universe_hash": frozen["fixed_universe_hash"],
            "fixed_universe_symbol_count": len(frozen["symbols"]),
            "daily_ops_provenance": daily_ops_provenance,
            "label_provenance": (
                "actual frontiers derived from the working Dataset against the "
                "current canonical-cache common trading calendar"
            ),
            "network_access_used": False,
        }

    def _validate_daily_ops_metadata(
        self,
        metadata: dict[str, Any] | None,
        *,
        feature_end: pd.Timestamp,
        target: pd.Timestamp,
        feature_columns: list[str],
        label_columns: list[str],
        fixed_symbol_count: int,
    ) -> dict[str, Any]:
        if not isinstance(metadata, dict):
            raise PostJulyIndependentRefreshError(
                "Daily Ops working Dataset metadata is missing or invalid"
            )
        errors: list[str] = []
        if str(metadata.get("target_date") or "") != target.date().isoformat():
            errors.append("target_date")
        if str(metadata.get("max_as_of_date") or "") != feature_end.date().isoformat():
            errors.append("max_as_of_date")
        if int(metadata.get("symbols_count") or -1) != fixed_symbol_count:
            errors.append("symbols_count")
        if metadata.get("network_access") is not False:
            errors.append("network_access")
        metadata_features = [str(value) for value in metadata.get("feature_columns") or []]
        if metadata_features != feature_columns:
            errors.append("feature_columns")
        metadata_labels = {str(value) for value in metadata.get("label_columns") or []}
        if not set(label_columns).issubset(metadata_labels):
            errors.append("label_columns")
        source_frozen = str(metadata.get("source_frozen_dataset") or "")
        if Path(source_frozen).name != Path(self.config.frozen_dataset_path).name:
            errors.append("source_frozen_dataset")
        if errors:
            raise PostJulyIndependentRefreshError(
                "Daily Ops working Dataset metadata contract mismatch: "
                + ", ".join(sorted(errors))
            )
        return {
            "source_metadata_path": str(
                Path(str(self.config.working_dataset_path) + ".meta.json")
            ),
            "source_metadata_sha256": file_sha256(
                Path(str(self.config.working_dataset_path) + ".meta.json")
            ),
            "build_mode": metadata.get("build_mode"),
            "network_access": False,
            "source_frozen_dataset": source_frozen,
            "source_dataset": metadata.get("source_dataset"),
            "symbols_file": metadata.get("symbols_file"),
            "symbols_hash": metadata.get("symbols_hash"),
            "target_date": target.date().isoformat(),
            "max_as_of_date": feature_end.date().isoformat(),
        }

    def _cache_common_dates(self, symbols: Iterable[str]) -> list[str]:
        from src.ml.executable_evaluation import LocalMarketDataRepository

        repository = LocalMarketDataRepository(
            self.config.canonical_cache_dir,
            provider="baostock",
            frequency="1d",
            adjustment="qfq",
        )
        # build_coverage_index populates the selected validated source frames;
        # _combined_calendar is then the same canonical-reader common calendar
        # used by Executable Evaluation, not a wall-clock approximation.
        values = sorted(str(symbol).upper() for symbol in symbols)
        repository.build_coverage_index(
            values,
            start_date="2025-01-01",
            # The observation cutoff is the latest verified cache session, not
            # the Dataset feature date.  A one-day later close can mature a
            # T+1 label while the feature Dataset correctly ends at target.
            end_date=(
                pd.Timestamp(self.config.target_date) + pd.Timedelta(days=21)
            ).date().isoformat(),
        )
        dates = repository._combined_calendar(repository._selected_sources)
        return [value.date().isoformat() for value in dates]

    def _ordered_working_features(self, frame: pd.DataFrame) -> list[str]:
        return self.preprocessor.select_features(frame, "future_top30_5d")

    def _authoritative_training_frame(
        self,
        working: pd.DataFrame,
        frozen: dict[str, Any],
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Use frozen features with legally matured working labels for history."""
        frozen_frame = frozen["frozen_dataset"].copy()
        frozen_end = pd.Timestamp(frozen["dataset_max_date"]).normalize()
        frozen_dates = pd.to_datetime(
            frozen_frame["as_of_date"], errors="coerce"
        ).dt.normalize()
        working_dates = pd.to_datetime(
            working["as_of_date"], errors="coerce"
        ).dt.normalize()
        if frozen_dates.isna().any() or working_dates.isna().any():
            raise PostJulyIndependentRefreshError(
                "historical training source contains an invalid as_of_date"
            )
        if frozen_dates.gt(frozen_end).any():
            raise PostJulyIndependentRefreshError(
                "frozen Dataset contains rows beyond its frozen maximum date"
            )

        # Existing historical keys retain the frozen signal-time columns while
        # their future labels may mature in the working Dataset.  New dates stay
        # fully versioned working rows.
        try:
            authoritative, merge_audit = merge_daily_dataset_segments(
                frozen_frame,
                working,
            )
        except DailyDatasetRefreshError as exc:
            raise PostJulyIndependentRefreshError(str(exc)) from exc
        if authoritative.duplicated(["as_of_date", "symbol"]).any():
            raise PostJulyIndependentRefreshError(
                "authoritative training frame has duplicate as_of_date + symbol keys"
            )
        parity = self._historical_training_input_parity(
            working,
            frozen,
            authoritative,
            merge_audit,
        )
        if not parity["parity_passed"]:
            raise PostJulyIndependentRefreshError(
                "historical training input parity failed: "
                + ", ".join(parity["hard_blocking_reasons"])
            )
        return authoritative, parity

    def _historical_training_input_parity(
        self,
        working: pd.DataFrame,
        frozen: dict[str, Any],
        authoritative: pd.DataFrame,
        merge_audit: dict[str, Any],
    ) -> dict[str, Any]:
        """Audit only historical rows that a post-July fit can actually use."""
        evaluator = UnifiedModelEvaluator(UnifiedEvaluationConfig(
            target="future_top30_5d",
            mode="full",
            prediction_timing="after_close",
            initial_train_end=str(frozen["contract"]["initial_train_end"]),
            min_train_samples=int(frozen["contract"]["min_train_samples"]),
            minimum_symbols=int(
                frozen["contract"].get("minimum_symbols")
                or self.config.minimum_symbols
            ),
        ))
        training, _, _ = evaluator._prepare_frame(authoritative)
        prediction, _, _ = evaluator._prepare_frame(working)
        frozen_end = pd.Timestamp(frozen["dataset_max_date"]).normalize()
        oof_end = pd.Timestamp(frozen["oof_max_prediction_date"]).normalize()
        target = pd.Timestamp(self.config.target_date).normalize()
        calendar = normalized_trading_dates(training["_as_of_date"])
        prediction_dates = normalized_trading_dates(prediction["_as_of_date"])
        post_dates = prediction_dates[
            (prediction_dates > oof_end) & (prediction_dates <= target)
        ]
        if post_dates.empty:
            raise PostJulyIndependentRefreshError(
                "working Dataset has no post-July prediction dates"
            )

        used_keys: set[tuple[str, str]] = set()
        target_values = pd.to_numeric(
            training["future_top30_5d"], errors="coerce"
        )
        for period in sorted(post_dates.strftime("%Y-%m").unique()):
            window_dates = post_dates[post_dates.strftime("%Y-%m") == period]
            prior_dates = calendar[calendar < window_dates.min()]
            if prior_dates.empty:
                continue
            label_cutoff = prior_dates.max()
            mask = mature_training_mask(
                training["_as_of_date"],
                target_values,
                "future_top30_5d",
                label_cutoff,
                max_sample_date=label_cutoff,
                trading_dates=calendar,
            )
            historical = training.loc[
                mask & training["_as_of_date"].le(frozen_end)
            ]
            used_keys.update(
                zip(
                    historical["_as_of_date"].dt.strftime("%Y-%m-%d"),
                    historical["symbol"].astype(str).str.upper(),
                )
            )

        input_columns = [*frozen["feature_columns"]]
        comparison_columns = [*input_columns, "future_top30_5d"]
        frozen_frame = frozen["frozen_dataset"].copy()
        frozen_frame["_parity_date"] = pd.to_datetime(
            frozen_frame["as_of_date"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")
        frozen_frame["_parity_symbol"] = (
            frozen_frame["symbol"].astype(str).str.upper()
        )
        working_frame = working.copy()
        working_frame["_parity_date"] = pd.to_datetime(
            working_frame["as_of_date"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")
        working_frame["_parity_symbol"] = (
            working_frame["symbol"].astype(str).str.upper()
        )
        working_historical = working_frame.loc[
            pd.to_datetime(working_frame["as_of_date"], errors="coerce")
            .dt.normalize()
            .le(frozen_end)
        ]
        compared = frozen_frame.loc[:, [
            "_parity_date", "_parity_symbol", *comparison_columns
        ]].merge(
            working_historical.loc[:, [
                "_parity_date", "_parity_symbol", *comparison_columns
            ]],
            on=["_parity_date", "_parity_symbol"],
            how="outer",
            suffixes=("_frozen", "_working"),
            indicator=True,
            validate="one_to_one",
        )
        key_index = pd.MultiIndex.from_frame(
            compared[["_parity_date", "_parity_symbol"]]
        )
        active = key_index.isin(pd.MultiIndex.from_tuples(
            sorted(used_keys), names=["_parity_date", "_parity_symbol"]
        )) if used_keys else np.zeros(len(compared), dtype=bool)
        matched = compared["_merge"].eq("both").to_numpy()
        feature_mismatch = np.zeros(len(compared), dtype=bool)
        for column in frozen["feature_columns"]:
            feature_mismatch |= ~self._training_values_equal(
                compared[f"{column}_frozen"],
                compared[f"{column}_working"],
            )
        target_mismatch = ~self._training_values_equal(
            compared["future_top30_5d_frozen"],
            compared["future_top30_5d_working"],
        )
        missing_active = active & compared["_merge"].eq("left_only").to_numpy()
        feature_mismatch_active = active & matched & feature_mismatch
        target_mismatch_active = active & matched & target_mismatch
        feature_parity_passed = bool(
            not missing_active.any() and not feature_mismatch_active.any()
        )
        candidate_audit = merge_audit.get("candidate_label_recompute_audit")
        committed_audit = merge_audit.get("committed_label_transition_audit")
        if not isinstance(candidate_audit, dict):
            candidate_audit = {}
        if not isinstance(committed_audit, dict):
            committed_audit = {}
        committed_label_transition_passed = bool(
            committed_audit.get("label_transition_ready", False)
        )
        candidate_label_source_drift_detected = bool(
            candidate_audit.get("candidate_label_source_drift_detected", False)
        )
        candidate_warnings = list(candidate_audit.get("warnings") or [])
        if (
            candidate_label_source_drift_detected
            and "mature_label_recompute_disagreement" not in candidate_warnings
        ):
            candidate_warnings.append("mature_label_recompute_disagreement")
        target_maturity_audit = self._target_maturity_audit(
            frozen_frame,
            working,
            authoritative,
            target="future_top30_5d",
        )
        reasons: list[str] = []
        if missing_active.any():
            reasons.append("missing_in_working")
        if feature_mismatch_active.any():
            reasons.append("feature_mismatch_rows")
        if not committed_label_transition_passed:
            reasons.extend(
                committed_audit.get("hard_blocking_reasons")
                or ["committed_label_transition_contract_missing_or_invalid"]
            )
        return {
            "mode": "frozen_features_with_matured_labels_and_post_frozen_tail",
            "frozen_dataset_max_date": frozen_end.date().isoformat(),
            "training_input_columns": ["as_of_date", "symbol", *input_columns],
            "training_mask_historical_row_count": int(len(used_keys)),
            "overlap_rows": int(compared["_merge"].eq("both").sum()),
            "missing_in_working": int(compared["_merge"].eq("left_only").sum()),
            "extra_in_working": int(compared["_merge"].eq("right_only").sum()),
            "actual_training_missing_in_working": int(missing_active.sum()),
            "feature_mismatch_rows": int(feature_mismatch_active.sum()),
            "target_mismatch_rows": int(target_mismatch_active.sum()),
            "feature_parity": {
                "feature_parity_passed": feature_parity_passed,
                "historical_feature_mismatch_rows": int(
                    feature_mismatch_active.sum()
                ),
                "historical_feature_mismatch_columns": sorted(
                    column
                    for column in frozen["feature_columns"]
                    if bool(
                        (
                            active
                            & matched
                            & ~self._training_values_equal(
                                compared[f"{column}_frozen"],
                                compared[f"{column}_working"],
                            )
                        ).any()
                    )
                ),
            },
            "feature_parity_passed": feature_parity_passed,
            "candidate_label_recompute_audit": candidate_audit,
            "committed_label_transition_audit": committed_audit,
            # Compatibility alias: this now unambiguously means the committed
            # transition, never the mutable-cache recomputation candidate.
            "label_transition_audit": committed_audit,
            "committed_label_transition_passed": (
                committed_label_transition_passed
            ),
            "candidate_label_source_drift_detected": (
                candidate_label_source_drift_detected
            ),
            "target_maturity_audit": target_maturity_audit,
            "warnings": sorted(set(candidate_warnings)),
            "hard_blocking_reasons": reasons,
            "parity_passed": bool(
                feature_parity_passed and committed_label_transition_passed
            ),
        }

    @staticmethod
    def _target_maturity_audit(
        frozen: pd.DataFrame,
        working: pd.DataFrame,
        authoritative: pd.DataFrame,
        *,
        target: str,
    ) -> dict[str, Any]:
        """Separate target-source drift from the committed training values."""

        if target not in frozen.columns:
            raise PostJulyIndependentRefreshError(
                f"frozen Dataset is missing target column: {target}"
            )
        candidate = label_transition_audit(frozen, working, [target])
        committed = label_transition_audit(frozen, authoritative, [target])
        frozen_values = pd.to_numeric(frozen[target], errors="coerce")
        return {
            "target": target,
            "frozen_mature_rows": int(frozen_values.notna().sum()),
            "frozen_pending_rows": int(frozen_values.isna().sum()),
            "newly_matured_rows": int(committed["newly_matured_rows"]),
            "mature_disagreement_rows": int(
                candidate["mature_value_changed_rows"]
            ),
            "mature_disagreement_columns": candidate[
                "mature_value_changed_columns"
            ],
            "regressed_to_pending_rows": int(
                candidate["regressed_to_pending_rows"]
            ),
            "regressed_to_pending_columns": candidate[
                "regressed_to_pending_columns"
            ],
            "committed_mature_value_changed_rows": int(
                committed["mature_value_changed_rows"]
            ),
            "committed_regressed_to_pending_rows": int(
                committed["regressed_to_pending_rows"]
            ),
            "committed_label_transition_passed": bool(
                committed["label_transition_ready"]
            ),
        }

    @staticmethod
    def _training_values_equal(left: pd.Series, right: pd.Series) -> np.ndarray:
        left_numeric = pd.to_numeric(left, errors="coerce")
        right_numeric = pd.to_numeric(right, errors="coerce")
        numeric = left_numeric.notna() & right_numeric.notna()
        result = np.zeros(len(left), dtype=bool)
        result[numeric.to_numpy()] = np.isclose(
            left_numeric.loc[numeric],
            right_numeric.loc[numeric],
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
        )
        non_numeric = ~numeric
        result[non_numeric.to_numpy()] = (
            left.loc[non_numeric].fillna("").astype(str).to_numpy()
            == right.loc[non_numeric].fillna("").astype(str).to_numpy()
        )
        return result

    def _build_post_july_oof(
        self,
        working: pd.DataFrame,
        frozen: dict[str, Any],
        authoritative_training: pd.DataFrame,
    ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        evaluator_config = UnifiedEvaluationConfig(
            target="future_top30_5d",
            mode="full",
            prediction_timing="after_close",
            initial_train_end=str(frozen["contract"]["initial_train_end"]),
            min_train_samples=int(frozen["contract"]["min_train_samples"]),
            minimum_symbols=int(
                frozen["contract"].get("minimum_symbols")
                or self.config.minimum_symbols
            ),
        )
        evaluator = UnifiedModelEvaluator(evaluator_config)
        work, _, _ = evaluator._prepare_frame(working)
        training_source, _, _ = evaluator._prepare_frame(authoritative_training)
        calendar = normalized_trading_dates(training_source["_as_of_date"])
        frozen_end = pd.Timestamp(frozen["oof_max_prediction_date"]).normalize()
        target = pd.Timestamp(self.config.target_date).normalize()
        post_dates = calendar[(calendar > frozen_end) & (calendar <= target)]
        if post_dates.empty:
            raise PostJulyIndependentRefreshError(
                "working Dataset has no post-July prediction dates"
            )
        target_values = pd.to_numeric(
            training_source["future_top30_5d"], errors="coerce"
        )
        scored: list[pd.DataFrame] = []
        audits: list[dict[str, Any]] = []
        for period in sorted(post_dates.strftime("%Y-%m").unique()):
            window_dates = post_dates[post_dates.strftime("%Y-%m") == period]
            first_prediction = window_dates.min()
            prior_dates = calendar[calendar < first_prediction]
            if prior_dates.empty:
                raise PostJulyIndependentRefreshError(
                    f"post-July window {period} has no prior trading date"
                )
            label_cutoff = prior_dates.max()
            mask = mature_training_mask(
                training_source["_as_of_date"],
                target_values,
                "future_top30_5d",
                label_cutoff,
                max_sample_date=label_cutoff,
                trading_dates=calendar,
            )
            train = training_source.loc[mask].copy()
            train_dates = pd.to_datetime(train["_as_of_date"], errors="coerce")
            audit: dict[str, Any] = {
                "walk_forward_window_id": f"wf_{period}",
                "prediction_start_date": first_prediction.date().isoformat(),
                "prediction_end_date": window_dates.max().date().isoformat(),
                "label_maturity_cutoff": label_cutoff.date().isoformat(),
                "training_rows": int(len(train)),
                "status": "skipped",
            }
            if len(train) < evaluator_config.min_train_samples:
                raise PostJulyIndependentRefreshError(
                    f"post-July window {period} has insufficient mature training rows"
                )
            y_train = pd.to_numeric(
                train["future_top30_5d"], errors="coerce"
            ).astype(int)
            if y_train.nunique() < 2:
                raise PostJulyIndependentRefreshError(
                    f"post-July window {period} lacks both target classes"
                )
            features = frozen["feature_columns"]
            missing_features = sorted(set(features).difference(train.columns))
            if missing_features:
                raise PostJulyIndependentRefreshError(
                    "working Dataset missing frozen features: "
                    + ", ".join(missing_features)
                )
            pipeline = self._build_frozen_logistic_pipeline(
                frozen["contract"]["logistic_parameters"]
            )
            pipeline.fit(self.preprocessor.numeric_frame(train, features), y_train)
            self._assert_model_parameters(
                pipeline_model_parameters(pipeline),
                frozen["contract"]["logistic_parameters"],
            )
            predicted = work.loc[work["_as_of_date"].isin(window_dates)].copy()
            predicted["model_score"] = pipeline.predict_proba(
                self.preprocessor.numeric_frame(predicted, features)
            )[:, 1]
            predicted["walk_forward_window_id"] = f"wf_{period}"
            predicted["train_start_date"] = train_dates.min().date().isoformat()
            predicted["train_end_date"] = train_dates.max().date().isoformat()
            predicted["label_maturity_cutoff"] = label_cutoff.date().isoformat()
            predicted["feature_count"] = len(features)
            predicted["feature_cutoff_date"] = predicted["_as_of_date"]
            predicted["prediction_date"] = predicted["_as_of_date"]
            predicted["evaluation_anchor_date"] = predicted["_as_of_date"]
            scored.append(predicted)
            audit.update({
                "status": "trained",
                "model_type": "logistic",
                "model_parameters": pipeline_model_parameters(pipeline),
                "feature_columns": features,
                "feature_count": len(features),
                "train_start_date": train_dates.min().date().isoformat(),
                "train_end_date": train_dates.max().date().isoformat(),
                "prediction_rows": int(len(predicted)),
            })
            audits.append(audit)
        oof = evaluator._format_oof(pd.concat(scored, ignore_index=True))
        if oof.duplicated(list(OOF_KEY_COLUMNS)).any():
            raise PostJulyIndependentRefreshError(
                "post-July OOF contains duplicate prediction keys"
            )
        if not pd.to_datetime(oof["prediction_date"], errors="coerce").gt(
            frozen_end
        ).all():
            raise PostJulyIndependentRefreshError(
                "post-July OOF attempted to regenerate frozen prediction dates"
            )
        return oof, audits

    @staticmethod
    def _assert_model_parameters(
        actual: dict[str, Any], expected: dict[str, Any]
    ) -> None:
        if not expected:
            return
        mismatches = [
            key for key, value in expected.items()
            if key not in actual or actual.get(key) != value
        ]
        if mismatches:
            raise PostJulyIndependentRefreshError(
                "Logistic model parameters differ from frozen Baseline: "
                + ", ".join(sorted(mismatches))
            )

    def _build_frozen_logistic_pipeline(self, parameters: dict[str, Any]) -> Any:
        """Reuse the shared pipeline while explicitly applying frozen settings."""
        pipeline = self.preprocessor.build_pipeline("logistic")
        if not parameters:
            raise PostJulyIndependentRefreshError(
                "frozen Baseline metadata does not record Logistic parameters"
            )
        try:
            pipeline.set_params(
                **{f"model__{name}": value for name, value in parameters.items()}
            )
        except ValueError as exc:
            raise PostJulyIndependentRefreshError(
                "frozen Logistic parameters are incompatible with the current "
                "shared pipeline"
            ) from exc
        return pipeline

    def _frozen_oof_reference(
        self, frozen_oof: pd.DataFrame, frozen: dict[str, Any]
    ) -> dict[str, Any]:
        """Validate the immutable OOF as a reference, never as a replay."""
        historical = frozen_oof.loc[
            pd.to_datetime(frozen_oof["prediction_date"], errors="coerce").le(
                pd.Timestamp(frozen["oof_max_prediction_date"])
            )
        ].copy()
        required = {
            *OOF_KEY_COLUMNS,
            "model_score",
            "rank",
            "feature_cutoff_date",
            "walk_forward_window_id",
            "target",
            "model_type",
        }
        missing = sorted(required.difference(frozen_oof.columns))
        duplicate_count = int(
            frozen_oof.duplicated(list(OOF_KEY_COLUMNS)).sum()
        )
        prediction_dates = pd.to_datetime(
            frozen_oof["prediction_date"], errors="coerce"
        )
        invalid_scope_count = int((
            prediction_dates.isna()
            | prediction_dates.gt(pd.Timestamp(frozen["oof_max_prediction_date"]))
        ).sum())
        sha256_actual = file_sha256(self.config.frozen_oof_path)
        sha256_expected = self.config.expected_frozen_oof_sha256
        sha256_matches = (
            sha256_expected is None or sha256_actual == sha256_expected
        )
        integrity_passed = bool(
            not missing
            and duplicate_count == 0
            and invalid_scope_count == 0
            and len(historical) == len(frozen_oof)
            and sha256_matches
        )
        return {
            "mode": "authoritative_direct_reference",
            "frozen_historical_oof_reference_mode": (
                "authoritative_direct_reference"
            ),
            "historical_oof_replay_performed": False,
            "overlap_prediction_date_count": int(
                historical["prediction_date"].nunique()
            ),
            "overlap_row_count": int(len(historical)),
            "frozen_oof_sha256_expected": sha256_expected,
            "frozen_oof_sha256_actual": sha256_actual,
            "frozen_oof_sha256_matches": sha256_matches,
            "required_columns_missing": missing,
            "duplicate_key_count": duplicate_count,
            "out_of_scope_prediction_row_count": invalid_scope_count,
            "frozen_metadata_contract_valid": True,
            "frozen_oof_integrity_passed": integrity_passed,
        }

    def _build_executable_extension(
        self,
        post_oof: pd.DataFrame,
        frozen: dict[str, Any],
        input_paths: dict[str, Path],
    ) -> dict[str, Any]:
        replay = frozen["replay_bundle"]
        market, sources, market_contract, coverage = build_market_snapshot_contract(
            post_oof,
            self.config.canonical_cache_dir,
            provider=replay.provider,
            frequency=replay.frequency,
            adjustment=replay.adjustment,
            stored_market_data_hash=None,
            market_end_date=self._cache_latest_common_date(frozen["symbols"]),
        )
        if market.empty:
            raise PostJulyIndependentRefreshError(
                "canonical cache has no market rows for the post-July extension"
            )
        outcomes = replay.evaluator.evaluate_symbol_outcomes(post_oof, market)
        if outcomes.duplicated(
            ["prediction_date", "symbol", "prediction_timing", "horizon"]
        ).any():
            raise PostJulyIndependentRefreshError(
                "post-July executable outcomes contain duplicate keys"
            )
        if pd.to_datetime(outcomes["prediction_date"], errors="coerce").le(
            pd.Timestamp(frozen["oof_max_prediction_date"])
        ).any():
            raise PostJulyIndependentRefreshError(
                "post-July executable extension attempted to write historical outcomes"
            )
        manifest_report = frozen["frozen_contract"]
        parity_report = {
            "historical_contract_a_static_integrity_passed": bool(
                manifest_report["frozen_outcomes_contract_valid"]
            ),
            "historical_contract_a_validation_mode": (
                "immutable files and declared Contract A hash; current post-July "
                "market snapshot is intentionally separate"
            ),
            "historical_market_snapshot_replayed": False,
            "historical_oof_outcome_keyed_alignment": frozen[
                "frozen_outcome_alignment"
            ],
            "post_july_evaluator_semantics_match": bool(
                frozen["replay_bundle"].report["stored_contract_replayable"]
            ),
            "post_july_provider": replay.provider,
            "post_july_frequency": replay.frequency,
            "post_july_adjustment": replay.adjustment,
            "post_july_market_data_hash": market_contract[
                "current_market_data_hash"
            ],
            "post_july_market_source_manifest": self._records(sources),
            "post_july_outcome_row_count": int(len(outcomes)),
            "post_july_historical_overlap_row_count": 0,
            "network_access_used": False,
        }
        maturity_by_horizon: dict[str, dict[str, Any]] = {}
        for horizon in HORIZONS:
            horizon_rows = outcomes.loc[outcomes["horizon"].eq(horizon)]
            by_date = horizon_rows.groupby("prediction_date", sort=True)[
                "outcome_status"
            ].apply(lambda values: bool(values.eq("pending").any()))
            maturity_by_horizon[str(horizon)] = {
                "mature_prediction_dates": sorted(
                    str(date) for date, pending in by_date.items() if not pending
                ),
                "pending_prediction_dates": sorted(
                    str(date) for date, pending in by_date.items() if pending
                ),
                "mature_prediction_date_count": int((~by_date).sum()),
                "pending_prediction_date_count": int(by_date.sum()),
            }
        return {
            "outcomes": outcomes,
            "parity_report": parity_report,
            "market_contract": market_contract,
            "coverage": coverage,
            "maturity_by_horizon": maturity_by_horizon,
        }

    def _maturity_summary(
        self,
        oof: pd.DataFrame,
        symbols: tuple[str, ...],
        *,
        maximum_mature_dates: dict[str, str | None] | None = None,
    ) -> dict[str, Any]:
        expected = set(symbols)
        statuses: dict[str, dict[str, str]] = {}
        by_horizon: dict[str, dict[str, Any]] = {}
        for horizon in HORIZONS:
            column = f"future_return_{horizon}d"
            date_status: dict[str, str] = {}
            for date, group in oof.groupby("prediction_date", sort=True):
                group_symbols = set(group["symbol"].astype(str).str.upper())
                date_text = str(date)
                max_mature_date = (
                    None
                    if maximum_mature_dates is None
                    else maximum_mature_dates.get(str(horizon))
                )
                complete = (
                    len(group) == len(symbols)
                    and group_symbols == expected
                    and pd.to_numeric(group[column], errors="coerce").notna().all()
                    and (
                        max_mature_date is None
                        or pd.Timestamp(date_text) <= pd.Timestamp(max_mature_date)
                    )
                )
                date_status[date_text] = "mature" if complete else "pending"
            statuses[str(horizon)] = date_status
            mature_dates = [date for date, status in date_status.items() if status == "mature"]
            pending_dates = [date for date, status in date_status.items() if status == "pending"]
            by_horizon[str(horizon)] = {
                "mature_date_count": len(mature_dates),
                "pending_date_count": len(pending_dates),
                "mature_dates": mature_dates,
                "pending_dates": pending_dates,
                "actual_label_frontier": max(mature_dates) if mature_dates else None,
                "maximum_mature_date": (
                    None
                    if maximum_mature_dates is None
                    else maximum_mature_dates.get(str(horizon))
                ),
            }
        return {
            "maturity_semantics": (
                "a horizon is mature only when all fixed-universe rows have a "
                "non-null return label; pending labels are not zero returns"
            ),
            "by_horizon": by_horizon,
            "date_status_by_horizon": statuses,
        }

    def _cache_latest_common_date(self, symbols: Iterable[str]) -> str:
        dates = self._cache_common_dates(symbols)
        if not dates:
            raise PostJulyIndependentRefreshError(
                "canonical cache has no common latest date for executable outcomes"
            )
        return dates[-1]

    def _post_daily_metrics(
        self,
        post_oof: pd.DataFrame,
        maturity: dict[str, Any],
        frozen: dict[str, Any],
    ) -> pd.DataFrame:
        config = UnifiedEvaluationConfig(
            target="future_top30_5d",
            mode="full",
            prediction_timing="after_close",
            minimum_symbols=int(
                frozen["contract"].get("minimum_symbols")
                or self.config.minimum_symbols
            ),
        )
        raw = UnifiedModelEvaluator(config).daily_evaluation(post_oof)
        if raw.empty:
            return pd.DataFrame()
        rows: list[dict[str, Any]] = []
        for record in raw.to_dict(orient="records"):
            date = str(record["prediction_date"])
            for horizon in HORIZONS:
                suffix = f"{horizon}d"
                status = maturity["date_status_by_horizon"][str(horizon)][date]
                row = {
                    "prediction_date": date,
                    "horizon": horizon,
                    "outcome_status": status,
                    "symbol_count": record.get("symbol_count"),
                    "daily_spearman": record.get(f"daily_spearman_{suffix}"),
                    "market_all_avg_return": record.get(
                        f"market_all_avg_return_{suffix}"
                    ),
                    "positive_stock_ratio": record.get(
                        f"positive_stock_ratio_{suffix}"
                    ),
                    "outside_top50_return": record.get(
                        f"outside_top50_avg_return_{suffix}"
                    ),
                    "top10_bottom10_spread": record.get(
                        f"top_bottom_spread_{suffix}"
                    ),
                }
                for top_k in REQUIRED_TOP_K:
                    row[f"top{top_k}_gross_return"] = record.get(
                        f"top{top_k}_avg_return_{suffix}"
                    )
                    row[f"top{top_k}_excess_vs_outside"] = record.get(
                        f"top{top_k}_excess_vs_outside_{suffix}"
                    )
                if status != "mature":
                    for key in list(row):
                        if key not in {
                            "prediction_date",
                            "horizon",
                            "outcome_status",
                            "symbol_count",
                        }:
                            row[key] = None
                rows.append(row)
        return pd.DataFrame(rows).sort_values(
            ["prediction_date", "horizon"], kind="stable"
        ).reset_index(drop=True)

    @staticmethod
    def _merge_executable_daily(
        ranking_daily: pd.DataFrame,
        executable_daily: pd.DataFrame,
        *,
        post_dates: set[str],
    ) -> pd.DataFrame:
        if ranking_daily.empty:
            return ranking_daily
        executable = executable_daily.copy()
        executable = executable.loc[
            executable["prediction_date"].astype(str).isin(post_dates)
        ].copy()
        columns = ["prediction_date", "horizon"]
        for top_k in REQUIRED_TOP_K:
            prefix = f"validated_rule_no_replacement_cash_top{top_k}"
            mapping = {
                f"{prefix}_gross_return": f"top{top_k}_executable_gross_return",
                f"{prefix}_net_return": f"top{top_k}_executable_net_return",
                f"{prefix}_gross_excess_vs_outside": (
                    f"top{top_k}_executable_gross_excess_vs_outside"
                ),
                f"{prefix}_net_excess_vs_outside": (
                    f"top{top_k}_executable_net_excess_vs_outside"
                ),
                f"{prefix}_total_turnover": f"top{top_k}_turnover",
                f"{prefix}_total_transaction_cost": (
                    f"top{top_k}_transaction_cost"
                ),
                f"{prefix}_cash_weight": f"top{top_k}_cash_weight",
            }
            for source, target in mapping.items():
                if source not in executable.columns:
                    executable[source] = np.nan
                executable = executable.rename(columns={source: target})
                columns.append(target)
        for source, target in {
            "validated_rule_execution_rate": "execution_rate",
            "validated_rule_top_bottom_spread": "executable_top10_bottom10_spread",
        }.items():
            if source not in executable.columns:
                executable[source] = np.nan
            executable = executable.rename(columns={source: target})
            columns.append(target)
        merged = ranking_daily.merge(
            executable.loc[:, columns],
            on=["prediction_date", "horizon"],
            how="left",
            validate="one_to_one",
        )
        metric_columns = [
            column for column in merged.columns
            if column.startswith("top") and (
                "executable" in column
                or column.endswith("turnover")
                or column.endswith("transaction_cost")
                or column.endswith("cash_weight")
            )
        ] + ["execution_rate", "executable_top10_bottom10_spread"]
        pending = merged["outcome_status"].ne("mature")
        for column in metric_columns:
            merged.loc[pending, column] = np.nan
        return merged.sort_values(
            ["prediction_date", "horizon"], kind="stable"
        ).reset_index(drop=True)

    @staticmethod
    def _topk_summary(daily: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for horizon, group in daily.groupby("horizon", sort=True):
            mature = group.loc[group["outcome_status"].eq("mature")]
            for top_k in REQUIRED_TOP_K:
                rows.append({
                    "horizon": int(horizon),
                    "top_k": top_k,
                    "mature_date_count": int(len(mature)),
                    "avg_daily_spearman": PostJulyIndependentRefresh._mean(
                        mature.get("daily_spearman")
                    ),
                    "positive_spearman_date_count": int(
                        pd.to_numeric(
                            mature.get("daily_spearman", pd.Series(dtype=float)),
                            errors="coerce",
                        ).gt(0).sum()
                    ),
                    "avg_gross_return": PostJulyIndependentRefresh._mean(
                        mature.get(f"top{top_k}_gross_return")
                    ),
                    "avg_outside_return": PostJulyIndependentRefresh._mean(
                        mature.get("outside_top50_return")
                    ),
                    "avg_excess_vs_outside": PostJulyIndependentRefresh._mean(
                        mature.get(f"top{top_k}_excess_vs_outside")
                    ),
                    "avg_top10_bottom10_spread": PostJulyIndependentRefresh._mean(
                        mature.get("top10_bottom10_spread")
                    ),
                    "avg_executable_gross_return": PostJulyIndependentRefresh._mean(
                        mature.get(f"top{top_k}_executable_gross_return")
                    ),
                    "avg_executable_net_return": PostJulyIndependentRefresh._mean(
                        mature.get(f"top{top_k}_executable_net_return")
                    ),
                    "avg_executable_net_excess_vs_outside": (
                        PostJulyIndependentRefresh._mean(
                            mature.get(
                                f"top{top_k}_executable_net_excess_vs_outside"
                            )
                        )
                    ),
                    "avg_execution_rate": PostJulyIndependentRefresh._mean(
                        mature.get("execution_rate")
                    ),
                    "avg_turnover": PostJulyIndependentRefresh._mean(
                        mature.get(f"top{top_k}_turnover")
                    ),
                    "avg_transaction_cost": PostJulyIndependentRefresh._mean(
                        mature.get(f"top{top_k}_transaction_cost")
                    ),
                    "avg_cash_weight": PostJulyIndependentRefresh._mean(
                        mature.get(f"top{top_k}_cash_weight")
                    ),
                })
        return pd.DataFrame(rows)

    def _market_opportunity(
        self,
        working: pd.DataFrame,
        post_oof: pd.DataFrame,
        maturity: dict[str, Any],
    ) -> pd.DataFrame:
        diagnostics = BaselineFailureOpportunityDiagnostics()
        diagnostics.validate_dataset_oof_alignment(working, post_oof)
        source = working.loc[:, ["as_of_date", "symbol", *CONTEXT_SOURCE_COLUMNS]].copy()
        source["as_of_date"] = diagnostics.normalized_dates(source["as_of_date"])
        source["symbol"] = source["symbol"].astype(str)
        oof = post_oof.copy()
        oof["prediction_date"] = diagnostics.normalized_dates(oof["prediction_date"])
        oof["symbol"] = oof["symbol"].astype(str)
        joined = oof.merge(
            source.rename(columns={"as_of_date": "prediction_date"}),
            on=["prediction_date", "symbol"],
            how="left",
            validate="one_to_one",
        )
        context = diagnostics.context_daily_metrics(joined)
        realized = diagnostics.model_daily_metrics(joined)
        result = context.merge(realized, on="prediction_date", how="inner")
        result["outcome_status_5d"] = result["prediction_date"].map(
            maturity["date_status_by_horizon"]["5"]
        )
        pending = result["outcome_status_5d"].ne("mature")
        for column in (
            "realized_universe_return_5d",
            "realized_universe_up_ratio_5d",
            "daily_rank_spearman_5d",
            "close_top20_bottom20_spread_5d",
        ):
            result.loc[pending, column] = np.nan
        return result.sort_values("prediction_date", kind="stable").reset_index(drop=True)

    def _july_comparison(
        self,
        frozen_oof: pd.DataFrame,
        post_oof: pd.DataFrame,
        continuous_executable: pd.DataFrame,
        frozen: dict[str, Any],
        post_maturity: dict[str, Any],
    ) -> pd.DataFrame:
        july_oof = frozen_oof.loc[
            pd.to_datetime(frozen_oof["prediction_date"], errors="coerce")
            .between("2026-07-01", "2026-07-31")
        ].copy()
        # Historical Baseline OOF may have a different per-date universe from
        # the new fixed-universe extension.  Its existing non-null labels are
        # the authoritative maturity evidence for this descriptive comparison;
        # do not apply the post-July all-symbol completeness guard backwards.
        july_maturity = self._label_maturity_from_oof(july_oof)
        july_daily = self._post_daily_metrics(july_oof, july_maturity, frozen)
        post_daily = self._post_daily_metrics(post_oof, post_maturity, frozen)
        rows = []
        for period, ranking, executable in (
            ("july_mature_period", july_daily, continuous_executable),
            ("post_july_mature_period", post_daily, continuous_executable),
        ):
            rank = ranking.loc[
                ranking["horizon"].eq(5)
                & ranking["outcome_status"].eq("mature")
            ]
            dates = set(rank["prediction_date"].astype(str))
            exec_rows = executable.loc[
                executable["horizon"].eq(5)
                & executable["prediction_date"].astype(str).isin(dates)
            ].copy()
            pending = exec_rows["pending_count"].gt(0)
            exec_rows = exec_rows.loc[~pending]
            prefix = "validated_rule_no_replacement_cash_top20"
            rows.append({
                "period": period,
                "mature_5d_date_count": int(len(rank)),
                "selected_dates": "|".join(rank["prediction_date"].astype(str)),
                "avg_spearman_5d": self._mean(rank.get("daily_spearman")),
                "avg_top20_gross_return": self._mean(
                    rank.get("top20_gross_return")
                ),
                "avg_top20_excess_vs_outside": self._mean(
                    rank.get("top20_excess_vs_outside")
                ),
                "avg_market_equal_weight_return": self._mean(
                    rank.get("market_all_avg_return")
                ),
                "avg_positive_stock_ratio": self._mean(
                    rank.get("positive_stock_ratio")
                ),
                "avg_top20_executable_gross_return": self._mean(
                    exec_rows.get(f"{prefix}_gross_return")
                ),
                "avg_top20_executable_net_return": self._mean(
                    exec_rows.get(f"{prefix}_net_return")
                ),
                "avg_top20_executable_net_excess_vs_outside": self._mean(
                    exec_rows.get(f"{prefix}_net_excess_vs_outside")
                ),
                "avg_execution_rate": self._mean(
                    exec_rows.get("validated_rule_execution_rate")
                ),
                "avg_turnover": self._mean(
                    exec_rows.get(f"{prefix}_total_turnover")
                ),
                "avg_transaction_cost": self._mean(
                    exec_rows.get(f"{prefix}_total_transaction_cost")
                ),
                "avg_cash_weight": self._mean(
                    exec_rows.get(f"{prefix}_cash_weight")
                ),
                "sample_size_warning": period == "post_july_mature_period",
            })
        return pd.DataFrame(rows)

    @staticmethod
    def _label_maturity_from_oof(oof: pd.DataFrame) -> dict[str, Any]:
        """Return per-date maturity from the immutable OOF label columns.

        This is intentionally only for historical descriptive reporting.  New
        post-July dates use ``_maturity_summary`` and must cover the frozen
        fixed universe before they count as mature.
        """
        statuses: dict[str, dict[str, str]] = {}
        by_horizon: dict[str, dict[str, Any]] = {}
        for horizon in HORIZONS:
            column = f"future_return_{horizon}d"
            date_status: dict[str, str] = {}
            for date, group in oof.groupby("prediction_date", sort=True):
                source = (
                    group[column]
                    if column in group.columns
                    else pd.Series(index=group.index, dtype=float)
                )
                values = pd.to_numeric(source, errors="coerce")
                date_status[str(date)] = (
                    "mature" if not values.empty and values.notna().all()
                    else "pending"
                )
            statuses[str(horizon)] = date_status
            mature_dates = [
                date for date, status in date_status.items() if status == "mature"
            ]
            pending_dates = [
                date for date, status in date_status.items() if status == "pending"
            ]
            by_horizon[str(horizon)] = {
                "mature_date_count": len(mature_dates),
                "pending_date_count": len(pending_dates),
                "mature_dates": mature_dates,
                "pending_dates": pending_dates,
                "actual_label_frontier": max(mature_dates) if mature_dates else None,
            }
        return {
            "date_status_by_horizon": statuses,
            "by_horizon": by_horizon,
        }

    def _spec(self, frozen: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
        return {
            "refresh_version": POST_JULY_REFRESH_VERSION,
            "purpose": "research-only independent post-July Baseline checkpoint",
            "frozen_overlap_strategy": (
                "retain immutable frozen historical OOF and fit only prediction "
                "dates after the frozen OOF maximum"
            ),
            "frozen_baseline_contract": frozen["contract"],
            "snapshot_contract": {
                key: snapshot.get(key)
                for key in (
                    "feature_data_end_date",
                    "signal_target_date",
                    "label_observation_cutoff_date",
                    "cache_latest_common_date",
                    "actual_label_frontier_by_horizon",
                    "future_top30_5d_frontier",
                )
            },
            "minimum_mature_5d_dates_for_stability_review": (
                MINIMUM_MATURE_5D_DATES_FOR_STABILITY_REVIEW
            ),
            "formal_stability_decision_allowed": False,
            "july_comparison_is_descriptive_only": True,
            "research_only": True,
            "model_change_performed": False,
            "feature_change_performed": False,
            "target_change_performed": False,
            "gate_change_performed": False,
            "challenger_created": False,
        }

    @staticmethod
    def _write_snapshot(source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                with source.open("rb") as input_handle:
                    shutil.copyfileobj(input_handle, handle, length=1024 * 1024)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, destination)
        except Exception:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _hashes(paths: Iterable[Path]) -> dict[str, str]:
        unique = sorted({Path(path) for path in paths}, key=lambda path: str(path))
        return {str(path): file_sha256(path) for path in unique if path.is_file()}

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PostJulyIndependentRefreshError(
                f"cannot read JSON contract {path}: {type(exc).__name__}"
            ) from exc
        if not isinstance(payload, dict):
            raise PostJulyIndependentRefreshError(f"JSON object required: {path}")
        return payload

    @staticmethod
    def _stable_list_hash(values: Iterable[str]) -> str:
        payload = json.dumps(list(values), ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        return frame.replace({np.nan: None, pd.NA: None}).to_dict(orient="records")

    @staticmethod
    def _earlier_date(left: str | None, right: str | None) -> str | None:
        values = [
            pd.Timestamp(value).date().isoformat()
            for value in (left, right)
            if value not in (None, "")
        ]
        return min(values) if values else None

    @staticmethod
    def _mean(values: pd.Series | None) -> float | None:
        if values is None:
            return None
        value = pd.to_numeric(values, errors="coerce").mean()
        return None if pd.isna(value) else float(value)

    @staticmethod
    def _date_min(frame: pd.DataFrame) -> str | None:
        values = pd.to_datetime(frame.get("prediction_date"), errors="coerce").dropna()
        return None if values.empty else values.min().date().isoformat()

    @staticmethod
    def _date_max(frame: pd.DataFrame) -> str | None:
        values = pd.to_datetime(frame.get("prediction_date"), errors="coerce").dropna()
        return None if values.empty else values.max().date().isoformat()
