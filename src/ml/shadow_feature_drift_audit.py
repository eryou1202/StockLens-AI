"""Read-only impact audit for corrected historical Shadow feature inputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from scripts.generate_ml_shadow_signals import replay_shadow_signals
from src.ml.daily_dataset_refresh import (
    inspect_historical_feature_stability,
    label_transition_audit,
    read_dataset,
    repair_historical_features,
)
from src.ml.shadow_manifest import atomic_write_csv, atomic_write_json, file_sha256


AUDIT_VERSION = "ml_shadow_historical_feature_drift_impact_v1"
AUDIT_DATES = ("2026-08-11", "2026-08-14")
TOP_K = (10, 20, 50)
NO_MATERIAL_TOP20_JACCARD = 0.95
NO_MATERIAL_MAX_RANK_CHANGE = 10
MINOR_TOP20_JACCARD = 0.80
PROTECTED_SHADOW_FILENAMES = (
    "ml_shadow_history.csv",
    "ml_shadow_latest.csv",
    "ml_shadow_latest.json",
    "ml_shadow_outcomes.csv",
    "ml_shadow_manifest_history.csv",
)


class ShadowFeatureDriftAuditError(RuntimeError):
    """Raised when a read-only replay contract cannot be proven."""


@dataclass(frozen=True)
class ShadowFeatureDriftAuditConfig:
    frozen_dataset: str | Path
    baseline_oof: str | Path
    dataset_by_date: Mapping[str, str | Path]
    shadow_dir: str | Path = "data/ml/shadow_mode"
    output_dir: str | Path = (
        "data/ml/shadow_mode/audits/historical_feature_drift_20260816"
    )
    audit_dates: tuple[str, ...] = AUDIT_DATES
    target: str = "future_top30_5d"
    top_k: tuple[int, int, int] = TOP_K
    expected_symbol_count: int = 500


def audit_spec(config: ShadowFeatureDriftAuditConfig) -> dict[str, Any]:
    return {
        "audit_version": AUDIT_VERSION,
        "research_only": True,
        "audit_dates": list(config.audit_dates),
        "target": config.target,
        "model_type": "logistic",
        "prediction_timing": "after_close",
        "top_k": list(config.top_k),
        "universe_mode": "fixed_liquid500",
        "expected_symbol_count": config.expected_symbol_count,
        "point_in_time_replay_contract": {
            "historical_signal_time_fields": (
                "frozen_dataset_authoritative_through_frozen_max_date"
            ),
            "labels": "dated_dataset_as_recorded_for_each_replay_date",
            "later_matured_labels_allowed": False,
            "generation_mode": "historical_replay",
            "promote_latest": "never",
        },
        "impact_classification": {
            "no_material_impact": {
                "top20_jaccard_min": NO_MATERIAL_TOP20_JACCARD,
                "max_rank_change_strictly_less_than": (
                    NO_MATERIAL_MAX_RANK_CHANGE
                ),
            },
            "minor_ranking_impact": {
                "top20_jaccard_min": MINOR_TOP20_JACCARD,
                "condition": "not_no_material_impact",
            },
            "otherwise": "material_ranking_impact",
        },
        "official_batch_write_allowed": False,
        "latest_promotion_allowed": False,
    }


def _normalized_text(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.strip()


def _managed(frame: pd.DataFrame) -> pd.Series:
    manifest = _normalized_text(frame["manifest_id"])
    batch = _normalized_text(frame["shadow_batch_id"])
    return ~manifest.isin(["", "legacy_unknown"]) & ~batch.isin(
        ["", "legacy_unknown"]
    )


def select_original_live_batch(
    shadow_history: pd.DataFrame,
    manifest_history: pd.DataFrame,
    prediction_date: str,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Select one managed live batch by explicit date and Manifest identity."""

    history_required = {
        "as_of_date",
        "symbol",
        "manifest_id",
        "shadow_batch_id",
        "generation_mode",
    }
    manifest_required = {
        "prediction_date",
        "manifest_id",
        "shadow_batch_id",
        "generation_mode",
    }
    missing_history = sorted(history_required.difference(shadow_history.columns))
    missing_manifest = sorted(manifest_required.difference(manifest_history.columns))
    if missing_history:
        raise ShadowFeatureDriftAuditError(
            f"Shadow history missing columns: {missing_history}"
        )
    if missing_manifest:
        raise ShadowFeatureDriftAuditError(
            f"Manifest history missing columns: {missing_manifest}"
        )
    date_text = pd.Timestamp(prediction_date).date().isoformat()
    history_dates = pd.to_datetime(
        shadow_history["as_of_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    manifest_dates = pd.to_datetime(
        manifest_history["prediction_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    live_history = shadow_history.loc[
        history_dates.eq(date_text)
        & _managed(shadow_history)
        & _normalized_text(shadow_history["generation_mode"]).eq("live_shadow")
    ].copy()
    live_manifests = manifest_history.loc[
        manifest_dates.eq(date_text)
        & _managed(manifest_history)
        & _normalized_text(manifest_history["generation_mode"]).eq("live_shadow")
    ].copy()
    history_pairs = set(
        live_history[["manifest_id", "shadow_batch_id"]]
        .astype("string")
        .itertuples(index=False, name=None)
    )
    manifest_pairs = set(
        live_manifests[["manifest_id", "shadow_batch_id"]]
        .astype("string")
        .itertuples(index=False, name=None)
    )
    if len(history_pairs) != 1 or len(manifest_pairs) != 1:
        raise ShadowFeatureDriftAuditError(
            "original live Shadow batch is missing or ambiguous for " + date_text
        )
    if live_manifests.duplicated(["manifest_id", "shadow_batch_id"]).any():
        raise ShadowFeatureDriftAuditError(
            "Manifest history contains duplicate original live batch identity for "
            + date_text
        )
    if history_pairs != manifest_pairs:
        raise ShadowFeatureDriftAuditError(
            "Shadow history and Manifest history identify different live batches for "
            + date_text
        )
    manifest_id, shadow_batch_id = next(iter(history_pairs))
    selected = live_history.loc[
        _normalized_text(live_history["manifest_id"]).eq(str(manifest_id))
        & _normalized_text(live_history["shadow_batch_id"]).eq(
            str(shadow_batch_id)
        )
    ].copy()
    if selected["symbol"].astype("string").duplicated().any():
        raise ShadowFeatureDriftAuditError(
            f"original live Shadow batch has duplicate symbols for {date_text}"
        )
    return selected, {
        "prediction_date": date_text,
        "manifest_id": str(manifest_id),
        "shadow_batch_id": str(shadow_batch_id),
        "generation_mode": "live_shadow",
    }


def prepare_point_in_time_replay_dataset(
    dated_dataset: pd.DataFrame,
    frozen_dataset: pd.DataFrame,
    prediction_date: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Overlay frozen historical features while preserving dated labels."""

    dates = pd.to_datetime(dated_dataset["as_of_date"], errors="coerce").dt.normalize()
    if dates.isna().any() or dates.empty:
        raise ShadowFeatureDriftAuditError("dated Dataset has invalid as_of_date values")
    expected_max = pd.Timestamp(prediction_date).normalize()
    if dates.max() != expected_max:
        raise ShadowFeatureDriftAuditError(
            "dated Dataset max date does not match replay date: "
            f"{dates.max().date()} != {expected_max.date()}"
        )
    corrected, feature_audit = repair_historical_features(
        frozen_dataset,
        dated_dataset,
    )
    stability = inspect_historical_feature_stability(corrected, frozen_dataset)
    if not stability["historical_feature_stability_ready"]:
        raise ShadowFeatureDriftAuditError(
            "frozen historical feature overlay did not satisfy the contract"
        )
    labels = label_transition_audit(dated_dataset, corrected)
    if not labels["label_transition_ready"] or labels["newly_matured_rows"]:
        raise ShadowFeatureDriftAuditError(
            "point-in-time replay altered dated Dataset labels"
        )
    return corrected, {
        **feature_audit,
        "label_source_date": expected_max.date().isoformat(),
        "later_matured_labels_used": False,
        "dated_label_values_preserved": True,
        "historical_feature_stability_ready": True,
    }


def compare_shadow_frames(
    original: pd.DataFrame,
    corrected: pd.DataFrame,
    top_k: Sequence[int] = TOP_K,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    required = {
        "symbol",
        "ml_score",
        "ml_rank",
        "shadow_action",
        "shadow_risk_level",
    }
    for label, frame in (("original", original), ("corrected replay", corrected)):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ShadowFeatureDriftAuditError(f"{label} Shadow missing columns: {missing}")
        if frame["symbol"].astype("string").duplicated().any():
            raise ShadowFeatureDriftAuditError(f"{label} Shadow has duplicate symbols")
    left = original.copy()
    right = corrected.copy()
    left["symbol"] = _normalized_text(left["symbol"]).str.upper()
    right["symbol"] = _normalized_text(right["symbol"]).str.upper()
    if set(left["symbol"]) != set(right["symbol"]):
        raise ShadowFeatureDriftAuditError(
            "original and corrected replay symbol sets differ"
        )
    left = left.set_index("symbol", drop=False).sort_index()
    right = right.set_index("symbol", drop=False).sort_index()
    original_score = pd.to_numeric(left["ml_score"], errors="coerce")
    corrected_score = pd.to_numeric(right["ml_score"], errors="coerce")
    original_rank = pd.to_numeric(left["ml_rank"], errors="coerce")
    corrected_rank = pd.to_numeric(right["ml_rank"], errors="coerce")
    if any(
        series.isna().any()
        for series in (original_score, corrected_score, original_rank, corrected_rank)
    ):
        raise ShadowFeatureDriftAuditError("Shadow score or rank contains invalid values")
    score_delta = corrected_score - original_score
    rank_delta = corrected_rank - original_rank
    comparison = pd.DataFrame({
        "symbol": left.index,
        "original_ml_score": original_score,
        "corrected_ml_score": corrected_score,
        "score_delta": score_delta,
        "abs_score_delta": score_delta.abs(),
        "original_ml_rank": original_rank.astype(int),
        "corrected_ml_rank": corrected_rank.astype(int),
        "rank_change": rank_delta.astype(int),
        "abs_rank_change": rank_delta.abs().astype(int),
        "original_shadow_action": _normalized_text(left["shadow_action"]),
        "corrected_shadow_action": _normalized_text(right["shadow_action"]),
        "original_shadow_risk_level": _normalized_text(
            left["shadow_risk_level"]
        ),
        "corrected_shadow_risk_level": _normalized_text(
            right["shadow_risk_level"]
        ),
        "research_only": True,
    }).reset_index(drop=True)
    comparison["shadow_action_changed"] = comparison[
        "original_shadow_action"
    ].ne(comparison["corrected_shadow_action"])
    comparison["shadow_risk_level_changed"] = comparison[
        "original_shadow_risk_level"
    ].ne(comparison["corrected_shadow_risk_level"])
    top_metrics: dict[str, Any] = {}
    for value in top_k:
        original_set = set(left.index[original_rank.le(value)])
        corrected_set = set(right.index[corrected_rank.le(value)])
        union = original_set | corrected_set
        entered = sorted(corrected_set - original_set)
        exited = sorted(original_set - corrected_set)
        comparison[f"original_top{value}"] = comparison["symbol"].isin(
            original_set
        )
        comparison[f"corrected_top{value}"] = comparison["symbol"].isin(
            corrected_set
        )
        comparison[f"top{value}_membership_changed"] = comparison[
            f"original_top{value}"
        ].ne(comparison[f"corrected_top{value}"])
        top_metrics[f"top{value}_jaccard"] = (
            float(len(original_set & corrected_set) / len(union)) if union else 1.0
        )
        top_metrics[f"top{value}_entered_symbols"] = entered
        top_metrics[f"top{value}_exited_symbols"] = exited
        top_metrics[f"top{value}_entered_count"] = len(entered)
        top_metrics[f"top{value}_exited_count"] = len(exited)
    pearson = original_score.corr(corrected_score, method="pearson")
    rank_correlation = original_rank.corr(corrected_rank, method="pearson")
    metrics = {
        "row_count": int(len(comparison)),
        "score_pearson_correlation": (
            None if pd.isna(pearson) else float(pearson)
        ),
        "spearman_rank_correlation": (
            None if pd.isna(rank_correlation) else float(rank_correlation)
        ),
        "mean_abs_score_delta": float(comparison["abs_score_delta"].mean()),
        "max_abs_score_delta": float(comparison["abs_score_delta"].max()),
        "unchanged_rank_count": int(comparison["abs_rank_change"].eq(0).sum()),
        "mean_abs_rank_change": float(comparison["abs_rank_change"].mean()),
        "max_rank_change": int(comparison["abs_rank_change"].max()),
        "rank_change_ge_5_count": int(comparison["abs_rank_change"].ge(5).sum()),
        "rank_change_ge_10_count": int(comparison["abs_rank_change"].ge(10).sum()),
        "shadow_action_changed_count": int(
            comparison["shadow_action_changed"].sum()
        ),
        "shadow_risk_level_changed_count": int(
            comparison["shadow_risk_level_changed"].sum()
        ),
        **top_metrics,
    }
    return comparison.sort_values("corrected_ml_rank", kind="stable"), metrics


def classify_impact(metrics: Mapping[str, Any]) -> str:
    top20 = float(metrics["top20_jaccard"])
    max_rank = int(metrics["max_rank_change"])
    if top20 >= NO_MATERIAL_TOP20_JACCARD and max_rank < NO_MATERIAL_MAX_RANK_CHANGE:
        return "no_material_impact"
    if top20 >= MINOR_TOP20_JACCARD:
        return "minor_ranking_impact"
    return "material_ranking_impact"


class ShadowFeatureDriftImpactAudit:
    def __init__(
        self,
        config: ShadowFeatureDriftAuditConfig,
        *,
        replay_generator: Callable[..., tuple[pd.DataFrame, dict[str, Any]]] = (
            replay_shadow_signals
        ),
    ) -> None:
        self.config = config
        self._replay_generator = replay_generator

    def _protected_paths(self) -> list[Path]:
        shadow_dir = Path(self.config.shadow_dir)
        return [
            Path(self.config.frozen_dataset),
            Path(self.config.baseline_oof),
            *(Path(path) for path in self.config.dataset_by_date.values()),
            *(shadow_dir / name for name in PROTECTED_SHADOW_FILENAMES),
        ]

    def _hashes(self) -> dict[str, str]:
        hashes: dict[str, str] = {}
        missing: list[str] = []
        for path in self._protected_paths():
            if not path.exists():
                missing.append(str(path))
                continue
            hashes[str(path)] = file_sha256(path)
        if missing:
            raise ShadowFeatureDriftAuditError(
                "protected audit inputs missing: " + ", ".join(missing)
            )
        return dict(sorted(hashes.items()))

    def run(self) -> dict[str, Any]:
        output_dir = Path(self.config.output_dir)
        shadow_dir = Path(self.config.shadow_dir)
        if output_dir.resolve() == shadow_dir.resolve():
            raise ShadowFeatureDriftAuditError(
                "audit output directory cannot be the formal Shadow directory"
            )
        if output_dir.exists():
            raise ShadowFeatureDriftAuditError(
                f"audit output directory already exists: {output_dir}"
            )
        missing_dates = sorted(
            set(self.config.audit_dates).difference(self.config.dataset_by_date)
        )
        if missing_dates:
            raise ShadowFeatureDriftAuditError(
                f"dated Dataset mapping missing audit dates: {missing_dates}"
            )
        before = self._hashes()
        output_dir.mkdir(parents=True, exist_ok=False)
        spec = audit_spec(self.config)
        atomic_write_json(output_dir / "audit_spec.json", spec)

        frozen = read_dataset(self.config.frozen_dataset)
        history = pd.read_csv(
            shadow_dir / "ml_shadow_history.csv",
            encoding="utf-8-sig",
            low_memory=False,
        )
        manifest_history = pd.read_csv(
            shadow_dir / "ml_shadow_manifest_history.csv",
            encoding="utf-8-sig",
            low_memory=False,
        )
        date_results: list[dict[str, Any]] = []
        blocking_reasons: list[str] = []
        try:
            for date_text in self.config.audit_dates:
                original, identity = select_original_live_batch(
                    history,
                    manifest_history,
                    date_text,
                )
                if len(original) != self.config.expected_symbol_count:
                    raise ShadowFeatureDriftAuditError(
                        "original live Shadow batch does not match the fixed universe: "
                        f"{len(original)} != {self.config.expected_symbol_count}"
                    )
                dated_path = Path(self.config.dataset_by_date[date_text])
                dated = read_dataset(dated_path)
                replay_dataset, replay_contract = prepare_point_in_time_replay_dataset(
                    dated,
                    frozen,
                    date_text,
                )
                corrected, replay_metadata = self._replay_generator(
                    replay_dataset,
                    as_of_date=date_text,
                    target=self.config.target,
                    thresholds=self.config.top_k,
                )
                comparison, metrics = compare_shadow_frames(
                    original,
                    corrected,
                    self.config.top_k,
                )
                if metrics["row_count"] != self.config.expected_symbol_count:
                    raise ShadowFeatureDriftAuditError(
                        "corrected replay does not match the fixed universe: "
                        f"{metrics['row_count']} != {self.config.expected_symbol_count}"
                    )
                impact = classify_impact(metrics)
                original_output = original.copy()
                original_output["research_only"] = True
                original_output["audit_role"] = "original_managed_live_batch"
                corrected_output = corrected.copy()
                corrected_output["research_only"] = True
                corrected_output["audit_role"] = "corrected_replay_not_a_batch"
                corrected_output["source_manifest_id"] = identity["manifest_id"]
                corrected_output["source_shadow_batch_id"] = identity[
                    "shadow_batch_id"
                ]
                comparison.insert(0, "prediction_date", date_text)
                comparison["source_manifest_id"] = identity["manifest_id"]
                comparison["source_shadow_batch_id"] = identity["shadow_batch_id"]
                top20_changed = comparison.loc[
                    comparison["top20_membership_changed"]
                ].copy()
                stamp = date_text.replace("-", "")
                atomic_write_csv(
                    output_dir / f"shadow_{stamp}_original.csv",
                    original_output,
                )
                atomic_write_csv(
                    output_dir / f"shadow_{stamp}_corrected_replay.csv",
                    corrected_output,
                )
                atomic_write_csv(
                    output_dir / f"shadow_{stamp}_comparison.csv",
                    comparison,
                )
                atomic_write_csv(
                    output_dir / f"shadow_{stamp}_top20_changed_symbols.csv",
                    top20_changed,
                )
                date_results.append({
                    "prediction_date": date_text,
                    "research_only": True,
                    "impact_status": impact,
                    "original_batch_identity": identity,
                    "dated_dataset_path": str(dated_path),
                    "dated_dataset_sha256": file_sha256(dated_path),
                    "point_in_time_replay": replay_contract,
                    "replay_metadata": replay_metadata,
                    **metrics,
                })
        except Exception as exc:
            blocking_reasons.append(f"{type(exc).__name__}:{exc}")

        after = self._hashes()
        protected_unchanged = before == after
        if not protected_unchanged:
            blocking_reasons.append("protected_artifact_hash_changed")
        statuses = [item["impact_status"] for item in date_results]
        if blocking_reasons or len(date_results) != len(self.config.audit_dates):
            impact_status = "audit_blocked"
        elif "material_ranking_impact" in statuses:
            impact_status = "material_ranking_impact"
        elif "minor_ranking_impact" in statuses:
            impact_status = "minor_ranking_impact"
        else:
            impact_status = "no_material_impact"
        summary = {
            "audit_version": AUDIT_VERSION,
            "research_only": True,
            "impact_status": impact_status,
            "audit_completed": impact_status != "audit_blocked",
            "blocking_reasons": blocking_reasons,
            "date_results": date_results,
            "protected_hashes_before": before,
            "protected_hashes_after": after,
            "protected_artifacts_unchanged": protected_unchanged,
            "corrected_official_batch_generated": False,
            "latest_promoted": False,
            "formal_shadow_history_modified": False,
        }
        atomic_write_json(
            output_dir / "shadow_feature_drift_impact_summary.json",
            summary,
        )
        return summary
