from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ml.shadow_manifest import (
    MANIFEST_HISTORY_COLUMNS,
    annotate_shadow_manifest_status,
    atomic_write_csv,
    atomic_write_json,
    feature_columns_sha256,
)


ROLLING_WINDOWS = (20, 40, 60)
ROLLING_COLUMNS = (
    "window_days",
    "window_start_date",
    "window_end_date",
    "valid_date_count",
    "rolling_avg_spearman_5d",
    "rolling_avg_spearman_10d",
    "rolling_top10_excess_5d",
    "rolling_top20_excess_5d",
    "rolling_top50_excess_5d",
    "rolling_positive_excess_rate",
    "rolling_top_bottom_spread",
)
TOP_K = (10, 20, 50)
HORIZONS = (1, 3, 5, 10)
DEGRADATION_THRESHOLDS = {
    "top20_excess_decline": 0.005,
    "spearman_decline": 0.05,
    "low_top20_jaccard": 0.30,
}
MANIFEST_COMPARISON_FIELDS = (
    "target",
    "model_type",
    "model_parameters",
    "feature_count",
    "feature_columns_hash",
    "universe_mode",
    "universe_size",
    "training_start_date",
    "training_end_date",
    "label_maturity_cutoff",
    "purge_method",
    "purge_version",
    "prediction_timing",
    "top_k_definition",
    "random_seed",
)
CRITICAL_MANIFEST_FIELDS = (
    "target",
    "model_type",
    "model_parameters",
    "feature_columns_hash",
    "training_end_date",
    "label_maturity_cutoff",
    "purge_method",
    "purge_version",
    "universe_mode",
    "prediction_timing",
    "top_k_definition",
)
WINDOW_MANIFEST_FIELDS = (
    "model_type",
    "model_parameters",
    "feature_count",
    "feature_columns_hash",
    "training_start_date",
    "training_end_date",
    "label_maturity_cutoff",
)


class UnifiedEvaluationAnalyzer:
    """Pure analysis layer over existing unified OOF evaluation outputs."""

    OUTPUT_NAMES = {
        "monthly_stability": "monthly_stability.csv",
        "rolling_stability": "rolling_stability.csv",
        "recent_period_comparison": "recent_period_comparison.csv",
        "live_shadow_reconciliation": "live_shadow_reconciliation_by_date.csv",
        "live_shadow_reconciliation_summary": "live_shadow_reconciliation_summary.json",
    }

    @staticmethod
    def read_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
        options = {"encoding": "utf-8-sig", "low_memory": False}
        options.update(kwargs)
        return pd.read_csv(path, **options)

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
    def _spearman(left: pd.Series, right: pd.Series) -> float | None:
        paired = pd.DataFrame({
            "left": pd.to_numeric(left, errors="coerce"),
            "right": pd.to_numeric(right, errors="coerce"),
        }).dropna()
        if len(paired) < 2:
            return None
        left_rank = paired["left"].rank(method="average")
        right_rank = paired["right"].rank(method="average")
        value = left_rank.corr(right_rank)
        return None if pd.isna(value) else float(value)

    @staticmethod
    def _date_text(value: Any) -> str | None:
        if value is None or pd.isna(value):
            return None
        return pd.Timestamp(value).date().isoformat()

    @staticmethod
    def _json_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                str(key): UnifiedEvaluationAnalyzer._json_value(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [UnifiedEvaluationAnalyzer._json_value(item) for item in value]
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return None if np.isnan(value) else float(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        if pd.isna(value) if not isinstance(value, (str, bytes)) else False:
            return None
        return value

    @classmethod
    def _write_json(cls, path: Path, payload: dict[str, Any]) -> None:
        atomic_write_json(path, cls._json_value(payload))

    @staticmethod
    def _prepare_daily(daily: pd.DataFrame) -> pd.DataFrame:
        work = daily.copy()
        date_column = "prediction_date" if "prediction_date" in work.columns else "as_of_date"
        if date_column not in work.columns:
            raise ValueError("daily evaluation requires prediction_date or as_of_date")
        work["_date"] = pd.to_datetime(work[date_column], errors="coerce").dt.normalize()
        work = work.loc[work["_date"].notna()].copy()
        return work.sort_values("_date", kind="stable").reset_index(drop=True)

    def _valid_primary_dates(self, frame: pd.DataFrame) -> pd.Series:
        columns = [
            "daily_spearman_5d",
            "top10_excess_vs_outside_5d",
            "top20_excess_vs_outside_5d",
            "top50_excess_vs_outside_5d",
            "top_bottom_spread_5d",
        ]
        valid = pd.Series(False, index=frame.index)
        for column in columns:
            valid |= self._numeric(frame, column).notna()
        return valid

    def monthly_stability(self, daily: pd.DataFrame) -> pd.DataFrame:
        work = self._prepare_daily(daily)
        work["_month"] = work["_date"].dt.to_period("M").astype(str)
        rows: list[dict[str, Any]] = []
        for month, group in work.groupby("_month", sort=True):
            primary = self._numeric(group, "top20_excess_vs_outside_5d")
            valid_primary = primary.dropna()
            best_date = worst_date = None
            if not valid_primary.empty:
                best_date = self._date_text(group.loc[valid_primary.idxmax(), "_date"])
                worst_date = self._date_text(group.loc[valid_primary.idxmin(), "_date"])
            row: dict[str, Any] = {
                "month": month,
                "valid_date_count": int(self._valid_primary_dates(group).sum()),
                "positive_excess_date_rate": self._positive_rate(primary),
                "top_bottom_spread": self._mean(
                    self._numeric(group, "top_bottom_spread_5d")
                ),
                "market_avg_return": self._mean(
                    self._numeric(group, "market_all_avg_return_5d")
                ),
                "best_date": best_date,
                "worst_date": worst_date,
            }
            for horizon in HORIZONS:
                row[f"avg_spearman_{horizon}d"] = self._mean(
                    self._numeric(group, f"daily_spearman_{horizon}d")
                )
            for top_k in TOP_K:
                values = self._numeric(group, f"top{top_k}_excess_vs_outside_5d")
                row[f"top{top_k}_excess_vs_outside"] = self._mean(values)
                row[f"top{top_k}_excess_vs_outside_5d"] = self._mean(values)
                row[f"top{top_k}_positive_excess_date_rate_5d"] = self._positive_rate(values)
            rows.append(row)
        return pd.DataFrame(rows)

    def rolling_stability(self, daily: pd.DataFrame) -> pd.DataFrame:
        work = self._prepare_daily(daily)
        rows: list[dict[str, Any]] = []
        for window in ROLLING_WINDOWS:
            for end in range(window - 1, len(work)):
                group = work.iloc[end - window + 1:end + 1]
                rows.append({
                    "window_days": window,
                    "window_start_date": self._date_text(group["_date"].iloc[0]),
                    "window_end_date": self._date_text(group["_date"].iloc[-1]),
                    "valid_date_count": int(self._valid_primary_dates(group).sum()),
                    "rolling_avg_spearman_5d": self._mean(
                        self._numeric(group, "daily_spearman_5d")
                    ),
                    "rolling_avg_spearman_10d": self._mean(
                        self._numeric(group, "daily_spearman_10d")
                    ),
                    "rolling_top10_excess_5d": self._mean(
                        self._numeric(group, "top10_excess_vs_outside_5d")
                    ),
                    "rolling_top20_excess_5d": self._mean(
                        self._numeric(group, "top20_excess_vs_outside_5d")
                    ),
                    "rolling_top50_excess_5d": self._mean(
                        self._numeric(group, "top50_excess_vs_outside_5d")
                    ),
                    "rolling_positive_excess_rate": self._positive_rate(
                        self._numeric(group, "top20_excess_vs_outside_5d")
                    ),
                    "rolling_top_bottom_spread": self._mean(
                        self._numeric(group, "top_bottom_spread_5d")
                    ),
                })
        return pd.DataFrame(rows, columns=ROLLING_COLUMNS)

    def recent_period_comparison(self, daily: pd.DataFrame) -> pd.DataFrame:
        work = self._prepare_daily(daily)
        periods: list[tuple[str, pd.DataFrame]] = [("full_history", work)]
        for size in ROLLING_WINDOWS:
            periods.append((f"last_{size}_trading_days", work.tail(size)))
        quarter_ranges = (
            ("2025_Q4", "2025-10-01", "2025-12-31"),
            ("2026_Q1", "2026-01-01", "2026-03-31"),
            ("2026_Q2", "2026-04-01", "2026-06-30"),
            ("2026_Q3_to_date", "2026-07-01", "2026-09-30"),
        )
        for name, start, end in quarter_ranges:
            mask = work["_date"].between(pd.Timestamp(start), pd.Timestamp(end))
            periods.append((name, work.loc[mask]))

        rows: list[dict[str, Any]] = []
        for name, group in periods:
            row: dict[str, Any] = {
                "period": name,
                "start_date": None if group.empty else self._date_text(group["_date"].min()),
                "end_date": None if group.empty else self._date_text(group["_date"].max()),
                "date_count": int(len(group)),
                "positive_excess_date_rate": self._positive_rate(
                    self._numeric(group, "top20_excess_vs_outside_5d")
                ),
                "top_bottom_spread": self._mean(
                    self._numeric(group, "top_bottom_spread_5d")
                ),
                "top_bottom_spread_5d": self._mean(
                    self._numeric(group, "top_bottom_spread_5d")
                ),
            }
            for horizon in HORIZONS:
                row[f"avg_spearman_{horizon}d"] = self._mean(
                    self._numeric(group, f"daily_spearman_{horizon}d")
                )
            for top_k in TOP_K:
                values = self._numeric(group, f"top{top_k}_excess_vs_outside_5d")
                row[f"top{top_k}_excess"] = self._mean(values)
                row[f"top{top_k}_excess_vs_outside_5d"] = self._mean(values)
                row[f"top{top_k}_positive_excess_date_rate_5d"] = self._positive_rate(values)
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def _comparison(status: str, oof: Any, shadow: Any, detail: str) -> dict[str, Any]:
        return {"status": status, "oof": oof, "shadow": shadow, "detail": detail}

    @staticmethod
    def _single_text(frame: pd.DataFrame, column: str) -> str | None:
        if column not in frame.columns:
            return None
        values = frame[column].dropna().astype(str).unique().tolist()
        return values[0] if len(values) == 1 else None

    def static_comparability(
        self,
        oof: pd.DataFrame,
        shadow: pd.DataFrame,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        oof_target = metadata.get("target") or self._single_text(oof, "target")
        shadow_target = self._single_text(shadow, "ml_target")
        if oof_target is not None and shadow_target is not None:
            target_status = "match" if oof_target == shadow_target else "mismatch"
        else:
            target_status = "unknown"

        shadow_models = sorted(
            set(shadow.get("ml_model_id", pd.Series(dtype=str)).dropna().astype(str))
        )
        shadow_model_names = sorted(
            set(shadow.get("ml_model_name", pd.Series(dtype=str)).dropna().astype(str))
        )
        top_k_status = "unknown"
        checks = {
            "feature_columns": self._comparison(
                "unknown",
                metadata.get("feature_columns"),
                None,
                "Shadow history does not record the model feature column list.",
            ),
            "target": self._comparison(
                target_status,
                oof_target,
                shadow_target,
                "Compared OOF target with the single Shadow ml_target value.",
            ),
            "logistic_parameters": self._comparison(
                "unknown",
                metadata.get("logistic_parameters") or {
                    "random_state": metadata.get("logistic_random_seed")
                },
                None,
                "Shadow history does not record Logistic parameters.",
            ),
            "universe": self._comparison(
                "unknown",
                metadata.get("universe_mode"),
                None,
                "Observed symbols do not prove identical universe construction.",
            ),
            "training_schedule": self._comparison(
                "unknown",
                metadata.get("walk_forward_method"),
                None,
                "Shadow history does not record its training schedule.",
            ),
            "purge_rule": self._comparison(
                "unknown",
                {
                    "method": metadata.get("purge_method"),
                    "version": metadata.get("purge_version"),
                },
                None,
                "Shadow history does not record a purge rule.",
            ),
            "prediction_timing": self._comparison(
                "unknown",
                metadata.get("prediction_timing"),
                None,
                "Shadow as_of_date alone does not prove prediction timing.",
            ),
            "top_k_definition": self._comparison(
                top_k_status,
                metadata.get("top_k_semantics"),
                "ml_rank <= K available" if "ml_rank" in shadow.columns else None,
                "Shadow ranking permits overlap calculation but does not prove identical TopK construction.",
            ),
            "model_version": self._comparison(
                "unknown",
                metadata.get("model_id"),
                {"ids": shadow_models, "names": shadow_model_names},
                "OOF metadata does not expose a comparable registered model version.",
            ),
        }
        critical = (
            "feature_columns",
            "target",
            "logistic_parameters",
            "universe",
            "training_schedule",
            "purge_rule",
            "prediction_timing",
            "top_k_definition",
        )
        mismatches = [name for name in critical if checks[name]["status"] == "mismatch"]
        unknowns = [
            name for name in critical
            if checks[name]["status"] not in {"match"}
        ]
        directly_comparable = not mismatches and not unknowns
        return {
            "checks": checks,
            "model_config_match": "mismatch" if mismatches else (
                "match" if directly_comparable else "unknown"
            ),
            "purge_rule_match": checks["purge_rule"]["status"],
            "training_schedule_match": checks["training_schedule"]["status"],
            "cannot_directly_compare": not directly_comparable,
            "live_vs_oof_comparable": directly_comparable,
            "mismatched_checks": mismatches,
            "unconfirmed_checks": unknowns,
        }

    @staticmethod
    def _identity_value(value: Any) -> str | None:
        if value is None or (not isinstance(value, (str, bytes)) and pd.isna(value)):
            return None
        text = str(value).strip()
        if not text or text.lower() in {"nan", "<na>", "none", "legacy_unknown"}:
            return None
        return text

    @staticmethod
    def _aggregate_status(statuses: list[str]) -> str:
        if not statuses:
            return "not_comparable"
        for status in ("mismatch", "ambiguous", "legacy_unknown", "not_comparable"):
            if status in statuses:
                return status
        return "match" if all(status == "match" for status in statuses) else "not_comparable"

    @staticmethod
    def _top_k_values(value: Any) -> tuple[int, ...] | None:
        if isinstance(value, (list, tuple, set)):
            values = [int(item) for item in value if str(item).isdigit()]
        elif value is None:
            return None
        else:
            values = [int(item) for item in re.findall(r"\d+", str(value))]
        relevant = sorted(set(item for item in values if item in TOP_K))
        return tuple(relevant) if relevant else None

    def _config_equal(self, field: str, expected: Any, actual: Any) -> bool:
        if field == "top_k_definition":
            expected_top_k = self._top_k_values(expected)
            actual_top_k = self._top_k_values(actual)
            return expected_top_k is not None and expected_top_k == actual_top_k
        if field == "model_parameters":
            return json.dumps(
                self._json_value(expected), sort_keys=True, separators=(",", ":")
            ) == json.dumps(
                self._json_value(actual), sort_keys=True, separators=(",", ":")
            )
        if field.endswith("_date"):
            try:
                return self._date_text(expected) == self._date_text(actual)
            except (TypeError, ValueError):
                return str(expected) == str(actual)
        if field in {"feature_count", "universe_size", "random_seed"}:
            try:
                return int(expected) == int(actual)
            except (TypeError, ValueError):
                return False
        return str(expected) == str(actual)

    def _expected_manifest_config(
        self,
        metadata: dict[str, Any],
        oof_for_date: pd.DataFrame,
        prediction_date: pd.Timestamp,
    ) -> tuple[dict[str, Any], str]:
        oof_config = metadata.get("oof_config") or {}
        matching_windows: list[dict[str, Any]] = []
        for candidate in metadata.get("walk_forward_windows") or []:
            if candidate.get("status") != "trained":
                continue
            start = pd.to_datetime(candidate.get("prediction_start_date"), errors="coerce")
            end = pd.to_datetime(candidate.get("prediction_end_date"), errors="coerce")
            if pd.notna(start) and pd.notna(end) and start <= prediction_date <= end:
                matching_windows.append(candidate)
        if len(matching_windows) == 1:
            window = matching_windows[0]
            window_status = "match"
        elif len(matching_windows) > 1:
            window = {}
            window_status = "ambiguous"
        else:
            window = {}
            window_status = "not_comparable"
        window_features = window.get("feature_columns")
        ordered_features = (
            [str(column) for column in window_features]
            if isinstance(window_features, (list, tuple)) and window_features
            else None
        )
        return {
            "target": metadata.get("target") or self._single_text(oof_for_date, "target"),
            "model_type": window.get("model_type"),
            "model_parameters": window.get("model_parameters"),
            "feature_count": window.get("feature_count"),
            "feature_columns_hash": (
                feature_columns_sha256(ordered_features)
                if ordered_features is not None else None
            ),
            "universe_mode": metadata.get("universe_mode"),
            "universe_size": int(oof_for_date["symbol"].astype(str).nunique()),
            "training_start_date": window.get("train_start_date"),
            "training_end_date": window.get("train_end_date"),
            "label_maturity_cutoff": window.get("label_maturity_cutoff"),
            "purge_method": metadata.get("purge_method") or oof_config.get("purge_method"),
            "purge_version": metadata.get("purge_version") or oof_config.get("purge_version"),
            "prediction_timing": metadata.get("prediction_timing")
            or oof_config.get("prediction_timing"),
            "top_k_definition": metadata.get("top_k")
            or oof_config.get("top_k")
            or metadata.get("top_k_semantics"),
            "random_seed": metadata.get("random_seed")
            or metadata.get("logistic_random_seed")
            or oof_config.get("random_seed"),
        }, window_status

    def _load_resolved_manifest(
        self,
        manifest_id: str,
        history_row: pd.Series | None,
        manifest_dir: Path | None,
    ) -> dict[str, Any] | None:
        candidates: list[Path] = []
        if manifest_dir is not None:
            candidates.append(manifest_dir / f"{manifest_id}.json")
        if history_row is not None:
            history_path = self._identity_value(history_row.get("manifest_path"))
            if history_path is not None:
                candidates.append(Path(history_path))
        path = next((candidate for candidate in candidates if candidate.exists()), None)
        if path is None:
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Shadow Manifest is unreadable: {path}") from exc
        if str(payload.get("manifest_id")) != manifest_id:
            raise ValueError(f"Shadow Manifest identity mismatch: {path}")
        if history_row is not None:
            for field in MANIFEST_HISTORY_COLUMNS:
                if field == "manifest_path" or field not in payload:
                    continue
                indexed = self._identity_value(history_row.get(field))
                if indexed is not None and not self._config_equal(field, indexed, payload[field]):
                    raise ValueError(
                        f"Manifest History field {field} conflicts with {manifest_id}"
                    )
        return payload

    def _resolve_shadow_batches(
        self,
        shadow: pd.DataFrame,
        manifest_history: pd.DataFrame | None,
        manifest_dir: str | Path | None,
    ) -> list[dict[str, Any]]:
        work = annotate_shadow_manifest_status(shadow)
        prediction_dates = pd.to_datetime(
            work.get("prediction_date", pd.Series(index=work.index, dtype="string")),
            errors="coerce",
        )
        date_column = "prediction_date" if prediction_dates.notna().any() else "as_of_date"
        work["_date"] = pd.to_datetime(work[date_column], errors="coerce").dt.normalize()
        work["_rank"] = pd.to_numeric(work["ml_rank"], errors="coerce")
        batch_values = work["shadow_batch_id"].map(self._identity_value)
        manifest_values = work["manifest_id"].map(self._identity_value)
        legacy_model = work.get("ml_model_name", pd.Series("", index=work.index)).astype(str)
        legacy_key = (
            "legacy:"
            + work["_date"].astype(str)
            + ":"
            + legacy_model
        )
        work["_batch_group"] = np.where(
            batch_values.notna(),
            "batch:" + batch_values.fillna(""),
            np.where(
                manifest_values.notna(),
                "manifest:" + manifest_values.fillna(""),
                legacy_key,
            ),
        )

        history = pd.DataFrame(columns=MANIFEST_HISTORY_COLUMNS)
        if manifest_history is not None and not manifest_history.empty:
            history = manifest_history.copy()
            missing = sorted(set(MANIFEST_HISTORY_COLUMNS).difference(history.columns))
            if missing:
                raise ValueError(f"Manifest History schema is incomplete: {missing}")
            if history["manifest_id"].astype(str).duplicated().any():
                raise ValueError("Manifest History contains duplicate manifest_id values")
            if history["shadow_batch_id"].astype(str).duplicated().any():
                raise ValueError("Manifest History contains duplicate shadow_batch_id values")
        manifest_root = None if manifest_dir is None else Path(manifest_dir)
        batches: list[dict[str, Any]] = []
        for _, group in work.groupby("_batch_group", sort=False):
            group = group.sort_values(["_date", "_rank", "symbol"], kind="stable")
            dates = group["_date"].dropna().unique()
            if len(dates) != 1:
                raise ValueError("one Shadow batch contains multiple prediction dates")
            date = pd.Timestamp(dates[0])
            direct_manifests = sorted(
                set(filter(None, group["manifest_id"].map(self._identity_value)))
            )
            direct_batches = sorted(
                set(filter(None, group["shadow_batch_id"].map(self._identity_value)))
            )
            if len(direct_manifests) > 1 or len(direct_batches) > 1:
                resolution_status = "ambiguous"
                candidate = pd.DataFrame()
                manifest_id = None
                batch_id = None
            elif direct_manifests:
                manifest_id = direct_manifests[0]
                batch_id = direct_batches[0] if direct_batches else None
                candidate = history.loc[history["manifest_id"].astype(str).eq(manifest_id)]
                resolution_status = "resolved_manifest_id"
            elif direct_batches:
                batch_id = direct_batches[0]
                candidate = history.loc[
                    history["shadow_batch_id"].astype(str).eq(batch_id)
                ]
                if candidate.empty:
                    manifest_id = None
                    resolution_status = "legacy_unknown"
                else:
                    manifest_id = str(candidate.iloc[0]["manifest_id"])
                    resolution_status = "resolved_shadow_batch_id"
            else:
                batch_id = None
                date_text = date.date().isoformat()
                candidate = history.loc[
                    history["prediction_date"].astype(str).eq(date_text)
                ]
                if len(candidate) > 1:
                    manifest_id = None
                    resolution_status = "ambiguous"
                elif len(candidate) == 1:
                    manifest_id = str(candidate.iloc[0]["manifest_id"])
                    batch_id = str(candidate.iloc[0]["shadow_batch_id"])
                    resolution_status = "resolved_unique_date"
                else:
                    manifest_id = None
                    resolution_status = "legacy_unknown"
            history_row = None if candidate.empty else candidate.iloc[0]
            manifest = None
            if manifest_id is not None and resolution_status != "ambiguous":
                manifest = self._load_resolved_manifest(
                    manifest_id, history_row, manifest_root
                )
                if manifest is None:
                    resolution_status = "manifest_json_missing"
                else:
                    resolved_batch = str(manifest.get("shadow_batch_id"))
                    if batch_id is not None and batch_id != resolved_batch:
                        raise ValueError("Shadow row batch id conflicts with Manifest")
                    batch_id = resolved_batch
                    if self._date_text(manifest.get("prediction_date")) != self._date_text(date):
                        raise ValueError("Shadow prediction date conflicts with Manifest")
            row_modes = sorted(
                set(filter(None, group["generation_mode"].map(self._identity_value)))
            )
            if len(row_modes) > 1:
                raise ValueError("one Shadow batch contains multiple generation_mode values")
            generation_mode = (
                str(manifest.get("generation_mode"))
                if manifest is not None
                else (row_modes[0] if row_modes else "legacy_unknown")
            )
            if row_modes and manifest is not None and row_modes[0] != generation_mode:
                raise ValueError("Shadow generation_mode conflicts with Manifest")
            batches.append({
                "date": date,
                "frame": group.drop_duplicates("symbol", keep="first"),
                "shadow_batch_id": batch_id or "legacy_unknown",
                "manifest_id": manifest_id or "legacy_unknown",
                "generation_mode": generation_mode,
                "manifest_resolution_status": resolution_status,
                "manifest": manifest,
            })
        return batches

    def _compare_batch_manifest(
        self,
        manifest: dict[str, Any] | None,
        resolution_status: str,
        expected: dict[str, Any],
        oof_window_resolution_status: str,
    ) -> dict[str, Any]:
        if resolution_status == "ambiguous":
            statuses = {field: "ambiguous" for field in MANIFEST_COMPARISON_FIELDS}
        elif resolution_status == "legacy_unknown":
            statuses = {field: "legacy_unknown" for field in MANIFEST_COMPARISON_FIELDS}
        elif manifest is None:
            statuses = {field: "not_comparable" for field in MANIFEST_COMPARISON_FIELDS}
        else:
            statuses = {}
            for field in MANIFEST_COMPARISON_FIELDS:
                if (
                    field in WINDOW_MANIFEST_FIELDS
                    and oof_window_resolution_status != "match"
                ):
                    statuses[field] = oof_window_resolution_status
                    continue
                expected_value = expected.get(field)
                shadow_value = manifest.get(field)
                if expected_value is None or shadow_value is None:
                    statuses[field] = "not_comparable"
                else:
                    statuses[field] = (
                        "match"
                        if self._config_equal(field, expected_value, shadow_value)
                        else "mismatch"
                    )
        critical_statuses = [statuses[field] for field in CRITICAL_MANIFEST_FIELDS]
        model_status = self._aggregate_status(critical_statuses)
        purge_status = self._aggregate_status([
            statuses["purge_method"], statuses["purge_version"]
        ])
        training_status = self._aggregate_status([
            statuses["training_start_date"],
            statuses["training_end_date"],
            statuses["label_maturity_cutoff"],
        ])
        return {
            "field_statuses": statuses,
            "model_config_match": model_status,
            "purge_rule_match": purge_status,
            "training_schedule_match": training_status,
            "prediction_timing_match": statuses["prediction_timing"],
            "strictly_comparable": all(status == "match" for status in critical_statuses),
        }

    def reconcile_live_shadow(
        self,
        oof: pd.DataFrame,
        shadow: pd.DataFrame | None,
        metadata: dict[str, Any],
        manifest_history: pd.DataFrame | None = None,
        manifest_dir: str | Path | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        output_columns = [
            "date", "shadow_batch_id", "manifest_id", "generation_mode",
            "manifest_resolution_status", "oof_window_resolution_status",
            "oof_symbol_count", "shadow_symbol_count",
            "top10_overlap_count", "top20_overlap_count", "top50_overlap_count",
            "top10_jaccard", "top20_jaccard", "top50_jaccard",
            "rank_spearman", "score_correlation", "oof_top20_future_return_5d",
            "shadow_top20_future_return_5d", "outside_top50_return_5d",
            "model_config_match", "purge_rule_match", "training_schedule_match",
            "prediction_timing_match", "feature_columns_hash_match",
            "model_parameters_match", "strictly_comparable",
            "oof_dataset_hash", "shadow_dataset_hash", "oof_git_commit",
            "shadow_git_commit", "cannot_directly_compare",
        ]
        empty_counts = {
            "manifest_resolution_summary": {},
            "live_shadow_batch_count": 0,
            "historical_replay_batch_count": 0,
            "legacy_unknown_batch_count": 0,
            "ambiguous_batch_count": 0,
            "strictly_comparable_batch_count": 0,
        }
        if shadow is None:
            summary = {
                "status": "shadow_history_missing",
                "common_date_count": 0,
                "live_vs_oof_comparable": False,
                "cannot_directly_compare": True,
                "primary_warning": "Shadow history was not supplied; live reconciliation is unavailable.",
                "checks": {},
                **empty_counts,
            }
            return pd.DataFrame(columns=output_columns), summary

        shadow = annotate_shadow_manifest_status(shadow)
        required_oof = {"symbol", "rank", "future_return_5d"}
        required_shadow = {"as_of_date", "symbol", "ml_rank"}
        oof_date_column = "prediction_date" if "prediction_date" in oof.columns else "as_of_date"
        missing_oof = required_oof.union({oof_date_column}).difference(oof.columns)
        missing_shadow = required_shadow.difference(shadow.columns)
        if missing_oof or missing_shadow:
            raise ValueError(
                "reconciliation columns missing: "
                f"oof={sorted(missing_oof)}, shadow={sorted(missing_shadow)}"
            )

        legacy_comparison = self.static_comparability(oof, shadow, metadata)
        batches = self._resolve_shadow_batches(shadow, manifest_history, manifest_dir)
        oof_work = oof.copy()
        oof_work["_date"] = pd.to_datetime(
            oof_work[oof_date_column], errors="coerce"
        ).dt.normalize()
        oof_work["_rank"] = pd.to_numeric(oof_work["rank"], errors="coerce")
        oof_work = oof_work.sort_values(["_date", "_rank", "symbol"], kind="stable")
        oof_work = oof_work.drop_duplicates(["_date", "symbol"], keep="first")

        rows: list[dict[str, Any]] = []
        batch_checks: list[dict[str, Any]] = []
        for batch in batches:
            date = batch["date"]
            historical = oof_work.loc[oof_work["_date"].eq(date)].copy()
            if historical.empty:
                continue
            live = batch["frame"].copy()
            expected, window_status = self._expected_manifest_config(
                metadata, historical, date
            )
            compared = self._compare_batch_manifest(
                batch["manifest"],
                batch["manifest_resolution_status"],
                expected,
                window_status,
            )
            manifest = batch["manifest"] or {}
            row: dict[str, Any] = {
                "date": self._date_text(date),
                "shadow_batch_id": batch["shadow_batch_id"],
                "manifest_id": batch["manifest_id"],
                "generation_mode": batch["generation_mode"],
                "manifest_resolution_status": batch["manifest_resolution_status"],
                "oof_window_resolution_status": window_status,
                "oof_symbol_count": int(len(historical)),
                "shadow_symbol_count": int(len(live)),
                "model_config_match": compared["model_config_match"],
                "purge_rule_match": compared["purge_rule_match"],
                "training_schedule_match": compared["training_schedule_match"],
                "prediction_timing_match": compared["prediction_timing_match"],
                "feature_columns_hash_match": compared["field_statuses"][
                    "feature_columns_hash"
                ],
                "model_parameters_match": compared["field_statuses"][
                    "model_parameters"
                ],
                "strictly_comparable": compared["strictly_comparable"],
                "oof_dataset_hash": metadata.get("dataset_hash"),
                "shadow_dataset_hash": manifest.get("dataset_hash"),
                "oof_git_commit": metadata.get("code_version") or metadata.get("git_commit"),
                "shadow_git_commit": manifest.get("git_commit"),
                "cannot_directly_compare": not compared["strictly_comparable"],
            }
            batch_checks.append({
                "date": row["date"],
                "shadow_batch_id": row["shadow_batch_id"],
                "manifest_id": row["manifest_id"],
                "oof_window_resolution_status": window_status,
                "field_statuses": compared["field_statuses"],
            })
            for top_k in TOP_K:
                oof_symbols = set(
                    historical.loc[historical["_rank"].le(top_k), "symbol"].astype(str)
                )
                shadow_symbols = set(
                    live.loc[live["_rank"].le(top_k), "symbol"].astype(str)
                )
                intersection = oof_symbols.intersection(shadow_symbols)
                union = oof_symbols.union(shadow_symbols)
                row[f"top{top_k}_overlap_count"] = int(len(intersection))
                row[f"top{top_k}_jaccard"] = (
                    None if not union else float(len(intersection) / len(union))
                )
            common = historical[["symbol", "_rank"]].merge(
                live[["symbol", "_rank"]],
                on="symbol",
                how="inner",
                suffixes=("_oof", "_shadow"),
            )
            row["rank_spearman"] = self._spearman(
                common["_rank_oof"], common["_rank_shadow"]
            )
            score_correlation = None
            if "model_score" in historical.columns and "ml_score" in live.columns:
                scores = historical[["symbol", "model_score"]].merge(
                    live[["symbol", "ml_score"]], on="symbol", how="inner"
                )
                scores["model_score"] = pd.to_numeric(scores["model_score"], errors="coerce")
                scores["ml_score"] = pd.to_numeric(scores["ml_score"], errors="coerce")
                scores = scores.dropna()
                if len(scores) >= 2:
                    value = scores["model_score"].corr(scores["ml_score"])
                    score_correlation = None if pd.isna(value) else float(value)
            row["score_correlation"] = score_correlation
            outcomes = historical[["symbol", "_rank", "future_return_5d"]].copy()
            outcomes["future_return_5d"] = pd.to_numeric(
                outcomes["future_return_5d"], errors="coerce"
            )
            row["oof_top20_future_return_5d"] = self._mean(
                outcomes.loc[outcomes["_rank"].le(20), "future_return_5d"]
            )
            shadow_top20 = live.loc[live["_rank"].le(20), ["symbol"]].merge(
                outcomes[["symbol", "future_return_5d"]], on="symbol", how="left"
            )
            row["shadow_top20_future_return_5d"] = self._mean(
                shadow_top20["future_return_5d"]
            )
            row["outside_top50_return_5d"] = self._mean(
                outcomes.loc[outcomes["_rank"].gt(50), "future_return_5d"]
            )
            rows.append(row)

        by_date = pd.DataFrame(rows, columns=output_columns)
        if not by_date.empty:
            by_date = by_date.sort_values(
                ["date", "shadow_batch_id"], kind="stable"
            ).reset_index(drop=True)
        resolution_counts: dict[str, int] = {}
        for batch in batches:
            status = batch["manifest_resolution_status"]
            resolution_counts[status] = resolution_counts.get(status, 0) + 1
        live_batch_count = sum(
            batch["generation_mode"] == "live_shadow" for batch in batches
        )
        replay_batch_count = sum(
            batch["generation_mode"] == "historical_replay" for batch in batches
        )
        legacy_batch_count = sum(
            batch["generation_mode"] == "legacy_unknown"
            or batch["manifest_resolution_status"] == "legacy_unknown"
            for batch in batches
        )
        ambiguous_batch_count = sum(
            batch["manifest_resolution_status"] == "ambiguous" for batch in batches
        )
        live_evidence = by_date.loc[
            by_date["generation_mode"].eq("live_shadow")
        ] if not by_date.empty else by_date
        live_comparable = bool(
            not live_evidence.empty and live_evidence["strictly_comparable"].all()
        )
        if by_date.empty:
            reconciliation_status = "no_common_dates"
            reconciliation_warning = "OOF and Shadow have no common evaluation dates."
        elif not live_comparable:
            reconciliation_status = "cannot_directly_compare"
            reconciliation_warning = (
                "No complete set of comparable live_shadow batches is available; "
                "historical replay and legacy evidence remain descriptive only."
            )
        else:
            reconciliation_status = "comparable"
            reconciliation_warning = None
        summary_status_source = live_evidence if not live_evidence.empty else by_date
        summary = {
            **legacy_comparison,
            "status": reconciliation_status,
            "comparison_scope": (
                "direct_model_reconciliation" if live_comparable else "descriptive_overlap_only"
            ),
            "cannot_directly_compare": not live_comparable,
            "live_vs_oof_comparable": live_comparable,
            "common_date_count": int(by_date["date"].nunique()) if not by_date.empty else 0,
            "common_batch_count": int(len(by_date)),
            "common_start_date": None if by_date.empty else str(by_date["date"].min()),
            "common_end_date": None if by_date.empty else str(by_date["date"].max()),
            "model_config_match": self._aggregate_status(
                summary_status_source["model_config_match"].astype(str).tolist()
            ),
            "purge_rule_match": self._aggregate_status(
                summary_status_source["purge_rule_match"].astype(str).tolist()
            ),
            "training_schedule_match": self._aggregate_status(
                summary_status_source["training_schedule_match"].astype(str).tolist()
            ),
            "manifest_resolution_summary": dict(sorted(resolution_counts.items())),
            "live_shadow_batch_count": int(live_batch_count),
            "historical_replay_batch_count": int(replay_batch_count),
            "legacy_unknown_batch_count": int(legacy_batch_count),
            "ambiguous_batch_count": int(ambiguous_batch_count),
            "strictly_comparable_batch_count": int(
                by_date["strictly_comparable"].sum() if not by_date.empty else 0
            ),
            "batch_configuration_checks": batch_checks,
            "avg_top10_jaccard": self._mean(self._numeric(live_evidence, "top10_jaccard")),
            "avg_top20_jaccard": self._mean(self._numeric(live_evidence, "top20_jaccard")),
            "avg_top50_jaccard": self._mean(self._numeric(live_evidence, "top50_jaccard")),
            "avg_rank_spearman": self._mean(self._numeric(live_evidence, "rank_spearman")),
            "avg_score_correlation": self._mean(
                self._numeric(live_evidence, "score_correlation")
            ),
            "primary_warning": reconciliation_warning,
        }
        return by_date, summary

    @staticmethod
    def _period_record(recent: pd.DataFrame, period: str) -> dict[str, Any]:
        selected = recent.loc[recent["period"].eq(period)]
        if selected.empty:
            return {}
        return {
            key: value
            for key, value in selected.iloc[0].to_dict().items()
            if not str(key).startswith("_")
        }

    @staticmethod
    def _signal_status(top20_excess: Any, spearman: Any) -> str:
        if top20_excess is None or spearman is None or pd.isna(top20_excess) or pd.isna(spearman):
            return "unavailable"
        if top20_excess > 0 and spearman > 0:
            return "positive"
        if top20_excess < 0 and spearman < 0:
            return "negative"
        return "mixed"

    def _max_negative_run(self, values: pd.Series) -> int:
        best = current = 0
        for value in pd.to_numeric(values, errors="coerce"):
            current = current + 1 if pd.notna(value) and value < 0 else 0
            best = max(best, current)
        return int(best)

    def temporal_summary(
        self,
        monthly: pd.DataFrame,
        rolling: pd.DataFrame,
        recent: pd.DataFrame,
        daily: pd.DataFrame,
        weekly: pd.DataFrame,
        reconciliation: dict[str, Any],
    ) -> dict[str, Any]:
        full = self._period_record(recent, "full_history")
        last40 = self._period_record(recent, "last_40_trading_days")
        full_excess = full.get("top20_excess_vs_outside_5d")
        recent_excess = last40.get("top20_excess_vs_outside_5d")
        full_spearman = full.get("avg_spearman_5d")
        recent_spearman = last40.get("avg_spearman_5d")
        degradation_reasons: list[str] = []
        if recent_excess is not None and not pd.isna(recent_excess) and recent_excess < 0:
            degradation_reasons.append("last_40_trading_days Top20 excess is below zero")
        if recent_spearman is not None and not pd.isna(recent_spearman) and recent_spearman < 0:
            degradation_reasons.append("last_40_trading_days Spearman 5D is below zero")
        if (
            full_excess is not None and recent_excess is not None
            and not pd.isna(full_excess) and not pd.isna(recent_excess)
            and full_excess - recent_excess > DEGRADATION_THRESHOLDS["top20_excess_decline"]
        ):
            degradation_reasons.append("Top20 excess declined by more than 0.005 versus full history")
        if (
            full_spearman is not None and recent_spearman is not None
            and not pd.isna(full_spearman) and not pd.isna(recent_spearman)
            and full_spearman - recent_spearman > DEGRADATION_THRESHOLDS["spearman_decline"]
        ):
            degradation_reasons.append("Spearman 5D declined by more than 0.05 versus full history")

        avg_jaccard = reconciliation.get("avg_top20_jaccard")
        if (
            reconciliation.get("live_vs_oof_comparable")
            and avg_jaccard is not None
            and avg_jaccard < DEGRADATION_THRESHOLDS["low_top20_jaccard"]
        ):
            degradation_reasons.append("comparable Shadow Top20 Jaccard is below 0.30")

        prepared = self._prepare_daily(daily)
        max_negative_days = self._max_negative_run(
            self._numeric(prepared, "top20_excess_vs_outside_5d")
        )
        full_weeks = weekly
        if "week_type" in weekly.columns:
            full_weeks = weekly.loc[weekly["week_type"].eq("full_week")]
        max_negative_weeks = self._max_negative_run(
            self._numeric(full_weeks, "top20_excess_vs_outside")
        )
        temporal_degradation = bool(degradation_reasons)
        primary_warning = degradation_reasons[0] if degradation_reasons else (
            reconciliation.get("primary_warning")
        )
        latest_rolling: dict[str, dict[str, Any]] = {}
        for window in ROLLING_WINDOWS:
            candidates = rolling.loc[rolling["window_days"].eq(window)]
            if not candidates.empty:
                latest_rolling[str(window)] = candidates.iloc[-1].to_dict()
        return {
            "temporal_stability_summary": {
                "monthly_count": int(len(monthly)),
                "rolling_windows": list(ROLLING_WINDOWS),
                "latest_rolling_by_window": latest_rolling,
                "degradation_thresholds": dict(DEGRADATION_THRESHOLDS),
                "max_consecutive_negative_top20_excess_dates": max_negative_days,
                "max_consecutive_negative_top20_excess_weeks": max_negative_weeks,
                "metric_definitions": {
                    "primary_horizon": "5D",
                    "positive_excess_date_rate": "share of dates with Top20 excess_vs_outside_5d > 0",
                    "rolling_windows": "trailing trading-date cohorts ending on window_end_date",
                },
                "degradation_reasons": degradation_reasons,
            },
            "recent_period_summary": {
                str(row["period"]): {
                    key: value for key, value in row.items() if key != "period"
                }
                for row in recent.to_dict(orient="records")
            },
            "live_shadow_reconciliation_summary": reconciliation,
            "historical_signal_status": self._signal_status(full_excess, full_spearman),
            "recent_signal_status": self._signal_status(recent_excess, recent_spearman),
            "temporal_degradation_detected": temporal_degradation,
            "live_vs_oof_comparable": bool(reconciliation.get("live_vs_oof_comparable", False)),
            "primary_warning": primary_warning,
        }

    def analyze(
        self,
        oof: pd.DataFrame,
        daily: pd.DataFrame,
        weekly: pd.DataFrame,
        metadata: dict[str, Any],
        shadow: pd.DataFrame | None = None,
        manifest_history: pd.DataFrame | None = None,
        manifest_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        monthly = self.monthly_stability(daily)
        rolling = self.rolling_stability(daily)
        recent = self.recent_period_comparison(daily)
        reconciliation_by_date, reconciliation_summary = self.reconcile_live_shadow(
            oof, shadow, metadata, manifest_history, manifest_dir
        )
        summary_fields = self._json_value(self.temporal_summary(
            monthly, rolling, recent, daily, weekly, reconciliation_summary
        ))
        return {
            "monthly_stability": monthly,
            "rolling_stability": rolling,
            "recent_period_comparison": recent,
            "live_shadow_reconciliation": reconciliation_by_date,
            "live_shadow_reconciliation_summary": reconciliation_summary,
            "summary_fields": summary_fields,
        }

    def write_outputs(
        self,
        output_dir: str | Path,
        analysis: dict[str, Any],
    ) -> dict[str, str]:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        paths = {key: str(output / name) for key, name in self.OUTPUT_NAMES.items()}
        atomic_write_csv(
            paths["monthly_stability"], analysis["monthly_stability"]
        )
        atomic_write_csv(
            paths["rolling_stability"], analysis["rolling_stability"]
        )
        atomic_write_csv(
            paths["recent_period_comparison"], analysis["recent_period_comparison"]
        )
        atomic_write_csv(
            paths["live_shadow_reconciliation"],
            analysis["live_shadow_reconciliation"],
        )
        self._write_json(
            Path(paths["live_shadow_reconciliation_summary"]),
            analysis["live_shadow_reconciliation_summary"],
        )
        return paths

    def analyze_existing(
        self,
        output_dir: str | Path,
        shadow_history_path: str | Path | None = None,
    ) -> dict[str, Any]:
        output = Path(output_dir)
        required = {
            "oof": output / "unified_oof_predictions.csv",
            "daily": output / "daily_evaluation_by_date.csv",
            "weekly": output / "weekly_evaluation_by_week.csv",
            "metadata": output / "unified_model_evaluation_metadata.json",
            "summary": output / "unified_model_evaluation_summary.json",
        }
        missing = [str(path) for path in required.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"existing evaluation outputs missing: {missing}")
        oof = self.read_csv(required["oof"])
        daily = self.read_csv(required["daily"])
        weekly = self.read_csv(required["weekly"])
        metadata = json.loads(required["metadata"].read_text(encoding="utf-8"))
        summary = json.loads(required["summary"].read_text(encoding="utf-8"))
        shadow = None
        manifest_history = None
        manifest_dir = None
        if shadow_history_path is not None and Path(shadow_history_path).exists():
            shadow_path = Path(shadow_history_path)
            shadow = annotate_shadow_manifest_status(self.read_csv(shadow_path))
            manifest_history_path = shadow_path.parent / "ml_shadow_manifest_history.csv"
            if manifest_history_path.exists():
                manifest_history = self.read_csv(manifest_history_path)
            candidate_manifest_dir = shadow_path.parent / "manifests"
            if candidate_manifest_dir.exists():
                manifest_dir = candidate_manifest_dir
        analysis = self.analyze(
            oof,
            daily,
            weekly,
            metadata,
            shadow,
            manifest_history,
            manifest_dir,
        )
        paths = self.write_outputs(output, analysis)
        summary.update(analysis["summary_fields"])
        self._write_json(required["summary"], summary)
        metadata.setdefault("output_files", {}).update(paths)
        self._write_json(required["metadata"], metadata)
        return {"summary": summary, "metadata": metadata, "output_files": paths}
