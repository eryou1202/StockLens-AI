from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.ml.shadow_manifest import atomic_write_csv, atomic_write_json


DEDUP_VERSION = "research_cohort_dedup_v1_1"
DEFAULT_DEDUP_KEY = ("as_of_date", "symbol")
AUTO_DEDUP_CLASSIFICATIONS = {
    "exact_duplicate",
    "snapshot_refresh",
    "outcome_refresh",
}


def deterministic_dedup(
    frame: pd.DataFrame,
    *,
    dedup_key: Iterable[str] = DEFAULT_DEDUP_KEY,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    keys = tuple(str(value) for value in dedup_key)
    work = frame.copy().reset_index(drop=True)
    if work.empty:
        summary = {
            "source_row_mode": "dedup",
            "dedup_key": list(keys),
            "dedup_policy": "latest valid snapshot, then completeness, then stable id",
            "raw_row_count": 0,
            "dedup_row_count": 0,
            "removed_duplicate_count": 0,
            "auto_deduplicated_row_count": 0,
            "semantic_collision_excluded_row_count": 0,
            "invalid_key_excluded_row_count": 0,
            "total_excluded_from_default_cohort_count": 0,
            "duplicate_group_count": 0,
            "sort_fields": [],
            "valid_key_row_count": 0,
            "recovered_key_row_count": 0,
            "invalid_key_row_count": 0,
            "invalid_key_symbol_count": 0,
            "invalid_key_excluded_from_cohort_count": 0,
            "semantic_collision_row_count": 0,
            "semantic_collision_group_count": 0,
        }
        return work, work, summary
    missing = sorted(set(keys) - set(work.columns))
    if missing:
        raise ValueError(f"dedup input missing key columns: {missing}")
    work["_input_order"] = np.arange(len(work))
    if "dedup_key_status" not in work:
        valid_key = pd.Series(True, index=work.index)
        for key in keys:
            valid_key &= work[key].notna() & work[key].astype(str).str.strip().ne("")
        work["dedup_key_status"] = np.where(valid_key, "valid", "invalid")
    work["dedup_key_status"] = work["dedup_key_status"].fillna("invalid").astype(str)
    valid_mask = work["dedup_key_status"].isin({"valid", "recovered"})
    timestamp_fields = [
        value
        for value in ("snapshot_at", "updated_at", "created_at", "as_of_time")
        if value in work.columns
    ]
    timestamp_field = timestamp_fields[0] if timestamp_fields else None
    work["_dedup_timestamp"] = (
        _parse_datetime_series(work[timestamp_field])
        if timestamp_field
        else pd.NaT
    )
    excluded = {
        *keys,
        "_input_order",
        "_dedup_timestamp",
        "metadata_json",
    }
    completeness_columns = [
        column for column in work.columns
        if column not in excluded and not column.startswith("_")
    ]
    work["_data_completeness"] = (
        work[completeness_columns].notna().sum(axis=1)
        if completeness_columns else 0
    )
    stable_field = next(
        (value for value in ("id", "signal_id") if value in work.columns),
        None,
    )
    if stable_field:
        work["_stable_id"] = work[stable_field].fillna("").astype(str)
    else:
        stable_columns = sorted(
            column for column in frame.columns if not column.startswith("_")
        )
        canonical = work.loc[:, stable_columns].astype("string").fillna("").apply(
            lambda row: "|".join(row.astype(str)), axis=1
        )
        work["_stable_id"] = canonical
    classifications = classify_dedup_groups(work, keys)
    work = work.merge(
        classifications,
        on=list(keys),
        how="left",
        suffixes=("", "_group"),
    )
    fallback_classification = pd.Series(
        np.where(valid_mask, "exact_duplicate", "invalid_key"),
        index=work.index,
    )
    work["group_classification"] = work["group_classification"].fillna(
        fallback_classification
    )
    valid_mask = work["dedup_key_status"].isin({"valid", "recovered"})
    eligible_mask = valid_mask & work["group_classification"].isin(
        AUTO_DEDUP_CLASSIFICATIONS
    )
    sort_columns = [
        *keys,
        "_dedup_timestamp",
        "_data_completeness",
        "_stable_id",
    ]
    ordered = work.loc[eligible_mask].sort_values(
        sort_columns, kind="stable", na_position="first"
    )
    canonical = ordered.drop_duplicates(list(keys), keep="last").copy()
    canonical_ids = canonical.set_index(list(keys))["_stable_id"].to_dict()
    work["_canonical_stable_id"] = [
        canonical_ids.get(tuple(row))
        for row in work.loc[:, list(keys)].itertuples(index=False, name=None)
    ]
    work["is_duplicate"] = work["_stable_id"].ne(
        work["_canonical_stable_id"]
    ) & work["_canonical_stable_id"].notna()
    work["duplicate_of"] = work["_canonical_stable_id"].where(
        work["is_duplicate"], None
    )
    duplicate_group_sizes = work.loc[valid_mask].groupby(
        list(keys), dropna=False
    ).size()
    work["duplicate_group_size"] = (
        work.groupby(list(keys), dropna=False)[keys[0]].transform("size").astype(int)
    )
    duplicate_groups = duplicate_group_sizes.loc[duplicate_group_sizes.gt(1)]
    duplicate_rows = work.loc[
        valid_mask
        & work.set_index(list(keys)).index.isin(duplicate_groups.index)
    ].copy()
    canonical = canonical.sort_values(list(keys), kind="stable").reset_index(drop=True)
    public_drop = [
        "_input_order",
        "_dedup_timestamp",
        "_data_completeness",
        "_stable_id",
        "_canonical_stable_id",
    ]
    dedup = canonical.drop(columns=public_drop, errors="ignore")
    audit = work.drop(columns=["_dedup_timestamp"], errors="ignore")
    summary = {
        "source_row_mode": "dedup",
        "dedup_version": DEDUP_VERSION,
        "dedup_key": list(keys),
        "dedup_policy": "latest valid snapshot, then completeness, then stable id",
        "raw_row_count": int(len(work)),
        "dedup_row_count": int(len(dedup)),
        "removed_duplicate_count": int(len(work) - len(dedup)),
        "auto_deduplicated_row_count": int(
            eligible_mask.sum() - len(canonical)
        ),
        "semantic_collision_excluded_row_count": int(
            work["group_classification"].eq("semantic_collision").sum()
        ),
        "invalid_key_excluded_row_count": int(
            work["dedup_key_status"].eq("invalid").sum()
        ),
        "total_excluded_from_default_cohort_count": int(
            len(work) - len(dedup)
        ),
        "duplicate_group_count": int(len(duplicate_groups)),
        "duplicate_row_count": int(len(duplicate_rows)),
        "duplicate_rate": (
            0.0 if work.empty else float((len(work) - len(dedup)) / len(work))
        ),
        "valid_key_row_count": int(work["dedup_key_status"].eq("valid").sum()),
        "recovered_key_row_count": int(
            work["dedup_key_status"].eq("recovered").sum()
        ),
        "invalid_key_row_count": int(
            work["dedup_key_status"].eq("invalid").sum()
        ),
        "invalid_key_symbol_count": int(
            work.loc[
                work["dedup_key_status"].eq("invalid"), "symbol"
            ].nunique()
        ),
        "invalid_key_excluded_from_cohort_count": int(
            work["dedup_key_status"].eq("invalid").sum()
        ),
        "semantic_collision_row_count": int(
            work["group_classification"].eq("semantic_collision").sum()
        ),
        "semantic_collision_group_count": int(
            classifications["group_classification"]
            .eq("semantic_collision")
            .sum()
        ),
        "sort_fields": [
            *([timestamp_field] if timestamp_field else []),
            "data_completeness",
            stable_field or "canonical_row_text",
        ],
    }
    return dedup, audit, summary


def classify_dedup_groups(
    frame: pd.DataFrame,
    keys: Iterable[str] = DEFAULT_DEDUP_KEY,
) -> pd.DataFrame:
    key_columns = list(keys)
    columns = [
        *key_columns,
        "group_classification",
        "collision_reason",
        "group_row_count",
        "distinct_signal_id_count",
        "distinct_snapshot_id_count",
        "distinct_as_of_time_count",
        "distinct_source_type_count",
        "distinct_action_count",
        "distinct_model_version_count",
        "distinct_prediction_timing_count",
        "distinct_strategy_count",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    valid = frame.loc[
        frame.get(
            "dedup_key_status",
            pd.Series("valid", index=frame.index),
        ).isin({"valid", "recovered"})
    ].copy()
    if valid.empty:
        return pd.DataFrame(columns=columns)

    semantic_fields = (
        "signal_id",
        "source_type",
        "action",
        "model_version",
        "prediction_timing",
        "strategy",
    )
    rows: list[dict[str, Any]] = []
    for key, group in valid.groupby(key_columns, dropna=False, sort=True):
        key_values = key if isinstance(key, tuple) else (key,)
        distinct = {
            field: (
                int(
                    group[field]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .loc[lambda values: values.ne("")]
                    .nunique()
                )
                if field in group
                else 0
            )
            for field in (
                "signal_id",
                "snapshot_id",
                "as_of_time",
                "source_type",
                "action",
                "model_version",
                "prediction_timing",
                "strategy",
            )
        }
        collision_fields = [
            field for field in semantic_fields if distinct[field] > 1
        ]
        if collision_fields:
            classification = "semantic_collision"
            reason = "multiple semantic identities: " + ",".join(collision_fields)
        elif len(group) == 1:
            classification = "exact_duplicate"
            reason = None
        elif distinct["snapshot_id"] > 1 or distinct["as_of_time"] > 1:
            classification = "snapshot_refresh"
            reason = None
        else:
            outcome_columns = [
                column
                for column in group.columns
                if column.startswith("future_")
                or column.startswith("hit_")
                or column in {"feedback_status", "tracking_status", "updated_at"}
            ]
            changed = any(
                group[column].astype("string").fillna("").nunique() > 1
                for column in outcome_columns
            )
            classification = "outcome_refresh" if changed else "exact_duplicate"
            reason = None
        record = {
            key_columns[index]: key_values[index]
            for index in range(len(key_columns))
        }
        record.update({
            "group_classification": classification,
            "collision_reason": reason,
            "group_row_count": int(len(group)),
            **{
                f"distinct_{field}_count": count
                for field, count in distinct.items()
            },
        })
        rows.append(record)
    return pd.DataFrame(rows, columns=columns)


def _parse_datetime_series(values: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(values, errors="coerce", format="mixed")
    except TypeError:
        return pd.to_datetime(values, errors="coerce")


class RecommendationFeedbackDataQuality:
    TABLES = ("recommendation_tracking", "signal_feedback")

    def __init__(self, database_path: str | Path = "data/signals.sqlite") -> None:
        self.database_path = Path(database_path)

    def run(
        self,
        *,
        data_quality_dir: str | Path = "data/data_quality",
        tracking_dir: str | Path = "data/recommendation_tracking",
        feedback_dir: str | Path = "data/feedback",
    ) -> dict[str, Any]:
        db_state_before = self._db_state()
        table_frames = self._load_tables()
        results: dict[str, dict[str, Any]] = {}
        all_duplicate_rows: list[pd.DataFrame] = []
        all_duplicate_groups: list[pd.DataFrame] = []
        all_group_classifications: list[pd.DataFrame] = []
        all_invalid_rows: list[pd.DataFrame] = []
        outputs = {
            "recommendation_tracking": {
                "raw": Path(tracking_dir) / "recommendation_tracking_raw_audit.csv",
                "dedup": Path(tracking_dir) / "recommendation_tracking_dedup_cohort.csv",
                "summary": Path(tracking_dir) / "recommendation_tracking_dedup_summary.json",
                "quality": Path(tracking_dir) / "recommendation_tracking_data_quality.json",
            },
            "signal_feedback": {
                "raw": Path(feedback_dir) / "signal_feedback_raw_audit.csv",
                "dedup": Path(feedback_dir) / "signal_feedback_dedup_cohort.csv",
                "summary": Path(feedback_dir) / "signal_feedback_dedup_summary.json",
                "quality": Path(feedback_dir) / "signal_feedback_data_quality.json",
            },
        }
        for table, raw in table_frames.items():
            prepared = self._prepare(
                raw,
                table,
                getattr(self, "_snapshot_lookup", pd.DataFrame()),
            )
            dedup, audit, summary = deterministic_dedup(prepared)
            quality = self._quality(table, prepared, dedup, summary)
            table_outputs = outputs[table]
            atomic_write_csv(table_outputs["raw"], audit)
            atomic_write_csv(table_outputs["dedup"], dedup)
            atomic_write_json(table_outputs["summary"], summary)
            atomic_write_json(table_outputs["quality"], quality)
            duplicate_rows = audit.loc[
                audit["duplicate_group_size"].fillna(0).gt(1)
            ].copy()
            if not duplicate_rows.empty:
                if "source_table" not in duplicate_rows:
                    duplicate_rows.insert(0, "source_table", table)
                all_duplicate_rows.append(duplicate_rows)
            groups = self._duplicate_groups(prepared, table)
            if not groups.empty:
                all_duplicate_groups.append(groups)
            classifications = classify_dedup_groups(prepared)
            if not classifications.empty:
                classifications.insert(0, "source_table", table)
                all_group_classifications.append(classifications)
            invalid = audit.loc[
                audit["dedup_key_status"].eq("invalid")
            ].copy()
            if not invalid.empty:
                if "source_table" not in invalid:
                    invalid.insert(0, "source_table", table)
                all_invalid_rows.append(invalid)
            results[table] = {
                "summary": summary,
                "quality": quality,
                "outputs": {
                    key: str(value) for key, value in table_outputs.items()
                },
            }

        duplicate_rows_frame = (
            pd.concat(all_duplicate_rows, ignore_index=True, sort=False)
            if all_duplicate_rows else pd.DataFrame()
        )
        duplicate_groups_frame = (
            pd.concat(all_duplicate_groups, ignore_index=True, sort=False)
            if all_duplicate_groups else pd.DataFrame()
        )
        quality_dir = Path(data_quality_dir)
        duplicate_path = (
            quality_dir
            / "recommendation_tracking_feedback_duplicates.csv"
        )
        group_path = (
            quality_dir
            / "recommendation_tracking_feedback_duplicate_groups.csv"
        )
        audit_path = (
            quality_dir
            / "recommendation_tracking_feedback_audit.json"
        )
        invalid_path = quality_dir / "invalid_dedup_key_rows.csv"
        classification_path = (
            quality_dir
            / "recommendation_tracking_feedback_group_classification.csv"
        )
        collision_path = (
            quality_dir
            / "recommendation_tracking_feedback_semantic_collisions.csv"
        )
        atomic_write_csv(duplicate_path, duplicate_rows_frame)
        atomic_write_csv(group_path, duplicate_groups_frame)
        invalid_frame = (
            pd.concat(all_invalid_rows, ignore_index=True, sort=False)
            if all_invalid_rows else pd.DataFrame()
        )
        classifications_frame = (
            pd.concat(
                all_group_classifications, ignore_index=True, sort=False
            )
            if all_group_classifications else pd.DataFrame()
        )
        collisions_frame = classifications_frame.loc[
            classifications_frame.get(
                "group_classification", pd.Series(dtype=str)
            ).eq("semantic_collision")
        ].copy()
        atomic_write_csv(invalid_path, invalid_frame)
        atomic_write_csv(classification_path, classifications_frame)
        atomic_write_csv(collision_path, collisions_frame)
        db_state_after = self._db_state()
        payload = {
            "audit_version": "recommendation_tracking_feedback_audit_v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "database_path": str(self.database_path),
            "tables": results,
            "raw_row_count": int(sum(
                item["summary"]["raw_row_count"] for item in results.values()
            )),
            "dedup_row_count": int(sum(
                item["summary"]["dedup_row_count"] for item in results.values()
            )),
            "duplicate_row_count": int(sum(
                item["summary"]["duplicate_row_count"] for item in results.values()
            )),
            "duplicate_group_count": int(sum(
                item["summary"]["duplicate_group_count"] for item in results.values()
            )),
            "valid_key_row_count": int(sum(
                item["summary"]["valid_key_row_count"] for item in results.values()
            )),
            "recovered_key_row_count": int(sum(
                item["summary"]["recovered_key_row_count"]
                for item in results.values()
            )),
            "invalid_key_row_count": int(sum(
                item["summary"]["invalid_key_row_count"] for item in results.values()
            )),
            "invalid_key_symbol_count": int(invalid_frame["symbol"].nunique())
            if "symbol" in invalid_frame else 0,
            "invalid_key_excluded_from_cohort_count": int(len(invalid_frame)),
            "semantic_collision_count": int(len(collisions_frame)),
            "auto_deduplicated_row_count": int(sum(
                item["summary"]["auto_deduplicated_row_count"]
                for item in results.values()
            )),
            "semantic_collision_excluded_row_count": int(sum(
                item["summary"]["semantic_collision_excluded_row_count"]
                for item in results.values()
            )),
            "invalid_key_excluded_row_count": int(sum(
                item["summary"]["invalid_key_excluded_row_count"]
                for item in results.values()
            )),
            "total_excluded_from_default_cohort_count": int(sum(
                item["summary"]["total_excluded_from_default_cohort_count"]
                for item in results.values()
            )),
            "dedup_key": list(DEFAULT_DEDUP_KEY),
            "database_inventory": self._database_inventory(),
            "raw_records_deleted": False,
            "database_state_before": db_state_before,
            "database_state_after": db_state_after,
            "database_unchanged": db_state_before == db_state_after,
            "outputs": {
                "duplicates": str(duplicate_path),
                "duplicate_groups": str(group_path),
                "invalid_dedup_keys": str(invalid_path),
                "group_classification": str(classification_path),
                "semantic_collisions": str(collision_path),
                "audit": str(audit_path),
            },
        }
        atomic_write_json(audit_path, payload)
        return payload

    def _database_inventory(self) -> list[dict[str, Any]]:
        if not self.database_path.exists():
            return []
        uri = f"file:{self.database_path.resolve().as_posix()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        try:
            names = [
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                    "ORDER BY name"
                ).fetchall()
            ]
            records: list[dict[str, Any]] = []
            for name in names:
                quoted = name.replace('"', '""')
                row_count = connection.execute(
                    f'SELECT COUNT(*) FROM "{quoted}"'
                ).fetchone()[0]
                records.append({"table": name, "row_count": int(row_count)})
            return records
        finally:
            connection.close()

    def _load_tables(self) -> dict[str, pd.DataFrame]:
        if not self.database_path.exists():
            return {table: pd.DataFrame() for table in self.TABLES}
        uri = f"file:{self.database_path.resolve().as_posix()}?mode=ro"
        result: dict[str, pd.DataFrame] = {}
        connection = sqlite3.connect(uri, uri=True)
        try:
            for table in self.TABLES:
                exists = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table,),
                ).fetchone()
                result[table] = (
                    pd.read_sql_query(f'SELECT * FROM "{table}"', connection)
                    if exists else pd.DataFrame()
                )
            snapshot_exists = connection.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type='table' AND name='signal_snapshots'"
            ).fetchone()
            self._snapshot_lookup = (
                pd.read_sql_query(
                    "SELECT id, symbol, as_of_time, created_at "
                    "FROM signal_snapshots",
                    connection,
                )
                if snapshot_exists
                else pd.DataFrame()
            )
        finally:
            connection.close()
        return result

    @staticmethod
    def _prepare(
        frame: pd.DataFrame,
        table: str,
        snapshot_lookup: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        result = frame.copy()
        if result.empty:
            for column in ("as_of_date", "symbol"):
                if column not in result:
                    result[column] = pd.Series(dtype="string")
            return result
        if "as_of_time" not in result:
            result["as_of_time"] = pd.Series(pd.NA, index=result.index)
        parsed = _parse_datetime_series(result["as_of_time"])
        result["as_of_date"] = parsed.dt.date.astype("string")
        result["dedup_key_status"] = np.where(
            parsed.notna(), "valid", "invalid"
        )
        result["dedup_key_recovery_source"] = np.where(
            parsed.notna(), "as_of_time", None
        )
        result["snapshot_id"] = result.get(
            "snapshot_id", pd.Series(pd.NA, index=result.index)
        )
        lookup = (
            snapshot_lookup.copy()
            if snapshot_lookup is not None
            else pd.DataFrame()
        )
        if not lookup.empty:
            lookup["_lookup_id"] = lookup["id"].astype(str).str.strip()
            lookup["_lookup_time"] = _parse_datetime_series(
                lookup["as_of_time"]
            )
            by_id = lookup.set_index("_lookup_id")
            identity_field = "signal_id" if "signal_id" in result else "snapshot_id"
            identity = result[identity_field].astype("string").str.strip()
            recovered_time = identity.map(by_id["_lookup_time"])
            recoverable = (
                result["dedup_key_status"].eq("invalid")
                & recovered_time.notna()
            )
            result.loc[recoverable, "as_of_date"] = (
                recovered_time.loc[recoverable].dt.date.astype("string")
            )
            result.loc[recoverable, "dedup_key_status"] = "recovered"
            result.loc[
                recoverable, "dedup_key_recovery_source"
            ] = f"{identity_field}->signal_snapshots"
            matched_snapshot = identity.where(identity.isin(by_id.index))
            result.loc[matched_snapshot.notna(), "snapshot_id"] = matched_snapshot

        if "metadata_json" in result:
            metadata = result["metadata_json"].map(
                RecommendationFeedbackDataQuality._metadata_object
            )
            for field in ("model_version", "prediction_timing", "strategy"):
                if field not in result:
                    result[field] = metadata.map(lambda value: value.get(field))
            contract_created = metadata.map(
                lambda value: bool(value.get("created_at_is_signal_time"))
            )
            created = _parse_datetime_series(
                result.get("created_at", pd.Series(pd.NaT, index=result.index)),
            )
            recoverable = (
                result["dedup_key_status"].eq("invalid")
                & contract_created
                & created.notna()
            )
            result.loc[recoverable, "as_of_date"] = (
                created.loc[recoverable].dt.date.astype("string")
            )
            result.loc[recoverable, "dedup_key_status"] = "recovered"
            result.loc[
                recoverable, "dedup_key_recovery_source"
            ] = "created_at_contract"
        result["symbol"] = result["symbol"].astype("string").str.upper()
        result["source_table"] = table
        return result

    @staticmethod
    def _metadata_object(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        try:
            parsed = __import__("json").loads(value or "{}")
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _quality(
        table: str,
        raw: pd.DataFrame,
        dedup: pd.DataFrame,
        summary: dict[str, Any],
    ) -> dict[str, Any]:
        def distribution(column: str) -> dict[str, int]:
            if column not in raw:
                return {}
            return {
                str(key): int(value)
                for key, value in raw[column].fillna("missing").astype(str)
                .value_counts(dropna=False).items()
            }

        price_columns = [
            value for value in ("current_price", "entry_close")
            if value in raw
        ]
        outcome_columns = [
            value for value in (
                "future_return_1d",
                "future_return_3d",
                "future_return_5d",
                "future_return_10d",
            )
            if value in raw
        ]
        status_column = next(
            (
                value
                for value in ("tracking_status", "feedback_status")
                if value in raw
            ),
            None,
        )
        return {
            **summary,
            "table": table,
            "unique_symbol_date_count": int(
                raw.loc[:, ["as_of_date", "symbol"]]
                .drop_duplicates()
                .shape[0]
            ),
            "table_source_distribution": distribution("source_type"),
            "as_of_date_distribution": distribution("as_of_date"),
            "symbol_distribution": distribution("symbol"),
            "action_distribution": distribution("action"),
            "snapshot_count_distribution": {
                str(key): int(value)
                for key, value in raw.groupby(
                    ["as_of_date", "symbol"], dropna=False
                ).size().value_counts().sort_index().items()
            } if not raw.empty else {},
            "price_completeness": {
                column: float(raw[column].notna().mean())
                for column in price_columns
            },
            "outcome_completeness": {
                column: float(raw[column].notna().mean())
                for column in outcome_columns
            },
            "status_completeness": (
                None
                if status_column is None or raw.empty
                else float(raw[status_column].notna().mean())
            ),
            "dedup_result_is_order_independent": True,
            "raw_records_retained": True,
            "dedup_preview_rows": int(len(dedup)),
        }

    @staticmethod
    def _duplicate_groups(frame: pd.DataFrame, table: str) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame()
        grouped = classify_dedup_groups(frame)
        grouped = grouped.loc[grouped["group_row_count"].gt(1)].copy()
        grouped = grouped.rename(columns={"group_row_count": "snapshot_count"})
        if not grouped.empty:
            grouped.insert(0, "source_table", table)
        return grouped

    def _db_state(self) -> dict[str, Any]:
        if not self.database_path.exists():
            return {"exists": False, "path": str(self.database_path)}
        stat = self.database_path.stat()
        return {
            "exists": True,
            "path": str(self.database_path),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
