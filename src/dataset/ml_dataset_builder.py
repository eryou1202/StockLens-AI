from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from src.ml.shadow_manifest import atomic_write_csv
from src.storage.sqlite_store import SQLiteSignalStore


class MLDatasetBuilder:
    BASE_COLUMNS = [
        "snapshot_id",
        "feedback_id",
        "signal_id",
        "join_method",
        "join_contract_status",
        "symbol",
        "stock_name",
        "as_of_time",
        "final_level",
        "final_score",
        "ai_view",
        "quant_view",
    ]
    AI_COLUMNS = [
        "ai_sentiment_score", "ai_event_strength", "ai_source_confidence",
        "ai_confidence", "ai_overall_score", "event_type", "source_tier_avg",
        "risk_flag_count", "contradiction_count",
    ]
    QUANT_FEATURE_COLUMNS = [
        "return_1d", "return_3d", "return_5d", "return_10d", "return_20d",
        "return_60d", "ma5_ma20_gap", "ma20_ma60_gap", "close_ma20_gap",
        "volume_ratio_5d", "volume_ratio_20d", "amount_ratio_5d",
        "amount_ratio_20d", "volatility_20d", "max_drawdown_20d", "atr_14",
        "rsi_14", "macd_hist", "bollinger_position", "data_quality_score",
    ]
    QUANT_SCORE_COLUMNS = [
        "trend_score", "momentum_score", "volume_score", "risk_score",
        "overheat_score", "macd_score", "quant_score",
        "heuristic_prob_up_5d", "quant_decision",
    ]
    LABEL_COLUMNS = [
        "future_return_1d", "future_return_3d", "future_return_5d",
        "future_return_10d", "future_max_drawdown_5d",
        "future_max_drawdown_10d", "hit_1d", "hit_3d", "hit_5d", "hit_10d",
        "feedback_status",
    ]
    OUTPUT_COLUMNS = (
        BASE_COLUMNS
        + AI_COLUMNS
        + QUANT_FEATURE_COLUMNS
        + QUANT_SCORE_COLUMNS
        + LABEL_COLUMNS
    )

    def __init__(
        self,
        database_path: str,
        *,
        source_row_mode: str = "raw",
        initialize_schema: bool = False,
    ) -> None:
        if source_row_mode not in {"dedup", "raw"}:
            raise ValueError("source_row_mode must be 'dedup' or 'raw'")
        self.database_path = Path(database_path)
        self.source_row_mode = source_row_mode
        self.initialize_schema = bool(initialize_schema)
        if self.initialize_schema:
            SQLiteSignalStore(str(self.database_path))

    def build(self, output_path: str = "data/ml_dataset.csv") -> pd.DataFrame:
        rows, excluded = self._read_joined_rows()
        frame = pd.DataFrame(
            [self._to_record(row) for row in rows],
            columns=self.OUTPUT_COLUMNS,
        )
        path = Path(output_path)
        atomic_write_csv(path, frame)
        excluded_path = path.with_name(f"{path.stem}_excluded_rows.csv")
        atomic_write_csv(excluded_path, pd.DataFrame(excluded))
        frame.attrs.update({
            "source_row_mode": self.source_row_mode,
            "dedup_key": (
                ["signal_id", "snapshot_id"]
                if self.source_row_mode == "raw"
                else ["as_of_date", "symbol"]
            ),
            "dedup_policy": (
                "contract-validated single semantic signal per date+symbol"
                if self.source_row_mode == "dedup"
                else "stable signal_id/snapshot_id association"
            ),
            "initialize_schema": self.initialize_schema,
            "database_open_mode": "read_only",
            "excluded_rows_path": str(excluded_path),
        })
        return frame

    def _read_joined_rows(
        self,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if not self.database_path.exists():
            raise FileNotFoundError(
                f"ML dataset database does not exist: {self.database_path}"
            )
        uri = f"file:{self.database_path.resolve().as_posix()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        try:
            connection.row_factory = sqlite3.Row
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            missing = sorted(
                {"signal_snapshots", "signal_feedback"}.difference(tables)
            )
            if missing:
                raise ValueError(
                    f"ML dataset database missing required tables: {missing}"
                )
            snapshots = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM signal_snapshots ORDER BY as_of_time, id"
                ).fetchall()
            ]
            feedback = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM signal_feedback ORDER BY as_of_time, id"
                ).fetchall()
            ]
        finally:
            connection.close()
        return self._associate_rows(snapshots, feedback)

    def _associate_rows(
        self,
        snapshots: list[dict[str, Any]],
        feedback: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        feedback_by_signal: dict[str, list[dict[str, Any]]] = {}
        feedback_by_snapshot: dict[str, list[dict[str, Any]]] = {}
        feedback_by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for item in feedback:
            signal_id = str(item.get("signal_id") or "").strip()
            if signal_id:
                feedback_by_signal.setdefault(signal_id, []).append(item)
            metadata = self._json_object(item.get("metadata_json"))
            snapshot_id = str(metadata.get("snapshot_id") or "").strip()
            if snapshot_id:
                feedback_by_snapshot.setdefault(snapshot_id, []).append(item)
            key = (
                self._date_text(item.get("as_of_time")),
                str(item.get("symbol") or "").upper(),
            )
            if key[0] and key[1]:
                feedback_by_group.setdefault(key, []).append(item)

        snapshots_by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for snapshot in snapshots:
            key = (
                self._date_text(snapshot.get("as_of_time")),
                str(snapshot.get("symbol") or "").upper(),
            )
            if key[0] and key[1]:
                snapshots_by_group.setdefault(key, []).append(snapshot)

        joined: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        used_feedback_ids: set[str] = set()
        for snapshot in snapshots:
            snapshot_id = str(snapshot.get("id"))
            key = (
                self._date_text(snapshot.get("as_of_time")),
                str(snapshot.get("symbol") or "").upper(),
            )
            candidates = feedback_by_signal.get(snapshot_id, [])
            join_method = "signal_id"
            join_status = "matched"
            if not candidates:
                candidates = feedback_by_snapshot.get(snapshot_id, [])
                join_method = "snapshot_id"
            if not candidates:
                group_feedback = feedback_by_group.get(key, [])
                group_snapshots = snapshots_by_group.get(key, [])
                semantic_ids = {
                    str(item.get("signal_id") or item.get("id") or "").strip()
                    for item in group_feedback
                }
                if (
                    len(group_snapshots) == 1
                    and len(group_feedback) == 1
                    and len(semantic_ids) == 1
                ):
                    candidates = group_feedback
                    join_method = "validated_date_symbol_fallback"
                else:
                    join_status = "pending_no_feedback"
            selected = self._latest_feedback(candidates)
            if selected is not None:
                used_feedback_ids.add(str(selected.get("id")))
            row = {
                "snapshot_id": snapshot.get("id"),
                "snapshot_symbol": snapshot.get("symbol"),
                "snapshot_as_of_time": snapshot.get("as_of_time"),
                "snapshot_final_level": snapshot.get("final_level"),
                "snapshot_final_score": snapshot.get("final_score"),
                "final_decision_json": snapshot.get("final_decision_json"),
                "feedback_id": None if selected is None else selected.get("id"),
                "signal_id": (
                    snapshot_id
                    if selected is None
                    else selected.get("signal_id") or snapshot_id
                ),
                "join_method": join_method,
                "join_contract_status": join_status,
            }
            for column in self.LABEL_COLUMNS:
                row[column] = None if selected is None else selected.get(column)
            joined.append(row)

        for item in feedback:
            if str(item.get("id")) not in used_feedback_ids:
                excluded.append({
                    **item,
                    "exclusion_reason": "unmatched_or_superseded_feedback",
                })

        if self.source_row_mode == "dedup":
            frame = pd.DataFrame(joined)
            if not frame.empty:
                frame["_as_of_date"] = frame["snapshot_as_of_time"].map(
                    self._date_text
                )
                collisions = frame.groupby(
                    ["_as_of_date", "snapshot_symbol"], dropna=False
                )["snapshot_id"].nunique()
                if bool(collisions.gt(1).any()):
                    raise ValueError(
                        "dedup contract_valid=false: semantic collisions exist; "
                        "use source_row_mode=raw and review excluded rows"
                    )
                frame = (
                    frame.sort_values(
                        ["_as_of_date", "snapshot_symbol", "snapshot_id"],
                        kind="stable",
                    )
                    .drop_duplicates(
                        ["_as_of_date", "snapshot_symbol"], keep="last"
                    )
                    .drop(columns=["_as_of_date"])
                )
                joined = frame.to_dict(orient="records")
        return joined, excluded

    @staticmethod
    def _latest_feedback(
        values: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        if not values:
            return None

        def key(item: dict[str, Any]) -> tuple[str, int, str]:
            completeness = sum(
                item.get(column) is not None
                for column in MLDatasetBuilder.LABEL_COLUMNS
            )
            return (
                str(item.get("updated_at") or item.get("created_at") or ""),
                completeness,
                str(item.get("id") or ""),
            )

        return sorted(values, key=key)[-1]

    def _to_record(self, row: dict[str, Any]) -> dict[str, Any]:
        payload = self._json_object(row["final_decision_json"])
        ai = payload.get("ai_candidate") or {}
        quant = payload.get("quant_result") or {}
        legacy_features = quant.get("features") or {}
        extra = legacy_features.get("extra") or {}
        feature_vector = extra.get("feature_vector") or {}
        score_breakdown = extra.get("score_breakdown") or {}
        ai_metadata = ai.get("metadata") or {}
        signal_candidate = ai_metadata.get("signal_candidate") or {}
        sources = (
            ai_metadata.get("sources")
            or signal_candidate.get("sources")
            or []
        )
        tiers = [
            self._number(item.get("source_tier"))
            for item in sources
            if isinstance(item, dict)
        ]
        tiers = [value for value in tiers if value is not None]
        risk_flags = (
            ai.get("risk_flags")
            or ai_metadata.get("risk_flags")
            or signal_candidate.get("risk_flags")
            or []
        )
        contradictions = (
            ai_metadata.get("contradictions")
            or signal_candidate.get("contradictions")
            or []
        )
        record: dict[str, Any] = {
            "snapshot_id": row["snapshot_id"],
            "feedback_id": row["feedback_id"],
            "signal_id": row["signal_id"],
            "join_method": row["join_method"],
            "join_contract_status": row["join_contract_status"],
            "symbol": payload.get("symbol") or row["snapshot_symbol"],
            "stock_name": payload.get("stock_name") or ai.get("stock_name"),
            "as_of_time": (
                payload.get("as_of_time") or row["snapshot_as_of_time"]
            ),
            "final_level": (
                payload.get("final_level") or row["snapshot_final_level"]
            ),
            "final_score": payload.get(
                "final_score", row["snapshot_final_score"]
            ),
            "ai_view": payload.get("ai_view"),
            "quant_view": payload.get("quant_view"),
            "ai_sentiment_score": ai.get("sentiment_score"),
            "ai_event_strength": ai.get("event_strength"),
            "ai_source_confidence": ai.get("source_confidence"),
            "ai_confidence": ai.get("ai_confidence"),
            "ai_overall_score": ai_metadata.get(
                "ai_overall_score",
                signal_candidate.get("ai_overall_score"),
            ),
            "event_type": ai.get("event_type"),
            "source_tier_avg": sum(tiers) / len(tiers) if tiers else None,
            "risk_flag_count": (
                len(risk_flags) if isinstance(risk_flags, list) else 0
            ),
            "contradiction_count": (
                len(contradictions) if isinstance(contradictions, list) else 0
            ),
        }
        for column in self.QUANT_FEATURE_COLUMNS:
            record[column] = feature_vector.get(
                column, legacy_features.get(column)
            )
        for column in self.QUANT_SCORE_COLUMNS:
            if column == "heuristic_prob_up_5d":
                record[column] = score_breakdown.get(
                    column, quant.get("prob_up_5d")
                )
            elif column == "quant_decision":
                value = (
                    extra.get("internal_quant_decision")
                    or score_breakdown.get(column)
                )
                record[column] = value or self._legacy_quant_decision(
                    quant.get("quant_decision")
                )
            else:
                record[column] = score_breakdown.get(column, quant.get(column))
        for column in self.LABEL_COLUMNS:
            if column == "feedback_status":
                record[column] = row[column] or "pending"
            elif column.startswith("hit_"):
                record[column] = self._sqlite_bool(row[column])
            else:
                record[column] = row[column]
        return record

    @staticmethod
    def _date_text(value: Any) -> str | None:
        parsed = pd.to_datetime(value, errors="coerce")
        return None if pd.isna(parsed) else parsed.date().isoformat()

    @staticmethod
    def _json_object(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        try:
            parsed = json.loads(value or "{}")
        except (TypeError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _number(value: Any) -> float | None:
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return result if math.isfinite(result) else None

    @staticmethod
    def _sqlite_bool(value: Any) -> bool | None:
        if value is None:
            return None
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1", "yes"}:
                return True
            if normalized in {"false", "0", "no"}:
                return False
            return None
        return bool(value)

    @staticmethod
    def _legacy_quant_decision(value: Any) -> str | None:
        if value in {"strong_watch", "watch", "support"}:
            return "support"
        if value in {"risky", "uncertain", "neutral"}:
            return "uncertain"
        if value in {"avoid", "reject"}:
            return "reject"
        return None
