from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from src.feedback.feedback_schema import FutureLabel
from src.models.schemas import FinalDecision


SELL_SIGNAL_SNAPSHOT_COLUMNS = (
    "signal_id",
    "position_id",
    "symbol",
    "signal_date",
    "signal_generated_at",
    "sell_action",
    "sell_reason",
    "sell_reason_codes_json",
    "rule_version",
    "signal_source",
    "signal_price",
    "evaluation_anchor_price",
    "evaluation_anchor_type",
    "entry_date",
    "entry_price",
    "peak_price",
    "holding_days",
    "unrealized_return",
    "drawdown_from_peak",
    "risk_score",
    "quant_score",
    "risk_level",
    "research_only",
    "formal_trade_executed",
)

SELL_SIGNAL_OUTCOME_COLUMNS = tuple(
    column
    for horizon in (1, 3, 5, 10)
    for column in (
        f"maturity_date_{horizon}d",
        f"future_close_{horizon}d",
        f"future_return_{horizon}d",
        f"status_{horizon}d",
        f"pending_{horizon}d",
        f"completed_{horizon}d",
    )
) + (
    "resolved_evaluation_anchor_price",
    "resolved_evaluation_anchor_date",
    "anchor_resolution_source",
    "anchor_resolution_status",
    "max_favorable_excursion_5d",
    "max_adverse_excursion_5d",
    "max_favorable_excursion_10d",
    "max_adverse_excursion_10d",
    "outcome_5d",
    "avoided_loss_5d",
    "missed_upside_5d",
)


class SQLiteSignalStore:
    """
    SQLite 存储层。

    初版保存完整 JSON 快照。
    """

    def __init__(self, db_path: str = "data/signals.sqlite"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(self.db_path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _init_db(self):
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    as_of_time TEXT NOT NULL,
                    final_level TEXT NOT NULL,
                    final_score REAL NOT NULL,
                    final_decision_json TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_signal_snapshots_symbol_as_of_time "
                "ON signal_snapshots(symbol, as_of_time)"
            )
            self._init_feedback_table(conn)
            self._init_positions_table(conn)
            self._init_recommendation_tracking_table(conn)
            self._init_sell_signal_outcomes_table(conn)

    @staticmethod
    def _init_positions_table(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                stock_name TEXT,
                entry_date TEXT NOT NULL,
                entry_price REAL NOT NULL,
                position_size REAL,
                entry_reason TEXT,
                entry_signal_id TEXT,
                entry_action TEXT,
                stop_loss_price REAL,
                take_profit_price REAL,
                max_holding_days INTEGER,
                status TEXT NOT NULL,
                exit_date TEXT,
                exit_price REAL,
                exit_reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata_json TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_positions_status_symbol "
            "ON positions(status, symbol)"
        )
        try:
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_positions_one_open_symbol "
                "ON positions(symbol) WHERE status = 'open'"
            )
        except sqlite3.IntegrityError:
            # 旧开发库若已有重复 open 记录，不阻断其他模块启动；manager 仍会拒绝新增重复。
            pass
        try:
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_positions_one_watch_symbol "
                "ON positions(symbol) WHERE status = 'watch_only'"
            )
        except sqlite3.IntegrityError:
            pass

    @staticmethod
    def _init_recommendation_tracking_table(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS recommendation_tracking (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                stock_name TEXT,
                as_of_time TEXT NOT NULL,
                source_type TEXT,
                action TEXT NOT NULL,
                action_level TEXT,
                confidence REAL,
                final_score REAL,
                ai_view TEXT,
                quant_decision TEXT,
                final_level TEXT,
                current_price REAL,
                suggested_horizon_days_json TEXT,
                reason_json TEXT,
                risks_json TEXT,
                invalid_conditions_json TEXT,
                future_return_1d REAL,
                future_return_3d REAL,
                future_return_5d REAL,
                future_return_10d REAL,
                future_max_drawdown_5d REAL,
                future_max_drawdown_10d REAL,
                tracking_status TEXT NOT NULL,
                manual_verdict TEXT,
                manual_notes TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata_json TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_recommendation_tracking_status_as_of "
            "ON recommendation_tracking(tracking_status, as_of_time)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_recommendation_tracking_symbol "
            "ON recommendation_tracking(symbol)"
        )

    @staticmethod
    def _init_feedback_table(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS signal_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                signal_id TEXT,
                symbol TEXT NOT NULL,
                stock_name TEXT,
                as_of_time TEXT NOT NULL,
                entry_trade_date TEXT,
                entry_close REAL,
                future_trade_date_1d TEXT,
                future_trade_date_3d TEXT,
                future_trade_date_5d TEXT,
                future_trade_date_10d TEXT,
                future_close_1d REAL,
                future_close_3d REAL,
                future_close_5d REAL,
                future_close_10d REAL,
                future_return_1d REAL,
                future_return_3d REAL,
                future_return_5d REAL,
                future_return_10d REAL,
                future_max_drawdown_5d REAL,
                future_max_drawdown_10d REAL,
                hit_1d INTEGER,
                hit_3d INTEGER,
                hit_5d INTEGER,
                hit_10d INTEGER,
                feedback_status TEXT NOT NULL,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata_json TEXT,
                UNIQUE(symbol, as_of_time)
            )
            """
        )

        # 兼容早期开发库：表存在但字段不完整时只增量补列。
        existing = {row[1] for row in conn.execute("PRAGMA table_info(signal_feedback)")}
        required_columns = {
            "signal_id": "TEXT",
            "stock_name": "TEXT",
            "entry_trade_date": "TEXT",
            "entry_close": "REAL",
            "future_trade_date_1d": "TEXT",
            "future_trade_date_3d": "TEXT",
            "future_trade_date_5d": "TEXT",
            "future_trade_date_10d": "TEXT",
            "future_close_1d": "REAL",
            "future_close_3d": "REAL",
            "future_close_5d": "REAL",
            "future_close_10d": "REAL",
            "future_return_1d": "REAL",
            "future_return_3d": "REAL",
            "future_return_5d": "REAL",
            "future_return_10d": "REAL",
            "future_max_drawdown_5d": "REAL",
            "future_max_drawdown_10d": "REAL",
            "hit_1d": "INTEGER",
            "hit_3d": "INTEGER",
            "hit_5d": "INTEGER",
            "hit_10d": "INTEGER",
            "feedback_status": "TEXT NOT NULL DEFAULT 'pending'",
            "error_message": "TEXT",
            "created_at": "TEXT NOT NULL DEFAULT ''",
            "updated_at": "TEXT NOT NULL DEFAULT ''",
            "metadata_json": "TEXT",
        }
        for column, definition in required_columns.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE signal_feedback ADD COLUMN {column} {definition}")

        try:
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_signal_feedback_symbol_as_of_time "
                "ON signal_feedback(symbol, as_of_time)"
            )
        except sqlite3.IntegrityError:
            # upsert_feedback 仍会手动查重；旧库中即使已有重复数据也不会阻断启动。
            pass

    @staticmethod
    def _init_sell_signal_outcomes_table(conn: sqlite3.Connection) -> None:
        column_definitions = {
            "signal_id": "TEXT PRIMARY KEY",
            "position_id": "TEXT",
            "symbol": "TEXT",
            "signal_date": "TEXT",
            "signal_generated_at": "TEXT",
            "sell_action": "TEXT",
            "sell_reason": "TEXT",
            "sell_reason_codes_json": "TEXT",
            "rule_version": "TEXT",
            "signal_source": "TEXT",
            "signal_price": "REAL",
            "evaluation_anchor_price": "REAL",
            "evaluation_anchor_type": "TEXT",
            "entry_date": "TEXT",
            "entry_price": "REAL",
            "peak_price": "REAL",
            "holding_days": "INTEGER",
            "unrealized_return": "REAL",
            "drawdown_from_peak": "REAL",
            "risk_score": "REAL",
            "quant_score": "REAL",
            "risk_level": "TEXT",
            "research_only": "INTEGER",
            "formal_trade_executed": "INTEGER",
            "resolved_evaluation_anchor_price": "REAL",
            "resolved_evaluation_anchor_date": "TEXT",
            "anchor_resolution_source": "TEXT",
            "anchor_resolution_status": "TEXT",
            "max_favorable_excursion_5d": "REAL",
            "max_adverse_excursion_5d": "REAL",
            "max_favorable_excursion_10d": "REAL",
            "max_adverse_excursion_10d": "REAL",
            "outcome_5d": "TEXT",
            "avoided_loss_5d": "REAL",
            "missed_upside_5d": "REAL",
            "created_at": "TEXT",
            "last_updated_at": "TEXT",
        }
        for horizon in (1, 3, 5, 10):
            column_definitions.update({
                f"maturity_date_{horizon}d": "TEXT",
                f"future_close_{horizon}d": "REAL",
                f"future_return_{horizon}d": "REAL",
                f"status_{horizon}d": "TEXT DEFAULT 'pending'",
                f"pending_{horizon}d": "INTEGER DEFAULT 1",
                f"completed_{horizon}d": "INTEGER DEFAULT 0",
            })
        definitions = ",\n                    ".join(
            f"{column} {definition}"
            for column, definition in column_definitions.items()
        )
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS sell_signal_outcomes (
                {definitions}
            )
            """
        )

        existing = {
            row[1] for row in conn.execute("PRAGMA table_info(sell_signal_outcomes)")
        }
        for column, definition in column_definitions.items():
            if column in existing or column == "signal_id":
                continue
            conn.execute(
                f"ALTER TABLE sell_signal_outcomes ADD COLUMN {column} {definition}"
            )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS ux_sell_signal_outcomes_signal_id "
            "ON sell_signal_outcomes(signal_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_sell_signal_outcomes_symbol_date "
            "ON sell_signal_outcomes(symbol, signal_date)"
        )

    def save_decision(self, decision: FinalDecision) -> None:
        as_of_time = decision.as_of_time.isoformat()
        values = (
            decision.final_level.value,
            decision.final_score,
            decision.model_dump_json(),
        )
        with self._connection() as conn:
            existing = conn.execute(
                "SELECT id FROM signal_snapshots "
                "WHERE symbol = ? AND as_of_time = ? ORDER BY id DESC LIMIT 1",
                (decision.symbol, as_of_time),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE signal_snapshots
                    SET final_level = ?, final_score = ?, final_decision_json = ?
                    WHERE id = ?
                    """,
                    (*values, existing[0]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO signal_snapshots (
                        symbol, as_of_time, final_level, final_score, final_decision_json
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (decision.symbol, as_of_time, *values),
                )

    def list_recent_decisions(self, limit: int = 20) -> list[dict]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT symbol, as_of_time, final_level, final_score, final_decision_json
                FROM signal_snapshots
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            {
                "symbol": row[0],
                "as_of_time": row[1],
                "final_level": row[2],
                "final_score": row[3],
                "final_decision": json.loads(row[4]),
            }
            for row in rows
        ]

    def list_signals_for_feedback(self, limit: int | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT s.id, s.symbol, s.as_of_time, s.final_level, s.final_score,
                   s.final_decision_json
            FROM signal_snapshots AS s
            LEFT JOIN signal_feedback AS f
              ON f.symbol = s.symbol AND f.as_of_time = s.as_of_time
            WHERE f.id IS NULL OR f.feedback_status IN ('pending', 'partial')
            ORDER BY s.id ASC
        """
        params: tuple[Any, ...] = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (max(0, int(limit)),)

        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()

        signals: list[dict[str, Any]] = []
        for row in rows:
            try:
                payload = json.loads(row[5])
            except (TypeError, json.JSONDecodeError):
                payload = {}
            signals.append(
                {
                    "signal_id": str(row[0]),
                    "symbol": row[1],
                    "stock_name": payload.get("stock_name"),
                    "as_of_time": row[2],
                    "final_level": row[3],
                    "final_score": row[4],
                    "ai_view": payload.get("ai_view"),
                    "quant_view": payload.get("quant_view"),
                    "quant_decision": (payload.get("quant_result") or {}).get("quant_decision"),
                }
            )
        return signals

    def upsert_feedback(
        self,
        signal_id: str,
        label: FutureLabel,
        metadata: dict[str, Any] | None = None,
        as_of_time_key: str | None = None,
    ) -> None:
        now = datetime.now().isoformat()
        stored_as_of_time = as_of_time_key or label.as_of_time.isoformat()
        combined_metadata = dict(label.metadata)
        if metadata:
            combined_metadata.update(metadata)

        fields = [
            "signal_id", "symbol", "stock_name", "as_of_time",
            "entry_trade_date", "entry_close",
            "future_trade_date_1d", "future_trade_date_3d",
            "future_trade_date_5d", "future_trade_date_10d",
            "future_close_1d", "future_close_3d", "future_close_5d", "future_close_10d",
            "future_return_1d", "future_return_3d", "future_return_5d", "future_return_10d",
            "future_max_drawdown_5d", "future_max_drawdown_10d",
            "hit_1d", "hit_3d", "hit_5d", "hit_10d",
            "feedback_status", "error_message", "created_at", "updated_at", "metadata_json",
        ]
        values: list[Any] = [
            signal_id,
            label.symbol,
            label.stock_name,
            stored_as_of_time,
            self._iso_or_none(label.entry_trade_date),
            label.entry_close,
            self._iso_or_none(label.future_trade_date_1d),
            self._iso_or_none(label.future_trade_date_3d),
            self._iso_or_none(label.future_trade_date_5d),
            self._iso_or_none(label.future_trade_date_10d),
            label.future_close_1d,
            label.future_close_3d,
            label.future_close_5d,
            label.future_close_10d,
            label.future_return_1d,
            label.future_return_3d,
            label.future_return_5d,
            label.future_return_10d,
            label.future_max_drawdown_5d,
            label.future_max_drawdown_10d,
            self._bool_or_none(label.hit_1d),
            self._bool_or_none(label.hit_3d),
            self._bool_or_none(label.hit_5d),
            self._bool_or_none(label.hit_10d),
            label.feedback_status,
            label.error_message,
            now,
            now,
            json.dumps(combined_metadata, ensure_ascii=False, default=str),
        ]

        with self._connection() as conn:
            existing = conn.execute(
                "SELECT id, created_at FROM signal_feedback WHERE symbol = ? AND as_of_time = ? LIMIT 1",
                (label.symbol, stored_as_of_time),
            ).fetchone()
            if existing:
                update_fields = [field for field in fields if field != "created_at"]
                update_values = [value for field, value in zip(fields, values) if field != "created_at"]
                assignments = ", ".join(f"{field} = ?" for field in update_fields)
                conn.execute(
                    f"UPDATE signal_feedback SET {assignments} WHERE id = ?",
                    (*update_values, existing[0]),
                )
            else:
                placeholders = ", ".join("?" for _ in fields)
                conn.execute(
                    f"INSERT INTO signal_feedback ({', '.join(fields)}) VALUES ({placeholders})",
                    values,
                )

    def insert_sell_signal_outcome(
        self,
        snapshot: dict[str, Any],
        timestamp: str,
    ) -> bool:
        signal_id = str(snapshot.get("signal_id") or "").strip()
        if not signal_id:
            raise ValueError("sell signal snapshot requires signal_id")
        incoming = {
            column: snapshot.get(column)
            for column in SELL_SIGNAL_SNAPSHOT_COLUMNS
        }
        with self._connection() as conn:
            conn.row_factory = sqlite3.Row
            existing = conn.execute(
                "SELECT * FROM sell_signal_outcomes WHERE signal_id = ?",
                (signal_id,),
            ).fetchone()
            if existing is not None:
                conflicts = [
                    column
                    for column, value in incoming.items()
                    if not self._stored_value_equal(existing[column], value)
                ]
                if conflicts:
                    raise ValueError(
                        "sell signal snapshot conflicts with existing immutable fields: "
                        + ", ".join(conflicts)
                    )
                return False

            fields = [*SELL_SIGNAL_SNAPSHOT_COLUMNS, "created_at", "last_updated_at"]
            values = [incoming[column] for column in SELL_SIGNAL_SNAPSHOT_COLUMNS]
            placeholders = ", ".join("?" for _ in fields)
            conn.execute(
                f"INSERT INTO sell_signal_outcomes ({', '.join(fields)}) "
                f"VALUES ({placeholders})",
                (*values, timestamp, timestamp),
            )
        return True

    def get_sell_signal_outcome(self, signal_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM sell_signal_outcomes WHERE signal_id = ?",
                (str(signal_id),),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_sell_signal_outcomes(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM sell_signal_outcomes "
                "ORDER BY signal_date, symbol, signal_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def update_sell_signal_outcome(
        self,
        signal_id: str,
        updates: dict[str, Any],
        timestamp: str,
    ) -> bool:
        invalid = sorted(set(updates).difference(SELL_SIGNAL_OUTCOME_COLUMNS))
        if invalid:
            raise ValueError(f"invalid sell signal outcome columns: {invalid}")
        if not updates:
            return False
        with self._connection() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM sell_signal_outcomes WHERE signal_id = ?",
                (str(signal_id),),
            ).fetchone()
            if row is None:
                raise ValueError(f"sell signal outcome not found: {signal_id}")
            changed = {
                column: value
                for column, value in updates.items()
                if not self._stored_value_equal(row[column], value)
            }
            if not changed:
                return False
            assignments = ", ".join(
                [*(f"{column} = ?" for column in changed), "last_updated_at = ?"]
            )
            conn.execute(
                f"UPDATE sell_signal_outcomes SET {assignments} WHERE signal_id = ?",
                (*changed.values(), timestamp, str(signal_id)),
            )
        return True

    @staticmethod
    def _stored_value_equal(existing: Any, incoming: Any) -> bool:
        if existing is None or incoming is None:
            return existing is None and incoming is None
        if isinstance(existing, (int, float)) and isinstance(incoming, (int, float)):
            return float(existing) == float(incoming)
        return str(existing) == str(incoming)

    def feedback_status_counts(self) -> dict[str, int]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT feedback_status, COUNT(*) FROM signal_feedback GROUP BY feedback_status"
            ).fetchall()
        return {str(status): int(count) for status, count in rows}

    @staticmethod
    def _iso_or_none(value: datetime | None) -> str | None:
        return value.isoformat() if value is not None else None

    @staticmethod
    def _bool_or_none(value: bool | None) -> int | None:
        return None if value is None else int(value)
