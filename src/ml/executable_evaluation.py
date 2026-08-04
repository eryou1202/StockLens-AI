from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from src.data.market_cache_contract import (
    MARKET_CACHE_READER_CONTRACT_VERSION,
    inspect_market_cache_file,
    normalize_market_cache_frame,
)
from src.ml.shadow_manifest import (
    atomic_write_csv,
    atomic_write_json,
    file_sha256,
)
from src.ml.portfolio_cost import (
    PortfolioCostConfig,
    portfolio_rebalance_cost,
)
from src.market.a_share_tradability import AShareTradabilityRuleService


EXECUTABLE_EVALUATION_VERSION = "executable_evaluation_v1"
HORIZONS = (1, 3, 5, 10)
TOP_K = (10, 20, 50)
KEY_COLUMNS = (
    "prediction_date",
    "symbol",
    "prediction_timing",
    "entry_price_type",
    "horizon",
)
DIAGNOSTIC_START = "2026-07-01"
DIAGNOSTIC_END = "2026-07-24"
DESIGN_CUTOFF = "2026-07-24"


@dataclass(frozen=True)
class ExecutableCostConfig:
    buy_commission_rate: float = 0.001
    sell_commission_rate: float = 0.001
    minimum_commission: float | None = None
    stamp_duty_rate: float = 0.0
    slippage_rate: float = 0.002
    transfer_fee_rate: float = 0.0
    round_lot_size: int = 100
    cost_model_version: str = "unified_round_trip_rate_v1"
    minimum_commission_not_modeled: bool = True
    position_sizing_not_modeled: bool = True

    @property
    def total_rate(self) -> float:
        return float(
            self.buy_commission_rate
            + self.sell_commission_rate
            + self.stamp_duty_rate
            + self.slippage_rate
            + self.transfer_fee_rate
        )

    def portfolio_config(self) -> PortfolioCostConfig:
        return PortfolioCostConfig(
            buy_commission_rate=self.buy_commission_rate,
            sell_commission_rate=self.sell_commission_rate,
            stamp_duty_rate=self.stamp_duty_rate,
            slippage_rate=self.slippage_rate,
            transfer_fee_rate=self.transfer_fee_rate,
        )


@dataclass(frozen=True)
class ExecutableEvaluationConfig:
    mode: str = "audit"
    entry_price: str = "open"
    start_date: str | None = None
    end_date: str | None = None
    smoke_date_count: int = 3
    cost: ExecutableCostConfig = ExecutableCostConfig()

    def validate(self) -> None:
        if self.mode not in {"audit", "smoke", "full"}:
            raise ValueError(f"unsupported executable evaluation mode: {self.mode}")
        if self.entry_price != "open":
            raise ValueError("Executable Evaluation v1 only supports entry_price=open")
        if self.smoke_date_count not in {2, 3}:
            raise ValueError("smoke_date_count must be 2 or 3")


class LocalMarketDataRepository:
    PRIORITY = (
        "data/ml/cache/baostock/1d/qfq",
        "data/ml/cache_backup_20260709/baostock/1d/qfq",
        "data/cache/baostock/1d/qfq",
        "data/scans/cache/baostock/1d/qfq",
        "data/audit/cache/baostock/1d/qfq",
    )
    CONFLICT_FIELDS = (
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "volume",
        "amount",
        "trade_status",
        "limit_status",
    )
    PRICE_FIELDS = {"open", "high", "low", "close", "pre_close"}
    EQUIVALENT_RELATIVE_TOLERANCE = 1e-8
    EQUIVALENT_ABSOLUTE_TOLERANCE = 1e-8
    MATERIAL_PRICE_RELATIVE_TOLERANCE = 1e-4
    MATERIAL_PRICE_ABSOLUTE_TOLERANCE = 1e-3

    def __init__(
        self,
        path: str | Path | Sequence[str | Path] | None = None,
        *,
        provider: str = "baostock",
        frequency: str = "1d",
        adjustment: str = "qfq",
    ) -> None:
        if path is None:
            self.explicit_paths: tuple[Path, ...] = ()
        elif isinstance(path, (str, Path)):
            self.explicit_paths = (Path(path),)
        else:
            self.explicit_paths = tuple(Path(value) for value in path)
        self.explicit_path = (
            self.explicit_paths[0] if self.explicit_paths else None
        )
        self.provider = provider.lower()
        self.frequency = frequency.lower()
        self.adjustment = adjustment.lower()
        self._coverage_index = pd.DataFrame()
        self._coverage_summary: dict[str, Any] = {}
        self._source_frames: dict[str, pd.DataFrame] = {}
        self._selected_sources: dict[str, list[str]] = {}
        self._source_conflicts = pd.DataFrame()
        self._source_conflict_summary: dict[str, Any] = {}

    def discover(self) -> list[Path]:
        if self.explicit_paths:
            return list(dict.fromkeys(self.explicit_paths))
        candidates: list[Path] = []
        for value in self.PRIORITY:
            path = Path(value)
            if path.exists() and path not in candidates:
                candidates.append(path)
        data_root = Path("data")
        if data_root.exists():
            discovered = {
                path.parent
                for path in data_root.rglob("*.csv")
                if "cache" in str(path.parent).lower()
                and path.parent.name.lower() == self.adjustment
                and path.parent.parent.name.lower() == self.frequency
            }
            for path in sorted(discovered, key=lambda item: str(item).lower()):
                if path not in candidates:
                    candidates.append(path)
        return candidates

    def select(self, symbols: Sequence[str]) -> tuple[Path | None, list[dict[str, Any]]]:
        requested = {str(value).upper() for value in symbols}
        audits: list[dict[str, Any]] = []
        best: tuple[int, int, Path] | None = None
        for priority, path in enumerate(self.discover()):
            indexed = self._index(path)
            covered = requested.intersection(indexed)
            record = {
                "path": str(path),
                "priority": priority,
                "file_count": len(indexed),
                "requested_symbol_count": len(requested),
                "covered_symbol_count": len(covered),
                "coverage_rate": (
                    None if not requested else float(len(covered) / len(requested))
                ),
            }
            audits.append(record)
            score = (len(covered), -priority, path)
            if best is None or score[:2] > best[:2]:
                best = score
        return (None if best is None else best[2]), audits

    def build_coverage_index(
        self,
        symbols: Sequence[str],
        *,
        start_date: str,
        end_date: str,
        expected_trading_dates: Sequence[str] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        requested = {str(value).upper() for value in symbols}
        records: list[dict[str, Any]] = []
        self._source_frames = {}
        roots = self.discover()
        for priority, root in enumerate(roots):
            index = self._index(root)
            for symbol in sorted(requested.intersection(index)):
                file_path = index[symbol]
                record, frame = self._inspect_file(
                    file_path,
                    fallback_symbol=symbol,
                    source_root=root,
                    priority=priority,
                )
                records.append(record)
                if frame is not None:
                    self._source_frames[str(file_path)] = frame

        coverage = pd.DataFrame(records)
        if coverage.empty:
            self._coverage_index = coverage
            self._selected_sources = {}
            self._source_conflicts = pd.DataFrame()
            self._source_conflict_summary = self._summarize_conflicts(
                self._source_conflicts,
                source_conflict_count=0,
            )
            self._coverage_summary = {
                "single_source_coverage": {
                    "requested_symbol_count": len(requested),
                    "covered_symbol_count": 0,
                    "fully_date_covered_symbol_count": 0,
                },
                "combined_source_coverage": {
                    "requested_symbol_count": len(requested),
                    "covered_symbol_count": 0,
                    "fully_date_covered_symbol_count": 0,
                },
                "per_symbol_selected_sources": {},
                "per_symbol_date_coverage": [],
                "source_conflict_count": 0,
                "unresolved_conflict_count": 0,
                "source_conflict_summary": self._source_conflict_summary,
                "available_prediction_dates_by_horizon": {
                    str(horizon): [] for horizon in HORIZONS
                },
            }
            return coverage, self._coverage_summary

        coverage["contract_compatible"] = (
            coverage["provider"].astype(str).str.lower().eq(self.provider)
            & coverage["frequency"].astype(str).str.lower().eq(self.frequency)
            & coverage["adjustment"].astype(str).str.lower().eq(self.adjustment)
        )
        if "reader_contract_valid" not in coverage:
            coverage["reader_contract_valid"] = False
        expected_calendar = self._expected_calendar(
            start_date,
            end_date,
            expected_trading_dates,
        )
        expected_set = set(expected_calendar)
        selected: dict[str, list[str]] = {}
        conflict_records: list[dict[str, Any]] = []
        conflict_event_count = 0
        per_symbol_coverage: list[dict[str, Any]] = []
        single_full = 0
        request_start = pd.Timestamp(start_date)
        request_end = pd.Timestamp(end_date)
        for symbol in sorted(requested):
            candidates = coverage.loc[
                coverage["symbol"].eq(symbol)
                & coverage["contract_compatible"]
                & coverage["identity_contract_correct"]
                & coverage["reader_contract_valid"]
            ].copy()
            if candidates.empty:
                per_symbol_coverage.append({
                    "symbol": symbol,
                    "expected_trading_date_count": len(expected_set),
                    "available_trading_date_count": 0,
                    "missing_trading_date_count": len(expected_set),
                    "missing_trading_dates": [
                        value.date().isoformat()
                        for value in sorted(expected_set)
                    ],
                    "coverage_rate": 0.0 if expected_set else None,
                })
                continue
            candidates["_field_score"] = candidates["available_fields"].map(
                lambda value: sum(
                    field in set(value)
                    for field in ("open", "close", "trade_status")
                )
            )
            candidates["_manifest_score"] = candidates["manifest_status"].map(
                {"available": 2, "legacy_validated": 1}
            ).fillna(0)
            candidates = candidates.sort_values(
                [
                    "_field_score",
                    "row_count",
                    "_manifest_score",
                    "priority",
                    "source_path",
                ],
                ascending=[False, False, False, True, True],
                kind="stable",
            )
            source_paths = candidates["source_path"].astype(str).tolist()
            selected[symbol] = source_paths
            source_dates = {
                source_path: set(
                    pd.DatetimeIndex(
                        self._source_frames[source_path]
                        .loc[
                            self._source_frames[source_path]["symbol"].eq(symbol)
                            & self._source_frames[source_path]["trade_date"].between(
                                request_start, request_end
                            ),
                            "trade_date",
                        ]
                        .dropna()
                        .unique()
                    ).normalize()
                )
                for source_path in source_paths
            }
            if any(expected_set.issubset(values) for values in source_dates.values()):
                single_full += 1
            available_dates = set().union(*source_dates.values())
            missing_dates = sorted(expected_set.difference(available_dates))
            per_symbol_coverage.append({
                "symbol": symbol,
                "expected_trading_date_count": len(expected_set),
                "available_trading_date_count": len(
                    expected_set.intersection(available_dates)
                ),
                "missing_trading_date_count": len(missing_dates),
                "missing_trading_dates": [
                    value.date().isoformat() for value in missing_dates
                ],
                "coverage_rate": (
                    None
                    if not expected_set
                    else float(
                        len(expected_set.intersection(available_dates))
                        / len(expected_set)
                    )
                ),
            })
            records_for_symbol, event_count = self._compare_symbol_sources(
                symbol,
                source_paths,
                candidates=candidates,
            )
            conflict_records.extend(records_for_symbol)
            conflict_event_count += event_count

        coverage_by_symbol = {
            record["symbol"]: record for record in per_symbol_coverage
        }
        for field in (
            "expected_trading_date_count",
            "available_trading_date_count",
            "missing_trading_date_count",
            "missing_trading_dates",
            "coverage_rate",
        ):
            coverage[field] = coverage["symbol"].map(
                lambda value, key=field: coverage_by_symbol.get(
                    value, {}
                ).get(key)
            )
        combined_full = sum(
            record["missing_trading_date_count"] == 0
            for record in per_symbol_coverage
        )
        self._source_conflicts = pd.DataFrame(conflict_records)
        if not self._source_conflicts.empty:
            self._source_conflicts = self._source_conflicts.sort_values(
                ["symbol", "trade_date", "field", "rejected_priority", "rejected_source"],
                kind="stable",
            ).reset_index(drop=True)
        self._source_conflict_summary = self._summarize_conflicts(
            self._source_conflicts,
            source_conflict_count=conflict_event_count,
        )
        available_dates = self._combined_calendar(selected)
        prediction_dates = expected_calendar
        available_by_horizon = {
            str(horizon): [
                value.date().isoformat()
                for value in prediction_dates
                if len(available_dates[available_dates > value]) >= horizon
            ]
            for horizon in HORIZONS
        }
        root_coverage = []
        for root, group in coverage.groupby("source_root", sort=True):
            compatible = group.loc[group["contract_compatible"]]
            fully_covered = 0
            for symbol, symbol_group in compatible.groupby("symbol", sort=True):
                if any(
                    expected_set.issubset(
                        set(
                            pd.DatetimeIndex(
                                self._source_frames[str(source_path)]
                                .loc[
                                    self._source_frames[str(source_path)][
                                        "symbol"
                                    ].eq(symbol)
                                    & self._source_frames[str(source_path)][
                                        "trade_date"
                                    ].between(request_start, request_end),
                                    "trade_date",
                                ]
                                .dropna()
                                .unique()
                            ).normalize()
                        )
                    )
                    for source_path in symbol_group["source_path"]
                ):
                    fully_covered += 1
            root_coverage.append({
                "source_root": str(root),
                "covered_symbol_count": int(compatible["symbol"].nunique()),
                "fully_date_covered_symbol_count": int(fully_covered),
                "requested_symbol_count": len(requested),
            })
        self._coverage_index = coverage.drop(
            columns=["contract_compatible"], errors="ignore"
        )
        self._selected_sources = selected
        self._coverage_summary = {
            "coverage_version": "local_market_coverage_v1",
            "provider": self.provider,
            "frequency": self.frequency,
            "adjustment": self.adjustment,
            "requested_start_date": start_date,
            "requested_end_date": end_date,
            "single_source_coverage": {
                "requested_symbol_count": len(requested),
                "covered_symbol_count": int(
                    coverage.loc[coverage["contract_compatible"], "symbol"].nunique()
                ),
                "fully_date_covered_symbol_count": int(single_full),
                "per_directory": root_coverage,
            },
            "combined_source_coverage": {
                "requested_symbol_count": len(requested),
                "covered_symbol_count": len(selected),
                "fully_date_covered_symbol_count": int(combined_full),
            },
            "per_symbol_selected_sources": selected,
            "per_symbol_date_coverage": per_symbol_coverage,
            "source_conflict_count": int(conflict_event_count),
            "unresolved_conflict_count": int(
                self._source_conflict_summary["unresolved_conflict_count"]
            ),
            "source_conflict_summary": self._source_conflict_summary,
            "available_prediction_dates_by_horizon": available_by_horizon,
            "network_access_used": False,
        }
        return self._coverage_index.copy(), dict(self._coverage_summary)

    @property
    def coverage_index(self) -> pd.DataFrame:
        return self._coverage_index.copy()

    @property
    def coverage_summary(self) -> dict[str, Any]:
        return dict(self._coverage_summary)

    @property
    def source_conflicts(self) -> pd.DataFrame:
        return self._source_conflicts.copy()

    @property
    def source_conflict_summary(self) -> dict[str, Any]:
        return dict(self._source_conflict_summary)

    @staticmethod
    def _expected_calendar(
        start_date: str,
        end_date: str,
        expected_trading_dates: Sequence[str] | None,
    ) -> pd.DatetimeIndex:
        if expected_trading_dates is None:
            return pd.bdate_range(start_date, end_date).normalize()
        values = pd.to_datetime(
            pd.Series(list(expected_trading_dates), dtype="string"),
            errors="coerce",
        ).dropna()
        values = values.loc[
            values.between(pd.Timestamp(start_date), pd.Timestamp(end_date))
        ]
        return pd.DatetimeIndex(sorted(values.dt.normalize().unique()))

    def _compare_symbol_sources(
        self,
        symbol: str,
        source_paths: list[str],
        *,
        candidates: pd.DataFrame,
    ) -> tuple[list[dict[str, Any]], int]:
        priorities = {
            str(row.source_path): int(row.priority)
            for row in candidates.itertuples(index=False)
        }
        rows_by_source: dict[str, dict[pd.Timestamp, pd.Series]] = {}
        for source_path in source_paths:
            frame = self._source_frames[source_path]
            part = frame.loc[
                frame["symbol"].eq(symbol)
            ].drop_duplicates("trade_date", keep="last")
            rows_by_source[source_path] = {
                pd.Timestamp(row["trade_date"]): row
                for _, row in part.iterrows()
            }
        all_dates = sorted({
            trade_date
            for rows in rows_by_source.values()
            for trade_date in rows
        })
        records: list[dict[str, Any]] = []
        event_count = 0
        for trade_date in all_dates:
            present = [
                source_path
                for source_path in source_paths
                if trade_date in rows_by_source[source_path]
            ]
            if len(present) < 2:
                continue
            selected_source = present[0]
            selected_row = rows_by_source[selected_source][trade_date]
            for rejected_source in present[1:]:
                rejected_row = rows_by_source[rejected_source][trade_date]
                pair_records: list[dict[str, Any]] = []
                event_differs = False
                event_id = (
                    f"{symbol}|{trade_date.date().isoformat()}|"
                    f"{selected_source}|{rejected_source}"
                )
                selected_legacy = tuple(
                    selected_row.get(field)
                    for field in ("open", "close", "trade_status", "volume")
                )
                rejected_legacy = tuple(
                    rejected_row.get(field)
                    for field in ("open", "close", "trade_status", "volume")
                )
                legacy_event_differs = self._legacy_tuple_differs(
                    selected_legacy,
                    rejected_legacy,
                )
                for field in self.CONFLICT_FIELDS:
                    selected_value = selected_row.get(field)
                    rejected_value = rejected_row.get(field)
                    if self._values_exactly_equal(selected_value, rejected_value):
                        continue
                    if field in {"open", "close", "trade_status", "volume"}:
                        event_differs = True
                    classification, absolute, relative = (
                        self._classify_conflict(
                            field,
                            selected_value,
                            rejected_value,
                        )
                    )
                    pair_records.append({
                        "symbol": symbol,
                        "trade_date": trade_date.date().isoformat(),
                        "field": field,
                        "selected_source": selected_source,
                        "rejected_source": rejected_source,
                        "selected_value": self._plain_value(selected_value),
                        "rejected_value": self._plain_value(rejected_value),
                        "absolute_difference": absolute,
                        "relative_difference": relative,
                        "selected_priority": priorities[selected_source],
                        "rejected_priority": priorities[rejected_source],
                        "provider": self.provider,
                        "frequency": self.frequency,
                        "adjustment": self.adjustment,
                        "resolution_method": "deterministic_source_priority",
                        "conflict_classification": classification,
                        "conflict_event_id": event_id,
                        "legacy_source_conflict_event": bool(
                            legacy_event_differs
                        ),
                    })
                if legacy_event_differs and not event_differs:
                    pair_records.append({
                        "symbol": symbol,
                        "trade_date": trade_date.date().isoformat(),
                        "field": "legacy_row_signature",
                        "selected_source": selected_source,
                        "rejected_source": rejected_source,
                        "selected_value": "contains_missing_core_value",
                        "rejected_value": "contains_missing_core_value",
                        "absolute_difference": None,
                        "relative_difference": None,
                        "selected_priority": priorities[selected_source],
                        "rejected_priority": priorities[rejected_source],
                        "provider": self.provider,
                        "frequency": self.frequency,
                        "adjustment": self.adjustment,
                        "resolution_method": "deterministic_source_priority",
                        "conflict_classification": "schema_conflict",
                        "conflict_event_id": event_id,
                        "legacy_source_conflict_event": True,
                    })
                if legacy_event_differs:
                    event_count += 1
                records.extend(pair_records)
        return records, event_count

    @classmethod
    def _classify_conflict(
        cls,
        field: str,
        selected_value: Any,
        rejected_value: Any,
    ) -> tuple[str, float | None, float | None]:
        selected_missing = cls._missing_value(selected_value)
        rejected_missing = cls._missing_value(rejected_value)
        if selected_missing or rejected_missing:
            return "schema_conflict", None, None
        if field in {"trade_status", "limit_status"}:
            return "status_conflict", None, None
        try:
            selected_number = float(selected_value)
            rejected_number = float(rejected_value)
        except (TypeError, ValueError):
            return "schema_conflict", None, None
        absolute = abs(selected_number - rejected_number)
        denominator = max(
            abs(selected_number),
            abs(rejected_number),
            np.finfo(float).eps,
        )
        relative = absolute / denominator
        if (
            absolute <= cls.EQUIVALENT_ABSOLUTE_TOLERANCE
            or relative <= cls.EQUIVALENT_RELATIVE_TOLERANCE
        ):
            classification = "equivalent_within_tolerance"
        elif (
            field in cls.PRICE_FIELDS
            and absolute > cls.MATERIAL_PRICE_ABSOLUTE_TOLERANCE
            and relative > cls.MATERIAL_PRICE_RELATIVE_TOLERANCE
        ):
            classification = "material_price_conflict"
        else:
            classification = "minor_numeric_difference"
        return classification, float(absolute), float(relative)

    @classmethod
    def _summarize_conflicts(
        cls,
        frame: pd.DataFrame,
        *,
        source_conflict_count: int,
    ) -> dict[str, Any]:
        classification = frame.get(
            "conflict_classification", pd.Series(dtype="string")
        )
        material = classification.eq("material_price_conflict")
        status = classification.eq("status_conflict")
        equivalent = classification.eq("equivalent_within_tolerance")
        event_counts = {
            "equivalent_within_tolerance": 0,
            "minor_numeric_difference": 0,
            "material_price_conflict": 0,
            "status_conflict": 0,
            "schema_conflict": 0,
        }
        if (
            not frame.empty
            and "conflict_event_id" in frame
            and "legacy_source_conflict_event" in frame
        ):
            severity = {
                "equivalent_within_tolerance": 1,
                "minor_numeric_difference": 2,
                "schema_conflict": 3,
                "material_price_conflict": 4,
                "status_conflict": 5,
            }
            legacy = frame.loc[
                frame["legacy_source_conflict_event"].fillna(False)
            ]
            for _, group in legacy.groupby("conflict_event_id", sort=False):
                value = max(
                    group["conflict_classification"].astype(str),
                    key=lambda item: severity.get(item, 0),
                )
                event_counts[value] = event_counts.get(value, 0) + 1
        return {
            "conflict_audit_version": "local_market_source_conflict_v1",
            "source_conflict_count": int(source_conflict_count),
            "raw_conflict_count": int(len(frame)),
            "equivalent_conflict_count": int(equivalent.sum()),
            "minor_numeric_difference_count": int(
                classification.eq("minor_numeric_difference").sum()
            ),
            "material_conflict_count": int(material.sum()),
            "status_conflict_count": int(status.sum()),
            "schema_conflict_count": int(
                classification.eq("schema_conflict").sum()
            ),
            "event_equivalent_conflict_count": int(
                event_counts["equivalent_within_tolerance"]
            ),
            "event_minor_numeric_difference_count": int(
                event_counts["minor_numeric_difference"]
            ),
            "event_material_conflict_count": int(
                event_counts["material_price_conflict"]
            ),
            "event_status_conflict_count": int(
                event_counts["status_conflict"]
            ),
            "event_schema_conflict_count": int(
                event_counts["schema_conflict"]
            ),
            "symbols_with_material_conflict": int(
                frame.loc[material, "symbol"].nunique()
                if "symbol" in frame else 0
            ),
            "dates_with_material_conflict": int(
                frame.loc[material, "trade_date"].nunique()
                if "trade_date" in frame else 0
            ),
            "max_open_relative_difference": cls._field_max_relative(
                frame, "open"
            ),
            "max_close_relative_difference": cls._field_max_relative(
                frame, "close"
            ),
            "priority_resolved_conflict_count": int(len(frame)),
            "unresolved_conflict_count": 0,
            "equivalent_relative_tolerance": cls.EQUIVALENT_RELATIVE_TOLERANCE,
            "equivalent_absolute_tolerance": cls.EQUIVALENT_ABSOLUTE_TOLERANCE,
            "material_price_relative_tolerance": (
                cls.MATERIAL_PRICE_RELATIVE_TOLERANCE
            ),
            "material_price_absolute_tolerance": (
                cls.MATERIAL_PRICE_ABSOLUTE_TOLERANCE
            ),
            "priority_resolution_does_not_imply_value_equivalence": True,
        }

    @staticmethod
    def _field_max_relative(frame: pd.DataFrame, field: str) -> float | None:
        if frame.empty or "field" not in frame or "relative_difference" not in frame:
            return None
        values = pd.to_numeric(
            frame.loc[frame["field"].eq(field), "relative_difference"],
            errors="coerce",
        ).dropna()
        return None if values.empty else float(values.max())

    @staticmethod
    def _missing_value(value: Any) -> bool:
        try:
            return bool(pd.isna(value))
        except (TypeError, ValueError):
            return False

    @classmethod
    def _values_exactly_equal(cls, left: Any, right: Any) -> bool:
        if cls._missing_value(left) and cls._missing_value(right):
            return True
        if cls._missing_value(left) or cls._missing_value(right):
            return False
        return bool(left == right)

    @classmethod
    def _legacy_tuple_differs(
        cls,
        left: tuple[Any, ...],
        right: tuple[Any, ...],
    ) -> bool:
        for left_value, right_value in zip(left, right):
            if left_value is None and right_value is None:
                continue
            left_missing = cls._missing_value(left_value)
            right_missing = cls._missing_value(right_value)
            if left_missing != right_missing:
                return True
            if left_missing and right_missing:
                try:
                    differs = left_value != right_value
                    if differs is pd.NA or bool(differs):
                        return True
                except (TypeError, ValueError):
                    return True
                continue
            if bool(left_value != right_value):
                return True
        return False

    @classmethod
    def _plain_value(cls, value: Any) -> Any:
        if cls._missing_value(value):
            return None
        return value.item() if hasattr(value, "item") else value

    def source_audit(
        self,
        path: Path | None,
        requested_symbols: Sequence[str],
        prediction_min: str,
        prediction_max: str,
    ) -> dict[str, Any]:
        if path is None:
            return {
                "path": None,
                "symbol_count": 0,
                "start_date": None,
                "end_date": None,
                "available_columns": [],
                "missing_symbols": sorted(set(requested_symbols)),
            }
        index = self._index(path)
        requested = {str(value).upper() for value in requested_symbols}
        columns: set[str] = set()
        starts_by_symbol: dict[str, pd.Timestamp] = {}
        ends_by_symbol: dict[str, pd.Timestamp] = {}
        dates_by_symbol: dict[str, set[pd.Timestamp]] = {}
        source_files = sorted(set(
            index[symbol] for symbol in requested.intersection(index)
        ))
        for file_path in source_files:
            try:
                frame = pd.read_csv(
                    file_path,
                    usecols=lambda value: value in {
                        "trade_time",
                        "date",
                        "open",
                        "high",
                        "low",
                        "close",
                        "pre_close",
                        "preclose",
                        "volume",
                        "amount",
                        "trade_status",
                        "limit_status",
                        "symbol",
                        "provider",
                        "frequency",
                        "adjust_type",
                    },
                    low_memory=False,
                )
            except (OSError, pd.errors.ParserError, ValueError):
                continue
            columns.update(str(value) for value in frame.columns)
            date_column = "trade_time" if "trade_time" in frame else "date"
            if date_column not in frame:
                continue
            if path.is_file() and "symbol" in frame:
                frame["_audit_symbol"] = frame["symbol"].astype(str).str.upper()
                symbol_groups = frame.groupby("_audit_symbol", sort=False)
            else:
                file_symbols = [
                    symbol for symbol, value in index.items() if value == file_path
                ]
                symbol_groups = [
                    (symbol, frame) for symbol in file_symbols if symbol in requested
                ]
            for symbol, symbol_frame in symbol_groups:
                if symbol not in requested:
                    continue
                dates = pd.to_datetime(
                    symbol_frame[date_column], errors="coerce"
                ).dropna()
                if dates.empty:
                    continue
                starts_by_symbol[symbol] = dates.min()
                ends_by_symbol[symbol] = dates.max()
                dates_by_symbol[symbol] = {
                    pd.Timestamp(value).normalize() for value in dates
                }
        covered = requested.intersection(starts_by_symbol).intersection(
            ends_by_symbol
        )
        common_dates = (
            set.intersection(
                *(dates_by_symbol[symbol] for symbol in sorted(covered))
            )
            if covered
            else set()
        )
        future_common_date_count = sum(
            value > pd.Timestamp(prediction_max) for value in common_dates
        )
        source_start = (
            None
            if not covered
            else max(starts_by_symbol[symbol] for symbol in covered)
            .date()
            .isoformat()
        )
        source_end = (
            None
            if not covered
            else min(ends_by_symbol[symbol] for symbol in covered)
            .date()
            .isoformat()
        )
        return {
            "path": str(path),
            "symbol_count": len(index),
            "requested_symbol_count": len(requested),
            "covered_symbol_count": len(covered),
            "missing_symbols": sorted(requested.difference(covered)),
            "start_date": source_start,
            "end_date": source_end,
            "available_columns": sorted(columns),
            "common_trading_day_count_after_prediction_max": int(
                future_common_date_count
            ),
            "prediction_min_covered": bool(
                source_start is not None and source_start <= prediction_min
            ),
            "prediction_max_covered": bool(
                source_end is not None
                and source_end > prediction_max
                and future_common_date_count >= max(HORIZONS)
            ),
        }

    def load_combined(
        self,
        symbols: Sequence[str],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        requested = {str(value).upper() for value in symbols}
        rows: list[pd.DataFrame] = []
        for symbol in sorted(requested):
            sources = self._selected_sources.get(symbol, [])
            if not sources:
                continue
            source_starts = [
                frame.loc[frame["symbol"].eq(symbol), "trade_date"].min()
                for source_path in sources
                for frame in [self._source_frames.get(source_path)]
                if frame is not None
                and not frame.loc[frame["symbol"].eq(symbol)].empty
            ]
            known_listed_on_or_before = (
                min(source_starts) if source_starts else None
            )
            seen_dates: set[pd.Timestamp] = set()
            for source_path in sources:
                source = self._source_frames.get(source_path)
                if source is None:
                    continue
                frame = source.loc[
                    source["symbol"].eq(symbol)
                    & source["trade_date"].between(
                        pd.Timestamp(start_date), pd.Timestamp(end_date)
                    )
                ].copy()
                frame = frame.loc[~frame["trade_date"].isin(seen_dates)].copy()
                if frame.empty:
                    continue
                frame["source_path"] = source_path
                frame["known_listed_on_or_before_date"] = (
                    known_listed_on_or_before
                )
                seen_dates.update(pd.Timestamp(value) for value in frame["trade_date"])
                rows.append(frame)
        if not rows:
            return pd.DataFrame()
        return (
            pd.concat(rows, ignore_index=True, sort=False)
            .sort_values(["trade_date", "symbol"], kind="stable")
            .drop_duplicates(["trade_date", "symbol"], keep="first")
            .reset_index(drop=True)
        )

    def load(
        self,
        path: Path,
        symbols: Sequence[str],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        requested = {str(value).upper() for value in symbols}
        if path.is_file():
            frame = self._normalize(
                pd.read_csv(path, low_memory=False), "UNKNOWN"
            )
            return (
                frame.loc[
                    frame["symbol"].isin(requested)
                    & frame["trade_date"].between(
                        pd.Timestamp(start_date), pd.Timestamp(end_date)
                    )
                ]
                .sort_values(["trade_date", "symbol"], kind="stable")
                .drop_duplicates(["trade_date", "symbol"], keep="last")
                .reset_index(drop=True)
            )
        index = self._index(path)
        frames: list[pd.DataFrame] = []
        for symbol in sorted(requested):
            file_path = index.get(symbol)
            if file_path is None:
                continue
            try:
                frame = pd.read_csv(file_path, low_memory=False)
            except (OSError, pd.errors.ParserError):
                continue
            frame = self._normalize(frame, symbol)
            mask = frame["trade_date"].between(
                pd.Timestamp(start_date), pd.Timestamp(end_date)
            )
            frames.append(frame.loc[mask].copy())
        if not frames:
            return pd.DataFrame()
        result = pd.concat(frames, ignore_index=True, sort=False)
        result = (
            result.sort_values(["trade_date", "symbol"], kind="stable")
            .drop_duplicates(["trade_date", "symbol"], keep="last")
            .reset_index(drop=True)
        )
        return result

    def _inspect_file(
        self,
        path: Path,
        *,
        fallback_symbol: str,
        source_root: Path,
        priority: int,
    ) -> tuple[dict[str, Any], pd.DataFrame | None]:
        record, normalized = inspect_market_cache_file(
            path,
            fallback_symbol=fallback_symbol,
            expected_provider=self.provider,
            expected_frequency=self.frequency,
            expected_adjustment=self.adjustment,
            allow_missing_identity=True,
        )
        record = {
            **record,
            "source_path": str(path),
            "source_root": str(source_root),
            "mtime": path.stat().st_mtime_ns if path.exists() else None,
            "priority": priority,
        }
        if normalized is None:
            return record, None
        normalized = (
            normalized.sort_values("trade_date", kind="stable")
            .drop_duplicates(["symbol", "trade_date"], keep="last")
            .reset_index(drop=True)
        )
        return record, normalized

    def _combined_calendar(
        self, selected: dict[str, list[str]]
    ) -> pd.DatetimeIndex:
        dates: set[pd.Timestamp] = set()
        for paths in selected.values():
            for path in paths:
                frame = self._source_frames.get(path)
                if frame is not None:
                    dates.update(pd.Timestamp(value) for value in frame["trade_date"])
        return pd.DatetimeIndex(sorted(dates))

    @staticmethod
    def _identity_values(frame: pd.DataFrame, column: str) -> list[str]:
        if column not in frame:
            return []
        return sorted(
            frame[column].dropna().astype(str).str.strip().str.lower().unique()
        )

    @staticmethod
    def _path_identity(path: Path, parent_offset: int) -> str:
        try:
            return path.parents[parent_offset - 1].name.lower()
        except IndexError:
            return "unknown"

    @classmethod
    def _index(cls, path: Path) -> dict[str, Path]:
        if path.is_file():
            try:
                sample = pd.read_csv(path, usecols=["symbol"])
            except (OSError, ValueError, pd.errors.ParserError):
                return {}
            if sample.empty:
                return {}
            return {
                str(value).upper(): path
                for value in sample["symbol"].dropna().unique()
            }
        result: dict[str, Path] = {}
        if not path.exists():
            return result
        for file_path in path.glob("*.csv"):
            symbol = file_path.stem.replace("_", ".").upper()
            result[symbol] = file_path
        return result

    @staticmethod
    def _normalize(frame: pd.DataFrame, fallback_symbol: str) -> pd.DataFrame:
        result = normalize_market_cache_frame(
            frame,
            fallback_symbol=fallback_symbol,
        )
        for column in (
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "volume",
            "amount",
        ):
            if column not in result:
                result[column] = np.nan
            result[column] = pd.to_numeric(result[column], errors="coerce")
        return result

    @staticmethod
    def normalize_market_frame(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        if result.empty and "trade_date" not in result:
            return pd.DataFrame(columns=["symbol", "trade_date"])
        if "trade_date" not in result:
            for candidate in ("trade_time", "date"):
                if candidate in result:
                    result["trade_date"] = result[candidate]
                    break
        if "trade_date" not in result:
            raise ValueError("market data missing trade_date/trade_time")
        result["trade_date"] = pd.to_datetime(
            result["trade_date"], errors="coerce"
        ).dt.normalize()
        result["symbol"] = result["symbol"].astype(str).str.upper()
        return result


class ExecutableEvaluator:
    MIN_STRICT_EXECUTED_DATES = 20
    MIN_COMPLETED_FULL_WEEKS = 4

    OUTPUT_NAMES = {
        "audit": "executable_data_audit.json",
        "coverage_index": "local_market_coverage_index.csv",
        "coverage_summary": "local_market_coverage_summary.json",
        "source_conflicts": "local_market_source_conflicts.csv",
        "source_conflict_summary": "local_market_source_conflict_summary.json",
        "tradability_rule_gap": "tradability_rule_gap.json",
        "tradability_rule_audit": "tradability_rule_version_audit.csv",
        "tradability_rule_summary": "tradability_rule_version_summary.json",
        "metadata": "executable_evaluation_metadata.json",
        "outcomes": "executable_symbol_outcomes.csv",
        "portfolios": "executable_portfolio_policies_by_date.csv",
        "by_date": "executable_evaluation_by_date.csv",
        "by_month": "executable_evaluation_by_month.csv",
        "by_week": "executable_evaluation_by_week.csv",
        "by_period": "executable_evaluation_by_period.csv",
        "summary": "executable_evaluation_summary.json",
        "failure_csv": "execution_failure_reasons.csv",
        "failure_json": "execution_failure_reasons.json",
    }

    def __init__(self, config: ExecutableEvaluationConfig | None = None) -> None:
        self.config = config or ExecutableEvaluationConfig()
        self.config.validate()
        self.tradability_rules = AShareTradabilityRuleService()

    def audit_data(
        self,
        oof: pd.DataFrame,
        baseline_oof_path: str | Path,
        repository: LocalMarketDataRepository,
    ) -> tuple[dict[str, Any], Path | None]:
        self._validate_oof(oof)
        dates = pd.to_datetime(oof["prediction_date"], errors="coerce")
        symbols = sorted(oof["symbol"].astype(str).str.upper().unique())
        prediction_min = dates.min().date().isoformat()
        prediction_max = dates.max().date().isoformat()
        coverage_index, coverage_summary = repository.build_coverage_index(
            symbols,
            start_date=prediction_min,
            end_date=prediction_max,
            expected_trading_dates=[
                value.date().isoformat()
                for value in sorted(dates.dt.normalize().dropna().unique())
            ],
        )
        columns = {
            field
            for values in coverage_index.get(
                "available_fields", pd.Series(dtype=object)
            )
            for field in (values if isinstance(values, list) else [])
        }
        required = {
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "volume",
            "amount",
            "trade_status",
            "limit_status",
        }
        missing = sorted(required - columns)
        open_available = "open" in columns
        suspension_available = "trade_status" in columns
        limit_available = "limit_status" in columns
        validated_required = {
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "trade_status",
            "is_st",
        }
        validated_rule_missing = sorted(validated_required.difference(columns))
        combined = coverage_summary["combined_source_coverage"]
        symbol_covered = combined["covered_symbol_count"] == len(symbols)
        validated_rule_supported = bool(
            validated_required.issubset(columns) and symbol_covered
        )
        prediction_dates = sorted(dates.dt.normalize().dropna().unique())
        available_by_horizon = coverage_summary[
            "available_prediction_dates_by_horizon"
        ]
        mature_counts = {
            str(horizon): int(
                sum(
                    pd.Timestamp(value).date().isoformat()
                    in set(available_by_horizon[str(horizon)])
                    for value in prediction_dates
                )
            )
            for horizon in HORIZONS
        }
        pending_counts = {
            str(horizon): int(len(prediction_dates) - mature_counts[str(horizon)])
            for horizon in HORIZONS
        }
        any_allowed = bool(
            open_available
            and suspension_available
            and symbol_covered
            and any(mature_counts.values())
        )
        complete_window = bool(
            any_allowed
            and all(
                mature_counts[str(horizon)] == len(prediction_dates)
                for horizon in HORIZONS
            )
            and combined["fully_date_covered_symbol_count"] == len(symbols)
        )
        partial_allowed = bool(any_allowed and not complete_window)
        warnings: list[str] = []
        if not open_available:
            warnings.append("input market data has no real open price")
        if not complete_window:
            warnings.append(
                "local market cache covers only part of the Baseline outcome window"
            )
        if not limit_available:
            warnings.append(
                "reliable limit status is unavailable; strict execution remains unknown"
            )
        if not validated_rule_supported:
            warnings.append(
                "validated point-in-time execution is unavailable because "
                f"required fields are missing: {validated_rule_missing}"
            )
        audit = {
            "audit_version": "executable_data_audit_v1_1",
            "baseline_oof_path": str(baseline_oof_path),
            "baseline_oof_row_count": int(len(oof)),
            "prediction_date_min": dates.min().date().isoformat(),
            "prediction_date_max": dates.max().date().isoformat(),
            "symbol_count": len(symbols),
            "available_market_sources": coverage_summary.get(
                "single_source_coverage", {}
            ).get("per_directory", []),
            "selected_market_source": "combined_local_market_coverage",
            "market_source_priority": [
                str(value) for value in repository.discover()
            ],
            "selected_source_coverage": combined,
            "single_source_coverage": coverage_summary[
                "single_source_coverage"
            ],
            "combined_source_coverage": combined,
            "source_conflict_summary": repository.source_conflict_summary,
            "available_columns": sorted(columns),
            "missing_columns": missing,
            "open_price_available": open_available,
            "high_price_available": "high" in columns,
            "low_price_available": "low" in columns,
            "close_price_available": "close" in columns,
            "preclose_available": "pre_close" in columns or "preclose" in columns,
            "volume_available": "volume" in columns,
            "amount_available": "amount" in columns,
            "suspension_flag_available": suspension_available,
            "limit_status_available": limit_available,
            "trading_calendar_available": "trade_time" in columns or "date" in columns,
            "benchmark_data_available": False,
            "can_run_open_execution": any_allowed,
            "can_run_vwap_execution": False,
            "strict_tradability_supported": bool(
                suspension_available and limit_available
            ),
            "validated_rule_supported": validated_rule_supported,
            "validated_rule_missing_columns": validated_rule_missing,
            "validated_rule_listing_evidence_mode": (
                "listing_date_or_known_listed_on_or_before_historical_bar"
            ),
            "full_history_replay_allowed": complete_window,
            "any_historical_replay_allowed": any_allowed,
            "complete_full_window_available": complete_window,
            "partial_historical_replay_available": partial_allowed,
            "mature_prediction_date_count_by_horizon": mature_counts,
            "pending_prediction_date_count_by_horizon": pending_counts,
            "evaluable_oof_row_count_by_horizon": {
                str(horizon): 0 for horizon in HORIZONS
            },
            "market_missing_row_count_by_horizon": {
                str(horizon): 0 for horizon in HORIZONS
            },
            "earliest_evaluable_prediction_date": None,
            "latest_evaluable_prediction_date": None,
            "latest_mature_prediction_date_by_horizon": {
                str(horizon): (
                    max(available_by_horizon[str(horizon)])
                    if available_by_horizon[str(horizon)]
                    else None
                )
                for horizon in HORIZONS
            },
            "fallbacks": {
                "open_price": "none",
                "vwap": "blocked",
                "limit_detection_mode": (
                    "explicit_provider_status"
                    if limit_available
                    else "validated_point_in_time_rule"
                    if validated_rule_supported
                    else "unavailable"
                ),
                "permissive_execution": (
                    "uses real open and suspension/volume checks but does not "
                    "claim strict limit-state certainty"
                ),
            },
            "blocked_metrics": [
                *([] if any_allowed else ["historical_next_open_execution"]),
                *([] if complete_window else ["complete_full_window"]),
                "vwap_execution",
                *([] if limit_available else ["strict_limit_up_buyability"]),
                *(
                    []
                    if validated_rule_supported
                    else ["validated_rule_required_fields"]
                ),
                "index_benchmark_return",
            ],
            "warnings": warnings,
            "network_access_used": False,
        }
        selected_paths = [
            Path(path)
            for paths in coverage_summary.get(
                "per_symbol_selected_sources", {}
            ).values()
            for path in paths
        ]
        return audit, (selected_paths[0] if selected_paths else None)

    def run(
        self,
        dataset_path: str | Path,
        baseline_oof_path: str | Path,
        output_dir: str | Path,
        *,
        market_data_path: str | Path | None = None,
        baseline_metadata_path: str | Path | None = None,
        baseline_summary_path: str | Path | None = None,
        overwrite: bool = False,
        update_plan_path: str | Path | None = None,
    ) -> dict[str, Any]:
        output = Path(output_dir)
        paths = {key: output / name for key, name in self.OUTPUT_NAMES.items()}
        if output.exists() and not overwrite and any(path.exists() for path in paths.values()):
            raise FileExistsError(
                f"Executable Evaluation outputs already exist: {output}"
            )
        oof_path = Path(baseline_oof_path)
        metadata_path = Path(
            baseline_metadata_path
            or oof_path.with_name("unified_model_evaluation_metadata.json")
        )
        summary_path = Path(
            baseline_summary_path
            or oof_path.with_name("unified_model_evaluation_summary.json")
        )
        protected = [path for path in (oof_path, metadata_path, summary_path) if path.exists()]
        hashes_before = {str(path): file_sha256(path) for path in protected}
        oof = pd.read_csv(oof_path, low_memory=False)
        repository = LocalMarketDataRepository(market_data_path)
        audit, selected = self.audit_data(oof, oof_path, repository)
        atomic_write_csv(paths["coverage_index"], repository.coverage_index)
        atomic_write_json(paths["coverage_summary"], repository.coverage_summary)
        atomic_write_csv(paths["source_conflicts"], repository.source_conflicts)
        atomic_write_json(
            paths["source_conflict_summary"],
            repository.source_conflict_summary,
        )
        tradability_gap = self._tradability_rule_gap(audit)
        atomic_write_json(paths["tradability_rule_gap"], tradability_gap)
        rule_audit, rule_summary = self._tradability_rule_version_audit(
            pd.DataFrame()
        )
        if self.config.mode == "audit" and selected is not None:
            audit_market = repository.load_combined(
                sorted(oof["symbol"].astype(str).str.upper().unique()),
                str(oof["prediction_date"].min())[:10],
                str(oof["prediction_date"].max())[:10],
            )
            rule_rows = self._audit_market_rule_rows(audit_market)
            rule_audit, rule_summary = self._tradability_rule_version_audit(
                rule_rows
            )
        atomic_write_csv(paths["tradability_rule_audit"], rule_audit)
        atomic_write_json(paths["tradability_rule_summary"], rule_summary)
        update_plan = self._local_market_update_plan(
            repository.coverage_summary,
            symbols=sorted(oof["symbol"].astype(str).str.upper().unique()),
        )
        if update_plan_path is not None:
            atomic_write_json(update_plan_path, update_plan)
        atomic_write_json(paths["audit"], audit)

        metadata = self._metadata(
            dataset_path,
            oof_path,
            hashes_before,
            audit,
            repository,
        )
        if self.config.mode == "audit":
            metadata["evaluation_status"] = (
                "ready"
                if audit["complete_full_window_available"]
                else "ready_partial"
                if audit["any_historical_replay_allowed"]
                else "blocked"
            )
            summary = (
                self._audit_ready_summary(audit)
                if audit["any_historical_replay_allowed"]
                else self._blocked_summary(audit)
            )
            atomic_write_json(paths["metadata"], metadata)
            atomic_write_json(paths["summary"], summary)
            self._verify_hashes(hashes_before)
            return {
                "audit": audit,
                "metadata": metadata,
                "summary": summary,
                "source_conflict_summary": repository.source_conflict_summary,
                "tradability_rule_gap": tradability_gap,
                "local_market_update_plan": update_plan,
            }

        scoped = self._scope_oof(oof)
        coverage_end = pd.to_datetime(
            repository.coverage_index.get("end_date", pd.Series(dtype=str)),
            errors="coerce",
        ).max()
        market_end = (
            pd.Timestamp(scoped["prediction_date"].max()).date().isoformat()
            if pd.isna(coverage_end)
            else coverage_end.date().isoformat()
        )
        market = repository.load_combined(
            scoped["symbol"].astype(str).unique(),
            scoped["prediction_date"].min(),
            market_end,
        )
        outcomes = self.evaluate_symbol_outcomes(scoped, market)
        rule_audit, rule_summary = self._tradability_rule_version_audit(
            outcomes
        )
        atomic_write_csv(paths["tradability_rule_audit"], rule_audit)
        atomic_write_json(paths["tradability_rule_summary"], rule_summary)
        self._update_audit_from_outcomes(audit, outcomes)
        audit["validated_rule_executed_row_count"] = int(
            outcomes.get(
                "validated_rule_executable",
                pd.Series(False, index=outcomes.index),
            ).fillna(False).sum()
        )
        audit["validated_rule_executed_date_count"] = int(
            outcomes.loc[
                outcomes.get(
                    "validated_rule_executable",
                    pd.Series(False, index=outcomes.index),
                ).fillna(False),
                "prediction_date",
            ].nunique()
        )
        atomic_write_json(paths["audit"], audit)
        coverage_summary = repository.coverage_summary
        coverage_summary["available_prediction_dates_by_horizon"] = {
            str(horizon): sorted(
                outcomes.loc[
                    outcomes["horizon"].eq(horizon)
                    & outcomes["outcome_status"].ne("pending"),
                    "prediction_date",
                ].unique()
            )
            for horizon in HORIZONS
        }
        atomic_write_json(paths["coverage_summary"], coverage_summary)
        portfolios = self.evaluate_portfolio_policies(outcomes)
        by_date = self.evaluate_by_date(outcomes)
        by_month = self.evaluate_by_month(by_date)
        by_week = self.evaluate_by_week(outcomes)
        by_period = self.evaluate_by_period(by_date)
        failures = self.failure_reasons(outcomes)
        summary = (
            self._summary(oof, outcomes, by_period, by_week, audit)
            if audit["any_historical_replay_allowed"]
            else self._blocked_summary(audit)
        )
        metadata.update({
            "evaluation_status": (
                "completed"
                if audit["complete_full_window_available"]
                else "completed_partial"
                if audit["any_historical_replay_allowed"]
                else "blocked"
            ),
            "outcome_row_count": int(len(outcomes)),
            "duplicate_key_count": int(outcomes.duplicated(list(KEY_COLUMNS)).sum()),
            "market_data_hash": self._combined_source_hash(
                repository.coverage_index
            ),
        })
        if metadata["duplicate_key_count"]:
            raise ValueError("Executable Evaluation produced duplicate outcome keys")
        for key, frame in (
            ("outcomes", outcomes),
            ("portfolios", portfolios),
            ("by_date", by_date),
            ("by_month", by_month),
            ("by_week", by_week),
            ("by_period", by_period),
            ("failure_csv", failures),
        ):
            atomic_write_csv(paths[key], frame)
        atomic_write_json(paths["failure_json"], {
            "reasons": failures.to_dict(orient="records"),
        })
        atomic_write_json(paths["metadata"], metadata)
        atomic_write_json(paths["summary"], summary)
        self._verify_hashes(hashes_before)
        return {
            "audit": audit,
            "metadata": metadata,
            "summary": summary,
            "outcomes": outcomes,
            "source_conflict_summary": repository.source_conflict_summary,
            "tradability_rule_gap": tradability_gap,
            "local_market_update_plan": update_plan,
        }

    @staticmethod
    def _tradability_rule_gap(audit: dict[str, Any]) -> dict[str, Any]:
        explicit = bool(audit.get("limit_status_available"))
        validated = bool(audit.get("validated_rule_supported"))
        return {
            "audit_version": "tradability_rule_gap_v1_1",
            "existing_tested_a_share_limit_rule_module_found": True,
            "rule_module": "src.market.a_share_tradability",
            "rule_config": (
                "config/market_rules/a_share_price_limit_rules.json"
            ),
            "limit_detection_mode": (
                "explicit_provider_status"
                if explicit
                else "validated_point_in_time_rule"
                if validated
                else "unavailable"
            ),
            "strict_tradability_status": (
                "potentially_available" if explicit else "blocked"
            ),
            "validated_rule_status": (
                "potentially_available" if validated else "blocked"
            ),
            "approximate_rule_connected": True,
            "hardcoded_rule_added": False,
            "required_point_in_time_fields": [
                "symbol",
                "trade_date",
                "board_or_market_segment",
                "st_status",
                "pre_close",
                "open",
                "high",
                "low",
                "close",
                "trade_status",
                "effective_rule_version",
            ],
            "searched_concepts": [
                "limit_status",
                "price_limit",
                "limit_up",
                "limit_down",
                "board",
                "is_st",
                "asset_type",
                "symbol_reference",
            ],
            "warnings": (
                []
                if explicit or validated
                else [
                    "point-in-time rule service is available but required fields are incomplete",
                    "strict explicit execution remains blocked without provider limit status",
                    "validated execution remains blocked until board/ST/listing and price fields are complete",
                ]
            ),
            "network_access_used": False,
        }

    @staticmethod
    def _local_market_update_plan(
        coverage_summary: dict[str, Any],
        *,
        symbols: Sequence[str],
    ) -> dict[str, Any]:
        per_symbol = coverage_summary.get("per_symbol_date_coverage") or []
        missing_date_symbol_counts: dict[str, int] = {}
        for record in per_symbol:
            for value in record.get("missing_trading_dates") or []:
                key = str(value)
                missing_date_symbol_counts[key] = (
                    missing_date_symbol_counts.get(key, 0) + 1
                )
        missing_dates = sorted(missing_date_symbol_counts)
        requested_symbol_count = int(
            len(set(str(value).upper() for value in symbols))
        )
        universally_missing_dates = sorted(
            value
            for value, count in missing_date_symbol_counts.items()
            if count == requested_symbol_count
        )
        plan_dates = universally_missing_dates or missing_dates
        missing_start = min(plan_dates) if plan_dates else None
        missing_end = max(plan_dates) if plan_dates else None
        proposed_command = (
            "python -m scripts.refresh_local_market_cache "
            "--provider baostock "
            "--symbols-from-oof data/ml/evaluation/unified_oof_predictions.csv "
            f"--start {missing_start or '<missing-start>'} "
            f"--end {missing_end or '<missing-end>'} "
            "--cache-dir data/ml/cache --frequency 1d --adjustment qfq "
            "--mode dry-run"
        )
        return {
            "plan_version": "local_market_update_plan_v1",
            "recommended_existing_script": None,
            "recommended_existing_service": (
                "src.data.provider_factory.create_market_data_provider + "
                "src.data.providers.baostock_provider.BaostockProvider.session + "
                "src.data.cache_store.MarketDataCache"
            ),
            "recommended_command_template": proposed_command,
            "recommended_command_template_status": (
                "implemented_dry_run_default_execute_requires_explicit_mode"
            ),
            "recommended_command_is_currently_executable": True,
            "provider": coverage_summary.get("provider", "baostock"),
            "missing_start_date": missing_start,
            "missing_end_date": missing_end,
            "missing_trading_dates": plan_dates,
            "all_missing_trading_dates": missing_dates,
            "universally_missing_trading_dates": universally_missing_dates,
            "missing_symbol_count_by_date": missing_date_symbol_counts,
            "symbol_count": requested_symbol_count,
            "session_reuse_supported": True,
            "incremental_supported": True,
            "cache_manifest_supported": True,
            "would_modify_paths": [
                "data/ml/cache/baostock/1d/qfq/*.csv",
                "data/ml/cache/baostock/1d/qfq/*.csv.manifest.json",
            ],
            "duplicate_downloader_required": False,
            "thin_orchestration_entrypoint_required": False,
            "warnings": [
                "refresh_local_market_cache defaults to dry-run and does not contact a provider",
                "execute mode must be explicitly selected and writes only canonical cache files",
                "build_ml_research_dataset is not used as a cache updater",
                "this plan is audit-only and did not execute any market-data request",
            ],
            "network_access_used": False,
            "command_executed": False,
        }

    def evaluate_symbol_outcomes(
        self, oof: pd.DataFrame, market: pd.DataFrame
    ) -> pd.DataFrame:
        self._validate_oof(oof)
        market = LocalMarketDataRepository.normalize_market_frame(market)
        calendar = pd.DatetimeIndex(
            market["trade_date"].dropna().drop_duplicates().sort_values()
        )
        indexed = market.set_index(["symbol", "trade_date"], drop=False)
        rows: list[dict[str, Any]] = []
        for record in oof.to_dict(orient="records"):
            prediction = pd.Timestamp(record["prediction_date"]).normalize()
            future_calendar = calendar[calendar > prediction]
            next_trade = future_calendar[0] if len(future_calendar) else None
            for horizon in HORIZONS:
                row = self._outcome_row(
                    record,
                    indexed,
                    future_calendar,
                    next_trade,
                    horizon,
                    market_available=not market.empty,
                )
                rows.append(row)
        result = pd.DataFrame(rows)
        if result.duplicated(list(KEY_COLUMNS)).any():
            raise ValueError("duplicate executable outcome key")
        return result.sort_values(list(KEY_COLUMNS), kind="stable").reset_index(drop=True)

    def _outcome_row(
        self,
        record: dict[str, Any],
        indexed: pd.DataFrame,
        future_calendar: pd.DatetimeIndex,
        next_trade: pd.Timestamp | None,
        horizon: int,
        *,
        market_available: bool,
    ) -> dict[str, Any]:
        symbol = str(record["symbol"]).upper()
        base = {
            "prediction_date": str(record["prediction_date"])[:10],
            "symbol": symbol,
            "prediction_timing": str(record["prediction_timing"]),
            "score": self._number(record.get("model_score")),
            "rank": int(record["rank"]),
            "bucket": self._bucket(int(record["rank"])),
            "entry_price_type": "open",
            "horizon": horizon,
            "next_trade_date": self._date_text(next_trade),
            "entry_date": self._date_text(next_trade),
            "entry_attempt_date": self._date_text(next_trade),
            "entry_price": None,
            "entry_price_source": "local_market_open",
            "entry_price_adjusted": True,
            "entry_limit_status": None,
            "entry_suspended": None,
            "entry_missing_price": False,
            "entry_zero_volume": False,
            "entry_invalid_price": False,
            "exit_date": None,
            "exit_price": None,
            "gross_return": None,
            "buy_cost": self.config.cost.buy_commission_rate,
            "sell_cost": (
                self.config.cost.sell_commission_rate
                + self.config.cost.stamp_duty_rate
                + self.config.cost.transfer_fee_rate
            ),
            "slippage_cost": self.config.cost.slippage_rate,
            "total_cost": self.config.cost.total_rate,
            "net_return": None,
            "benchmark_return": None,
            "gross_excess_return": None,
            "net_excess_return": None,
            "executable": False,
            "strict_executable": False,
            "strict_explicit_executable": False,
            "validated_rule_executable": False,
            "permissive_executable": False,
            "tradability_status": "unknown",
            "tradability_tier": "unknown",
            "tradability_reason": "not_evaluated",
            "entry_rule_version": None,
            "exit_rule_version": None,
            "rule_effective_date": None,
            "price_limit_ratio": None,
            "calculated_limit_up": None,
            "calculated_limit_down": None,
            "is_limit_up_open": None,
            "is_limit_down_open": None,
            "is_one_price_limit_up": None,
            "is_one_price_limit_down": None,
            "entry_open_executable": None,
            "exit_close_executable": None,
            "required_field_missing": None,
            "board_or_market_segment": None,
            "security_status": None,
            "execution_status": "not_executable",
            "execution_reason": "insufficient_history",
            "outcome_status": (
                "pending" if market_available else "missing_market_data"
            ),
            "market_data_source": None,
            "data_version": EXECUTABLE_EVALUATION_VERSION,
        }
        if next_trade is None or len(future_calendar) < horizon:
            base["execution_status"] = (
                "pending" if market_available else "not_executable"
            )
            base["execution_reason"] = (
                "horizon_not_mature"
                if market_available
                else "market_data_unavailable"
            )
            return base
        exit_date = pd.Timestamp(future_calendar[horizon - 1])
        base["exit_date"] = exit_date.date().isoformat()
        try:
            entry = indexed.loc[(symbol, pd.Timestamp(next_trade))]
            exit_row = indexed.loc[(symbol, exit_date)]
            if isinstance(entry, pd.DataFrame):
                entry = entry.iloc[-1]
            if isinstance(exit_row, pd.DataFrame):
                exit_row = exit_row.iloc[-1]
        except KeyError:
            base["execution_reason"] = "missing_market_row"
            base["outcome_status"] = "missing_market_data"
            return base
        entry_price = self._number(entry.get("open"))
        exit_price = self._number(exit_row.get("close"))
        base["entry_price"] = entry_price
        base["exit_price"] = exit_price
        base["market_data_source"] = str(entry.get("provider") or "local_cache")
        if entry_price is None:
            base["entry_missing_price"] = True
            base["execution_reason"] = "missing_open"
            base["outcome_status"] = "missing_market_data"
            return base
        if entry_price <= 0:
            base["entry_invalid_price"] = True
            base["execution_reason"] = "invalid_open"
            base["outcome_status"] = "missing_market_data"
            return base
        if exit_price is None or exit_price <= 0:
            base["execution_reason"] = "missing_exit_price"
            base["outcome_status"] = "missing_market_data"
            return base
        trade_status = self._text(entry.get("trade_status"))
        if trade_status in {"0", "0.0", "suspended"}:
            base["entry_suspended"] = True
            base["execution_reason"] = "suspended"
            base["outcome_status"] = "not_executable"
            return base
        if trade_status in {None, "", "unknown"}:
            base["entry_suspended"] = None
            base["execution_status"] = "unknown"
            base["execution_reason"] = "unknown_suspension_status"
            base["outcome_status"] = "unknown_tradability"
            return base
        base["entry_suspended"] = False
        volume = self._number(entry.get("volume"))
        if volume is not None and volume <= 0:
            base["entry_zero_volume"] = True
            base["execution_reason"] = "zero_volume"
            base["outcome_status"] = "not_executable"
            return base

        gross = exit_price / entry_price - 1.0
        base["gross_return"] = gross
        base["net_return"] = gross - self.config.cost.total_rate
        base["permissive_executable"] = True

        entry_rule = self._market_rule_result(
            symbol,
            pd.Timestamp(next_trade),
            entry,
        )
        exit_rule = self._market_rule_result(
            symbol,
            exit_date,
            exit_row,
        )
        base.update({
            "entry_limit_status": self._text(entry.get("limit_status")),
            "tradability_status": entry_rule["tradability_status"],
            "tradability_tier": entry_rule["tradability_tier"],
            "tradability_reason": entry_rule["tradability_reason"],
            "entry_rule_version": entry_rule["rule_version"],
            "exit_rule_version": exit_rule["rule_version"],
            "rule_effective_date": entry_rule["rule_effective_date"],
            "price_limit_ratio": entry_rule["price_limit_ratio"],
            "calculated_limit_up": entry_rule["calculated_limit_up"],
            "calculated_limit_down": entry_rule["calculated_limit_down"],
            "is_limit_up_open": entry_rule["is_limit_up_open"],
            "is_limit_down_open": entry_rule["is_limit_down_open"],
            "is_one_price_limit_up": entry_rule["is_one_price_limit_up"],
            "is_one_price_limit_down": entry_rule["is_one_price_limit_down"],
            "entry_open_executable": entry_rule["entry_open_executable"],
            "exit_close_executable": exit_rule["exit_close_executable"],
            "required_field_missing": "|".join(sorted(set(
                entry_rule["required_field_missing"]
                + exit_rule["required_field_missing"]
            ))),
            "board_or_market_segment": entry_rule[
                "board_or_market_segment"
            ],
            "security_status": entry_rule["security_status"],
        })
        entry_allowed = entry_rule["entry_open_executable"]
        exit_allowed = exit_rule["exit_close_executable"]
        if entry_allowed is False or exit_allowed is False:
            blocked = entry_rule if entry_allowed is False else exit_rule
            base["tradability_status"] = "not_executable"
            base["tradability_tier"] = blocked["tradability_tier"]
            base["tradability_reason"] = blocked["tradability_reason"]
            base["execution_reason"] = blocked["tradability_reason"]
            base["outcome_status"] = "not_executable"
            return base
        if entry_allowed is None or exit_allowed is None:
            base["execution_status"] = "unknown"
            detailed_reason = (
                entry_rule["tradability_reason"]
                if entry_allowed is None else exit_rule["tradability_reason"]
            )
            base["execution_reason"] = (
                "unknown_limit_status"
                if base["entry_limit_status"] in {None, "", "unknown"}
                else detailed_reason
            )
            base["outcome_status"] = "unknown_tradability"
            return base

        tiers = {
            entry_rule["tradability_tier"],
            exit_rule["tradability_tier"],
        }
        if tiers == {"explicit"}:
            base["strict_executable"] = True
            base["strict_explicit_executable"] = True
            base["executable"] = True
            base["execution_status"] = "executed"
            base["execution_reason"] = "explicit_provider_status"
            base["outcome_status"] = "completed"
        elif tiers.issubset({"explicit", "validated_rule"}):
            base["validated_rule_executable"] = True
            base["executable"] = True
            base["tradability_tier"] = "validated_rule"
            base["tradability_status"] = "validated_rule_executable"
            base["execution_status"] = "executed"
            base["execution_reason"] = "validated_point_in_time_rule"
            base["outcome_status"] = "completed"
        else:
            base["execution_status"] = "unknown"
            base["execution_reason"] = "unknown_tradability"
            base["outcome_status"] = "unknown_tradability"
        return base

    def _market_rule_result(
        self,
        symbol: str,
        trade_date: pd.Timestamp,
        row: pd.Series,
    ) -> dict[str, Any]:
        board = self._text(row.get("board_or_market_segment"))
        if board is None:
            board = self.tradability_rules.infer_board_or_market_segment(
                symbol
            )
        return self.tradability_rules.evaluate(
            symbol=symbol,
            trade_date=trade_date,
            board_or_market_segment=board,
            is_st=row.get("is_st"),
            pre_close=row.get("pre_close"),
            open=row.get("open"),
            high=row.get("high"),
            low=row.get("low"),
            close=row.get("close"),
            trade_status=row.get("trade_status"),
            listing_date=row.get("listing_date"),
            known_listed_on_or_before_date=row.get(
                "known_listed_on_or_before_date"
            ),
            explicit_limit_status=self._text(row.get("limit_status")),
        ).as_dict()

    def evaluate_portfolio_policies(
        self, outcomes: pd.DataFrame
    ) -> pd.DataFrame:
        outcomes = self._with_tradability_flags(outcomes)
        rows: list[dict[str, Any]] = []
        previous: dict[tuple[str, str, int, int], set[str]] = {}
        cost_config = self.config.cost.portfolio_config()
        grouped = outcomes.groupby(["prediction_date", "horizon"], sort=True)
        for (prediction_date, horizon), raw_group in grouped:
            group = raw_group.sort_values(["rank", "symbol"], kind="stable")
            mature = bool(group["outcome_status"].ne("pending").any())
            outside = group.loc[group["rank"].gt(50)]
            for mode, flag in (
                ("strict", "strict_executable"),
                ("strict_explicit", "strict_explicit_executable"),
                ("validated_rule", "validated_rule_executable"),
                ("permissive", "permissive_executable"),
            ):
                outside_executed = outside.loc[outside[flag].fillna(False)]
                outside_conditional = self._mean(outside_executed["gross_return"])
                outside_fixed = (
                    None
                    if outside.empty or not mature
                    else float(
                        pd.to_numeric(
                            outside_executed["gross_return"], errors="coerce"
                        ).fillna(0.0).sum()
                        / len(outside)
                    )
                )
                for top_k in TOP_K:
                    initial = group.loc[group["rank"].le(top_k)]
                    initial_executed = initial.loc[initial[flag].fillna(False)]
                    unknown_count = int(
                        initial["outcome_status"].eq("unknown_tradability").sum()
                    )
                    for policy in (
                        "conditional_executed_only",
                        "no_replacement_cash",
                        "next_ranked_replacement",
                    ):
                        if policy == "next_ranked_replacement":
                            executed = group.loc[group[flag].fillna(False)].head(top_k)
                            gross = (
                                None
                                if not mature
                                else float(
                                    pd.to_numeric(
                                        executed["gross_return"], errors="coerce"
                                    ).fillna(0.0).sum()
                                    / top_k
                                )
                            )
                            replacement_count = int(
                                executed["rank"].gt(top_k).sum()
                            )
                            outside_return = outside_fixed
                        elif policy == "no_replacement_cash":
                            executed = initial_executed
                            gross = (
                                None
                                if not mature
                                else float(
                                    pd.to_numeric(
                                        executed["gross_return"], errors="coerce"
                                    ).fillna(0.0).sum()
                                    / top_k
                                )
                            )
                            replacement_count = 0
                            outside_return = outside_fixed
                        else:
                            executed = initial_executed
                            gross = (
                                None
                                if not mature
                                else self._mean(executed["gross_return"])
                            )
                            replacement_count = 0
                            outside_return = outside_conditional
                        symbols = set(executed["symbol"].astype(str))
                        key = (mode, policy, int(horizon), top_k)
                        if mature:
                            costs = portfolio_rebalance_cost(
                                previous.get(key),
                                symbols,
                                top_k,
                                cost_config,
                            )
                            previous[key] = symbols
                        else:
                            costs = {
                                "buy_turnover": None,
                                "sell_turnover": None,
                                "total_turnover": None,
                                "buy_cost": None,
                                "sell_cost": None,
                                "slippage_cost": None,
                                "total_transaction_cost": None,
                            }
                        net = (
                            None
                            if gross is None
                            else float(gross - (costs["total_transaction_cost"] or 0.0))
                        )
                        rows.append({
                            "prediction_date": str(prediction_date),
                            "horizon": int(horizon),
                            "tradability_mode": mode,
                            "portfolio_policy": policy,
                            "top_k": top_k,
                            "is_primary_policy": policy == "no_replacement_cash",
                            "planned_position_count": top_k,
                            "executed_position_count": int(len(executed)),
                            "unknown_position_count": unknown_count,
                            "replacement_count": replacement_count,
                            "cash_position_count": int(top_k - len(executed)),
                            "invested_weight": float(len(executed) / top_k),
                            "cash_weight": float(1.0 - len(executed) / top_k),
                            "gross_return": gross,
                            "net_return": net,
                            "outside_top50_return": outside_return,
                            "gross_excess_vs_outside": self._difference(
                                gross, outside_return
                            ),
                            "net_excess_vs_outside": self._difference(
                                net, outside_return
                            ),
                            "final_holdings": "|".join(
                                executed["symbol"].astype(str)
                            ),
                            **costs,
                        })
                if mode == "permissive":
                    rows.append({
                    "prediction_date": str(prediction_date),
                    "horizon": int(horizon),
                    "tradability_mode": "unknown",
                    "portfolio_policy": "diagnostic_only",
                    "top_k": 20,
                    "is_primary_policy": False,
                    "planned_position_count": 20,
                    "executed_position_count": 0,
                    "unknown_position_count": int(
                        group.loc[group["rank"].le(20), "outcome_status"]
                        .eq("unknown_tradability")
                        .sum()
                    ),
                    "replacement_count": 0,
                    "cash_position_count": 20,
                    "invested_weight": 0.0,
                    "cash_weight": 1.0,
                    })
        return pd.DataFrame(rows)

    def evaluate_by_date(self, outcomes: pd.DataFrame) -> pd.DataFrame:
        outcomes = self._with_tradability_flags(outcomes)
        policies = self.evaluate_portfolio_policies(outcomes)
        rows: list[dict[str, Any]] = []
        grouped = outcomes.groupby(["prediction_date", "horizon"], sort=True)
        for (prediction_date, horizon), group in grouped:
            row: dict[str, Any] = {
                "prediction_date": str(prediction_date),
                "horizon": int(horizon),
                "symbol_count": int(group["symbol"].nunique()),
                "completed_count": int(group["outcome_status"].eq("completed").sum()),
                "pending_count": int(group["outcome_status"].eq("pending").sum()),
                "market_missing_count": int(
                    group["outcome_status"].eq("missing_market_data").sum()
                ),
                "not_executable_count": int(
                    group["outcome_status"].eq("not_executable").sum()
                ),
                "unknown_count": int(
                    group["outcome_status"].eq("unknown_tradability").sum()
                ),
                "missing_outcome_count": int(group["gross_return"].isna().sum()),
                "portfolio_policy": "no_replacement_cash",
            }
            part = policies.loc[
                policies["prediction_date"].eq(str(prediction_date))
                & policies["horizon"].eq(int(horizon))
                & policies["tradability_mode"].isin((
                    "strict",
                    "strict_explicit",
                    "validated_rule",
                    "permissive",
                ))
            ]
            for record in part.to_dict(orient="records"):
                mode = record["tradability_mode"]
                policy = record["portfolio_policy"]
                top_k = int(record["top_k"])
                prefix = f"{mode}_{policy}_top{top_k}"
                for metric in (
                    "gross_return",
                    "net_return",
                    "gross_excess_vs_outside",
                    "net_excess_vs_outside",
                    "planned_position_count",
                    "executed_position_count",
                    "unknown_position_count",
                    "replacement_count",
                    "cash_position_count",
                    "invested_weight",
                    "cash_weight",
                    "buy_turnover",
                    "sell_turnover",
                    "total_turnover",
                    "buy_cost",
                    "sell_cost",
                    "slippage_cost",
                    "total_transaction_cost",
                ):
                    row[f"{prefix}_{metric}"] = record.get(metric)
                if policy == "no_replacement_cash":
                    legacy = f"{mode}_top{top_k}"
                    for metric in (
                        "gross_return",
                        "net_return",
                        "gross_excess_vs_outside",
                        "net_excess_vs_outside",
                    ):
                        row[f"{legacy}_{metric}"] = record.get(metric)
                    row[f"{legacy}_executable_count"] = record.get(
                        "executed_position_count"
                    )
                    row[f"{legacy}_turnover"] = record.get("total_turnover")
                    row[f"{legacy}_transaction_cost"] = record.get(
                        "total_transaction_cost"
                    )
                    row[f"{mode}_outside_top50_gross_return"] = record.get(
                        "outside_top50_return"
                    )
                    row[f"{mode}_outside_top50_net_return"] = record.get(
                        "outside_top50_return"
                    )
            for mode, flag in (
                ("strict", "strict_executable"),
                ("strict_explicit", "strict_explicit_executable"),
                ("validated_rule", "validated_rule_executable"),
                ("permissive", "permissive_executable"),
            ):
                mode_rows = group.loc[group[flag].fillna(False)]
                row[f"{mode}_executable_count"] = int(len(mode_rows))
                row[f"{mode}_execution_rate"] = float(len(mode_rows) / len(group))
                bottom = group.loc[group["rank"].gt(group["rank"].max() - 10)]
                bottom_exec = bottom.loc[bottom[flag].fillna(False)]
                bottom_fixed = float(
                    pd.to_numeric(
                        bottom_exec["gross_return"], errors="coerce"
                    ).fillna(0.0).sum()
                    / 10.0
                )
                row[f"{mode}_top_bottom_spread"] = self._difference(
                    row.get(f"{mode}_top10_net_return"),
                    bottom_fixed,
                )
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def evaluate_by_month(by_date: pd.DataFrame) -> pd.DataFrame:
        if by_date.empty:
            return pd.DataFrame()
        work = by_date.copy()
        work["month"] = pd.to_datetime(
            work["prediction_date"], errors="coerce"
        ).dt.to_period("M").astype(str)
        numeric = [
            column
            for column in work.select_dtypes(include=[np.number]).columns
            if column != "horizon"
        ]
        result = work.groupby(["month", "horizon"], sort=True)[list(numeric)].mean()
        result["date_count"] = work.groupby(
            ["month", "horizon"], sort=True
        )["prediction_date"].nunique()
        return result.reset_index()

    def evaluate_by_week(self, outcomes: pd.DataFrame) -> pd.DataFrame:
        outcomes = self._with_tradability_flags(outcomes)
        five = outcomes.loc[outcomes["horizon"].eq(5)].copy()
        if five.empty:
            return pd.DataFrame()
        five["_date"] = pd.to_datetime(five["prediction_date"], errors="coerce")
        five["_week"] = five["_date"].dt.to_period("W-SUN")
        rows: list[dict[str, Any]] = []
        previous: dict[str, set[str]] = {}
        equity = {
            "strict": 1.0,
            "strict_explicit": 1.0,
            "validated_rule": 1.0,
            "permissive": 1.0,
        }
        peak = dict(equity)
        cost_config = self.config.cost.portfolio_config()
        for _, week in five.groupby("_week", sort=True):
            selection_date = week["_date"].max()
            selected = week.loc[week["_date"].eq(selection_date)].sort_values(
                ["rank", "symbol"], kind="stable"
            )
            entry_dates = sorted(selected["entry_date"].dropna().astype(str).unique())
            exit_dates = sorted(selected["exit_date"].dropna().astype(str).unique())
            if len(entry_dates) > 1 or len(exit_dates) > 1:
                raise ValueError("weekly executable entry/exit dates are not aligned")
            row = {
                "selection_date": selection_date.date().isoformat(),
                "entry_date": entry_dates[0] if entry_dates else None,
                "exit_date": exit_dates[0] if exit_dates else None,
                "week_end_date": selection_date.date().isoformat(),
                "week_type": "full_week" if entry_dates and exit_dates else "incomplete",
                "portfolio_policy": "no_replacement_cash",
            }
            for mode, flag in (
                ("strict", "strict_executable"),
                ("strict_explicit", "strict_explicit_executable"),
                ("validated_rule", "validated_rule_executable"),
                ("permissive", "permissive_executable"),
            ):
                initial = selected.loc[selected["rank"].le(20)]
                top20 = initial.loc[initial[flag].fillna(False)]
                outside = selected.loc[selected["rank"].gt(50)]
                outside_exec = outside.loc[outside[flag].fillna(False)]
                mature = bool(selected["outcome_status"].ne("pending").any())
                gross = (
                    None
                    if not mature
                    else float(
                        pd.to_numeric(
                            top20["gross_return"], errors="coerce"
                        ).fillna(0.0).sum()
                        / 20.0
                    )
                )
                outside_return = (
                    None
                    if not mature or outside.empty
                    else float(
                        pd.to_numeric(
                            outside_exec["gross_return"], errors="coerce"
                        ).fillna(0.0).sum()
                        / len(outside)
                    )
                )
                symbols = set(top20["symbol"].astype(str))
                costs = (
                    portfolio_rebalance_cost(
                        previous.get(mode), symbols, 20, cost_config
                    )
                    if mature
                    else {
                        "buy_turnover": None,
                        "sell_turnover": None,
                        "total_turnover": None,
                        "buy_cost": None,
                        "sell_cost": None,
                        "slippage_cost": None,
                        "total_transaction_cost": None,
                    }
                )
                if mature:
                    previous[mode] = symbols
                net = (
                    None
                    if gross is None
                    else float(gross - (costs["total_transaction_cost"] or 0.0))
                )
                gross_excess = self._difference(gross, outside_return)
                net_excess = self._difference(net, outside_return)
                row[f"{mode}_top20_gross_return"] = gross
                row[f"{mode}_top20_net_return"] = net
                row[f"{mode}_outside_return"] = outside_return
                row[f"{mode}_gross_excess_vs_outside"] = gross_excess
                row[f"{mode}_net_excess_vs_outside"] = net_excess
                row[f"{mode}_positive_excess"] = (
                    None if net_excess is None else bool(net_excess > 0)
                )
                row[f"{mode}_top20_execution_count"] = int(len(top20))
                row[f"{mode}_cash_weight"] = float(1.0 - len(top20) / 20.0)
                for name, value in costs.items():
                    row[f"{mode}_{name}"] = value
                if net is not None:
                    equity[mode] *= 1.0 + net
                    peak[mode] = max(peak[mode], equity[mode])
                row[f"{mode}_equity"] = (
                    equity[mode] if net is not None else None
                )
                row[f"{mode}_drawdown"] = (
                    equity[mode] / peak[mode] - 1.0
                    if net is not None else None
                )
                if mode == "permissive":
                    row.update({
                        "top20_gross_return": gross,
                        "top20_net_return": net,
                        "outside_return": outside_return,
                        "gross_excess_vs_outside": gross_excess,
                        "net_excess_vs_outside": net_excess,
                        "turnover": costs["total_turnover"],
                        "transaction_cost": costs["total_transaction_cost"],
                        "positive_excess": (
                            None if net_excess is None else bool(net_excess > 0)
                        ),
                        "completed_position_count": int(len(top20)),
                        "cash_weight": float(1.0 - len(top20) / 20.0),
                    })
                    row["equity"] = (
                        equity[mode] if net is not None else None
                    )
                    row["drawdown"] = (
                        equity[mode] / peak[mode] - 1.0
                        if net is not None else None
                    )
            rows.append(row)
        return pd.DataFrame(rows)

    def evaluate_by_period(self, by_date: pd.DataFrame) -> pd.DataFrame:
        if by_date.empty:
            return pd.DataFrame()
        dates = pd.DatetimeIndex(
            pd.to_datetime(by_date["prediction_date"], errors="coerce")
            .dropna()
            .drop_duplicates()
            .sort_values()
        )
        scopes = {
            "full_history": dates,
            "pre_design_history": dates[dates <= pd.Timestamp("2026-06-30")],
            "2025_Q4": dates[(dates >= "2025-10-01") & (dates <= "2025-12-31")],
            "2026_Q1": dates[(dates >= "2026-01-01") & (dates <= "2026-03-31")],
            "2026_Q2": dates[(dates >= "2026-04-01") & (dates <= "2026-06-30")],
            "diagnostic_july": dates[
                (dates >= DIAGNOSTIC_START) & (dates <= DIAGNOSTIC_END)
            ],
            "2026_Q3_to_date": dates[
                (dates >= DIAGNOSTIC_START) & (dates <= DIAGNOSTIC_END)
            ],
            "last_20_trading_days": dates[-20:],
            "last_40_trading_days": dates[-40:],
            "last_60_trading_days": dates[-60:],
        }
        mature_5d = by_date.loc[
            by_date["horizon"].eq(5)
            & pd.to_numeric(
                by_date["permissive_top20_net_return"], errors="coerce"
            ).notna()
        ]
        non_overlap = pd.DatetimeIndex(
            pd.to_datetime(mature_5d["prediction_date"]).drop_duplicates().sort_values()
        )[::5]
        scopes["non_overlapping_5d_cohorts"] = non_overlap
        rows: list[dict[str, Any]] = []
        parsed = pd.to_datetime(by_date["prediction_date"], errors="coerce")
        for name, selected_dates in scopes.items():
            part = by_date.loc[parsed.isin(selected_dates)]
            for horizon in HORIZONS:
                horizon_rows = part.loc[part["horizon"].eq(horizon)]
                row = {
                    "period": name,
                    "horizon": horizon,
                    "date_count": int(horizon_rows["prediction_date"].nunique()),
                    "selected_dates": "|".join(
                        sorted(horizon_rows["prediction_date"].astype(str).unique())
                    ),
                    "overlapping_forward_return_drawdown_invalid": not (
                        name == "non_overlapping_5d_cohorts" and horizon == 5
                    ),
                }
                for mode in (
                    "strict",
                    "strict_explicit",
                    "validated_rule",
                    "permissive",
                ):
                    for top_k in TOP_K:
                        prefix = f"{mode}_top{top_k}"
                        for metric in (
                            "gross_return",
                            "net_return",
                            "gross_excess_vs_outside",
                            "net_excess_vs_outside",
                            "turnover",
                            "transaction_cost",
                        ):
                            column = f"{prefix}_{metric}"
                            row[column] = self._mean(
                                horizon_rows.get(column, pd.Series(dtype=float))
                            )
                    row[f"{mode}_positive_net_excess_rate"] = self._positive_rate(
                        horizon_rows.get(
                            f"{mode}_top20_net_excess_vs_outside",
                            pd.Series(dtype=float),
                        )
                    )
                    row[f"{mode}_top_bottom_spread"] = self._mean(
                        horizon_rows.get(
                            f"{mode}_top_bottom_spread", pd.Series(dtype=float)
                        )
                    )
                    row[f"{mode}_top20_max_drawdown"] = (
                        self._max_drawdown(
                            horizon_rows.get(
                                f"{mode}_top20_net_return",
                                pd.Series(dtype=float),
                            )
                        )
                        if name == "non_overlapping_5d_cohorts" and horizon == 5
                        else None
                    )
                rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def failure_reasons(outcomes: pd.DataFrame) -> pd.DataFrame:
        if outcomes.empty:
            return pd.DataFrame(columns=["execution_status", "execution_reason", "count", "rate"])
        result = (
            outcomes.groupby(
                ["execution_status", "execution_reason"], dropna=False
            )
            .size()
            .rename("count")
            .reset_index()
        )
        result["rate"] = result["count"] / len(outcomes)
        return result.sort_values("count", ascending=False, kind="stable")

    @staticmethod
    def _with_tradability_flags(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        if "strict_explicit_executable" not in result:
            result["strict_explicit_executable"] = result.get(
                "strict_executable",
                pd.Series(False, index=result.index),
            )
        if "validated_rule_executable" not in result:
            result["validated_rule_executable"] = False
        if "permissive_executable" not in result:
            result["permissive_executable"] = False
        if "strict_executable" not in result:
            result["strict_executable"] = False
        return result

    @staticmethod
    def _update_audit_from_outcomes(
        audit: dict[str, Any], outcomes: pd.DataFrame
    ) -> None:
        mature_counts: dict[str, int] = {}
        pending_counts: dict[str, int] = {}
        evaluable_counts: dict[str, int] = {}
        missing_counts: dict[str, int] = {}
        latest_mature: dict[str, str | None] = {}
        evaluable_dates: list[str] = []
        for horizon in HORIZONS:
            part = outcomes.loc[outcomes["horizon"].eq(horizon)]
            grouped = part.groupby("prediction_date", sort=True)
            mature_dates = [
                str(prediction_date)
                for prediction_date, group in grouped
                if not bool(group["outcome_status"].eq("pending").all())
            ]
            pending_dates = [
                str(prediction_date)
                for prediction_date, group in grouped
                if bool(group["outcome_status"].eq("pending").all())
            ]
            evaluable = part["gross_return"].notna()
            evaluable_dates.extend(
                part.loc[evaluable, "prediction_date"].astype(str).tolist()
            )
            mature_counts[str(horizon)] = len(mature_dates)
            pending_counts[str(horizon)] = len(pending_dates)
            evaluable_counts[str(horizon)] = int(evaluable.sum())
            missing_counts[str(horizon)] = int(
                part["outcome_status"].eq("missing_market_data").sum()
            )
            latest_mature[str(horizon)] = (
                max(mature_dates) if mature_dates else None
            )
        any_allowed = any(value > 0 for value in evaluable_counts.values())
        complete = bool(
            any_allowed
            and not any(pending_counts.values())
            and not any(missing_counts.values())
        )
        audit.update({
            "mature_prediction_date_count_by_horizon": mature_counts,
            "pending_prediction_date_count_by_horizon": pending_counts,
            "evaluable_oof_row_count_by_horizon": evaluable_counts,
            "market_missing_row_count_by_horizon": missing_counts,
            "earliest_evaluable_prediction_date": (
                min(evaluable_dates) if evaluable_dates else None
            ),
            "latest_evaluable_prediction_date": (
                max(evaluable_dates) if evaluable_dates else None
            ),
            "latest_mature_prediction_date_by_horizon": latest_mature,
            "any_historical_replay_allowed": any_allowed,
            "complete_full_window_available": complete,
            "partial_historical_replay_available": bool(
                any_allowed and not complete
            ),
            "full_history_replay_allowed": complete,
            "can_run_open_execution": any_allowed,
        })

    def _audit_market_rule_rows(
        self,
        market: pd.DataFrame,
    ) -> pd.DataFrame:
        if market.empty:
            return pd.DataFrame()
        rows: list[dict[str, Any]] = []
        normalized = LocalMarketDataRepository.normalize_market_frame(market)
        for record in normalized.to_dict(orient="records"):
            row = pd.Series(record)
            result = self._market_rule_result(
                str(record["symbol"]).upper(),
                pd.Timestamp(record["trade_date"]),
                row,
            )
            rows.append({
                "symbol": str(record["symbol"]).upper(),
                "entry_date": pd.Timestamp(
                    record["trade_date"]
                ).date().isoformat(),
                "prediction_date": pd.Timestamp(
                    record["trade_date"]
                ).date().isoformat(),
                "horizon": 1,
                "entry_rule_version": result["rule_version"],
                "board_or_market_segment": result[
                    "board_or_market_segment"
                ],
                "security_status": result["security_status"],
                "tradability_reason": result["tradability_reason"],
            })
        return pd.DataFrame(rows)

    @staticmethod
    def _tradability_rule_version_audit(
        outcomes: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        columns = [
            "rule_version",
            "effective_date_range",
            "row_count",
            "symbol_count",
            "board_distribution",
            "st_distribution",
            "unknown_rule_count",
            "no_limit_exception_count",
            "rule_transition_date_count",
        ]
        if outcomes.empty:
            return pd.DataFrame(columns=columns), {
                "audit_version": "tradability_rule_version_audit_v1",
                "row_count": 0,
                "rule_versions": [],
                "pre_2026_07_06_row_count": 0,
                "from_2026_07_06_row_count": 0,
                "unknown_rule_count": 0,
                "rule_transition_date_count": 0,
                "point_in_time_version_transition_verified": False,
            }
        work = outcomes.copy()
        work["_rule_date"] = pd.to_datetime(
            work.get("entry_date", work.get("prediction_date")),
            errors="coerce",
        )
        work = (
            work.sort_values(
                ["symbol", "_rule_date", "horizon"],
                kind="stable",
            )
            .drop_duplicates(["symbol", "_rule_date"], keep="first")
            .reset_index(drop=True)
        )
        work["_rule_version"] = work.get(
            "entry_rule_version",
            pd.Series(index=work.index, dtype=object),
        ).fillna("unknown")
        rows: list[dict[str, Any]] = []
        for version, group in work.groupby("_rule_version", sort=True):
            dates = group["_rule_date"].dropna()
            board_counts = group.get(
                "board_or_market_segment",
                pd.Series(index=group.index, dtype=object),
            ).fillna("unknown").value_counts().sort_index().to_dict()
            st_counts = group.get(
                "security_status",
                pd.Series(index=group.index, dtype=object),
            ).fillna("unknown").value_counts().sort_index().to_dict()
            reasons = group.get(
                "tradability_reason",
                pd.Series("", index=group.index),
            ).astype(str)
            rows.append({
                "rule_version": version,
                "effective_date_range": (
                    None
                    if dates.empty
                    else (
                        f"{dates.min().date().isoformat()}/"
                        f"{dates.max().date().isoformat()}"
                    )
                ),
                "row_count": int(len(group)),
                "symbol_count": int(group["symbol"].nunique()),
                "board_distribution": json.dumps(
                    board_counts, sort_keys=True
                ),
                "st_distribution": json.dumps(st_counts, sort_keys=True),
                "unknown_rule_count": int(version == "unknown") * len(group),
                "no_limit_exception_count": int(
                    reasons.str.contains("listing_no_limit").sum()
                ),
                "rule_transition_date_count": int(
                    dates.dt.date.astype(str).eq("2026-07-06").sum()
                ),
            })
        frame = pd.DataFrame(rows, columns=columns)
        versions = set(frame["rule_version"].astype(str))
        transition_count = int(
            work["_rule_date"].dt.date.astype(str).eq("2026-07-06").sum()
        )
        summary = {
            "audit_version": "tradability_rule_version_audit_v1",
            "row_count": int(len(work)),
            "symbol_count": int(work["symbol"].nunique()),
            "rule_versions": sorted(versions),
            "pre_2026_07_06_row_count": int(
                work["_rule_version"].eq("pre_2026_07_06").sum()
            ),
            "from_2026_07_06_row_count": int(
                work["_rule_version"].eq("from_2026_07_06").sum()
            ),
            "unknown_rule_count": int(
                work["_rule_version"].eq("unknown").sum()
            ),
            "rule_transition_date_count": transition_count,
            "point_in_time_version_transition_verified": bool(
                {"pre_2026_07_06", "from_2026_07_06"}.issubset(versions)
            ),
            "future_rule_used_for_pre_transition_date_count": int(
                (
                    work["_rule_date"].lt(pd.Timestamp("2026-07-06"))
                    & work["_rule_version"].eq("from_2026_07_06")
                ).sum()
            ),
            "legacy_rule_used_for_post_transition_date_count": int(
                (
                    work["_rule_date"].ge(pd.Timestamp("2026-07-06"))
                    & work["_rule_version"].eq("pre_2026_07_06")
                ).sum()
            ),
        }
        return frame, summary

    def _metadata(
        self,
        dataset_path: str | Path,
        oof_path: Path,
        hashes: dict[str, str],
        audit: dict[str, Any],
        repository: LocalMarketDataRepository,
    ) -> dict[str, Any]:
        return {
            "evaluation_version": EXECUTABLE_EVALUATION_VERSION,
            "mode": self.config.mode,
            "dataset_path": str(dataset_path),
            "baseline_oof_path": str(oof_path),
            "baseline_hashes_before": hashes,
            "selected_market_source": "combined_local_market_coverage",
            "market_source_selection_contract": {
                "version": "local_market_coverage_v1",
                "source_roots": [
                    str(path) for path in repository.discover()
                ],
                "selection_policy": (
                    "identity_contract_then_field_coverage_then_date_coverage_"
                    "then_manifest_then_priority"
                ),
                "same_date_resolution": (
                    "deterministic_source_priority"
                ),
            },
            "provider": repository.provider,
            "frequency": repository.frequency,
            "adjustment": repository.adjustment,
            "reader_contract_version": (
                MARKET_CACHE_READER_CONTRACT_VERSION
            ),
            "prediction_timing": "after_close",
            "entry_price": self.config.entry_price,
            "entry_semantics": "T+1 trading-day open",
            "entry_day_position": 1,
            "exit_semantics": {
                "1D": "T+1 close",
                "3D": "T+3 close",
                "5D": "T+5 close",
                "10D": "T+10 close",
            },
            "cost_config": {
                **asdict(self.config.cost),
                **self.config.cost.portfolio_config().as_dict(),
            },
            "cost_total_rate": self.config.cost.total_rate,
            "limit_detection_mode": audit["fallbacks"]["limit_detection_mode"],
            "tradability_rule_version": (
                self.tradability_rules.schema_version
            ),
            "primary_portfolio_policy": "no_replacement_cash",
            "conditional_executed_only_is_diagnostic": True,
            "strict_tradability_is_authoritative": bool(
                audit.get("strict_tradability_supported")
            ),
            "validated_rule_supported": bool(
                audit.get("validated_rule_supported")
            ),
            "authoritative_research_execution_tier": (
                "strict_explicit"
                if audit.get("strict_tradability_supported")
                else "validated_rule"
                if audit.get("validated_rule_supported")
                else "none"
            ),
            "permissive_execution_is_separate": True,
            "permissive_execution_is_research_approximation": True,
            "unknown_tradability_is_not_executed": True,
            "overlapping_forward_return_drawdown_invalid": True,
            "close_to_close_is_research_only": True,
            "diagnostic_period": {
                "start": DIAGNOSTIC_START,
                "end": DIAGNOSTIC_END,
            },
            "design_cutoff": DESIGN_CUTOFF,
            "network_access_used": False,
        }

    def _summary(
        self,
        original_oof: pd.DataFrame,
        outcomes: pd.DataFrame,
        periods: pd.DataFrame,
        weekly: pd.DataFrame,
        audit: dict[str, Any],
    ) -> dict[str, Any]:
        close_metrics = self._close_to_close_metrics(original_oof)
        period_records = periods.to_dict(orient="records")
        decision = self._research_decision_gate(
            audit,
            periods,
            close_metrics,
            weekly,
            outcomes,
        )
        validated_periods = [
            record
            for record in period_records
            if int(record.get("horizon", 0)) == 5
        ]
        return {
            "evaluation_version": EXECUTABLE_EVALUATION_VERSION,
            "close_to_close_research_metrics": close_metrics,
            "next_open_executable_metrics": {
                "periods": period_records,
                "weekly": weekly.to_dict(orient="records"),
                "strict_executable_only": True,
                "permissive_executable": True,
                "primary_portfolio_policy": "no_replacement_cash",
                "conditional_executed_only": "diagnostic_only",
                "evaluation_status": (
                    "completed"
                    if audit["complete_full_window_available"]
                    else "completed_partial"
                ),
                "outcome_row_count": int(len(outcomes)),
                "duplicate_key_count": int(
                    outcomes.duplicated(list(KEY_COLUMNS)).sum()
                ),
            },
            "strict_tradability_status": decision[
                "strict_tradability_status"
            ],
            "strict_executed_row_count": decision[
                "strict_executed_row_count"
            ],
            "strict_executed_date_count": decision[
                "strict_executed_date_count"
            ],
            "strict_execution_rate": decision["strict_execution_rate"],
            "validated_rule_supported": decision[
                "validated_rule_supported"
            ],
            "validated_rule_executed_row_count": decision[
                "validated_rule_executed_row_count"
            ],
            "validated_rule_executed_date_count": decision[
                "validated_rule_executed_date_count"
            ],
            "validated_rule_execution_rate": decision[
                "validated_rule_execution_rate"
            ],
            "validated_rule_top20_metrics": {
                str(record["period"]): {
                    "net_return": record.get(
                        "validated_rule_top20_net_return"
                    ),
                    "net_excess_vs_outside": record.get(
                        "validated_rule_top20_net_excess_vs_outside"
                    ),
                }
                for record in validated_periods
            },
            "validated_rule_weekly_metrics": self._weekly_gate_metrics(
                weekly,
                mode="validated_rule",
            ),
            "permissive_scenario_status": decision[
                "permissive_scenario_status"
            ],
            "executable_signal_status": decision[
                "executable_signal_status"
            ],
            "next_model_direction": decision["next_model_direction"],
            "research_decision_gate": decision,
            "maturity": {
                key: audit[key]
                for key in (
                    "mature_prediction_date_count_by_horizon",
                    "pending_prediction_date_count_by_horizon",
                    "evaluable_oof_row_count_by_horizon",
                    "market_missing_row_count_by_horizon",
                    "earliest_evaluable_prediction_date",
                    "latest_evaluable_prediction_date",
                    "latest_mature_prediction_date_by_horizon",
                )
            },
            "research_only": True,
            "warnings": audit["warnings"],
        }

    @staticmethod
    def _blocked_summary(audit: dict[str, Any]) -> dict[str, Any]:
        return {
            "evaluation_version": EXECUTABLE_EVALUATION_VERSION,
            "close_to_close_research_metrics": {},
            "next_open_executable_metrics": {
                "status": "blocked",
                "reasons": audit["blocked_metrics"],
            },
            "strict_tradability_status": "blocked",
            "strict_executed_row_count": 0,
            "strict_executed_date_count": 0,
            "strict_execution_rate": 0.0,
            "validated_rule_supported": bool(
                audit.get("validated_rule_supported")
            ),
            "validated_rule_executed_row_count": 0,
            "validated_rule_executed_date_count": 0,
            "validated_rule_execution_rate": 0.0,
            "validated_rule_top20_metrics": {},
            "validated_rule_weekly_metrics": {},
            "permissive_scenario_status": "inconclusive",
            "executable_signal_status": "blocked_by_market_data",
            "next_model_direction": "blocked_by_market_data",
            "research_only": True,
            "warnings": audit["warnings"],
        }

    @staticmethod
    def _audit_ready_summary(audit: dict[str, Any]) -> dict[str, Any]:
        strict_supported = bool(audit.get("strict_tradability_supported"))
        validated_supported = bool(audit.get("validated_rule_supported"))
        executable_status = (
            "completed_partial_inconclusive"
            if strict_supported or validated_supported
            else "blocked_by_tradability_data"
        )
        direction = (
            "wait_for_validated_execution_evidence"
            if strict_supported or validated_supported
            else "wait_for_tradability_resolution"
        )
        return {
            "evaluation_version": EXECUTABLE_EVALUATION_VERSION,
            "close_to_close_research_metrics": {},
            "next_open_executable_metrics": {
                "status": (
                    "ready"
                    if audit["complete_full_window_available"]
                    else "ready_partial"
                ),
                "primary_portfolio_policy": "no_replacement_cash",
                "maturity": {
                    "mature_prediction_date_count_by_horizon": audit[
                        "mature_prediction_date_count_by_horizon"
                    ],
                    "pending_prediction_date_count_by_horizon": audit[
                        "pending_prediction_date_count_by_horizon"
                    ],
                },
            },
            "strict_tradability_status": (
                "partially_available" if strict_supported else "blocked"
            ),
            "strict_executed_row_count": 0,
            "strict_executed_date_count": 0,
            "strict_execution_rate": 0.0,
            "validated_rule_supported": validated_supported,
            "validated_rule_executed_row_count": 0,
            "validated_rule_executed_date_count": 0,
            "validated_rule_execution_rate": 0.0,
            "validated_rule_top20_metrics": {},
            "validated_rule_weekly_metrics": {},
            "permissive_scenario_status": "inconclusive",
            "executable_signal_status": executable_status,
            "next_model_direction": direction,
            "research_decision_gate": {
                "strict_tradability_status": (
                    "partially_available" if strict_supported else "blocked"
                ),
                "strict_tradability_supported": strict_supported,
                "strict_executed_row_count": 0,
                "strict_executed_date_count": 0,
                "strict_execution_rate": 0.0,
                "validated_rule_supported": validated_supported,
                "validated_rule_executed_row_count": 0,
                "validated_rule_executed_date_count": 0,
                "validated_rule_execution_rate": 0.0,
                "permissive_scenario_status": "inconclusive",
                "weekly_metrics": {
                    "completed_full_week_count": 0,
                    "average_net_return": None,
                    "average_net_excess": None,
                    "positive_week_rate": None,
                    "max_drawdown": None,
                },
                "executable_signal_status": executable_status,
                "next_model_direction": direction,
                "failed_conditions": (
                    ["strict_execution_not_evaluated"]
                    if strict_supported
                    else ["validated_rule_execution_not_evaluated"]
                    if validated_supported
                    else ["strict_tradability_data_unavailable"]
                ),
                "permissive_is_sensitivity_analysis_only": True,
            },
            "research_only": True,
            "warnings": audit["warnings"],
        }

    @classmethod
    def _close_to_close_metrics(cls, oof: pd.DataFrame) -> dict[str, Any]:
        work = oof.copy()
        returns = pd.to_numeric(work.get("future_return_5d"), errors="coerce")
        top = returns.loc[pd.to_numeric(work["rank"], errors="coerce").le(20)]
        outside = returns.loc[pd.to_numeric(work["rank"], errors="coerce").gt(50)]
        return {
            "return_semantics": "prediction-date close to future close; not executable",
            "top20_5d_return": cls._mean(top),
            "outside_top50_5d_return": cls._mean(outside),
            "top20_5d_excess_vs_outside": cls._difference(
                cls._mean(top), cls._mean(outside)
            ),
        }

    @classmethod
    def _research_status(
        cls,
        audit: dict[str, Any],
        periods: pd.DataFrame,
        close_metrics: dict[str, Any],
        weekly: pd.DataFrame | None = None,
        outcomes: pd.DataFrame | None = None,
    ) -> tuple[str, str]:
        decision = cls._research_decision_gate(
            audit,
            periods,
            close_metrics,
            weekly if weekly is not None else pd.DataFrame(),
            outcomes if outcomes is not None else pd.DataFrame(),
        )
        return (
            str(decision["executable_signal_status"]),
            str(decision["next_model_direction"]),
        )

    @classmethod
    def _research_decision_gate(
        cls,
        audit: dict[str, Any],
        periods: pd.DataFrame,
        close_metrics: dict[str, Any],
        weekly: pd.DataFrame,
        outcomes: pd.DataFrame,
    ) -> dict[str, Any]:
        if not audit["any_historical_replay_allowed"]:
            return cls._decision_payload(
                strict_status="blocked",
                strict_supported=bool(
                    audit.get("strict_tradability_supported")
                ),
                strict_rows=0,
                strict_dates=0,
                strict_rate=0.0,
                permissive_status="inconclusive",
                weekly_metrics=cls._weekly_gate_metrics(weekly),
                signal_status="blocked_by_market_data",
                direction="blocked_by_market_data",
                failed=["historical_market_data_unavailable"],
                validated_supported=bool(
                    audit.get("validated_rule_supported")
                ),
            )
        evaluable = (
            outcomes.loc[
                pd.to_numeric(
                    outcomes.get("gross_return", pd.Series(dtype=float)),
                    errors="coerce",
                ).notna()
            ].copy()
            if not outcomes.empty
            else pd.DataFrame()
        )
        strict_mask = (
            evaluable.get(
                "strict_executable",
                pd.Series(False, index=evaluable.index),
            ).fillna(False).astype(bool)
            if not evaluable.empty
            else pd.Series(dtype=bool)
        )
        strict_rows = int(strict_mask.sum())
        strict_dates = int(
            evaluable.loc[strict_mask, "prediction_date"].nunique()
            if "prediction_date" in evaluable else 0
        )
        evaluable_rows = int(len(evaluable))
        evaluable_dates = int(
            evaluable["prediction_date"].nunique()
            if "prediction_date" in evaluable else 0
        )
        strict_rate = (
            0.0
            if evaluable_rows == 0
            else float(strict_rows / evaluable_rows)
        )
        validated_mask = (
            evaluable.get(
                "validated_rule_executable",
                pd.Series(False, index=evaluable.index),
            ).fillna(False).astype(bool)
            if not evaluable.empty
            else pd.Series(dtype=bool)
        )
        validated_rows = int(validated_mask.sum())
        validated_dates = int(
            evaluable.loc[validated_mask, "prediction_date"].nunique()
            if "prediction_date" in evaluable else 0
        )
        validated_rate = (
            0.0
            if evaluable_rows == 0
            else float(validated_rows / evaluable_rows)
        )
        strict_supported = bool(audit.get("strict_tradability_supported"))
        validated_supported = bool(audit.get("validated_rule_supported"))
        if not strict_supported or strict_dates == 0:
            strict_status = "blocked"
        elif strict_dates < evaluable_dates:
            strict_status = "partially_available"
        else:
            strict_status = "available"
        authoritative_mode = (
            "strict"
            if strict_status != "blocked"
            else "validated_rule"
            if validated_supported and validated_dates > 0
            else None
        )
        authoritative_tier = (
            "strict_explicit"
            if authoritative_mode == "strict"
            else authoritative_mode
        )
        authoritative_rows = (
            strict_rows
            if authoritative_mode == "strict"
            else validated_rows
        )
        authoritative_dates = (
            strict_dates
            if authoritative_mode == "strict"
            else validated_dates
        )
        decision_context = {
            "validated_supported": validated_supported,
            "validated_rows": validated_rows,
            "validated_dates": validated_dates,
            "validated_rate": validated_rate,
            "authoritative_tier": authoritative_tier,
        }
        lookup = {
            (row["period"], int(row["horizon"])): row
            for row in periods.to_dict(orient="records")
        }
        permissive_values = {
            name: cls._number(
                lookup.get((name, 5), {}).get(
                    "permissive_top20_net_excess_vs_outside"
                )
            )
            for name in (
                "full_history",
                "pre_design_history",
                "diagnostic_july",
                "last_40_trading_days",
            )
        }
        permissive_status = cls._scenario_status(permissive_values)
        weekly_metrics = cls._weekly_gate_metrics(
            weekly,
            mode=authoritative_mode or "strict",
        )
        if authoritative_mode is None:
            return cls._decision_payload(
                strict_status=strict_status,
                strict_supported=strict_supported,
                strict_rows=strict_rows,
                strict_dates=strict_dates,
                strict_rate=strict_rate,
                permissive_status=permissive_status,
                weekly_metrics=weekly_metrics,
                signal_status="blocked_by_tradability_data",
                direction="wait_for_tradability_resolution",
                failed=["authoritative_tradability_data_unavailable"],
                **decision_context,
            )
        if authoritative_dates < cls.MIN_STRICT_EXECUTED_DATES:
            return cls._decision_payload(
                strict_status=strict_status,
                strict_supported=strict_supported,
                strict_rows=strict_rows,
                strict_dates=strict_dates,
                strict_rate=strict_rate,
                permissive_status=permissive_status,
                weekly_metrics=weekly_metrics,
                signal_status="completed_partial_inconclusive",
                direction="wait_for_validated_execution_evidence",
                failed=["insufficient_authoritative_executed_dates"],
                **decision_context,
            )
        if (
            weekly_metrics["completed_full_week_count"]
            < cls.MIN_COMPLETED_FULL_WEEKS
        ):
            return cls._decision_payload(
                strict_status=strict_status,
                strict_supported=strict_supported,
                strict_rows=strict_rows,
                strict_dates=strict_dates,
                strict_rate=strict_rate,
                permissive_status=permissive_status,
                weekly_metrics=weekly_metrics,
                signal_status="completed_partial_inconclusive",
                direction="wait_for_validated_execution_evidence",
                failed=["insufficient_completed_full_weeks"],
                **decision_context,
            )
        metric_prefix = authoritative_mode
        strict_values = {
            name: cls._number(
                lookup.get((name, 5), {}).get(
                    f"{metric_prefix}_top20_net_excess_vs_outside"
                )
            )
            for name in (
                "full_history",
                "pre_design_history",
                "diagnostic_july",
                "last_40_trading_days",
            )
        }
        required = {
            "full_history_top20_net_excess": strict_values["full_history"],
            "pre_design_top20_net_excess": strict_values[
                "pre_design_history"
            ],
            "weekly_average_net_return": weekly_metrics[
                "average_net_return"
            ],
            "weekly_average_net_excess": weekly_metrics[
                "average_net_excess"
            ],
        }
        if any(value is None for value in required.values()):
            return cls._decision_payload(
                strict_status=strict_status,
                strict_supported=strict_supported,
                strict_rows=strict_rows,
                strict_dates=strict_dates,
                strict_rate=strict_rate,
                permissive_status=permissive_status,
                weekly_metrics=weekly_metrics,
                signal_status="completed_partial_inconclusive",
                direction="wait_for_validated_execution_evidence",
                failed=[
                    name for name, value in required.items() if value is None
                ],
                strict_metrics=strict_values,
                **decision_context,
            )
        non_positive = [
            name for name, value in required.items()
            if value is not None and value <= 0
        ]
        if non_positive:
            return cls._decision_payload(
                strict_status=strict_status,
                strict_supported=strict_supported,
                strict_rows=strict_rows,
                strict_dates=strict_dates,
                strict_rate=strict_rate,
                permissive_status=permissive_status,
                weekly_metrics=weekly_metrics,
                signal_status="negative",
                direction="execution_and_label_research",
                failed=non_positive,
                strict_metrics=strict_values,
                **decision_context,
            )
        recent_negative = [
            name
            for name in ("diagnostic_july", "last_40_trading_days")
            if strict_values[name] is not None and strict_values[name] < 0
        ]
        if recent_negative:
            return cls._decision_payload(
                strict_status=strict_status,
                strict_supported=strict_supported,
                strict_rows=strict_rows,
                strict_dates=strict_dates,
                strict_rate=strict_rate,
                permissive_status=permissive_status,
                weekly_metrics=weekly_metrics,
                signal_status="historically_positive_recently_negative",
                direction="execution_and_label_research",
                failed=[
                    f"recent_negative:{value}" for value in recent_negative
                ],
                strict_metrics=strict_values,
                **decision_context,
            )
        return cls._decision_payload(
            strict_status=strict_status,
            strict_supported=strict_supported,
            strict_rows=strict_rows,
            strict_dates=strict_dates,
            strict_rate=strict_rate,
            permissive_status=permissive_status,
            weekly_metrics=weekly_metrics,
            signal_status="historically_positive",
            direction="nonlinear_same_target_candidate",
            failed=[],
            strict_metrics=strict_values,
            **decision_context,
        )

    @classmethod
    def _weekly_gate_metrics(
        cls,
        weekly: pd.DataFrame,
        *,
        mode: str = "strict",
    ) -> dict[str, Any]:
        if weekly.empty:
            return {
                "completed_full_week_count": 0,
                "average_net_return": None,
                "average_net_excess": None,
                "positive_week_rate": None,
                "max_drawdown": None,
            }
        work = weekly.loc[
            weekly.get(
                "week_type", pd.Series("", index=weekly.index)
            ).eq("full_week")
        ].copy()
        net_return = pd.to_numeric(
            work.get(
                f"{mode}_top20_net_return",
                pd.Series(np.nan, index=work.index),
            ),
            errors="coerce",
        )
        net_excess = pd.to_numeric(
            work.get(
                f"{mode}_net_excess_vs_outside",
                pd.Series(np.nan, index=work.index),
            ),
            errors="coerce",
        )
        executed = pd.to_numeric(
            work.get(
                f"{mode}_top20_execution_count",
                pd.Series(np.nan, index=work.index),
            ),
            errors="coerce",
        )
        valid = net_return.notna() & net_excess.notna() & executed.gt(0)
        valid_return = net_return.loc[valid]
        valid_excess = net_excess.loc[valid]
        drawdown = pd.to_numeric(
            work.get(
                f"{mode}_drawdown",
                pd.Series(np.nan, index=work.index),
            ),
            errors="coerce",
        ).loc[valid]
        return {
            "completed_full_week_count": int(valid.sum()),
            "average_net_return": cls._mean(valid_return),
            "average_net_excess": cls._mean(valid_excess),
            "positive_week_rate": cls._positive_rate(valid_excess),
            "max_drawdown": (
                None if drawdown.dropna().empty else float(drawdown.min())
            ),
        }

    @staticmethod
    def _scenario_status(values: dict[str, float | None]) -> str:
        available = [value for value in values.values() if value is not None]
        if not available:
            return "inconclusive"
        if all(value > 0 for value in available):
            return "positive"
        if all(value < 0 for value in available):
            return "negative"
        return "mixed"

    @staticmethod
    def _decision_payload(
        *,
        strict_status: str,
        strict_supported: bool,
        strict_rows: int,
        strict_dates: int,
        strict_rate: float,
        permissive_status: str,
        weekly_metrics: dict[str, Any],
        signal_status: str,
        direction: str,
        failed: list[str],
        strict_metrics: dict[str, Any] | None = None,
        validated_supported: bool = False,
        validated_rows: int = 0,
        validated_dates: int = 0,
        validated_rate: float = 0.0,
        authoritative_tier: str | None = None,
    ) -> dict[str, Any]:
        return {
            "strict_tradability_status": strict_status,
            "strict_tradability_supported": strict_supported,
            "strict_executed_row_count": strict_rows,
            "strict_executed_date_count": strict_dates,
            "strict_execution_rate": strict_rate,
            "validated_rule_supported": validated_supported,
            "validated_rule_executed_row_count": validated_rows,
            "validated_rule_executed_date_count": validated_dates,
            "validated_rule_execution_rate": validated_rate,
            "authoritative_research_execution_tier": (
                authoritative_tier or "none"
            ),
            "minimum_strict_executed_dates": (
                ExecutableEvaluator.MIN_STRICT_EXECUTED_DATES
            ),
            "minimum_completed_full_weeks": (
                ExecutableEvaluator.MIN_COMPLETED_FULL_WEEKS
            ),
            "permissive_scenario_status": permissive_status,
            "permissive_is_sensitivity_analysis_only": True,
            "weekly_metrics": weekly_metrics,
            "strict_period_metrics": strict_metrics or {},
            "executable_signal_status": signal_status,
            "next_model_direction": direction,
            "failed_conditions": failed,
        }

    def _scope_oof(self, oof: pd.DataFrame) -> pd.DataFrame:
        work = oof.copy()
        dates = pd.to_datetime(work["prediction_date"], errors="coerce")
        if self.config.start_date:
            work = work.loc[dates.ge(pd.Timestamp(self.config.start_date))].copy()
            dates = pd.to_datetime(work["prediction_date"], errors="coerce")
        if self.config.end_date:
            work = work.loc[dates.le(pd.Timestamp(self.config.end_date))].copy()
        if self.config.mode == "smoke":
            unique = sorted(work["prediction_date"].astype(str).unique())
            work = work.loc[
                work["prediction_date"].astype(str).isin(
                    unique[: self.config.smoke_date_count]
                )
            ].copy()
        return work.reset_index(drop=True)

    @staticmethod
    def _validate_oof(oof: pd.DataFrame) -> None:
        required = {
            "prediction_date",
            "symbol",
            "prediction_timing",
            "model_score",
            "rank",
        }
        missing = sorted(required - set(oof.columns))
        if missing:
            raise ValueError(f"Baseline OOF missing columns: {missing}")
        if oof.duplicated(["prediction_date", "symbol", "prediction_timing"]).any():
            raise ValueError("Baseline OOF contains duplicate prediction keys")
        timing = set(oof["prediction_timing"].dropna().astype(str))
        if timing != {"after_close"}:
            raise ValueError(
                f"Executable Evaluation requires after_close OOF; found {sorted(timing)}"
            )

    @staticmethod
    def _verify_hashes(expected: dict[str, str]) -> None:
        actual = {
            path: file_sha256(path)
            for path in expected
        }
        if actual != expected:
            raise RuntimeError("Baseline files changed during executable evaluation")

    @staticmethod
    def _source_hash(path: Path) -> str:
        if path.is_file():
            return file_sha256(path)
        digest = hashlib.sha256()
        for file_path in sorted(path.glob("*.csv")):
            digest.update(file_path.name.encode("utf-8"))
            digest.update(str(file_path.stat().st_size).encode("ascii"))
            digest.update(str(file_path.stat().st_mtime_ns).encode("ascii"))
        return digest.hexdigest()

    @staticmethod
    def _combined_source_hash(coverage_index: pd.DataFrame) -> str:
        digest = hashlib.sha256()
        if coverage_index.empty:
            return digest.hexdigest()
        for record in coverage_index.sort_values(
            ["source_path", "symbol"], kind="stable"
        ).to_dict(orient="records"):
            digest.update(str(record.get("source_path")).encode("utf-8"))
            digest.update(str(record.get("mtime")).encode("ascii"))
            digest.update(str(record.get("row_count")).encode("ascii"))
        return digest.hexdigest()

    @staticmethod
    def _bucket(rank: int) -> str:
        if rank <= 10:
            return "top10"
        if rank <= 20:
            return "top20"
        if rank <= 50:
            return "top50"
        return "outside_top50"

    @staticmethod
    def _date_text(value: Any) -> str | None:
        if value is None or pd.isna(value):
            return None
        return pd.Timestamp(value).date().isoformat()

    @staticmethod
    def _text(value: Any) -> str | None:
        if value is None or pd.isna(value):
            return None
        text = str(value).strip().lower()
        return text or None

    @staticmethod
    def _number(value: Any) -> float | None:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if np.isfinite(result) else None

    @classmethod
    def _mean(cls, values: pd.Series) -> float | None:
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.mean())

    @staticmethod
    def _positive_rate(values: pd.Series) -> float | None:
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        return None if numeric.empty else float(numeric.gt(0).mean())

    @staticmethod
    def _difference(left: float | None, right: float | None) -> float | None:
        return None if left is None or right is None else float(left - right)

    @staticmethod
    def _max_drawdown(values: pd.Series) -> float | None:
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        if numeric.empty:
            return None
        equity = (1.0 + numeric).cumprod()
        drawdown = equity / equity.cummax() - 1.0
        return float(drawdown.min())
