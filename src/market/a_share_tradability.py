from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_RULES_PATH = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "market_rules"
    / "a_share_price_limit_rules.json"
)

TIER_PRIORITY = {
    "explicit": 1,
    "validated_rule": 2,
    "permissive": 3,
    "unknown": 4,
}


@dataclass(frozen=True)
class TradabilityResult:
    tradability_status: str
    tradability_tier: str
    tradability_reason: str
    rule_version: str | None
    rule_effective_date: str | None
    price_limit_ratio: float | None
    calculated_limit_up: float | None
    calculated_limit_down: float | None
    is_limit_up_open: bool | None
    is_limit_down_open: bool | None
    is_one_price_limit_up: bool | None
    is_one_price_limit_down: bool | None
    entry_open_executable: bool | None
    exit_close_executable: bool | None
    required_field_missing: tuple[str, ...]
    board_or_market_segment: str | None
    security_status: str | None

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["required_field_missing"] = list(
            self.required_field_missing
        )
        return payload


class AShareTradabilityRuleService:
    """Point-in-time A-share price-limit and execution rule evaluator."""

    BOARD_ALIASES = {
        "main": "main_board",
        "main_board": "main_board",
        "sh_main": "main_board",
        "sz_main": "main_board",
        "star": "star_market",
        "star_market": "star_market",
        "kcb": "star_market",
        "chinext": "chinext",
        "cyb": "chinext",
        "bse": "bse",
        "beijing": "bse",
    }
    TRADING_VALUES = {"1", "1.0", "trading", "normal", "true"}
    EXPLICIT_EXECUTABLE = {"ok", "normal", "buyable", "executable"}
    EXPLICIT_BUY_BLOCKED = {
        "limit_up_unbuyable",
        "limit_up_locked",
        "one_price_limit_up",
    }
    EXPLICIT_SELL_BLOCKED = {
        "limit_down_unsellable",
        "limit_down_locked",
        "one_price_limit_down",
    }

    def __init__(
        self,
        rules_path: str | Path | None = None,
    ) -> None:
        self.rules_path = Path(rules_path or DEFAULT_RULES_PATH)
        payload = json.loads(self.rules_path.read_text(encoding="utf-8"))
        self.schema_version = str(payload["schema_version"])
        self.price_tick = Decimal(str(payload.get("price_tick", "0.01")))
        self.listing_safety_days = int(
            payload.get("listing_no_limit_calendar_day_safety_buffer", 30)
        )
        self.rules = tuple(payload["rules"])
        self._validate_rules()

    def evaluate(
        self,
        *,
        symbol: str,
        trade_date: str | date | pd.Timestamp,
        board_or_market_segment: str | None = None,
        is_st: bool | str | int | None,
        pre_close: Any,
        open: Any,
        high: Any,
        low: Any,
        close: Any,
        trade_status: Any,
        listing_date: str | date | pd.Timestamp | None = None,
        known_listed_on_or_before_date: (
            str | date | pd.Timestamp | None
        ) = None,
        explicit_limit_status: str | None = None,
    ) -> TradabilityResult:
        normalized_date = pd.Timestamp(trade_date).date()
        board = self.normalize_board(
            board_or_market_segment
            or self.infer_board_or_market_segment(symbol)
        )
        st_status = self._bool_value(is_st)
        missing: list[str] = []
        if board is None:
            missing.append("board_or_market_segment")
        if st_status is None:
            missing.append("is_st")
        security_status = self._security_status(st_status)
        point_in_time_rule = self._select_rule(
            board=board,
            security_status=security_status,
            trade_date=normalized_date,
        )

        trading = self._trading_value(trade_status)
        if trading is False:
            return self._result(
                status="not_executable",
                tier="explicit",
                reason="suspended_or_not_trading",
                missing=missing,
                board=board,
                security_status=security_status,
                entry=False,
                exit=False,
            )
        if trading is None:
            missing.append("trade_status")
            return self._attach_rule(self._result(
                status="unknown",
                tier="unknown",
                reason="required_point_in_time_field_missing",
                missing=missing,
                board=board,
                security_status=security_status,
            ), point_in_time_rule)

        explicit = self._text(explicit_limit_status)
        explicit_prices = {
            field: self._decimal(raw)
            for field, raw in (
                ("open", open),
                ("high", high),
                ("low", low),
                ("close", close),
            )
        }
        if explicit and any(
            value is None or value <= 0
            for value in explicit_prices.values()
        ):
            invalid = [
                field
                for field, value in explicit_prices.items()
                if value is None or value <= 0
            ]
            return self._result(
                status="not_executable",
                tier="explicit",
                reason="invalid_price",
                missing=invalid,
                board=board,
                security_status=security_status,
                entry=False,
                exit=False,
            )
        if explicit in self.EXPLICIT_EXECUTABLE:
            return self._result(
                status="explicit_executable",
                tier="explicit",
                reason="explicit_provider_status",
                missing=missing,
                board=board,
                security_status=security_status,
                entry=True,
                exit=True,
            )
        if explicit in self.EXPLICIT_BUY_BLOCKED:
            return self._result(
                status="not_executable",
                tier="explicit",
                reason="explicit_limit_up_unbuyable",
                missing=missing,
                board=board,
                security_status=security_status,
                entry=False,
                exit=True,
            )
        if explicit in self.EXPLICIT_SELL_BLOCKED:
            return self._result(
                status="not_executable",
                tier="explicit",
                reason="explicit_limit_down_unsellable",
                missing=missing,
                board=board,
                security_status=security_status,
                entry=True,
                exit=False,
            )

        parsed_listing = self._date_value(listing_date)
        listed_bound = self._date_value(known_listed_on_or_before_date)
        if parsed_listing is None:
            if (
                listed_bound is None
                or (normalized_date - listed_bound).days
                <= self.listing_safety_days
            ):
                missing.append("listing_date_or_safe_historical_listing_bound")
        elif (normalized_date - parsed_listing).days <= self.listing_safety_days:
            return self._attach_rule(self._result(
                status="unknown",
                tier="unknown",
                reason="listing_no_limit_window_requires_explicit_status",
                missing=missing,
                board=board,
                security_status=security_status,
            ), point_in_time_rule)

        values: dict[str, Decimal | None] = {}
        for field, raw in (
            ("pre_close", pre_close),
            ("open", open),
            ("high", high),
            ("low", low),
            ("close", close),
        ):
            values[field] = self._decimal(raw)
            if values[field] is None or values[field] <= 0:
                missing.append(field)
        if missing:
            return self._attach_rule(self._result(
                status="unknown",
                tier="unknown",
                reason="required_point_in_time_field_missing",
                missing=missing,
                board=board,
                security_status=security_status,
            ), point_in_time_rule)
        if (
            values["low"] > values["high"]
            or not values["low"] <= values["open"] <= values["high"]
            or not values["low"] <= values["close"] <= values["high"]
        ):
            return self._attach_rule(self._result(
                status="unknown",
                tier="unknown",
                reason="inconsistent_ohlc_price",
                missing=(),
                board=board,
                security_status=security_status,
            ), point_in_time_rule)

        rule = point_in_time_rule
        if rule is None:
            return self._result(
                status="unknown",
                tier="unknown",
                reason="point_in_time_rule_unavailable",
                missing=(),
                board=board,
                security_status=security_status,
            )

        ratio = Decimal(str(rule["price_limit_ratio"]))
        limit_up = self._round_price(values["pre_close"] * (Decimal("1") + ratio))
        limit_down = self._round_price(
            values["pre_close"] * (Decimal("1") - ratio)
        )
        observed = {
            key: self._round_price(value)
            for key, value in values.items()
            if key != "pre_close"
        }
        limit_up_open = observed["open"] == limit_up
        limit_down_open = observed["open"] == limit_down
        one_up = all(value == limit_up for value in observed.values())
        one_down = all(value == limit_down for value in observed.values())

        if one_up:
            return self._rule_result(
                rule,
                board,
                security_status,
                ratio,
                limit_up,
                limit_down,
                limit_up_open,
                limit_down_open,
                one_up,
                one_down,
                status="not_executable",
                reason="one_price_limit_up",
                entry=False,
                exit=True,
            )
        if limit_up_open:
            return self._rule_result(
                rule,
                board,
                security_status,
                ratio,
                limit_up,
                limit_down,
                limit_up_open,
                limit_down_open,
                one_up,
                one_down,
                status="unknown",
                reason="limit_up_open_but_opened_intraday",
                entry=None,
                exit=True,
            )
        if one_down:
            return self._rule_result(
                rule,
                board,
                security_status,
                ratio,
                limit_up,
                limit_down,
                limit_up_open,
                limit_down_open,
                one_up,
                one_down,
                status="not_executable",
                reason="one_price_limit_down",
                entry=True,
                exit=False,
            )
        if limit_down_open:
            return self._rule_result(
                rule,
                board,
                security_status,
                ratio,
                limit_up,
                limit_down,
                limit_up_open,
                limit_down_open,
                one_up,
                one_down,
                status="validated_rule_executable",
                reason="limit_down_open_but_opened_intraday",
                entry=True,
                exit=None,
            )
        return self._rule_result(
            rule,
            board,
            security_status,
            ratio,
            limit_up,
            limit_down,
            limit_up_open,
            limit_down_open,
            one_up,
            one_down,
            status="validated_rule_executable",
            reason="ordinary_trading_open",
            entry=True,
            exit=True,
        )

    @classmethod
    def infer_board_or_market_segment(cls, symbol: str) -> str | None:
        text = str(symbol).strip().upper()
        if "." not in text:
            return None
        code, exchange = text.split(".", 1)
        if exchange == "BJ" or (exchange in {"BJ", "BSE"}):
            return "bse"
        if exchange == "SH" and code.startswith("688"):
            return "star_market"
        if exchange == "SZ" and code.startswith(("300", "301")):
            return "chinext"
        if exchange == "SH" and code.startswith(("600", "601", "603", "605")):
            return "main_board"
        if exchange == "SZ" and code.startswith(("000", "001", "002", "003")):
            return "main_board"
        return None

    @classmethod
    def normalize_board(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return cls.BOARD_ALIASES.get(str(value).strip().lower())

    def _select_rule(
        self,
        *,
        board: str | None,
        security_status: str | None,
        trade_date: date,
    ) -> dict[str, Any] | None:
        for rule in self.rules:
            start = self._date_value(rule.get("effective_start"))
            end = self._date_value(rule.get("effective_end"))
            if (
                rule.get("board") == board
                and rule.get("security_status") == security_status
                and start is not None
                and start <= trade_date
                and (end is None or trade_date <= end)
            ):
                return rule
        return None

    def _rule_result(
        self,
        rule: dict[str, Any],
        board: str,
        security_status: str,
        ratio: Decimal,
        limit_up: Decimal,
        limit_down: Decimal,
        limit_up_open: bool,
        limit_down_open: bool,
        one_up: bool,
        one_down: bool,
        *,
        status: str,
        reason: str,
        entry: bool | None,
        exit: bool | None,
    ) -> TradabilityResult:
        return TradabilityResult(
            tradability_status=status,
            tradability_tier="validated_rule",
            tradability_reason=reason,
            rule_version=str(rule["rule_version"]),
            rule_effective_date=str(rule["source_effective_date"]),
            price_limit_ratio=float(ratio),
            calculated_limit_up=float(limit_up),
            calculated_limit_down=float(limit_down),
            is_limit_up_open=limit_up_open,
            is_limit_down_open=limit_down_open,
            is_one_price_limit_up=one_up,
            is_one_price_limit_down=one_down,
            entry_open_executable=entry,
            exit_close_executable=exit,
            required_field_missing=(),
            board_or_market_segment=board,
            security_status=security_status,
        )

    @staticmethod
    def _attach_rule(
        result: TradabilityResult,
        rule: dict[str, Any] | None,
    ) -> TradabilityResult:
        if rule is None:
            return result
        return replace(
            result,
            rule_version=str(rule["rule_version"]),
            rule_effective_date=str(rule["source_effective_date"]),
            price_limit_ratio=float(rule["price_limit_ratio"]),
        )

    @staticmethod
    def _result(
        *,
        status: str,
        tier: str,
        reason: str,
        missing: Any,
        board: str | None,
        security_status: str | None,
        entry: bool | None = None,
        exit: bool | None = None,
    ) -> TradabilityResult:
        return TradabilityResult(
            tradability_status=status,
            tradability_tier=tier,
            tradability_reason=reason,
            rule_version=None,
            rule_effective_date=None,
            price_limit_ratio=None,
            calculated_limit_up=None,
            calculated_limit_down=None,
            is_limit_up_open=None,
            is_limit_down_open=None,
            is_one_price_limit_up=None,
            is_one_price_limit_down=None,
            entry_open_executable=entry,
            exit_close_executable=exit,
            required_field_missing=tuple(sorted(set(missing))),
            board_or_market_segment=board,
            security_status=security_status,
        )

    def _round_price(self, value: Decimal) -> Decimal:
        return value.quantize(self.price_tick, rounding=ROUND_HALF_UP)

    @classmethod
    def _trading_value(cls, value: Any) -> bool | None:
        text = cls._text(value)
        if text is None:
            return None
        if text in cls.TRADING_VALUES:
            return True
        if text in {"0", "0.0", "suspended", "false", "halted"}:
            return False
        return None

    @staticmethod
    def _bool_value(value: Any) -> bool | None:
        if isinstance(value, bool):
            return value
        if value is None or pd.isna(value):
            return None
        text = str(value).strip().lower()
        if text in {"1", "1.0", "true", "yes", "st"}:
            return True
        if text in {"0", "0.0", "false", "no", "normal"}:
            return False
        return None

    @staticmethod
    def _security_status(value: bool | None) -> str | None:
        if value is None:
            return None
        return "st" if value else "normal"

    @staticmethod
    def _decimal(value: Any) -> Decimal | None:
        if value is None or pd.isna(value):
            return None
        try:
            parsed = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return None
        return parsed if parsed.is_finite() else None

    @staticmethod
    def _date_value(value: Any) -> date | None:
        if value in (None, "", "null"):
            return None
        try:
            return pd.Timestamp(value).date()
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _text(value: Any) -> str | None:
        if value is None or pd.isna(value):
            return None
        text = str(value).strip().lower()
        return text or None

    def _validate_rules(self) -> None:
        required = {
            "exchange",
            "board",
            "security_status",
            "effective_start",
            "effective_end",
            "price_limit_ratio",
            "no_limit_condition",
            "source_name",
            "source_effective_date",
            "rule_version",
        }
        for index, rule in enumerate(self.rules):
            missing = sorted(required.difference(rule))
            if missing:
                raise ValueError(
                    f"price-limit rule {index} missing fields: {missing}"
                )
            if self.normalize_board(str(rule["board"])) != rule["board"]:
                raise ValueError(f"invalid board in price-limit rule {index}")
