from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class PortfolioCostConfig:
    buy_commission_rate: float = 0.001
    sell_commission_rate: float = 0.001
    stamp_duty_rate: float = 0.0
    slippage_rate: float = 0.002
    transfer_fee_rate: float = 0.0
    cost_model_version: str = "shadow_portfolio_turnover_v1"

    @property
    def buy_rate(self) -> float:
        return float(self.buy_commission_rate + self.slippage_rate / 2.0)

    @property
    def sell_rate(self) -> float:
        return float(
            self.sell_commission_rate
            + self.stamp_duty_rate
            + self.transfer_fee_rate
            + self.slippage_rate / 2.0
        )

    @property
    def round_trip_rate(self) -> float:
        return float(self.buy_rate + self.sell_rate)

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "buy_rate": self.buy_rate,
            "sell_rate": self.sell_rate,
            "round_trip_rate": self.round_trip_rate,
            "signal_level_round_trip_cost": self.round_trip_rate,
            "portfolio_rebalance_cost": (
                "buy_turnover * buy_rate + sell_turnover * sell_rate"
            ),
        }


def portfolio_rebalance_cost(
    previous_symbols: Iterable[str] | None,
    current_symbols: Iterable[str],
    planned_position_count: int,
    config: PortfolioCostConfig,
) -> dict[str, float]:
    if planned_position_count <= 0:
        raise ValueError("planned_position_count must be positive")
    previous = set(previous_symbols or ())
    current = set(current_symbols)
    buys = current if previous_symbols is None else current.difference(previous)
    sells = set() if previous_symbols is None else previous.difference(current)
    denominator = float(planned_position_count)
    buy_turnover = len(buys) / denominator
    sell_turnover = len(sells) / denominator
    buy_cost = buy_turnover * config.buy_rate
    sell_cost = sell_turnover * config.sell_rate
    return {
        "buy_turnover": float(buy_turnover),
        "sell_turnover": float(sell_turnover),
        "total_turnover": float(buy_turnover + sell_turnover),
        "buy_cost": float(buy_cost),
        "sell_cost": float(sell_cost),
        "slippage_cost": float(
            (buy_turnover + sell_turnover) * config.slippage_rate / 2.0
        ),
        "total_transaction_cost": float(buy_cost + sell_cost),
    }


def weighted_portfolio_rebalance_cost(
    previous_weights: Mapping[str, float] | None,
    current_weights: Mapping[str, float],
    config: PortfolioCostConfig,
) -> dict[str, float]:
    """Apply the shared cost contract to changes in target stock weights."""

    def normalized(values: Mapping[str, float] | None) -> dict[str, float]:
        result: dict[str, float] = {}
        for symbol, raw_weight in (values or {}).items():
            weight = float(raw_weight)
            if weight < 0:
                raise ValueError("portfolio target weights cannot be negative")
            if weight > 0:
                result[str(symbol)] = weight
        if sum(result.values()) > 1.0 + 1e-12:
            raise ValueError("portfolio stock weights cannot exceed total capital")
        return result

    previous = normalized(previous_weights)
    current = normalized(current_weights)
    symbols = set(previous).union(current)
    buy_turnover = sum(
        max(current.get(symbol, 0.0) - previous.get(symbol, 0.0), 0.0)
        for symbol in symbols
    )
    sell_turnover = sum(
        max(previous.get(symbol, 0.0) - current.get(symbol, 0.0), 0.0)
        for symbol in symbols
    )
    buy_cost = buy_turnover * config.buy_rate
    sell_cost = sell_turnover * config.sell_rate
    return {
        "buy_turnover": float(buy_turnover),
        "sell_turnover": float(sell_turnover),
        "total_turnover": float(buy_turnover + sell_turnover),
        "buy_cost": float(buy_cost),
        "sell_cost": float(sell_cost),
        "slippage_cost": float(
            (buy_turnover + sell_turnover) * config.slippage_rate / 2.0
        ),
        "total_transaction_cost": float(buy_cost + sell_cost),
    }
