from __future__ import annotations

import argparse
import math
from datetime import datetime, timedelta
from rich.console import Console
from rich.table import Table
from src.ai.file_ai_info_engine import FileAIInfoEngine
from src.config.settings import load_settings
from src.data.market_data_provider import MarketDataProvider
from src.data.provider_factory import create_market_data_provider
from src.data.realtime_quote_provider import RealtimeQuoteProvider
from src.data.symbol_name_resolver import SymbolNameResolver
from src.decision.decision_engine import DecisionEngine
from src.models.schemas import AICandidate
from src.portfolio.position_manager import PositionManager
from src.quant.quant_engine import RuleBasedQuantEngine
from src.recommendation.recommendation_explainer import ACTION_LABELS
from src.recommendation.recommendation_schema import Recommendation
from src.recommendation.sell_signal_engine import SellSignalEngine


def build_open_position_sell_signals(
    as_of_time: datetime | None = None,
    use_cache: bool = False,
    force_refresh: bool = True,
    market_data_provider: MarketDataProvider | None = None,
    database_path: str | None = None,
) -> list[Recommendation]:
    """Compatibility name; v1.1 monitors both open and watch_only records."""
    settings = load_settings()
    selected_database = database_path or settings.database_path
    manager = PositionManager(selected_database)
    name_resolver = SymbolNameResolver(selected_database, "data/ai_candidates.json")
    positions = manager.list_positions("active")
    if not positions:
        return []
    now = as_of_time or datetime.now()
    candidates = FileAIInfoEngine("data/ai_candidates.json").generate_candidates(now)
    candidate_map = {item.stock_code: item for item in candidates}
    missing_name_symbols = [
        position.symbol for position in positions
        if _missing_position_name(position.stock_name)
    ]
    resolved_names = name_resolver.resolve_many(missing_name_symbols)
    if resolved_names:
        updated_positions = []
        for position in positions:
            resolved_name = resolved_names.get(position.symbol)
            if _missing_position_name(position.stock_name) and resolved_name:
                if position.id:
                    manager.update_stock_name(position.id, resolved_name)
                position = position.model_copy(update={"stock_name": resolved_name})
            updated_positions.append(position)
        positions = updated_positions
    # force_refresh wins over use_cache. Providers without a dedicated refresh API
    # are refreshed by constructing them with cache reads/writes disabled.
    provider = market_data_provider or create_market_data_provider(
        settings.market_provider,
        cache_dir=settings.cache_dir,
        use_cache=bool(use_cache and not force_refresh),
    )
    quote_provider = RealtimeQuoteProvider(cache_seconds=30)
    quotes = quote_provider.get_all_quotes(force_refresh=force_refresh)
    quant_engine, decision_engine, sell_engine = RuleBasedQuantEngine(), DecisionEngine(), SellSignalEngine()
    market_data_by_symbol = {}
    with provider.session():
        for symbol in dict.fromkeys(position.symbol for position in positions):
            market_data_by_symbol[symbol] = provider.get_bars(
                symbol, now - timedelta(days=settings.default_lookback_days), now,
                settings.market_frequency, settings.market_adjust_type,
            )
    results: list[Recommendation] = []
    for position in positions:
        candidate = candidate_map.get(position.symbol)
        if candidate and not position.stock_name and candidate.stock_name and position.id:
            manager.update_stock_name(position.id, candidate.stock_name)
            position = position.model_copy(update={"stock_name": candidate.stock_name})
        candidate = candidate or AICandidate(
            stock_code=position.symbol, stock_name=position.stock_name, as_of_time=now,
            event_time=now, event_type="position_monitor",
            event_summary="持仓/观察监控使用中性 AI 信息，仅检查量价和风险条件。",
            sentiment_score=0.0, event_strength=0.0, source_confidence=0.0, ai_confidence=0.2,
            risk_flags=["该标的不在当前 AI 候选池中。"],
            metadata={"source_type": position.metadata.get("source_type", "position")},
        )
        market_data = market_data_by_symbol[position.symbol]
        latest_bar = _latest_market_bar(market_data)
        price = quote_provider.get_current_price(
            position.symbol,
            latest_market_bar=latest_bar,
            quotes=quotes,
        )
        if not position.stock_name:
            inferred = _infer_stock_name(market_data)
            if inferred and position.id:
                manager.update_stock_name(position.id, inferred)
                position = position.model_copy(update={"stock_name": inferred})
        decision = decision_engine.merge(candidate, quant_engine.analyze(candidate, market_data, now))
        results.append(
            sell_engine.build_sell_signal(
                position,
                decision,
                current_price=price.current_price,
                price_time=price.price_time.isoformat() if price.price_time else None,
                price_source=price.price_source,
                is_realtime=price.is_realtime,
                is_stale=price.is_stale,
                realtime_source=price.realtime_source,
                realtime_pct_change=price.realtime_pct_change,
                price_warning=price.warning,
                require_fresh_price=True,
            )
        )
    return results


def _missing_position_name(value: str | None) -> bool:
    return not value or value.strip() in {"", "-", "未知名称"}


def _latest_market_bar(bundle):
    """Return the newest valid daily bar as an explicit non-realtime fallback."""
    for bar in reversed(bundle.sorted_bars()):
        try:
            close = float(bar.close)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(close) and close > 0:
            return bar
    return None


def _infer_stock_name(bundle) -> str | None:
    for bar in reversed(bundle.sorted_bars()):
        raw = bar.raw if isinstance(bar.raw, dict) else {}
        for key in ("stock_name", "name", "证券名称", "名称"):
            value = raw.get(key)
            if value:
                return str(value).strip()
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Check positions with freshly fetched market data.")
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument("--use-cache", dest="use_cache", action="store_true")
    cache_group.add_argument("--no-cache", dest="use_cache", action="store_false")
    parser.set_defaults(use_cache=False)
    args = parser.parse_args()
    try:
        signals = build_open_position_sell_signals(
            use_cache=args.use_cache,
            force_refresh=not args.use_cache,
        )
    except Exception as exc:
        print(f"卖出提醒检查失败：{type(exc).__name__}: {exc}")
        return
    if not signals:
        print("当前没有 open 持仓或 watch_only 观察股。")
        return
    table = Table(title="StockLens 持仓/观察提醒（不构成自动交易指令）")
    for column in (
        "股票", "status", "action", "level", "当前价", "价格时间", "价格来源",
        "是否实时", "成本价", "浮动收益", "触发规则", "主要理由",
    ):
        table.add_column(column)
    for item in signals:
        meta = item.metadata
        table.add_row(
            f"{item.symbol} {item.stock_name or '未知名称'}", str(meta.get("position_status", "-")),
            ACTION_LABELS[item.action], item.action_level.value,
            "未获取" if meta.get("current_price") is None else f"{meta['current_price']:.2f}",
            str(meta.get("price_time") or "未获取"),
            str(meta.get("price_source") or "未获取"),
            "是" if meta.get("is_realtime") else "否（仅最新日线）",
            "-" if meta.get("is_watch_only") else f"{meta['entry_price']:.2f}",
            "-" if meta.get("unrealized_return") is None else f"{meta['unrealized_return']:.2%}",
            "；".join(meta.get("triggered_rule_labels", [])), "；".join(item.reason),
        )
    Console().print(table)


if __name__ == "__main__":
    main()
