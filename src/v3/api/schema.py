"""Versioned, closed response schemas. All monetary display fields use yuan."""
from typing import Literal
from pydantic import BaseModel, ConfigDict

Route=Literal["A","B","C","D"]
Policy=Literal["E0","E1","E2"]
Capital=Literal[100000,200000,300000]


class Model(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)


class Snapshot(Model):
    contract: Literal["3.0.0"]="3.0.0"
    run_id: str
    dataset: str
    as_of: str
    research_only: Literal[True]=True
    warnings: list[str]


class Budget(Model):
    attack: float
    defense: float
    cash: float


class Weather(Model):
    light: Literal["GREEN","YELLOW","RED"]
    ceiling: float
    message: str


class Ruler(Model):
    low: float
    high: float
    entry: float
    stop: float
    take: float
    entry_x: float
    stop_x: float
    take_x: float


class Detail(Model):
    rank: int
    score: float
    bucket: str
    risk_state: str
    up_probability: float | None
    down_probability: float | None
    timeout_probability: float | None
    expected_return: float | None
    industry: str | None
    diffusion: float | None
    horizon: int | None
    atr: float


class Card(Model):
    name: str | None = None
    symbol: str
    action: Literal["watch","skip"]
    close: float
    reason: str
    ruler: Ruler
    professional: Detail


class Brief(Model):
    mode: Literal["rule","ai","unavailable"]
    text: str
    sources: list[str]


class Quote(Model):
    symbol: str
    name: str | None = None
    close: float | None = None
    change5: float | None = None
    change20: float | None = None
    atr_pct: float | None = None
    amount20: float | None = None
    scores: dict[Route,float | None]


class Market(Model):
    states: dict[Route,str]
    rows: list[Quote]


class Today(Snapshot):
    market: Market | None = None
    route: Route
    state: str
    weather: Weather
    budget: Budget | None
    cards: list[Card]
    briefing: Brief


class Fee(Model):
    capital: int
    date: str
    price: float
    shares: int
    buy_commission: float
    sell_commission: float
    stamp: float
    transfer: float
    slippage: float
    roundtrip_cost: float
    debit: float
    affordable: bool
    breaches_limit: bool


class Holding(Model):
    name: str | None = None
    symbol: str
    shares: int
    mark: float
    value: float
    weight: float
    stop: float | None
    alerts: list[str]


class Checkpoint(Model):
    session: int
    state: Literal["sealed","pending","not_enrolled"]
    date: str | None
    digest: str | None


class Ledger(Snapshot):
    route: Route
    execution: Policy
    capital: int
    cash: float
    nav: float
    holdings: list[Holding]
    reminders: list[str]
    fees: list[Fee]
    checkpoints: list[Checkpoint]


class Point(Model):
    date: str
    nav: float
    drawdown: float
    turnover: float
    exposure: float


class Paper(Model):
    paper: str
    status: Literal["missing","diagnostic","graded","unavailable"]
    score: float | None
    failures: list[str]


class Trade(Model):
    name: str | None = None
    date: str
    symbol: str
    side: str
    status: str
    reason: str
    shares: int
    price: float | None
    commission: float
    transfer: float
    stamp: float


class Comparison(Model):
    route: Route
    state: str
    net: float | None
    drawdown: float | None
    turnover: float | None
    curve: list[Point]
    papers: list[Paper]
    total_orders: int
    replay: list[Trade]


class Lab(Snapshot):
    capital: int
    execution: Policy
    offset: int
    limit: int
    comparisons: list[Comparison]


class Candle(Model):
    date: str
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: float | None
    amount: float | None
    event: bool


class Event(Model):
    date: str
    cash_per_share: float
    bonus_per_share: float
    verified: bool


class History(Model):
    date: str
    scores: dict[Route,float | None]


class Stock(Snapshot):
    name: str | None = None
    symbol: str
    adjust: Literal["raw","qfq"]
    candles: list[Candle]
    events: list[Event]
    history: list[History]


class Source(Model):
    source: str
    status: str
    attempted: int
    successful: int
    circuits: int
    rate: float | None


class Configuration(Model):
    capitals: list[int]
    cap: float
    execution: list[Policy]
    slip_bps: int
    minimum_commission: float
    commission_bps: int
    gate: str


class DataStatus(Snapshot):
    full_status: Literal["isolated"]
    last_bar: str | None
    sources: list[Source]
    config: Configuration
    stocks: int
    sessions: int
    coverage: float | None
    tier1: bool
