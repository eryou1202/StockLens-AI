from datetime import date
from typing import Annotated
from pydantic import BaseModel, Field, ConfigDict, PositiveFloat

Symbol = Annotated[str, Field(pattern=r"^[0-9]{6}\.(SH|SZ|BJ)$")]
Quantity = Annotated[int, Field(gt=0, multiple_of=100, strict=True)]

class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

class Calc(Input):
    total: PositiveFloat
    symbol: Symbol
    price: PositiveFloat
    stop: PositiveFloat

class Buy(Input):
    symbol: Symbol
    price: PositiveFloat
    qty: Quantity
    date: date

class Sell(Input):
    lot_id: int = Field(gt=0)
    price: PositiveFloat
    qty: Quantity
    date: date
    review: bool = False

class Receipt(BaseModel):
    id: int
    review: str | None = None
    review_status: str = "disabled"

class Size(BaseModel):
    hands: int
    value: float
    loss: float
    pct: float

class Health(BaseModel):
    status: str
    date: date
    model: str
    deepseek_enabled: bool
    deepseek_status: str

class PlanItem(BaseModel):
    symbol: Symbol
    conditions: list[str]
    watch: tuple[float,float]
    stop: float
    target: tuple[float,float]
    hold_days: tuple[int,int]
    trailing_stop: float | None

class Plan(BaseModel):
    status: str = "pending"
    trigger: str | None = None
    message: str | None = None
    items: list[PlanItem] = []

class Memo(BaseModel):
    status: str = "disabled"
    summary: str | None = None

class Factor(BaseModel):
    feature: str
    rank_z: float
    contribution: float
    text: str

class Pick(BaseModel):
    symbol: Symbol
    score: float
    rank: int
    positive: list[Factor]
    risks: list[Factor]

class Brief(BaseModel):
    mode: str
    sentiment: str
    summary: str
    tags: list[str]
    titles: list[str]
    catalysts: list[str]
    risks: list[str]

class Quote(BaseModel):
    symbol: Symbol
    name: str
    close: float
    change: float | None
    industry: str
    observed: date
    suspended: bool
    stale: bool
    weak: bool
    tags: list[str]

class Live(BaseModel):
    quote_mode: str = "close"
    quote_time: str | None = None
    realtime_price: float | None = None
    realtime_change: float | None = None

class Card(Pick, Live):
    quote: Quote
    briefing: Brief
    watch: tuple[float,float]
    stop: float
    target: tuple[float,float]
    hold: int

class Weather(BaseModel):
    signal: str
    headline: str
    max_position_pct: float
    reasons: list[str]
    model_health_badge: str
    model_20d: dict
    metrics: dict[str,float]

class Today(BaseModel):
    date: date
    model: str
    weather: Weather
    model_health: str
    deepseek_briefing: Memo = Memo()
    plan_a: Plan = Plan()
    plan_b: Plan = Plan()
    cards: list[Card]

class KPI(BaseModel):
    net: float | None = None
    max_drawdown: float | None = None
    win_rate: float | None = None
    cash_ratio: float | None = None
    profit_loss_ratio: float | None = None
    daily_turnover: float | None = None
    sharpe: float | None = None
    calmar: float | None = None

class Point(BaseModel):
    mode: str | None = None
    date: date
    benchmark: float
    selection: float
    operation: float | None = None

class Comparison(BaseModel):
    status: str = "pending"
    fixed: KPI
    rolling: KPI = KPI()

class Backtest(BaseModel):
    start: date
    end: date
    sessions: int
    operation_status: str = "pending"
    daily: list[Point]
    benchmark: KPI
    selection: KPI
    operation: KPI = KPI()
    comparison: Comparison
    memory: dict[str,KPI] = {}
    note: str = ""

class Row(Pick):
    name: str
    industry: str
    close: float
    change: float | None

class IC(BaseModel):
    month: str
    horizon: int
    rank_ic: float
    icir: float | None
    days: int

class Version(BaseModel):
    model: str
    frozen_at: str
    role: str
    date: str | None = None
    train_last: str | None = None
    gate_ic: dict[str,float] = {}

class Importance(BaseModel):
    feature: str
    name: str
    ridge_coef: float
    tree_gain: float
    xgb_importance: float | None = None

class Pro(BaseModel):
    date: date
    top50: list[Row]
    monthly_rank_ic: list[IC]
    strategies: dict[str,KPI] = {}
    model_history: list[Version]
    feature_importance: list[Importance]
    audit: dict
    coverage: float

class Holding(Live):
    id: int
    symbol: Symbol
    name: str
    entered: date
    price: float
    remaining: int
    stop: float
    target: float
    current: float | None
    value: float | None
    pnl: float | None
    pnl_pct: float | None
    progress: float | None
    days: int
    unlocked: bool
    color: str
    action: str

class Sale(BaseModel):
    id: int
    lot: int
    sold: date
    price: float
    qty: int
    symbol: Symbol
    name: str
    entered: date
    cost: float
    pnl: float

class Portfolio(BaseModel):
    date: date
    holdings: list[Holding]
    sales: list[Sale]
    closed_count: int
    realized_pnl: float
    win_rate: float | None

class Job(BaseModel):
    job_id: str
    status: str
    progress: int
    logs: list[str]
