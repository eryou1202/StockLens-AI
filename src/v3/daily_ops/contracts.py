"""Draft 2020-12 contracts. Monetary JSON fields use yuan unless marked *_fen."""
import json
from jsonschema import Draft202012Validator, FormatChecker


def obj(fields, optional=(), extra=False):
    return dict(type="object", properties=fields, additionalProperties=extra,
                required=[key for key in fields if key not in optional])


def array(item, **kw):
    return dict(type="array", items=item, **kw)


def choice(*values):
    return dict(enum=list(values))


def contract(title, fields):
    return {"$schema":"https://json-schema.org/draft/2020-12/schema",
            "title":title, **obj(fields)}


def fraction(ceiling=1):
    return dict(type="number",exclusiveMinimum=0,maximum=ceiling)


DAY=dict(type="string",format="date")
SYMBOL=dict(type="string",pattern=r"^(?:(?:60[0-9]{4}|688[0-9]{3})\.SH|(?:00|30)[0-9]{4}\.SZ)$")
TEXT=dict(type="string",minLength=1)
PRICE=dict(type="number",exclusiveMinimum=0)
NUMBER=dict(type="number")
MONEY=dict(type="number",minimum=0)
MAYBE=dict(type=["number","null"])
FLAG=dict(type="boolean")
COUNT=dict(type="integer",minimum=0)
CAP=choice(15000,50000,150000)
HOLDING=obj(dict(symbol=SYMBOL,shares=dict(type="integer",minimum=1),
                 avg_cost=PRICE,buy_date=DAY,bucket=choice("attack","defense","B"),
                 stop_price=PRICE,take_price=PRICE,peak_price=PRICE),
            ("bucket","stop_price","take_price","peak_price"))
RISK=obj(dict(max_position=fraction(.2),max_exposure=fraction(),
              stop_loss=fraction(.5),take_profit=fraction(2)))
PORTFOLIO=contract("StockLens Dry Run Portfolio 1.0",dict(
    as_of_date=DAY,capital_tier=CAP,cash=MONEY,holdings=array(HOLDING),
    risk_preferences=RISK))
FEE=obj(dict(commission=MONEY,stamp_tax=MONEY,transfer=MONEY,slippage=MONEY,
             total_friction=MONEY,round_trip_friction=MONEY))
IDENTITY=dict(card_id=TEXT,symbol=SYMBOL,name=TEXT)
CARD=obj(dict(**IDENTITY,action=choice("BUY","SELL","HOLD"),
              shares=dict(**COUNT,multipleOf=100),current_shares=COUNT,
              reference_close=MAYBE,limit_range={"oneOf":[dict(type="null"),
                    obj(dict(low=PRICE,high=PRICE))]},estimated_price=MAYBE,
              required_cash=MONEY,estimated_cash_change=NUMBER,fees=FEE,
              stop_price=PRICE,take_price=PRICE,reason=TEXT,risk_tip=TEXT))
CANDIDATE=obj(dict(**IDENTITY,rank=dict(type="integer",minimum=1),
                   score=NUMBER,bucket=TEXT,industry=TEXT,selected=FLAG,
                   target_weight=MONEY,details=dict(type="object"),
                   factors=dict(type="object",minProperties=12,additionalProperties=NUMBER)))
BLOCK=obj(dict(**IDENTITY,side=choice("BUY","SELL","SWAP"),code=TEXT,reason=TEXT))
PRO=obj(dict(signal_state=TEXT,matured_days=COUNT,top10=array(CANDIDATE,maxItems=10),
             blocked=array(BLOCK),swap_cost_gate=FLAG,swap_checks=array(dict(type="object")),
             nav=MONEY,available_cash=MONEY,reserved_cash=MONEY,cash_utilization=MAYBE,
             exposure=MAYBE,exposure_ceiling=MONEY,target_exposure=MONEY,
             industry_concentration=dict(type="object",additionalProperties=MONEY),
             stale_marks=array(SYMBOL),review_day=FLAG,weight_mix=array(NUMBER),
             factor_note=TEXT))
PLAN=contract("StockLens Dry Run Plan 1.0",dict(
    schema_version=choice("1.0.0"),dataset=choice("pilot"),dry_run=choice(True),
    as_of_date=DAY,next_trade_date=DAY,route=choice(*"ABCD"),capital_tier=CAP,
    exec_rule=choice("E0","E1","E2"),market_regime=choice("RED","YELLOW","GREEN"),
    action_summary=choice("BUY","REBALANCE","HOLD","CASH_DEFENSE"),
    message=TEXT,conditions=array(TEXT,minItems=3),beginner_guide=array(CARD),
    pro_diagnostics=PRO,provenance=obj(dict(reference_sha256=TEXT,pit_sha256=TEXT,
        portfolio_sha256=TEXT,last_signal_date=DAY)),disclaimer=TEXT))


def validate(schema,value):
    json.dumps(value,allow_nan=False)
    Draft202012Validator(schema,format_checker=FormatChecker()).validate(value)
    return value
