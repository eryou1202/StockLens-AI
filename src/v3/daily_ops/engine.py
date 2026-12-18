"""Independent next-session research guide. The inbox is a snapshot, never a fill log."""
from bisect import bisect_right
from copy import copy
import json

import numpy as np

from ..backtest.execution import Planner, targets, week_end
from ..backtest.ledger import cents,fees
from ..backtest.swap import SwapGate
from ..exam.pit_sources import sha
from .contracts import PLAN,validate
from .rules import account,barriers,buy_size,charges,price_band,sellable
from .snapshot import snapshot

FACTORS=("trend_60_5","downside_resilience","near_high","stable_turnover","liquidity",
         "reversal_5","low_volatility","log_adv","momentum_20","above_ma20","volume_ratio","low_atr")
REASONS={
    "unknown":"风险警示信息不完整，暂不买入。","ST":"有风险警示，不新增持仓。",
    "delisting":"处于退市整理阶段，不新增持仓。","no_price":"缺少可用收盘价或参考价。",
    "unlimited":"没有常规涨跌幅限制，跳过。","halt":"停牌或没有成交，等恢复后再核实。",
    "limit_up":"收盘已涨停，暂不追高。","limit_down":"收盘已跌停，不抄底，卖出也可能排队。",
    "T1":"当天买入不能当天卖出。","lot":"预算或持股数量不足最低手数。",
    "cash":"现有现金不足以支付一手和费用，不预支卖款。",
    "weather":"市场偏弱，先保留现金。","stale":"持仓报价不完整，暂停新增。",
    "unseasoned":"可核实的历史样本不足，暂不换股。","cost":"预期改善不足以覆盖换股成本和安全余量。",
    "no_candidate":"没有合适的替代股票。","not_funded":"替代股票无法落实，暂不换出。",
    "weekly":"今天还没到每周复核日。","budget":"仓位、行业或调仓预算不足。",
    "deferred":"新仓首批金额过小，推迟至下次复核。","cool":"暂无新增信号。",
    "outside":"观察区间与止损或止盈线冲突，暂不加仓。",
    "expiry":"已到五个交易日的复核期限。","risk":"现有持仓超过本次计划上限，先降低风险。",
    "stop":"收盘已触及保护线，优先检查能否退出。","take":"价格已到止盈观察区，请复核盈利保护。",
    "weak":"这只股票连续复核偏弱，考虑减少持仓。","buffer":"排名跌出保留范围，替代标的更强。",
    "expectancy":"继续持有的预期回报偏低。","diffusion_exit":"同行带动减弱，考虑收回部分资金。",
    "enter":"今天的比较结果靠前，现有现金和仓位允许小额分批观察。",
    "hold":"暂未形成可执行的调整，保留原持仓。","inactive":"当前缺少有效信号，先复核再调整。",
    "residual":"不足整手的余股请另行核实处理。"
}


def previous_review(planner,stream,book,days,t):
    # Reconstruct only a consecutive weak review supported by a dated purchase.
    index=next((i for i in range(t-1,-1,-1)
                if planner.policy!="E2" or week_end(days,i)),None)
    old=stream.get(index)
    if not old:
        return
    for s,pos in book.positions.items():
        if pos.start>index:
            continue
        rank=old.ranks.get(s,999) if old.buckets.get(s)==pos.bucket else 999
        outside=rank>1.5*(6 if pos.bucket=="B" else 3)
        if old.utility.get(s,-1)<=0 or planner.policy=="E2" and outside:
            planner.weak[s]=1


def plan(state,route,rule,capital,as_of,meta,gate=False):
    if route not in tuple("ABCD") or rule not in ("E0","E1","E2"):
        raise ValueError("路线或执行规则不支持")
    if gate and rule!="E2":
        raise ValueError("换仓门槛只适用于 E2 周频换仓")
    data=snapshot(state,route,as_of,capital,meta)
    return decide(state,rule,gate,*data)


def decide(state,rule,gate,a,stream,sig,scores,calendar,names,info):
    p=a.p
    t=len(p.days)-1
    day=p.days[t]
    nxt=calendar[bisect_right(calendar,day)]
    route=sig.route
    cap=state["capital_tier"]
    pref=state["risk_preferences"]
    book,industry,stale=account(a,t,state,sig,calendar)
    nav=book.nav
    holdings=book.positions
    exposure=nav-book.cash
    ceiling=min(float(a.weather[t]),pref["max_exposure"])
    regime={0.:"RED",.3:"YELLOW",.6:"GREEN"}[float(a.weather[t])]
    weights,target=targets(a,t,sig,book) if nav and sig.ranks else ({},0.)
    target=min(target,ceiling)
    # Append only a calendar date to a shallow planning view, after all model fits.
    view=copy(a)
    view.p=copy(p)
    view.p.days=p.days+[nxt]
    review=rule!="E2" or week_end(view.p.days,t)
    guard=SwapGate(stream) if gate else None
    engine=Planner(rule,guard)
    engine.started=bool(holdings)
    previous_review(engine,stream,book,p.days,t)
    blocked=[]
    seen=set()
    risks={s:barriers(p,t,j) for s,j in p.ids.items()}
    digest=sha(json.dumps(state,sort_keys=True,ensure_ascii=False).encode())
    def identity(s):
        return dict(symbol=s,name=names.get(s) or s,
                    card_id=f"{day}-{route}-{rule}-{cap}-{digest[:10]}-{s}")
    def block(s,code,side="BUY"):
        if (s,code,side) not in seen:
            blocked.append(dict(**identity(s),side=side,code=code,reason=REASONS[code]))
            seen.add((s,code,side))
    for s,items in risks.items():
        for code in items:
            block(s,code)
    # No replacement on absent data or red light. Retain scheduled exits and
    # protective stops without inferring a forced liquidation from missing scores.
    inactive=sig.state in ("missing_industry","cold")
    freeze=inactive or not ceiling or bool(stale)
    if freeze:
        engine.weak.clear()
    planned=engine.decide(view,t,sig,book,{} if freeze else weights,
                          1. if freeze else target,exits_only=freeze) if nav else []
    skip={"buffer","weak","diffusion_exit","expectancy"}
    by_symbol={o.symbol:o for o in planned if not freeze or o.reason not in skip}
    for s in weights:
        if s in holdings or s in by_symbol or weights[s]<=0:
            continue
        code=("stale" if stale else "weather" if not ceiling else "weekly" if not review
              else "deferred" if s in engine.deferred else "cash" if book.cash<nav*.01 else "budget")
        block(s,code)
    swaps=guard.log if guard else []
    for entry in swaps:
        if not entry["allowed"]:
            block(entry["old"],entry["reason"],"SWAP")
    cards={}
    reserved=0
    def levels(s):
        pos=holdings.get(s)
        j=p.ids[s]
        price=pos.mark if pos else cents(p.close[t,j])
        base=pos.basis if pos else price
        atr=a.atr[t,j]
        unit=cents(atr) if np.isfinite(atr) and atr>0 else round(base*.025)
        multiple=2 if route=="C" or sig.buckets.get(s)=="defense" else 2.5
        stop=pos.stop if pos else max(1,base-round(unit*multiple),round(base*(1-pref["stop_loss"])))
        take=pos.take if pos else min(base+3*unit,round(base*(1+pref["take_profit"])))
        return price,stop,max(take,1)
    def band(s,side):
        price,stop,take=levels(s)
        lo,hi=price_band(s,price,nxt,p.st[t,p.ids[s]],side)
        if side=="BUY":
            lo,hi=max(lo,stop+1),min(hi,take-1)
        return lo,hi
    def card(s,side,qty,reason,reserve=0):
        pos=holdings.get(s)
        j=p.ids[s]
        price,stop,take=levels(s)
        amount=None
        if qty:
            lo,hi=band(s,side)
            amount=dict(low=lo/100,high=hi/100)
        px,change,cost=charges(nxt,price,qty,side)
        tip={"BUY":"次日开盘前核对风险警示与停牌信息，超出区间不追。",
             "SELL":"先核对可卖股数，停牌或封死跌停时不要假设卖得出。",
             "HOLD":"若触及保护线或出现风险公告，重新复核。"}[side]
        if s in stale:
            tip="报价缺失，市值暂用最近收盘或成本估算，请人工核对。"
        elif pos and side=="HOLD" and price<=stop:
            tip="已触及保护线，请优先人工检查退出条件。"
        elif pos and side=="HOLD" and price>=take:
            tip="已到止盈观察区，请复核是否保护盈利。"
        if pos and pos.shares*price>book.cap*nav:
            tip+=" 当前单股占比超限。"
        if pos and p.st[t,j]!=0:
            tip+=" 风险警示或状态未知，不能加仓。"
        cards[s]=dict(**identity(s),action=side,shares=qty,current_shares=pos.shares if pos else 0,
             reference_close=None if s in stale else price/100,limit_range=amount,
             estimated_price=px,required_cash=reserve/100,estimated_cash_change=change,fees=cost,
             stop_price=stop/100,take_price=take/100,reason=REASONS[reason],risk_tip=tip)
    declined={x.get("candidate"):x["reason"] for x in swaps if not x["allowed"]}
    for s,o in by_symbol.items():
        if s in declined and o.qty>=0:
            block(s,declined[s],"SWAP")
            continue
        if o.qty<0 or risks[s]:
            continue
        price=cents(p.close[t,p.ids[s]])
        low,high=band(s,"BUY")
        if not low<=price<=high or (price*10010+5000)//10000>high:
            block(s,"outside")
            continue
        budget=min(o.budget,book.cash-reserved)
        qty=min(o.qty,buy_size(s,high,budget,nxt))
        if not qty:
            block(s,"lot" if buy_size(s,high,book.cash-reserved,nxt) else "cash")
            continue
        reserve=qty*high+sum(fees(nxt,qty*high,False))
        reserved+=reserve
        card(s,"BUY",qty,"enter",reserve)
    for s,pos in holdings.items():
        if s in cards:
            continue
        o=by_symbol.get(s)
        why="inactive" if inactive else "hold"
        if o and o.qty<0:
            qty,code=sellable(min(-o.qty,pos.shares),pos.start,t+1,s)
            stop=next((v for v in risks[s] if v in ("halt","no_price","limit_down","unlimited")),None)
            code=code or stop
            if gate and o.reason in ("weak","buffer"):
                approved=next((x for x in swaps if x["old"]==s and x["allowed"]),None)
                if not approved or approved["candidate"] not in cards or cards[approved["candidate"]]["action"]!="BUY":
                    code=code or "not_funded"
            if not code:
                card(s,"SELL",qty,o.reason)
                if qty<min(pos.shares,-o.qty):
                    block(s,"residual","SELL")
                continue
            block(s,code,"SELL")
            why=code
        else:
            why=next((x["reason"] for x in swaps if x["old"]==s and not x["allowed"]),why)
        card(s,"HOLD",0,why)
    guide=sorted(cards.values(),key=lambda v:("SELL","BUY","HOLD").index(v["action"]))
    actions={v["action"] for v in guide}
    summary=("REBALANCE" if "SELL" in actions else "BUY" if "BUY" in actions
             else "CASH_DEFENSE" if not ceiling else "HOLD")
    message={"REBALANCE":"先核对减仓项，新增计划只用现有现金。",
             "BUY":"有符合条件的观察对象，明早复核后再决定。",
             "CASH_DEFENSE":"今日建议观望，市场偏弱，暂不新增持仓。",
             "HOLD":"今日建议不动，暂时没有满足条件的调整。"}[summary]
    if summary=="HOLD":
        message+=("风险信息或行情不足。" if inactive or stale else
                  "今天还没到每周复核日。" if not review else
                  "换仓的好处还不够明确。" if swaps else
                  "预算或手数未达要求。" if weights else "没有合适的候选。")
    candidates=[]
    for s in sorted(scores,key=lambda s:(-sig.utility.get(s,scores[s]["score"]),s))[:10]:
        j=p.ids[s]
        extras={**scores[s],**sig.details.get(s,{})}
        candidates.append(dict(**identity(s),rank=len(candidates)+1,
             score=sig.utility.get(s,scores[s]["score"]),bucket=sig.buckets.get(s,"candidate"),
             selected=weights.get(s,0.)>0,target_weight=weights.get(s,0.),
             industry=p.sector.get((t,s),"未知"),details=extras,
             factors=dict(zip(FACTORS,map(float,a.x[t,j])))))
    # The shared gate reports integer fen. Make every unit explicit in the public plan.
    money_keys={"buy_fees","sell_fees","slippage","cost","comparable"}
    diagnostics=[{k+"_fen" if k in money_keys else k:v for k,v in entry.items()} for entry in swaps]
    pro=dict(signal_state=sig.state,matured_days=len(a.matured(t)),top10=candidates,blocked=blocked,
             swap_cost_gate=gate,swap_checks=diagnostics,nav=nav/100,available_cash=book.cash/100,
             reserved_cash=reserved/100,cash_utilization=reserved/book.cash if book.cash else None,
             exposure=exposure/nav if nav else None,exposure_ceiling=ceiling,target_exposure=target,
             industry_concentration=industry,stale_marks=stale,review_day=review,weight_mix=list(sig.mix),
             factor_note="12 项收盘横截面标准分，不等于因子贡献。目标权重为路线原始分配，实际清单另受天气、现金和整手约束。")
    provenance=dict(reference_sha256=info["reference_sha256"],pit_sha256=info["manifest_sha256"],
                    portfolio_sha256=digest,last_signal_date=day)
    result=dict(schema_version="1.0.0",dataset="pilot",dry_run=True,as_of_date=day,next_trade_date=nxt,
        route=route,capital_tier=cap,exec_rule=rule,market_regime=regime,action_summary=summary,
        message=message,beginner_guide=guide,pro_diagnostics=pro,provenance=provenance,
        conditions=["只用当日收盘价作参考。买入范围最多下浮 2% 或上浮 4%，避开止损线和止盈线。卖出范围在常规涨跌停之间各留一分钱。",
          "次日先核实除权、停复牌、风险警示、涨跌停价与可卖股数。状态变化时废弃旧区间，封板或停牌不假设成交。",
          "买入当天不可卖出。预留款按区间上沿加费用计算，不使用预计卖款；同价往返成本含两次费用和滑点。",
          "止盈止损为观察位，跳空时可能无法按计划成交。历史简称以最近可核实记录为准，请按代码确认身份。"],
        disclaimer="历史样本干跑，仅作量化研究参考，不构成投资建议。所有操作由本人独立判断，系统不下单。")
    return validate(PLAN,json.loads(json.dumps(result,allow_nan=False,default=lambda v:v.item())))
