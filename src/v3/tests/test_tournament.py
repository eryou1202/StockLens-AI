"""Deterministic exchange, timing and scorecard tests. No production input."""
from datetime import date,timedelta
from types import SimpleNamespace
import numpy as np
import pytest

from src.v3.backtest.ledger import Action,Ledger,Order,Quote,fees,limits,band
from src.v3.backtest.execution import Planner,risk_exit
from src.v3.exam.tournament import reconcile
from src.v3.exam.data import Market,INDICES
from src.v3.exam.grading import summarize,reasons
from src.v3.exam.sealed import SealedExam
from src.v3.routes.panel import eligible,Panel
from src.v3.routes.models import Gate,Signal,generate,optimal,truncation_check

S="600001.SH"
R="000001.SZ"
Q=Quote(1000,1000,1000)


def step(b,t,orders=(),q=Q,events=None):
    return b.step(t,f"2024-01-{t+2:02}",{S:q,R:Q},orders,events)


def holding(n=100):
    b=Ledger()
    step(b,0,[Order(S,n,"entry",n*1100)])
    return b


def test_same_day_rejection_and_fifo():
    b=holding()
    step(b,0,[Order(S,-100,"close")])
    assert b.trades[-1]["status"]=="T+1" and b.positions[S].shares==100
    step(b,1)
    assert S not in b.positions
    b=holding()
    step(b,1,[Order(S,100,"top",110000),Order(S,200,"top",220000)])
    assert len(b.trades)==2 and b.positions[S].shares==400 and b.trades[-1]["commission"]==500
    step(b,1,[Order(S,-400,"all")])
    assert b.positions[S].shares==300
    step(b,2)
    assert len(b.cycles)==1 and not b.positions


@pytest.mark.parametrize("d,stamp,transfer",[
    ("2022-04-28",10000,200),("2022-04-29",10000,100),
    ("2023-08-27",10000,100),("2023-08-28",5000,100)])
def test_fees(d,stamp,transfer):
    assert fees(d,10_000_000,True)==(3000,stamp,transfer)
    assert fees(d,10_000_000,False)==(3000,0,transfer)
    assert fees(d,1000,False)[0]==500


def test_limits():
    assert limits(S,"2024-01-02",1005)==(905,1106)
    assert band(S,"2026-07-05",True)==5
    assert band(S,"2026-07-06",True)==10
    assert band("300123.SZ","2020-08-21")==10
    assert band("300123.SZ","2020-08-24",True)==20
    assert limits("688001.SH","2023-01-01",1000,ipo_session=5)==(None,None)
    assert limits("688001.SH","2023-01-01",1000,True)==(800,1200)
    b=Ledger()
    step(b,0,[Order(S,100,"main",150000)],Quote(1100,1100,1000))
    assert b.trades[0]["status"]=="limit_up"
    assert not b.positions


def test_queued_halts_and_consecutive_limits():
    b=holding()
    step(b,1,[Order(S,-100,"stop")],Quote(0,0,1000,halted=True))
    assert b.daily[-1]["frozen"]==100000
    step(b,2,q=Quote(900,900,1000))
    step(b,3,q=Quote(810,810,900))
    step(b,4,q=Quote(800,800,810))
    assert [x["status"] for x in b.trades[1:]]==["halt_or_missing","limit_down","limit_down","filled"]
    assert not b.positions and b.late>0 and b.exit_value==100000
    assert reconcile(b)==5


def test_10w_round_lots_minimum_and_star():
    b=Ledger(100000)
    step(b,0,[Order(S,177,"entry",180000)])
    assert b.positions[S].shares==100 and b.trades[0]["commission"]==500
    assert b.round_loss>0
    star="688001.SH"
    b.step(1,"2024-01-03",{star:Q},[Order(star,100,"entry",150000)])
    assert star not in b.positions
    b.step(2,"2024-01-04",{star:Q},[Order(star,200,"entry",220000)])
    assert b.positions[star].shares==200


def test_no_unsettled_proceeds():
    b=Ledger(10000,cap=1)
    step(b,0,[Order(S,900,"all",1000000)])
    assert b.cash<100000
    step(b,1,[Order(S,-900,"exit"),Order(R,100,"entry",120000)])
    assert not b.positions and b.cash>900000
    step(b,2,[Order(R,100,"entry",120000)])
    assert R in b.positions
    assert reconcile(b)==3


def test_dividend_split_and_deferred_cash():
    b=holding(200)
    cash=b.cash
    step(b,1,q=Quote(450,450,450),events={S:Action(1,1,pay_day="2024-01-04")})
    assert b.positions[S].shares==400
    assert b.cash==cash and b.daily[-1]["receivable"]==20000
    assert b.daily[-1]["nav"]==b.daily[0]["nav"]
    step(b,2,[Order(S,-400,"sell")],Quote(450,450,450))
    assert b.daily[-1]["income"]==20000 and b.cycles[-1]["pnl"]==b.cash-b.daily[0]["start_cash"]
    assert reconcile(b)==3


def test_delist_stress():
    b=holding()
    step(b,1,events={S:Action(delist=True)})
    assert b.positions[S].frozen
    b=holding()
    b.zero=True
    step(b,1,events={S:Action(delist=True,recovery=3)})
    assert not b.positions and b.cycles[0]["ret"]==-1
    assert reconcile(b)==2


def test_e0_age_and_trailing():
    b=holding()
    assert b.positions[S].available(4,5)==0
    assert b.positions[S].available(5,5)==100
    p=b.positions[S]
    p.peak=1500
    p.mark=1480
    assert not risk_exit(p,40)
    stop=p.stop
    p.mark=1370
    assert risk_exit(p,100) and p.stop==stop


def test_e2_delayed_alternate():
    b=Ledger()
    o=Order(S,500,"entry",600000,reserve=R)
    rejected=step(b,0,[o],Quote(1100,1100,1000))
    assert rejected and not b.positions
    p=SimpleNamespace(days=["2024-01-02","2024-01-03"],ids={R:0},sector={},
                      close=np.ones((2,1))*10,adv=np.ones((2,1))*1e8)
    panel=SimpleNamespace(p=p,atr=np.ones((2,1)),mask=np.ones((2,1),bool))
    sig=Signal({R:1},{R:.02},{R:"B"},(1,0,0),0,False,False)
    alt=Planner("E2").decide(panel,0,sig,b,{},.7,rejected)
    assert len(alt)==1 and alt[0].symbol==R and not alt[0].reserve
    step(b,1,alt)
    assert b.positions[R].start==1 and b.intent==600000


def test_maturity_boundary():
    assert eligible(73,94,100)
    assert not eligible(74,95,100)
    assert not eligible(73,95,100)
    assert not eligible(79,80,100)


def synthetic():
    rng=np.random.default_rng(19)
    n,m=184,12
    p=Market([(date(2024,1,1)+timedelta(days=i)).isoformat() for i in range(n)],
             [f"600{i:03}.SH" for i in range(m)])
    p.close[:]=10*np.cumprod(1+rng.normal(0,.008,(n,m)),axis=0)
    p.factor[:]=1
    p.op[:]=p.close
    p.ref[1:]=p.close[:-1]
    p.high[:]=p.close+.15
    p.low[:]=p.close-.15
    p.amount[:]=1e8
    p.turn[:]=2
    p.index={s:p.close[:,i].astype(float) for i,s in enumerate(INDICES)}
    return p


def test_delayed_auction_and_cohort_maturity():
    p=synthetic()
    p.halt[94:97,0]=True
    a=Panel(p)
    assert a.mat[73]==97
    assert 73 not in a.matured(102)
    assert 73 in a.matured(103)


def test_future_change_and_oof():
    p=synthetic()
    a=Panel(p)
    streams,trace=generate(a,True)
    assert trace["short_days"]>0
    assert truncation_check(a,streams,True,"learn")["passed"]
    p.close[165:]*=1.45
    p.op[165:]*=.51
    b=Panel(p)
    other,_=generate(b,True)
    np.testing.assert_array_equal(a.x[:165],b.x[:165])
    for k in ("B","A"):
        assert all(other[k][i]==sig for i,sig in streams[k].items() if i<=164)


def test_capped_gate_and_optimization():
    g=Gate()
    for _ in range(12):
        prev=g.weights.copy()
        weight,mix=g.step(np.ones(4),np.ones(4),True)
        assert 0<=weight<=.35 and mix.sum()==pytest.approx(1)
        assert prev[2]-mix[2]<=.100001
    assert g.step(np.array([np.nan]*4),np.ones(4),True)[0]==0
    w=optimal(np.ones(6),np.eye(6)*.0001,np.zeros(6))
    assert max(w)<=.2 and w.sum()<=1.00001
    unchanged=optimal(np.zeros(3),np.zeros((3,3)),np.array([.1,.1,0]))
    np.testing.assert_allclose(unchanged,[.1,.1,0])


def test_no_cash_winner():
    b=Ledger()
    for t in range(10):
        step(b,t)
        b.daily[-1].update(benchmark=-.01,matched=1.)
    m=summarize(b)
    assert "长期空仓" in reasons(m,"history",m)
    assert 0<=m["score"]<=100


def test_seal_checkpoints_and_no_early_grades(tmp_path,monkeypatch):
    from src.v3.exam import sealed
    monkeypatch.setattr(sealed,"BASE",tmp_path)
    f=SealedExam(tmp_path/"runs"/"sealed")
    calendar=[(date(2027,1,2)+timedelta(days=i)).isoformat() for i in range(252)]
    f.freeze("2027-01-01",dict(code="code",data="d",policy="a",champion="B",costs="c"),calendar)
    for i,d in enumerate(calendar[:60]):
        f.predict(d,calendar[i-1] if i else "2027-01-01","a","b",[])
        f.settle(d,[],dict(date=d,delta=0),{})
    for n in [20,60]:
        assert (f.folder/f"snapshot_{n}.json").exists()
    with pytest.raises(ValueError):
        f.reveal(None)
    with pytest.raises(ValueError):
        f.predict(calendar[4],"2027-01-01","a","b",[])
    path=f.folder/"006.plan"
    path.write_text("{}",encoding="utf8")
    with pytest.raises(ValueError):
        f.verify()


def test_ledger_audit_detects_fabricated_positions():
    b=holding()
    assert reconcile(b)==1
    b.daily[0]["holdings"][S][0]+=100
    with pytest.raises(ArithmeticError):
        reconcile(b)


def test_strict_unknown_and_caps():
    b=Ledger(strict=True)
    step(b,0,[Order(S,100,"enter",120000)],Quote(1000,1000,1000,st=None))
    assert not b.positions
    stocks=[f"600{i:03}.SH" for i in range(10)]
    b.step(1,"2024-01-03",dict.fromkeys(stocks,Q),[Order(s,100,"entry",120000) for s in stocks])
    assert len(b.positions)==8
    b=Ledger()
    b.step(1,"2024-01-03",dict.fromkeys(stocks,Q),
           [Order(s,100,"entry",120000,"attack") for s in stocks])
    assert len(b.positions)==3


def test_gate_adaptive_training():
    g=Gate()
    g.samples=[(np.ones(4),np.ones(4)*.1,.1,.05,[.01,-.01,0])]*750
    g.train()
    assert np.isfinite(g.theta).all() and len(g.theta)==8
    assert ((g.theta>=0)&(g.theta<=2)).all()
    assert not np.allclose(g.theta,1)


def test_ipo_and_explicit_limits():
    b=Ledger()
    step(b,0,[Order(S,100,"entry",130000)],Quote(1030,1030,1000,lower=970,upper=1030))
    assert b.trades[0]["status"]=="limit_up"
    assert limits(S,"2023-04-10",1000,ipo_session=1)==(None,None)
