"""No network or production files are needed by these tests."""
import random
import numpy as np
import pytest
from src.v3.tests.test_b_rank_validation import sample
from src.v3.b_rank_steps.schedule import schedule,assignments
from src.v3.b_rank_steps.engine import run
from src.v3.b_rank_steps.proof import apply_fact,terms
from src.v3.b_rank_validation.rotation import CrossSection
from src.v3.backtest.ledger import Action


def market():
    a,s=sample()
    p=a.p
    for field in ("close","op","ref"):
        getattr(p,field).fill(10)
    p.halt.fill(False)
    p.exit_only=np.zeros_like(p.halt)
    p.adv=np.full_like(p.close,1e8)
    p.st.fill(0)
    p.factor.fill(1.)
    p.actions.clear()
    return a,s


@pytest.mark.parametrize("arm",["S1p0","S1p5","S1p10","S1p15","S2","S3"])
def test_clock_and_exposure(arm):
    a,s=market()
    plans=schedule(a,s,arm,61,140)
    single=arm.startswith("S1")
    offset=int(arm[3:]) if single else 0
    assert list(plans)==list(range(61+offset,141,20 if single else 5))
    assert all(len(q.picks)==(6 if single else 2) for k,q in plans.values())
    nav={}
    one,x,parts=run(a.p,[(61,140,plans)],single,None,{},nav,True)
    assert x[offset]==0 and x[offset+1]>.18
    assert np.allclose(parts.sum(axis=1),.85-x)
    assert not one["holding_errors"] and one["ledger_error_fen"]==0
    assert all(r["purchases"]<=r["start_cash"]+r["income"] for r in one["daily"])
    if not single:
        assert min(x[16:])>.79
        assert nav[61]==2125000
    two,y,_=run(a.p,[(61,140,plans)],single,310000,{},nav)
    repeated,z,_=run(a.p,[(61,140,plans)],single,310000,{},nav)
    assert two==repeated and np.array_equal(y,z)


def test_pending_sale_never_finances_t2_order():
    a,s=market()
    p=a.p
    plans=schedule(a,s,"S1p0",61,106)
    names=p.symbols[6:]
    plans[81]=(0,CrossSection(80,names,{q:("x",1,"M") for q in names},{}))
    p.halt[81,:6]=True
    result,x,_=run(p,[(61,106,plans)],True,None,{}, {},True)
    day=result["daily"][21]
    assert day["sales"]>14_000_000 and 0<day["purchases"]<=day["start_cash"]<4_000_000
    assert x[21]<.2 and not result["daily"][22]["purchases"]


def test_future_auction_does_not_change_names():
    a,s=market()
    before=schedule(a,s,"S2",61,100)
    a.p.op[61:]=1000
    a.p.halt[61:]=True
    s[61:]=s[61:,::-1]
    assert before[61]==schedule(a,s,"S2",61,100)[61]
    live={}
    for t,k,names,old,n in assignments(before,random.Random(310007)):
        live[k]=names
        assert sum(map(len,live.values()))==len({q for ns in live.values() for q in ns})


def test_announcement_cannot_override_print_or_create_settlement():
    p=market()[0].p
    s=p.symbols[0]
    p.terminal_evidence={}
    p.actions[71]={s:Action(delist=True)}
    args=(p,{s:p.days[69]},s,p.days[65],p.days[70],"merger",1000)
    with pytest.raises(ValueError):
        apply_fact(*args)
    p.close[65:,0]=p.op[65:,0]=np.nan
    apply_fact(*args)
    assert p.halt[65:70,0].all() and not p.halt[70:,0].any()
    assert p.actions[70][s].recovery is None and s not in p.actions[71]
    assert p.terminal_evidence[s]==(64,70,1000)


def test_terms_must_be_published_and_independently_supported():
    t="2024年5月3日除权回购每股实派0.50元折算后参考价减0.4897元"
    assert terms(t,"2024-05-03",.5,0,20,19.5103)==(.4897,0.)
    assert terms(t,"2024-05-04",.5,0,20,19.5103) is None
    assert terms(t,"2024-05-03",.5,0,20,19.511) is None


def test_small_star_resize_does_not_prevent_liquidation():
    from src.v3.b_rank_steps.engine import intent
    from src.v3.backtest.ledger import Ledger,Order,Quote
    from types import SimpleNamespace
    s="688101.SH"
    b=Ledger(200000)
    b.step(0,"2024-01-02",{s:Quote(10000,10000,10000)},[Order(s,300,"test",3100000)])
    p=SimpleNamespace(close=np.array([[100.]]),ids={s:0})
    assert intent(p,b,0,[s],[s],6)[1]==[]
    b.pending[s]=Order(s,-100,"resize")
    assert intent(p,b,0,[],[s],6)[1][0].qty==-300 and s not in b.pending


def test_inference_does_not_promote_failed_seeds():
    from src.v3.b_rank_steps.aggregate import eligibility,inference
    assert not eligibility(.95,.05,{},0)
    assert inference(.2,[.1]*200,[])["p"]==pytest.approx(1/201)
    assert inference(.2,[.2]*200,[])["p"]==1
    for args in ((.9499,.04,{},0),(.98,.050001,{},0),(.98,.03,{},1),(.98,.03,{"err":1},0)):
        assert inference(.2,[.1]*200,eligibility(*args))["p"] is None
