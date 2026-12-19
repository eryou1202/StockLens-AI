from types import SimpleNamespace
import numpy as np
import pytest

from src.v3.tests.test_tournament import synthetic
from src.v3.exam.data import Action
from src.v3.exam import grading,placebo
from src.v3.routes.panel import Panel
from src.v3.backtest import execution
from src.v3.b_cost_ablation import variants as v
from src.v3.b_cost_ablation.run import parser
from src.v3.b_cost_ablation.evaluation import holm, block_test, verify, changes
from src.v3.b_cost_ablation.random_control import summarize, pools_for
from src.v3.b_cost_ablation.snapshot import identity


def panel():
    p=synthetic()
    p.index_open=p.index
    return Panel(p)


def test_pin_cli():
    assert parser().parse_args([]).placebo is False
    assert parser().parse_args(["--placebo"]).placebo
    with pytest.raises(ValueError):
        identity(dict(snapshot_sha256="old"))


def test_gross_preserves_distribution_and_delayed_exit():
    p=synthetic()
    p.actions[80][p.symbols[0]]=Action(.25,.4)
    p.halt[94:97,0]=True
    a=Panel(p)
    gross=v.gross20(a)
    assert a.valid[73,0]
    assert gross[73,0]==pytest.approx((p.op[97,0]*1.4+.25)/p.op[74,0]-1)
    assert gross[73,0]>a.raw[73,0,1]
    assert np.array_equal(np.isfinite(gross),a.valid)


def test_gross_does_not_pay_entry_dividend():
    p=synthetic()
    p.actions[74][p.symbols[0]]=Action(.25,.4)
    a=Panel(p)
    assert v.gross20(a)[73,0]==pytest.approx(p.op[94,0]/p.op[74,0]-1,abs=1e-6)


def test_gross_ignores_future_rows_at_fit():
    a=panel()
    stream=v.train(a,True)
    b=Panel(a.p.truncate(154))
    assert v.train(b,True)=={t:s for t,s in stream.items() if t<154}


@pytest.mark.parametrize("fen,extra",[(0,0),(500000,350),(1000000,200),(2000000,0)])
def test_minimum_only(fen,extra):
    assert v.incremental(fen)*fen==pytest.approx(extra)


def test_unmodified_replay_and_positive_entries():
    a=panel()
    stream=v.train(a)
    for s in stream.values():
        s.utility=dict.fromkeys(s.ranks,-.01)
    old=execution.replay(a,stream,"E0",200000,0,183)
    base=v.replay(a,stream,"E0",200000,0,183)
    fixed=v.replay(a,stream,"E0",200000,0,183,arm="B3")
    assert old.daily==base.daily and old.trades==base.trades
    assert not fixed.trades and not fixed.bought
    with pytest.raises(ValueError):
        v.replay(a,stream,"E0",200000,0,183,arm="A")


def test_incremental_isolated_and_balanced():
    a=panel()
    stream=v.train(a)
    for s in stream.values():
        s.utility=dict.fromkeys(s.ranks,.002)
    b=v.replay(a,stream,"E1",200000,0,183,arm="B2")
    assert b.bought and verify(a.p,b)==184
    assert not execution.replay(a,stream,"E1",200000,0,183).bought


def test_pools_do_not_change_matches_or_original_bootstrap():
    a=panel()
    stream=v.train(a)
    tape=[]
    b=v.replay(a,stream,"E1",200000,0,183,arm="B3",tape=tape)
    c,x=placebo.simulate(a,tape,200000,.2,310000,{}, {})
    d,y=placebo.simulate(a,tape,200000,.2,310000,pools_for(a,tape),{})
    assert c.trades==d.trades and x==y and b.bought
    r,s,_=changes(b)
    boot=block_test([r-s],20)
    assert boot["p"]==grading.paired_test(b,20)["p"]
    assert holm(dict(a=.01,b=.015,c=.6))==dict(a=.03,b=.03,c=.6)


def test_placebo_reports_median_and_counts_ties():
    paths=[dict(net=x,planned_fen=100,matched_fen=100,exact_fen=100,industry_fen=100,
                errors={},exposure_gap=0) for x in [0,0,.9]]
    r=summarize(paths,.9)
    assert r["difference"]==.9 and r["p"]==.5
    paths[0]["errors"]={"unpriced":1}
    assert not summarize(paths,.9)["valid"]
