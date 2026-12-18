import asyncio
import json
from pathlib import Path

from src.v3.api import market
from src.v3.api.export import get
from src.v2.api.app import app


def test_market_is_optional_and_scoped_to_pilot(monkeypatch):
    seed = Path(__file__).resolve().parents[3] / 'docs/samples_v3/sample_today.json'
    run = json.loads(seed.read_text(encoding='utf8'))['run_id']
    monkeypatch.setattr(market, 'display_names', lambda: {'600519.SH': '贵州茅台'})
    status, default = asyncio.run(get(app, '/api/v3/today', {'run_id': run}))
    assert status == 200 and default.get('market') is None
    status, data = asyncio.run(get(app, '/api/v3/today', {'run_id': run, 'include_market': 1}))
    assert status == 200 and data['cards'] == default['cards']
    rows = data['market']['rows']
    assert len(rows) == len({r['symbol'] for r in rows}) == 120
    assert data['market']['states']['D'] == 'missing_industry'
    assert all(r['scores']['D'] is None for r in rows)
    row = next(r for r in rows if r['symbol'] == '600519.SH')
    assert row['name'] == '贵州茅台'
    assert any(r['name'] is None for r in rows)
    assert row['atr_pct'] > 0 and row['amount20'] > 0


def test_missing_chain_no_raw_returns_or_stale_price():
    data = [dict(close=20, high=21, low=19, amount=500, event_factor=1, date='2024-12-31')
            for _ in range(21)]
    assert market.summarize(data, '2025-01-02') == {}
    row = market.summarize(data, '2024-12-31')
    assert row['change5'] == row['change20'] == 0 and row['atr_pct'] == .1
    data[-1]['event_factor'] = None
    assert market.summarize(data, '2024-12-31') == dict(close=20, amount20=500)
