"""Optional offline supplements, only from the frozen pilot run, via the read-only API."""
import asyncio
import gzip
import json
import sys
from pathlib import Path

from fastapi import FastAPI

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from src.v3.api.export import get
from src.v3.api.router import router

app = FastAPI()
app.include_router(router)
seed = json.loads((BASE / "docs/samples_v3/sample_today.json").read_text(encoding="utf8"))
assert seed['dataset'] == 'pilot'
out = HERE / 'public' / 'snapshots'
out.mkdir(exist_ok=True, parents=True)


async def query(path, **params):
    status, data = await get(app, '/api/v3/' + path, dict(run_id=seed['run_id'], **params))
    if status != 200:
        raise RuntimeError(path, params, data)
    assert data['run_id'] == seed['run_id'] and data['as_of'] == seed['as_of']
    return data


def save(name, value):
    raw = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    (out / (name + '.bin')).write_bytes(gzip.compress(raw.encode(), mtime=0))


async def main():
    today = await query('today', include_market=1)
    save('market', today)
    symbols = {row['symbol'] for row in today['market']['rows']}
    for route in 'ABCD':
        d = await query('today', route=route)
        if route in 'BD':
            save(route, d)
        symbols.update(c['symbol'] for c in d['cards'])
        for capital in (100000, 200000, 300000):
            for execution in ('E0', 'E1', 'E2'):
                if route == 'A' and capital == 200000 and execution == 'E1':
                    continue
                d = await query('ledger', route=route, capital=capital, execution=execution)
                save(f'{route}-{capital}-{execution}', d)
                symbols.update(c['symbol'] for c in d['holdings'])
    for capital in (100000, 200000, 300000):
        for execution in ('E0', 'E1', 'E2'):
            params = dict(capital=capital, execution=execution, limit=500)
            d = await query('lab', **params)
            rows = d['comparisons']
            for start in range(500, max(c['total_orders'] for c in rows), 500):
                page = await query('lab', offset=start, **params)
                for c, part in zip(rows, page['comparisons'], strict=True):
                    assert c['route'] == part['route']
                    c['replay'].extend(part['replay'])
            for c in rows:
                assert len(c['replay']) == c['total_orders']
                symbols.update(o['symbol'] for o in c['replay'])
            save(f'lab-{capital}-{execution}', d)
    for symbol in sorted(symbols - {'600519.SH'}):
        for adjust in ('qfq', 'raw'):
            save(f'{symbol}-{adjust}', await query('stocks/' + symbol, adjust=adjust))
    (out / 'symbols.json').write_text(json.dumps(sorted(symbols)), encoding='utf8')
    print(seed['run_id'], len(symbols), 'symbols')


if __name__ == '__main__':
    asyncio.run(main())
