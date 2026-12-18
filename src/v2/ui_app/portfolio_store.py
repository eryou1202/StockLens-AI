"""Local journal. No connection to a broker or order routing."""
from contextlib import contextmanager
from datetime import date
from math import isfinite
from pathlib import Path
import sqlite3

from ..data_hub.parquet_store import ROOT, iso
from ..data_hub.symbol_registry import a_share


@contextmanager
def database(root=ROOT):
    path = Path(root) / "portfolio.sqlite"
    path.parent.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(path, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS lots (
            id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, name TEXT NOT NULL,
            entered TEXT NOT NULL, price REAL NOT NULL CHECK(price>0),
            qty INTEGER NOT NULL CHECK(qty>0), stop REAL NOT NULL, target REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS sales (
            id INTEGER PRIMARY KEY, lot INTEGER REFERENCES lots(id),
            sold TEXT NOT NULL, price REAL NOT NULL CHECK(price>0), qty INTEGER NOT NULL CHECK(qty>0));
        CREATE TABLE IF NOT EXISTS prefs (key TEXT PRIMARY KEY, value REAL NOT NULL);
        """)
        with db:
            yield db
    finally:
        db.close()


def capital(value=None, root=ROOT):
    with database(root) as db:
        if value is not None:
            if not isfinite(value) or value <= 0:
                raise ValueError("本金必须大于零")
            db.execute("INSERT OR REPLACE INTO prefs VALUES ('capital',?)", (value,))
        row = db.execute("SELECT value FROM prefs WHERE key='capital'").fetchone()
        return row[0] if row else 100000.


def size(total, price, stop, limit, invested=0., same=0., risk=.015, symbol=""):
    if total <= 0 or not 0 < stop < price or not 0 <= limit <= 100 or not 0 < risk <= .02:
        return dict(hands=0, value=0., loss=0., pct=0.)
    room = max(0., min(total*limit/100-invested, total*.2-same))
    hands = int(min(room/price, total*risk/(price-stop)) // 100)
    if symbol.startswith("68") and hands < 2:
        hands = 0
    value = hands*100*price
    return dict(hands=hands, value=value, loss=hands*100*(price-stop), pct=value/total*100)


def _validate(day, price, qty):
    if iso(day) > date.today().isoformat() or not isfinite(price) or price <= 0:
        raise ValueError("请核对日期和成交价")
    if not isinstance(qty, int) or qty <= 0 or qty % 100:
        raise ValueError("请按100股的整数倍记录")


def buy(symbol, name, entered, price, qty, stop, target, root=ROOT):
    _validate(entered, price, qty)
    if not a_share(symbol) or not 0 < stop < price < target:
        raise ValueError("请核对股票代码、止损线和目标价")
    with database(root) as db:
        return db.execute("INSERT INTO lots(symbol,name,entered,price,qty,stop,target) VALUES(?,?,?,?,?,?,?)",
                          (symbol, name, entered, price, qty, stop, target)).lastrowid


def unlocked(entered, day):
    return iso(day) > iso(entered) and date.fromisoformat(day).weekday() < 5


def sell(lot, day, price, qty, root=ROOT):
    _validate(day, price, qty)
    with database(root) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("""SELECT entered,qty-COALESCE((SELECT SUM(qty) FROM sales WHERE lot=?),0)
                            FROM lots WHERE id=?""", (lot, lot)).fetchone()
        if not row or not unlocked(row[0], day) or qty > row[1]:
            raise ValueError("不符合 T+1 或超过可卖数量")
        return db.execute("INSERT INTO sales(lot,sold,price,qty) VALUES(?,?,?,?)",
                          (lot, day, price, qty)).lastrowid


def undo(table, record, root=ROOT):
    if table not in {"sales", "lots"}:
        raise ValueError("invalid journal type")
    with database(root) as db:
        if table == "lots" and db.execute("SELECT 1 FROM sales WHERE lot=?", (record,)).fetchone():
            raise ValueError("请先核对已有的卖出记录")
        db.execute(f"DELETE FROM {table} WHERE id=?", (record,))


def journal(root=ROOT):
    with database(root) as db:
        lots = db.execute("""SELECT l.*,l.qty-coalesce(sum(s.qty),0) AS remaining
            FROM lots l LEFT JOIN sales s ON l.id=s.lot GROUP BY l.id HAVING remaining>0""").fetchall()
        sales = db.execute("""SELECT s.*,l.symbol,l.name,l.entered,l.stop,l.target,l.price AS cost,
            (s.price-l.price)*s.qty AS pnl FROM sales s JOIN lots l ON l.id=s.lot
            ORDER BY s.sold DESC,s.id DESC""").fetchall()
    return [dict(r) for r in lots], [dict(r) for r in sales]


def status(lot, quote, sessions, today):
    current = (quote or {}).get("close")
    price = current or lot["price"]
    age = sum(lot["entered"] <= d <= today for d in sessions)
    pnl = (price - lot["price"]) * lot["remaining"]
    if not current or quote.get("stale") or quote.get("suspended"):
        color, text = "YELLOW", "行情缺失或停牌，先核实"
    elif price <= lot["stop"] or quote.get("weak") or (age >= 5 and pnl <= 0):
        color, text = "RED", "触及止损或走势偏弱，考虑卖出"
    elif price >= lot["target"] * .98 or (age >= 5 and pnl > 0):
        color, text = "YELLOW", "接近目标或观察期满，考虑分批止盈"
    else:
        color, text = "GREEN", "继续持有，观察风险线"
    return dict(**lot, color=color, action=text, days=age, current=price, pnl=pnl,
                value=price*lot["remaining"], unlocked=unlocked(lot["entered"], today))


from ..data_hub.providers.realtime import RealtimeQuoteService

quotes_service = RealtimeQuoteService(ttl=20)


def presentation(symbols, day):
    """Volatile view only. Never feed these fields to Store or the model."""
    try:
        data = quotes_service.get(list(symbols))
    except Exception:
        data = {}
    out = {}
    for symbol in symbols:
        q = data.get(symbol)
        live = q and q.is_realtime and not q.is_stale and q.latest_price and q.latest_price>0
        out[symbol] = dict(quote_mode="realtime" if live else "close",
                           quote_time=q.quote_time if live else day,
                           realtime_price=q.latest_price if live else None,
                           realtime_change=q.pct_chg/100 if live and q.pct_chg is not None else None)
    return out


def mark(quote, fields):
    if fields.get("realtime_price"):
        return dict(quote or {}, close=fields["realtime_price"], stale=False)
    return quote


def display_mode(fields):
    if fields.get("realtime_price"):
        change = fields["realtime_change"]
        suffix = f"{change:+.2%}" if change is not None else ""
        return f"实时报价 ¥{fields['realtime_price']:.2f}  {suffix}  ·  {fields['quote_time']}"
    return "收盘快照 · " + str(fields.get("quote_time", ""))

