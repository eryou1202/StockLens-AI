"""Read-only public ETF tick overlay. No writes to the research tape."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile
from threading import Lock
import time
import re

import requests

from ..api.release import DATA
from ..etf.data import NAMES

# No proxy across indices, bond maturities or cash products.
GROUPS = {
    "沪深300": "510300.SH 510310.SH 510330.SH 159919.SZ",
    "上证红利": "510880.SH",
    "中证红利": "515080.SH 515180.SH",
    "中证红利低波动": "512890.SH",
    "纳斯达克100": "513100.SH 513300.SH 159941.SZ",
    "标普500": "513500.SH 513650.SH 159612.SZ",
    "黄金现货 Au99.99": "518880.SH 518800.SH",
    "上证5年期国债": "511010.SH",
    "上证10年期国债": "511260.SH",
    "中证短融": "511360.SH",
    "银华日利货币基金": "511880.SH",
    "中证500": "510500.SH 512500.SH",
    "中证1000": "512100.SH 560010.SH",
    "创业板指": "159915.SZ 159952.SZ",
    "恒生指数": "159920.SZ 513600.SH",
    "恒生科技": "513180.SH 513130.SH",
}
INDEX = {s:k for k,group in GROUPS.items() for s in group.split()}
TZ = timezone(timedelta(hours=8))
LOCK = Lock()
URL = 'https://push2.eastmoney.com/api/qt/ulist.np/get'
TTL = 90
LIMIT = 30


def clock():
    return datetime.now(TZ)


def location():
    return Path(os.getenv('STOCKLENS_QUOTES_DIR',str(DATA.parent/'v4_operations'/'quotes')))/'latest.json'


def positive(v):
    try:
        x=Decimal(str(v))
        if x.is_finite() and Decimal('0.0001')<=x<=Decimal('100000'):
            return x
    except InvalidOperation:
        pass
    return None


def parse(payload, now):
    if payload.get('rc')!=0 or not isinstance(payload.get('data',{}).get('diff'),list):
        raise ValueError('行情服务拒绝请求')
    found={}
    for row in payload['data']['diff']:
        code=row['f12']+{0:'.SZ',1:'.SH'}[row['f13']]
        if code not in INDEX or code in found:
            raise ValueError('证券标识不一致')
        ts=row.get('f124')
        px=positive(row.get('f2'))
        if not px or not isinstance(ts,int) or not now.timestamp()-7*86400<=ts<=now.timestamp():
            continue
        stamp=datetime.fromtimestamp(ts,TZ)
        # f124 can be refreshed after settlement. Such rows are display only.
        if stamp.weekday()>=5 or not '09:15'<=stamp.strftime('%H:%M')<='19:00':
            continue
        value=positive(row.get('f441')) if not row.get('provider') else None
        reference=positive(row.get('f18'))
        if not reference or abs(px-reference)>reference*Decimal('0.205'):
            continue
        amt=row.get('f6')
        turnover=amt if type(amt) in (int,float) and 0<amt<1e13 else 0
        found[code]=dict(name=str(row.get('f14') or NAMES.get(code,code))[:36],provider=row.get('provider','东方财富'),
                         timestamp=ts,price=str(px),iopv=str(value) if value else None,
                         turnover=turnover,reference=str(reference))
    if not found:
        raise ValueError('无有效报价')
    return found


def download(url,origin,start):
    with requests.get(url,headers={'Referer':origin},
                      timeout=(1.5,3.5),allow_redirects=False,stream=True) as resp:
        resp.raise_for_status()
        raw=bytearray()
        for part in resp.iter_content(8192):
            if len(raw)+len(part)>262144 or time.monotonic()-start>7:
                raise ValueError('行情响应超限')
            raw.extend(part)
    return bytes(raw)


def fetch():
    start=time.monotonic()
    result={}
    # Prioritize liquid core ETFs. An unavailable value never crosses providers.
    core=['510300.SH','513500.SH','518880.SH']
    for batch in (core,[s for s in INDEX if s not in core]):
        ids=','.join(('1.' if s.endswith('SH') else '0.')+s[:6] for s in batch)
        url=URL+'?secids='+ids+'&fields=f2,f3,f12,f13,f14,f124,f441,f442,f18,f6&fltt=2&invt=2'
        try:
            payload=json.loads(download(url,'https://quote.eastmoney.com/',start))
            allowed=parse(payload,clock())
            for r in payload['data']['diff']:
                s=r['f12']+('.SH' if r['f13'] else '.SZ')
                if s in allowed and s in batch:
                    result[s]=r
        except (requests.RequestException,ValueError,KeyError,TypeError,AttributeError,OverflowError):
            break
        if time.monotonic()-start>3:
            break
        if batch is core:
            time.sleep(.45)
    need=[s for s in INDEX if s not in result]
    if need and time.monotonic()-start<7:
        url='https://hq.sinajs.cn/list='+','.join(s[-2:].lower()+s[:6] for s in need)
        try:
            raw=download(url,'https://finance.sina.com.cn/',start).decode('gb18030')
            for exchange,code,body in re.findall(r'hq_str_(sh|sz)(\d{6})="([^"]*)"',raw):
                s=code+'.'+exchange.upper()
                v=body.split(',')
                if s not in need or len(v)<32:
                    continue
                dt=datetime.strptime(v[30]+' '+v[31],'%Y-%m-%d %H:%M:%S').replace(tzinfo=TZ)
                result[s]=dict(f12=code,f13=int(exchange=='sh'),f2=v[3],f18=v[2],f14=v[0],
                               f6=float(v[9]),f124=int(dt.timestamp()),provider='新浪 · 仅报价')
        except (requests.RequestException,ValueError,OverflowError):
            pass
    return json.dumps(dict(rc=0,data=dict(diff=list(result.values()))),allow_nan=False).encode()


def cached():
    try:
        data=json.loads(location().read_bytes())
        if (isinstance(data.get('checked'),(int,float)) and 0<data['checked']<4102444800
                and data['sha256']==sha256(data['raw'].encode()).hexdigest()):
            return data
    except (OSError,ValueError,TypeError,KeyError,AttributeError):
        pass
    return {}


def refresh():
    with LOCK:
        now=clock()
        old=cached()
        if 0<=now.timestamp()-old.get('checked',0)<LIMIT:
            return dict(limited=True,**view())
        try:
            raw=fetch()
            now=clock()
            parse(json.loads(raw),now)
            result=dict(raw=raw.decode('utf8'),error=None)
        except (requests.RequestException,ValueError,KeyError,TypeError,AttributeError,OverflowError):
            result=dict(raw=old.get('raw',''),error='获取失败或响应未通过校验')
        result.update(checked=now.timestamp(),sha256=sha256(result['raw'].encode()).hexdigest())
        path=location()
        path.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            f.write(json.dumps(result).encode())
        os.replace(f.name,path)
        return dict(limited=False,**view())


def trading(t):
    hhmm=t.strftime('%H:%M:%S')
    return t.weekday()<5 and ('09:30:00'<=hhmm<='11:30:00' or '13:00:00'<=hhmm<'15:00:00')


def classify(px,nav):
    price,unit=positive(px),positive(nav)
    if not price or not unit:
        return 'unknown',None
    level='red' if price>unit*Decimal('1.02') else 'yellow' if price>=unit*Decimal('1.01') else 'green'
    return level,float(price/unit-1)


def view():
    data=cached()
    now=clock()
    stamp=data.get('checked')
    try:
        rows=parse(json.loads(data['raw']),now)
    except (ValueError,KeyError,TypeError,AttributeError,OverflowError):
        rows={}
    reason=data.get('error') or ('尚未刷新' if not rows else '休市时段' if not trading(now) else '')
    result={}
    for s,index in INDEX.items():
        row=rows.get(s,{})
        tick=datetime.fromtimestamp(row['timestamp'],TZ) if row else None
        live=bool(not reason and tick and trading(tick) and tick.date()==now.date()
                  and 0<=now.timestamp()-row['timestamp']<=TTL and stamp and
                  0<=now.timestamp()-stamp<=TTL and row['turnover'])
        state,rate=classify(row.get('price'),row.get('iopv')) if live else ('unknown',None)
        result[s]=dict(symbol=s,index=index,name=row.get('name',NAMES.get(s,s)),provider=row.get('provider'),
            observed=tick.strftime('%Y-%m-%d %H:%M:%S') if tick else None,
            price=float(row['price']) if row else None,live=live,
            reference=float(row['reference']) if live and row['reference'] else None,
            iopv=float(row['iopv']) if state!='unknown' else None,premium=rate,state=state,
            amount=row.get('turnover',0),reason='' if rate is not None else
            (reason or ('未提供有效 IOPV' if live else '报价缺失、未成交或超时')))
    expiry=min((int(TTL-(now-datetime.fromisoformat(x['observed']).replace(tzinfo=TZ)).total_seconds())
                for x in result.values() if x['live']),default=None)
    return dict(rows=result,source='东方财富 · IOPV 参考值 / 新浪 · 备用报价',ttl=TTL,expires=expiry,
                checked=datetime.fromtimestamp(stamp,TZ).strftime('%Y-%m-%d %H:%M:%S') if stamp else None,
                observed=max((x['observed'] for x in result.values() if x['observed']),default=None),
                reason=reason,sha256=data.get('sha256'),active=sum(x['live'] for x in result.values()),
                priced=sum(x['premium'] is not None for x in result.values()))


def guard(symbol,quotes):
    own=quotes['rows'][symbol]
    alt=None
    if own['state']=='red':
        matches=[q for q in quotes['rows'].values() if q['symbol']!=symbol and q['index']==own['index']
                 and q['state']=='green' and q['live'] and q['amount']>0
                 and abs((datetime.fromisoformat(q['observed'])-datetime.fromisoformat(own['observed'])).total_seconds())<=30]
        if matches:
            best=min(matches,key=lambda q:(q['premium'],-q['amount'],q['symbol']))
            alt={k:best[k] for k in ('symbol','name','price','premium','index','observed')}
    return dict(**own,alternative=alt,blocked=own['state']=='red')


def protect(orders,quotes):
    return [dict(o,guard=guard(o['symbol'],quotes) if o['side']=='buy' else None) for o in orders]
