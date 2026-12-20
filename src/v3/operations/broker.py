"""Only normalized, confirmed records enter the book. No source file is stored."""
import base64
import csv
import io
import re
import zipfile
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from datetime import datetime, date
from functools import lru_cache
import unicodedata
from .engine import NAMES, tape, gross
from ..api import release


def scaled(x, scale=100, signed=False):
    try:
        n=Decimal(str(x).strip().replace(',','').replace('￥',''))*scale
        if not n.is_finite() or abs(n)>10**13 or (not signed and n<0) or (scale==1 and int(n)!=n):
            raise ValueError
        return int(n.quantize(Decimal(1),ROUND_HALF_UP))
    except (InvalidOperation,ValueError,OverflowError):
        raise ValueError('数值错误，请核对价格、金额和整数份数') from None


@lru_cache(maxsize=1)
def stocks():
    meta,a=release.panel(tape().rid)
    if meta['days']!=tape().days:
        raise ValueError('股票日历未对齐')
    return dict(zip(meta['symbols'],range(len(meta['symbols'])))), a['close']


def symbol(value):
    code=str(value).strip().upper().lstrip("'")
    m=re.fullmatch(r'(SH|SZ)?(\d{1,6})(?:\.0)?(?:\.(SH|SZ))?',code)
    if not m:
        raise ValueError('无法识别证券代码 '+code[:18])
    digits=m[2].zfill(6)
    s=digits+'.'+(m[1] or m[3] or ('SH' if digits[0] in '569' else 'SZ'))
    if s not in NAMES and s not in stocks()[0]:
        raise ValueError('发布清单没有该标的 '+s)
    return s


def day(x):
    if isinstance(x,(datetime,date)):
        return x.strftime('%Y-%m-%d')
    text=str(x).strip().replace('/','-').replace('.','-')
    try:
        return datetime.strptime(text.split()[0],'%Y-%m-%d' if '-' in text else '%Y%m%d').date().isoformat()
    except (ValueError,IndexError):
        raise ValueError('日期格式错误') from None


def record(a,trade=False):
    s=symbol(a['symbol'])
    n=scaled(a['shares'],1)
    p=scaled(a['price'],1000)
    if not n or (trade and not p) or n>10**9 or p>10**8:
        raise ValueError('无效数量或价格')
    result=dict(symbol=s,shares=n,price=p)
    if not trade:
        return result
    side=str(a['side']).strip().upper()
    if side not in ('BUY','SELL','证券买入','证券卖出','买','卖','买入','卖出','基金买入','基金卖出'):
        raise ValueError('仅接受明确的买入、卖出方向')
    amount=gross(p,n)
    if a.get('amount') not in ('',None):
        actual=abs(scaled(a['amount'],signed=True))
        if abs(actual-amount)>1:
            raise ValueError('成交金额和价格乘份数不符，请使用逐笔成交价')
        amount=actual
    costs={key:scaled(a.get(key) or 0) for key in ('fee','tax','transfer','other')}
    return dict(**result,side='buy' if side in ('BUY','证券买入','买','买入','基金买入') else 'sell',
                day=day(a['day']),amount=amount,**costs,fee_known=a.get('fee') not in (None,''),
                ticket=str(a.get('ticket') or '').strip()[:80])


FIELDS={
 'symbol':'证券代码 股票代码 基金代码 代码 symbol',
 'shares':'股份余额 证券数量 股票余额 持仓数量 证券余额 持仓余额 当前持仓 持仓股数 总持仓 股数 成交数量 成交股数 份额 数量 shares',
 'price':'成本价 成本价格 持仓成本价 成本单价 买入均价 均价 成交均价 成交价格 成交价 价格 price avg_cost',
 'day':'日期 交易日期 发生日期 成交日期 day date',
 'side':'买卖方向 交易方向 业务名称 买卖标志 操作 业务类型 方向 买卖 交易类别 side',
 'amount':'成交金额 交易金额 发生金额不含费 amount',
 'fee':'佣金 手续费 交易佣金 fee commission',
 'tax':'印花税 tax','transfer':'过户费 transfer','other':'其他费 杂费 other','ticket':'成交编号 成交序号 ticket'
}


def table(name,content):
    if len(content)>4_200_000:
        raise ValueError('仅支持 3 MB 内的文件')
    data=base64.b64decode(content,validate=True)
    if name.lower().endswith('.csv'):
        try:
            txt=data.decode('utf-8-sig')
        except UnicodeError:
            txt=data.decode('gb18030')
        return list(csv.reader(io.StringIO(txt),delimiter='\t' if '\t' in txt[:150] else ','))
    if not name.lower().endswith('.xlsx'):
        raise ValueError('请上传 CSV 或 XLSX')
    from openpyxl import load_workbook
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sum(x.file_size for x in z.infolist())>24_000_000 or len(z.infolist())>300:
            raise ValueError('工作簿过大')
    wb=load_workbook(io.BytesIO(data),read_only=True,data_only=True,keep_links=False)
    try:
        ws=wb.worksheets[0]
        if (ws.max_column or 0)>96 or (ws.max_row or 0)>5100:
            raise ValueError('请精简工作表')
        return [list(r) for r in ws.iter_rows(values_only=True,max_col=ws.max_column or 96,max_row=ws.max_row or 5100)]
    finally:
        wb.close()


def parse(name,content):
    try:
        rows=table(name,content)
    except Exception as exc:
        raise ValueError('文件解析失败，请检查格式、表格大小和编码') from exc
    for start,row in enumerate(rows[:12]):
        names=[re.sub(r'\(.*?\)|\s','',unicodedata.normalize('NFKC',str(c))).lower() for c in row]
        fields={key:next(i for i,v in enumerate(names) if v in group.split())
                for key,group in FIELDS.items() if any(v in group.split() for v in names)}
        if {'symbol','shares','price'}<=fields.keys():
            break
    else:
        raise ValueError('至少需要证券代码、份额和成本价或成交价')
    trade='side' in fields
    if trade and 'day' not in fields or not trade and '成交' in ''.join(names):
        raise ValueError('交割单需要方向和成交日期')
    seen=set()
    data=[]
    for i,row in enumerate(rows[start+1:],start+2):
        if not any(str(x or '').strip() for x in row):
            continue
        try:
            a=record({k:row[j] if j<len(row) else None for k,j in fields.items()},trade)
            key=(a['day'],a['ticket']) if trade and a['ticket'] else tuple(a.values()) if trade else a['symbol']
            if key in seen:
                raise ValueError('重复行，逐笔成交请提供唯一成交编号')
            seen.add(key)
            data.append(a)
        except ValueError as exc:
            raise ValueError(f'第 {i} 行 · {exc}') from exc
    if not 0<len(data)<=5000:
        raise ValueError('请导入 1 至 5000 行')
    if trade:
        data.sort(key=lambda a:a['day'])
    return dict(kind='trade' if trade else 'holding',fields={k:names[j] for k,j in fields.items()},rows=data)
