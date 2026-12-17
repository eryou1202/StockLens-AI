"""DEV-only selection and immutable one-shot evaluation artifacts."""
from dataclasses import asdict
from datetime import date
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn

from ..data_hub.parquet_store import CUTOFF, ROOT, atomic, iso, now, save_json
from .backtest import Rules, ic_report, ic_series, replay
from .features import features, load
from .labels import folds, labels, mature
from .models import Ensemble, robust_weight

LOCK = "models/v2_locked"
REPORT = "reports/lockbox_report"
ENGINE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(root):
    # Deliberately enumerate only dev directories, never the parent partitions.
    dev = [p for name in ("bars_daily", "indices_daily")
           for p in (root / name / "dev").glob("year=*.parquet")]
    code = [*ENGINE.glob("*.py"), ENGINE.parent / "data_hub/parquet_store.py",
            ENGINE.parents[2] / "scripts/v2_train_and_eval.py"]
    return dict(dev={str(p.relative_to(root)): digest(p) for p in dev},
                code={p.name: digest(p) for p in code},
                versions=[lightgbm.__version__, sklearn.__version__, pd.__version__, np.__version__])


def blind_files(root):
    return {str(p.relative_to(root)): digest(p) for name in ("bars_daily", "indices_daily")
            for p in (root / name / "blind").glob("year=*.parquet")}


def train(root=ROOT):
    root = Path(root)
    locked = root / LOCK
    if locked.exists() or (root / "reports/lockbox.started").exists():
        raise FileExistsError("已冻结，禁止覆盖模型或在盲测后重新选择参数")
    snapshot = inputs(root)
    p = load(CUTOFF, root)
    if p.days[-1] != CUTOFF:
        raise ValueError("开发集未覆盖冻结日")
    x, y = features(p), labels(p)
    valid = y.target.notna().to_numpy()
    rows, out = [], []
    for start, end in folds(p.days):
        mask = mature(x.index, p.days, start) & valid
        # All validation labels must also mature inside DEV.
        test = (p.i >= start) & (p.i < end) & valid
        if not test.any():
            raise ValueError("DEV fold lacks mature validation labels")
        model = Ensemble().fit(x.loc[mask], y.target.loc[mask])
        predictions = model.components(x.loc[test])
        stats = {}
        for name in predictions:
            ic = ic_series(predictions[name], y.target.loc[test])
            if not ic:
                raise ValueError(f"DEV {name} lacks measurable RankIC")
            stats[name] = float(np.mean(list(ic.values())))
        rows.append(dict(train_last=p.days[p.i[mask].max()], mature_through=p.days[p.i[mask].max()+10],
                         validation_start=p.days[start], validation_last=p.days[p.i[test].max()],
                         train_n=int(mask.sum()), validation_n=int(test.sum()), **stats))
        out.append(predictions)
    weight = robust_weight([(r["ridge"], r["tree"]) for r in rows])
    oof = pd.concat(out)
    cv = ic_report(weight * oof.ridge + (1 - weight) * oof.tree, y.loc[oof.index])
    mask = mature(x.index, p.days, len(p.days)) & valid
    model = Ensemble(weight).fit(x.loc[mask], y.target.loc[mask])
    if snapshot != inputs(root):
        raise RuntimeError("DEV 输入发生变化，取消冻结")
    locked.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=locked.parent) as tmp:
        stage = Path(tmp) / "locked"
        stage.mkdir()
        joblib.dump(model, stage / "model.joblib", compress=3)
        manifest = dict(frozen_at=now(), cutoff=CUTOFF, inputs=snapshot,
                        model_sha256=digest(stage / "model.joblib"), rules=asdict(Rules()),
                        ridge_weight=weight, lightgbm_weight=1-weight, columns=model.columns,
                        train_rows=int(mask.sum()), train_last=p.days[p.i[mask].max()],
                        folds=rows, dev_ic=cv, primary="Top10 net minus CSI300",
                        ridge_alpha=model.ridge.alpha, lightgbm=model.tree.get_params())
        save_json(stage / "manifest.json", manifest)
        stage.rename(locked)
    return {k: manifest[k] for k in ("ridge_weight", "train_rows", "train_last", "folds", "columns")}


def frozen(root):
    folder = root / LOCK
    file = folder / "model.joblib"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["inputs"] != inputs(root) or manifest["cutoff"] != CUTOFF
            or manifest["model_sha256"] != digest(file) or manifest["rules"] != asdict(Rules())):
        raise RuntimeError("模型、开发数据、环境或代码与冻结记录不一致")
    return joblib.load(file), manifest


def markdown(report):
    def percent(v):
        return "无样本" if v is None else f"{v:.2%}"

    def number(v):
        return "无样本" if v is None else f"{v:.4f}"

    lines = ["# StockLens v2 样本外回放", "",
             f"{report['start']} 至 {report['end']}，共 {report['sessions']} 个交易日。",
             "", f"**主检验 Top10 · {report['verdict']}**", "",
             "净超额为组合扣费后累计收益减沪深300同期收益。换手率按每日双边成交额除以期初净值的两倍计算。",
             "", "|组合|净收益|沪深300|净超额|最大回撤|日均换手|已平仓胜率|未平仓批次|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, b in report["portfolios"].items():
        vals = [percent(b[f]) for f in ("net", "benchmark", "excess", "max_drawdown",
                                         "daily_turnover", "win_rate")]
        lines.append(f"|Top{k}|" + "|".join(vals) + f"|{b['open_lots']}|")
    lines.extend(["", "## 排名质量", "", "ICIR 为日度 RankIC 均值除以样本标准差，未年化。"])
    for h, info in report["ic"].items():
        lines.extend(["", f"- {h} 日 RankIC 均值 {number(info['mean'])}，ICIR {number(info['icir'])}，"
                      f"成熟样本 {info['n']} 天。"])
        for m, ic in info["monthly"].items():
            lines.append(f"  - {m} 平均 RankIC {number(ic)}")
    lines.extend(["", "## Top10 近期表现", ""])
    for n, v in report["portfolios"]["10"]["novice"].items():
        avg = v["average_trade_pct"]
        win = v["win_pct"]
        lines.append(f"- 近 {n} 日，实际 {v['days']} 日，平仓 {v['trades']} 笔，"
                     f"笔均 {percent(None if avg is None else avg/100)}，"
                     f"胜率 {percent(None if win is None else win/100)}，"
                     f"跑赢沪深300 {v['excess_pct']:.2f} 个百分点，{v['health']}。")
    lines.extend(["", "## 口径与限制", "", *["- " + note for note in report["notes"]]])
    return "\n".join(lines) + "\n"


def lockbox(root=ROOT):
    root = Path(root)
    reports = root / "reports"
    marker = reports / "lockbox.started"
    base = root / REPORT
    if marker.exists() or base.with_suffix(".json").exists() or base.with_suffix(".md").exists():
        raise FileExistsError("盲测已启动或已完成，禁止重复回放")
    model, manifest = frozen(root)
    snapshot = blind_files(root)
    p = load(date.today().isoformat(), root)
    begin = p.days.get_loc(CUTOFF) + 1
    if len(p.days) - begin < 11:
        raise ValueError("盲测交易日不足，尚未启动")
    reports.mkdir(parents=True, exist_ok=True)
    with marker.open("x", encoding="utf-8") as f:
        json.dump({"started_at": now(), "model": manifest["model_sha256"],
                   "blind_files": snapshot, "end": p.days[-1]}, f)
    x = features(p)
    # The first lockbox open uses the last DEV close; label metrics start inside lockbox.
    scores = model.predict(x.loc[p.i >= begin - 1])
    portfolios = {str(k): replay(p, scores, begin, k, Rules(**manifest["rules"])) for k in (5, 10, 20)}
    y = labels(p)
    inside = scores.index.get_level_values("date") > CUTOFF
    ic = ic_report(scores.loc[inside], y)
    primary = portfolios["10"]
    verdict = "🔴 WARNING · 未取得正净超额" if primary["excess"] <= 0 else "本期净超额为正，持续性待验证"
    if not primary["trades"]:
        verdict = "🔴 WARNING · 无平仓样本，无法验证"
    report = dict(start=p.days[begin], end=p.days[-1], sessions=len(p.days)-begin,
                  model=manifest["model_sha256"], rules=manifest["rules"], verdict=verdict,
                  blind_files=snapshot,
                  portfolios=portfolios, ic=ic, generated_at=now(),
                  notes=["固定模型，不在盲测期再训练。Top10 为主检验，Top5、Top20 仅用于对照。",
                         "前一日评分，次日开盘尝试买入。每日投入净值的五分之一，分批持有，未成交部分留现金。",
                         "收盘确认止盈止损，次日开盘执行。到期收盘卖出，跌停或停牌顺延。",
                         "末日未平仓按最后有效收盘估值，未扣未发生的平仓费用。缺失行情可能造成估值滞后。",
                         "使用前复权价格与板块比例近似涨跌停，无法还原精确限价、排队、特殊交易日或退市清算。",
                         "当前数据源未提供历史行业快照及精确上市日，使用60个交易日历史作为预热。",
                         "盲测只能说明该样本的表现，重叠持有期与有限样本不支持收益保证。"])
    if manifest["inputs"] != inputs(root) or snapshot != blind_files(root):
        raise RuntimeError("回放期间数据发生变化，禁止发布结果")
    md = markdown(report)
    atomic(base.with_suffix(".md"), lambda path: path.write_text(md, encoding="utf-8"))
    save_json(base.with_suffix(".json"), report)
    return dict(verdict=verdict, top10_excess=primary["excess"], report=str(base.with_suffix(".md")))


def infer(day, root=ROOT, top=20):
    root = Path(root)
    day = iso(day)
    model, manifest = frozen(root)
    if day > CUTOFF and not (root / REPORT).with_suffix(".json").exists():
        raise PermissionError("盲测报告完成前禁止查看盲测期信号")
    p = load(day, root)
    if p.days[-1] != day or day > date.today().isoformat():
        raise ValueError("指定日期没有收盘数据")
    x = features(p)
    x = x.loc[p.i == len(p.days)-1]
    if x.empty:
        raise ValueError("当日无可用候选")
    # Match the ledger: take Top K first and never backfill a filtered slot.
    score = model.predict(x).sort_values(ascending=False, kind="stable").head(top)
    ranks = {key: rank for rank, key in enumerate(score.index, 1)}
    score = score[p.r5.loc[day, score.index.get_level_values("symbol")].le(Rules().max_run + 1e-10).to_numpy()]
    reasons = model.explain(x.loc[score.index]) if len(score) else []
    result = dict(date=day, model=manifest["model_sha256"], in_sample=day <= CUTOFF,
                  candidates=[dict(symbol=key[1], rank=ranks[key], score=float(value), **why)
                              for (key, value), why in zip(score.items(), reasons, strict=True)])
    save_json(root / "signals" / f"{day}.json", result)
    return result

