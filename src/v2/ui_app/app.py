"""StockLens local research dashboard. Journal operations only."""
from datetime import date
import json
from pathlib import Path
import subprocess
import sys

import streamlit as st

BASE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE))
from src.v2.data_hub.parquet_store import ROOT
from src.v2.ui_app import portfolio_store as portfolio
from src.v2.ui_app.styles import CSS, metric, signed
from src.v2.ui_app.components import weather_banner, stock_card, holdings_panel, performance_panel

PAGES = ["今日行动指南", "今日精选", "我的持仓", "战绩复盘"]


def read(name):
    path = ROOT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def refresh():
    bar = st.progress(0, text="准备更新，本次只同步行情与研究记录")
    cmd = [str(BASE / ".venv/Scripts/python.exe"), "-X", "utf8", "-u", "scripts/v2_daily_pipeline.py"]
    with subprocess.Popen(cmd, cwd=BASE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        log = []
        for line in process.stdout:
            line = line.strip()
            log.append(line)
            if line.startswith("STEP "):
                _, pct, text = line.split(" ", 2)
                bar.progress(int(pct), text=text)
            elif line.startswith(("bars_daily ", "indices_daily ", "basic ")):
                bar.progress(20, text="更新中 · "+line)
        if process.wait():
            st.error("更新未完成，保留上次数据。请检查行情连接和冻结文件。")
            with st.expander("更新详情"):
                st.code("\n".join(log[-8:]))
        else:
            st.session_state["receipt"] = "已更新盘后数据。"
            st.rerun()


def go(page):
    st.session_state["page"] = page


def main():
    st.set_page_config(page_title="StockLens · 投资日记", page_icon="📘", layout="wide")
    st.html(CSS)
    with st.sidebar:
        st.html('<div class="brand">StockLens <b>AI</b></div>')
        st.caption("个人投资研究 · 本地日记")
        total = st.number_input("总投资本金（元）", min_value=1., value=portfolio.capital(), step=1000.,
                                key="money")
        if total != portfolio.capital():
            portfolio.capital(total)
        if st.button("一键盘后更新数据", type="primary", width="stretch"):
            refresh()
        mode = st.segmented_control("工作模式", ["🌱 新手模式","📊 专业研究模式"], default="🌱 新手模式")
        page = st.radio("我的投资日程", PAGES, key="page") if mode!="📊 专业研究模式" else None
        st.divider()
        st.caption("只做研究和记账，不连接券商。价格与仓位均为情景参考，不保证收益。")
    if "receipt" in st.session_state:
        st.success(st.session_state.pop("receipt"))
    bundle = read("app_state/daily_bundle.json")
    if not bundle:
        st.title("从今天的市场开始")
        st.info("暂无盘后数据，请先点击左侧一键盘后更新数据。")
        return
    if mode=="📊 专业研究模式":
        from src.v2.ui_app.components.pro import render
        render()
        return
    lots, sales = portfolio.journal()
    live = portfolio.presentation({x["symbol"] for x in lots + bundle["cards"]}, bundle["date"])
    for card in bundle["cards"]:
        card.update(live[card["symbol"]])
    positions = [portfolio.status(x, portfolio.mark(bundle["quotes"].get(x["symbol"]),live[x["symbol"]]), bundle["sessions"],
                                  date.today().isoformat()) for x in lots]
    for position in positions:
        position.update(live[position["symbol"]])
    alerts = len({r["symbol"] for r in positions if r["color"] != "GREEN"})
    weather = bundle["weather"]
    st.caption(f"收盘数据　{bundle['date']}　 /　 仅供研究　 /　 以实际成交记录为准")
    if (date.today()-date.fromisoformat(bundle["date"])).days > 3:
        st.warning("当前展示历史快照，请先更新行情。")
    if bundle.get("sync", {}).get("failures"):
        st.caption(f"有 {bundle['sync']['failures']} 个标的待核对，已隔离的标的不参与精选。")
    if page == PAGES[0]:
        st.title("今日行动指南")
        weather_banner.render(weather)
        memo = bundle.get("deepseek_briefing",{})
        if memo.get("summary"):
            st.caption("一分钟简报 · " + ("AI" if memo["status"]=="ready" else "规则生成"))
            st.write(memo["summary"])
        for name,key in [("Plan A · 主方案","plan_a"),("Plan B · 候补","plan_b")]:
            if key in bundle:
                plan=bundle[key]
                with st.container(border=True):
                    st.subheader(name)
                    st.write(plan["message"])
                    st.caption(plan["trigger"])
                    for item in plan["items"]:
                        st.write(item["symbol"],item["watch"],"硬止损",item["stop"],"目标",item["target"])
                        st.caption(" · ".join(item["conditions"]))
        value = sum(x["value"] for x in positions)
        left, right = st.columns(2)
        with left:
            metric("持仓市值 · 占本金", f"¥{value:,.0f}　{100*value/total:.1f}%")
        with right:
            metric("持仓浮动盈亏", signed(sum(x["pnl"] for x in positions), " 元"))
        st.subheader("今天按这三步来")
        cols = st.columns(3)
        for i, (title, desc, button, dest) in enumerate([
                ("先检查持仓", f"当前 {alerts} 只持仓触发提醒", "检查卖出提醒", PAGES[2]),
                ("再看候选", "今天只看不买" if weather["signal"]=="RED" else
                 f"{len(bundle['cards'])} 只候选，先看风险再算手数", "查看今日精选", PAGES[1]),
                ("盘后更新与记录", "从左侧更新数据，记下当天的实际成交", "查看我的复盘", PAGES[3])]):
            with cols[i], st.container(border=True):
                st.caption(f"0{i+1}")
                st.subheader(title)
                st.write(desc)
                st.button(button, on_click=go, args=(dest,), width="stretch")
    elif page == PAGES[1]:
        st.title("今日精选")
        if weather["signal"] == "RED":
            st.error("今天建议管住手，可只看不买。")
        if weather["model_health_badge"] == "WARNING":
            st.warning("模型近期状态偏弱，建议暂停参考或极轻仓观察。")
        st.caption("参考区间以当日收盘价估算，止损约 -7%，止盈观察区 +10% 至 +15%。")
        if not bundle["cards"]:
            st.info("今天没有符合条件的候选。")
        cols = st.columns(2)
        for i, card in enumerate(bundle["cards"]):
            with cols[i%2]:
                stock_card.render(card, total, weather["max_position_pct"], positions)
    elif page == PAGES[2]:
        st.title("我的持仓与卖出闹钟")
        holdings_panel.render(positions, bundle, total)
    else:
        st.title("战绩复盘")
        report=read("reports/three_line_backtest.json")
        if report:
            from src.v2.ui_app.components.pro import chart
            chart(report)
            st.caption("以下为原 v2.0 冻结模型复盘")
        performance_panel.render(read("reports/lockbox_report.json"), sales, read("reports/live_track.json"))


if __name__ == "__main__":
    main()

