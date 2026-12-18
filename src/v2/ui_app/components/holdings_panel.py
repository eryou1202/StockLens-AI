from datetime import date

import streamlit as st
from ..portfolio_store import display_mode

from ..portfolio_store import sell, undo
from ..styles import metric, signed, badge
from .stock_card import news


def render(positions, bundle, total):
    value = sum(x["value"] for x in positions)
    pnl = sum(x["pnl"] for x in positions)
    cap = bundle["weather"]["max_position_pct"]
    cols = st.columns(3)
    with cols[0]:
        metric("当前持仓市值", f"¥{value:,.2f}")
    with cols[1]:
        rate = 100*pnl/(value-pnl) if value > pnl else 0.
        metric("浮动盈亏 · 未计费用", signed(pnl, " 元") + " " + signed(rate, "%"))
    with cols[2]:
        metric("总仓位 / 天气上限", f"{100*value/total:.1f}% / {cap}%")
    if value > total*cap/100:
        st.warning("总仓位超过天气上限，请优先核对风险。")
    if not positions:
        st.info("暂无持仓。在今日精选卡下方可记录已完成的买入。")
    for x in sorted(positions, key=lambda r: ["RED","YELLOW","GREEN"].index(r["color"])):
        with st.container(border=True):
            st.caption(display_mode(x))
            st.html(badge(x["color"], x["action"]))
            st.subheader(f"{x['name']} · {x['symbol']}　{x['remaining']} 股")
            st.write(f"买入 ¥{x['price']:.2f}　当前参考 ¥{x['current']:.2f}　已持有 {x['days']} 个交易日")
            st.html("浮动盈亏　" + signed(x["pnl"], " 元"))
            if not x["unlocked"]:
                st.warning("🔒 A 股 T+1 限制或非交易日，请等下一个可交易日开盘后再核实。")
            st.progress(min(1., max(0., (x["current"]-x["stop"])/(x["target"]-x["stop"]))),
                        text=f"止损 ¥{x['stop']:.2f}　→　当前 ¥{x['current']:.2f}　→　目标 ¥{x['target']:.2f}")
            if x["symbol"] in bundle["briefings"]:
                news(bundle["briefings"][x["symbol"]])
            key = str(x["id"])
            with st.expander("记录卖出 · 全部或部分"):
                price = st.number_input("实际卖出价", min_value=.01, value=float(x["current"]), step=.01,
                                        key="sale"+key)
                lots = st.number_input("卖出手数", 1, x["remaining"]//100, x["remaining"]//100, key="sell"+key)
                if st.button("记录卖出", disabled=not x["unlocked"], key="done"+key):
                    sell(x["id"], date.today().isoformat(), price, lots*100)
                    st.rerun()
            if x["remaining"] == x["qty"]:
                with st.expander("更正误记"):
                    confirm = st.checkbox("确认撤销这条本地买入记录", key="confirm"+key)
                    if st.button("撤销记录", disabled=not confirm, key="undo"+key):
                        undo("lots", x["id"])
                        st.rerun()

