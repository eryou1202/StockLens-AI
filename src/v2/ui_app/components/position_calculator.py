from datetime import date
import streamlit as st

from ..portfolio_store import buy, size


def render(card, total, cap, positions):
    s = card["symbol"]
    with st.expander("算算买几手 / 准备买入"):
        st.caption("第 3 步 · 本金沿用侧栏设置。单股最多占 20%，单笔计划损失最多占 1.5%。")
        price = st.number_input("拟买入价 / 实际成交价（元）", min_value=.01,
                                value=float(card["quote"]["close"]), step=.01, key=s+"_price")
        invested = sum(p["value"] for p in positions)
        same = sum(p["value"] for p in positions if p["symbol"] == s)
        plan = size(total, price, card["stop"], cap, invested, same, symbol=s)
        st.write(f"最多 **{plan['hands']} 手** · 约 {plan['value']:,.0f} 元，占本金 {plan['pct']:.1f}%")
        if not plan["hands"]:
            st.warning("当前仓位额度或价格不满足计划，暂不增加持仓。")
            return
        qty = st.number_input("实际成交手数（每手 100 股）", 1, plan["hands"], 1, key=s+"_qty")
        loss = (price-card["stop"]) * qty * 100
        st.caption(f"本笔约占用 {price*qty*100:,.2f} 元。跳空、滑点和费用可能使实际亏损更高。")
        a = st.checkbox("确认没有在高开超过 4% 时追涨", key=s+"a")
        b = st.checkbox("确认没有在涨停板排队追高", key=s+"b")
        c = st.checkbox(f"能接受到止损线约亏 {loss:,.2f} 元", key=f"{s}-{price}-{qty}")
        if st.button("记录我已买入", type="primary", disabled=not (a and b and c) or price >= card["target"][1],
                     key=s+"buy"):
            buy(s, card["quote"]["name"], date.today().isoformat(), price, qty*100,
                card["stop"], card["target"][1])
            st.session_state["receipt"] = "已写入本地持仓记录，未发送任何订单。"
            st.rerun()

