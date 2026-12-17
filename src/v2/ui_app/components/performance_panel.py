import plotly.graph_objects as go
import streamlit as st

from ..styles import metric, signed
from ..portfolio_store import undo


def render(report, sales, live=None):
    model, real = st.tabs(["模型模拟战绩", "我的真实交易"])
    with model:
        if not report:
            st.info("暂无冻结回放报告。")
        else:
            options = ["盲测期"] + (["后续滚动跟踪"] if live else [])
            source = st.radio("区间", options, horizontal=True)
            b = report["portfolios"]["10"] if source == "盲测期" else live
            history = b["daily"]
            st.caption(f"{history[0]['date']} 至 {history[-1]['date']} · 每日精选前十名模拟 · 已计交易成本")
            if b["excess"] <= 0:
                st.error("本期扣费后未跑赢沪深300，谨慎参考。")
            cols = st.columns(4)
            for col, label, val in zip(cols, ["累计收益", "相对沪深300", "平仓胜率", "最大回撤"],
                                       [b["net"], b["excess"], b["win_rate"], b["max_drawdown"]]):
                with col:
                    metric(label, "暂无" if val is None else
                           (f"{val:.1%}" if label=="平仓胜率" else signed(val*100, " 个百分点" if label=="相对沪深300" else "%")))
            chart = go.Figure()
            initial = history[-1]["bench"] / (1+b["benchmark"])
            for name, field, base, color in [("模拟组合", "nav", report["rules"]["capital"], "#2563EB"),
                                              ("沪深300", "bench", initial, "#94A3B8")]:
                chart.add_scatter(x=[r["date"] for r in history], y=[r[field]/base for r in history],
                                  name=name, mode="lines", line=dict(color=color, width=2.4),
                                  hovertemplate="%{x}　净值 %{y:.4f}<extra>%{fullData.name}</extra>")
            chart.update_layout(template="plotly_white", hovermode="x unified", height=350,
                                legend=dict(orientation="h"), margin=dict(t=20,l=15,r=15,b=12))
            chart.update_xaxes(showgrid=False)
            chart.update_yaxes(gridcolor="#EEF2F6")
            st.plotly_chart(chart, width="stretch")
            with st.expander("查看专业数据"):
                st.json(report["ic"])
                st.write(report["notes"])
    with real:
        if not sales:
            st.info("记录卖出后，这里会统计每笔已实现盈亏。")
            return
        pnl = [s["pnl"] for s in sales]
        st.caption("按每次卖出计算，未计税费。")
        cols = st.columns(4)
        for c, label, val in zip(cols, ["总盈亏", "胜率", "单笔最高盈亏", "单笔最低盈亏"],
                                  [signed(sum(pnl)), f"{sum(v>0 for v in pnl)/len(pnl):.1%}", signed(max(pnl)), signed(min(pnl))]):
            with c:
                metric(label, val)
        for sale in sales:
            with st.expander(f"{sale['sold']} · {sale['name']} · {sale['qty']} 股 · {sale['pnl']:+,.2f} 元"):
                st.write(f"买入 {sale['entered']} · {sale['cost']:.2f} 元，卖出 {sale['price']:.2f} 元")
                key = str(sale["id"])
                confirm = st.checkbox("确认撤销误记并恢复持仓", key="saleUndo"+key)
                if st.button("撤销这笔卖出", key="removeSale"+key, disabled=not confirm):
                    undo("sales", sale["id"])
                    st.rerun()

