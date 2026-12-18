from pathlib import Path
import subprocess
import sys

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from ...api import views


def chart(report):
    st.subheader("三线日度净值")
    frame = pd.DataFrame(report["daily"])
    fig=go.Figure()
    for field,name,color in (("benchmark","沪深300","#94A3B8"),("selection","纯选股","#2563EB"),("operation","操作模拟","#7C3AED")):
        fig.add_scatter(x=frame.date,y=frame[field],mode="lines",name=name,line_color=color,
                        hovertemplate="%{x}  净值 %{y:.4f}<extra>%{fullData.name}</extra>")
    fig.update_layout(template="plotly_white",hovermode="x unified",height=350,
                      legend=dict(orientation="h"),margin=dict(t=12,l=20,r=10,b=12))
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(fig,width="stretch")
    st.caption(report["note"])


def render():
    st.title("专业研究")
    pro=views.overview().model_dump()
    report=views.backtest().model_dump(mode="json")
    st.caption(f"截至 {pro['date']} · 非退市标的行情覆盖 {pro['coverage']:.2%} · 收盘模型排名不代表可买入")
    tabs=st.tabs(["全市场 Top50","三线回测","月度 RankIC","模型与特征","数据体检"])
    with tabs[0]:
        st.dataframe(pd.DataFrame(pro["top50"]).drop(columns=["positive","risks"]),hide_index=True)
        pick=st.selectbox("查看个股贡献",pro["top50"],format_func=lambda v:v["symbol"]+" "+v["name"])
        st.json({k:pick[k] for k in ("positive","risks")})
    with tabs[1]:
        chart(report)
        st.write("仓位状态分解")
        st.dataframe(pd.DataFrame(pro["strategies"]).T)
        st.write("同一交易协议下的训练记忆对比")
        st.dataframe(pd.DataFrame(report["memory"]).T)
    with tabs[2]:
        st.dataframe(pd.DataFrame(pro["monthly_rank_ic"]),hide_index=True)
    with tabs[3]:
        st.dataframe(pd.DataFrame(pro["model_history"]),hide_index=True)
        st.dataframe(pd.DataFrame(pro["feature_importance"]),hide_index=True)
        with st.expander("版本回滚"):
            st.caption("恢复到前一期模型并固定线上版本。历史评分与回测不追溯改变。")
            if st.button("回滚到上一期"):
                base=Path(__file__).resolve().parents[4]
                try:
                    subprocess.run([sys.executable,"-m","src.v2.alpha_engine.evolution.run","rollback"],
                                   check=True,cwd=base)
                    subprocess.run([sys.executable,"scripts/v2_daily_pipeline.py"],check=True,cwd=base)
                    st.rerun()
                except subprocess.CalledProcessError:
                    st.error("回滚刷新未完成，请检查日志。")
    with tabs[4]:
        st.json(pro["audit"])

