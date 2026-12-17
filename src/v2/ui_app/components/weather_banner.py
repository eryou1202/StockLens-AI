from html import escape

import streamlit as st

from ..styles import badge


def render(weather):
    state = weather["signal"]
    label = {"GREEN": "绿灯 · 按计划观察", "YELLOW": "黄灯 · 谨慎观望", "RED": "红灯 · 建议空仓"}[state]
    reasons = "".join(f'<div class="muted">· {escape(t)}</div>' for t in weather["reasons"])
    st.html(f"""<div class="surface">{badge(state, label)}
        <h1>{escape(weather['headline'])}</h1>
        <div style="font-size:18px">总仓位上限 <b>{weather['max_position_pct']}%</b></div>
        <div class="rule"></div>{reasons}</div>""")
    health = weather["model_20d"]
    gap = health.get("excess_pct")
    note = (f"截至 {health['through']}，近 {health.get('days', 20)} 个交易日模拟"
            f"{'跑赢' if gap > 0 else '跑输' if gap < 0 else '持平于'}沪深300 {abs(gap):.2f} 个百分点。"
            if gap is not None else "连续样本不足。")
    if weather["model_health_badge"] == "WARNING":
        st.error("⚠️ 模型近期状态偏弱，建议暂停参考或极轻仓观察。" + note)
    elif weather["model_health_badge"] == "HEALTHY":
        st.info(note + "过往模拟成绩不代表未来表现。")
    else:
        st.warning(note + "模型仍需观察。")

