from html import escape
import streamlit as st
from ..portfolio_store import display_mode

from ..styles import signed
from .position_calculator import render as calculator


def news(note):
    if note["tags"]:
        st.html("".join(f'<span class="chip">{escape(tag)}</span>' for tag in note["tags"]))
    st.caption(note["mode"] + " · " + note["sentiment"])
    st.text(note["summary"])
    if note["titles"]:
        with st.expander("近七日公告与新闻检索 · 东方财富"):
            st.caption("检索结果可能仅涉及相关板块，请以公司公告原文为准。")
            for key in ("catalysts", "risks", "titles"):
                for title in note[key]:
                    st.text(title)


def render(card, total, cap, positions):
    q = card["quote"]
    sector = q["industry"] if q["industry"] != "Unknown" else "行业待补"
    move = signed(q["change"]*100, "%") if q["change"] is not None else "暂无涨跌"
    with st.container(border=True):
        st.caption(f"精选 {card['rank']:02}  /  {card['symbol']} · {sector}")
        st.html(f'<div class="price">{escape(q["name"])}　¥{q["close"]:.2f}　{move}</div>')
        st.caption(display_mode(card))
        st.write("；".join(x["text"] for x in card["positive"]) or "暂无明显正向贡献")
        if card["risks"]:
            st.caption("还需留意　" + "；".join(x["text"] for x in card["risks"]))
        news(card["briefing"])
        a, b = card["watch"]
        c, d = card["target"]
        st.html(f"""<div class="grid"><div><small>参考关注区 · 元</small>{a:.2f} – {b:.2f}</div>
        <div><small>止损参考 · 元</small>{card['stop']:.2f}</div>
        <div><small>观察止盈区 · 元</small>{c:.2f} – {d:.2f}</div>
        <div><small>观察周期</small>{card['hold']} 个交易日</div></div>""")
        calculator(card, total, cap, positions)
        with st.expander("查看专业量化详情"):
            st.json({k: card[k] for k in ("score", "rank", "positive", "risks")})

