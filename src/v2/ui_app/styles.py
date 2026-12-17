from html import escape

import streamlit as st

CSS = """
<style>
:root {color-scheme:light}
.stApp,[data-testid=stHeader] {background:#F7F9FC;color:#1E293B}
.stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp button {
 font-family:"PingFang SC","Microsoft YaHei","Noto Sans SC",sans-serif;
 font-variant-numeric:tabular-nums;letter-spacing:0}
[data-testid=stSidebar] {background:white;border-right:1px solid #EEF2F6}
.block-container {max-width:1260px;padding-top:3.4rem;padding-bottom:4rem}
h1 {font-size:1.85rem!important;line-height:1.45!important}
h3 {font-size:1.1rem!important}
[data-testid=stVerticalBlockBorderWrapper], .surface, [data-testid=stMetric] {
 background:#FFFFFF;border:1px solid #E5E9F0;border-radius:14px;
 box-shadow:0 2px 8px rgba(15,23,42,.04);padding:20px;margin-bottom:20px}
[data-testid=stMetricValue] {font-size:1.48rem}
[data-testid=stCaptionContainer], .muted {color:#64748B;font-size:14px}
.stButton button {border-radius:10px}
button[kind=primary],button[kind=primaryFormSubmit] {background:#2563EB;color:white;border-color:#2563EB}
button[kind=primary]:hover {background:#1D4ED8}
.badge {display:inline-block;border-radius:20px;font-size:14px;font-weight:600;padding:6px 12px}
.GREEN {background:#DCFCE7;color:#166534}.YELLOW{background:#FEF3C7;color:#92400E}
.RED{background:#FEE2E2;color:#991B1B}.chip{display:inline-block;font-size:13px;border-radius:12px;
 padding:4px 9px;background:#F1F5F9;color:#475569;margin:3px}
.gain{color:#DC2626}.loss{color:#16A34A}.flat{color:#64748B}
.price{font-size:1.5rem;font-weight:680}.grid{display:grid;grid-template-columns:1fr 1fr;gap:9px;margin:12px 0}
.grid div{border-radius:10px;background:#F7F9FC;padding:13px;font-weight:600}
.grid small{display:block;color:#64748B;font-weight:400;margin-bottom:6px}
.brand{font-size:23px;letter-spacing:-.6px;font-weight:800;margin-bottom:8px}
.brand b{color:#2563EB}.rule{border-top:1px solid #EEF2F6;margin:14px 0}
</style>
"""


def badge(signal, text):
    icon = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}[signal]
    return f'<span class="badge {signal}">{icon} {escape(text)}</span>'


def signed(value, suffix=""):
    cls = "gain" if value > 0 else "loss" if value < 0 else "flat"
    return f'<span class="{cls}">{value:+,.2f}{suffix}</span>'


def metric(label, value):
    st.html(f'<div class="surface"><div class="muted">{escape(label)}</div><div class="price">{value}</div></div>')

