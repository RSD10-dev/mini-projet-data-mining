"""Palette, navigation et composants du tableau de bord."""
from base64 import b64encode
from contextlib import contextmanager
from html import escape
from functools import lru_cache

import plotly.graph_objects as go
import streamlit as st
from src.preprocessing import ROOT

COLORS = {"Good": "#087f62", "Standard": "#ac6509", "Poor": "#cc3c4e"}
SERIES = ["#245cdb", "#087f83", "#7656ba", "#bf6a18", "#366e9d"]
NAV = {
    "Main": [("dashboard", "Executive Dashboard", "grid"), ("prediction", "Credit Score Prediction", "pulse"),
             ("batch", "Batch Prediction", "layers")],
    "Data analytics": [("explorer", "Dataset Explorer", "table"), ("quality", "Data Quality", "check"),
        ("eda", "Exploratory Data Analysis", "chart"), ("statistics", "Statistical Analysis", "pulse"),
        ("features", "Feature Engineering", "layers")],
    "Machine learning": [("benchmark", "Model Benchmark", "chart"), ("optimization", "Hyperparameter Optimization", "sliders"),
        ("comparison", "Model Comparison", "layers"), ("performance", "Performance Analysis", "pulse"),
        ("robustness", "Robustness Analysis", "check"), ("explainability", "Explainable AI", "eye")],
    "Resources": [("documentation", "Scientific Report & Documentation", "doc")],
}
TITLES = {slug: title for pages in NAV.values() for slug, title, _ in pages}
ICONS = {
    "grid": "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
    "pulse": "M3 12h4l3-7 4 14 3-7h4",
    "layers": "m12 3 9 5-9 5-9-5 9-5ZM3 12l9 5 9-5M3 16l9 5 9-5",
    "table": "M3 4h18v16H3zM3 9h18M9 9v11M15 9v11",
    "check": "m12 2 8 4v6c0 4-4 8-8 10-4-2-8-6-8-10V6l8-4Zm-4 10 3 3 5-6",
    "chart": "M3 3v18h18M7 17l4-6 4 2 5-7",
    "sliders": "M4 6h16M4 12h16M4 18h16M8 3v6M15 9v6M10 15v6",
    "eye": "M2 12s3-6 10-6 10 6 10 6-3 6-10 6-10-6-10-6Zm13 0a3 3 0 1 0-6 0 3 3 0 1 0 6 0Z",
    "doc": "M5 3h10l4 4v14H5zM14 3v5h5M8 12h8M8 16h8",
}


def icon(name):
    vector=(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
            f'stroke="#739ce5" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="{ICONS[name]}"/></svg>')
    encoded=b64encode(vector.encode()).decode()
    return f'<img class="cs-icon" alt="" src="data:image/svg+xml;base64,{encoded}">'


@lru_cache
def styles():
    return (ROOT / "assets/css/workspace.css").read_text(encoding="utf-8")


def sidebar(current, ready, total):
    logo = b64encode((ROOT / "assets/icons/creditscore.svg").read_bytes()).decode()
    elements = [f'<div class="cs-brand"><img alt="" src="data:image/svg+xml;base64,{logo}">'
                '<div><b>CreditScore</b><small>Intelligence · V5</small></div></div>',
                '<nav class="cs-nav" aria-label="Pages">']
    for group, items in NAV.items():
        elements.append(f"<h2>{group}</h2>")
        for slug, label, mark in items:
            state = ' aria-current="page"' if slug == current else ""
            elements.append(f'<a href="?page={slug}" target="_self"{state}>{icon(mark)}{escape(label)}</a>')
    elements.extend(["</nav>", f'<div class="cs-status"><i class="cs-dot{" partial" if ready < total else ""}"></i>'
                     f'{ready}/{total} modèles disponibles</div>'])
    st.sidebar.html("".join(elements))


def headline(slug, description):
    group = next(group for group, items in NAV.items() if any(i[0] == slug for i in items))
    st.html(f'<header class="cs-head"><div><div class="cs-path">{escape(group)}</div>'
            f'<h1>{escape(TITLES[slug])}</h1><p>{escape(description)}</p></div>'
            '<span class="cs-note">Usage académique</span></header>')


@contextmanager
def card():
    with st.container(border=True):
        st.html('<span class="cs-card-marker" aria-hidden="true" style="display:none"></span>')
        yield


def hero():
    actions = [("prediction", "Start Credit Assessment"), ("explorer", "Explore Dataset"),
               ("comparison", "Compare Models"), ("documentation", "View Scientific Report")]
    links = "".join(f'<a href="?page={p}" target="_self">{s}</a>' for p, s in actions)
    st.html('<section class="cs-hero"><h1>CreditScore Intelligence</h1>'
            '<p>Financial Risk Analytics &amp; Explainable Machine Learning</p>'
            f'<div class="cs-cta">{links}</div></section>')


def kpis(items):
    cards = []
    for title, value, note, mark in items:
        cards.append(f'<div class="cs-kpi">{icon(mark)}<span>{escape(title)}</span>'
                     f'<strong>{escape(str(value))}</strong><small>{escape(note)}</small></div>')
    st.html('<section class="cs-grid" aria-label="Indicateurs">' + "".join(cards) + "</section>")


def plot(fig, *, height=290, key=None):
    fig.update_layout(template="plotly_white", font=dict(family="Inter, system-ui, sans-serif", size=11, color="#344864"),
                      colorway=SERIES, height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
                      margin=dict(l=15,r=15,t=17,b=15), legend=dict(orientation="h", y=1.03, x=0),
                      hoverlabel=dict(bgcolor="#14233c",font=dict(color="white")),
                      hovermode="closest")
    defaults = dict(zip(("#636efa", "#ef553b", "#00cc96", "#ab63fa", "#ffa15a"), SERIES))
    for trace in fig.data:
        for attr in ("marker", "line"):
            style = getattr(trace, attr, None)
            value = getattr(style, "color", None)
            if isinstance(value, str) and value.lower() in defaults:
                style.color = defaults[value.lower()]
    if len(fig.data)==1 and fig.data[0].type!="pie":
        fig.update_layout(showlegend=False)
    if any(trace.type=="pie" for trace in fig.data):
        fig.update_layout(margin_t=35, legend=dict(y=1.15))
    fig.update_xaxes(gridcolor="#edf1f7", zerolinecolor="#ccd7e5", automargin=True)
    fig.update_yaxes(gridcolor="#edf1f7", zerolinecolor="#ccd7e5", automargin=True)
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displaylogo": False, "displayModeBar": "hover", "responsive": True})


def donut(counts, title):
    return go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.68,
                        marker=dict(colors=[COLORS.get(c, "#245cdb") for c in counts.index]),
                        textinfo="none", hovertemplate="%{label}<br>%{value:,} · %{percent}<extra></extra>"),
                     layout=dict(annotations=[dict(text=f"<b>{counts.sum():,}</b><br>{title}",x=.5,y=.5,showarrow=False)]))
