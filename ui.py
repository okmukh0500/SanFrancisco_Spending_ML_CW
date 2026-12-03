"""Visual design system for the app: colours, number formats, layout helpers and chart styling.

Nothing in this module changes a number. It only decides how numbers are shown.

Colour roles
------------
* Navy   - headings, neutral financial series, Linear Regression.
* Grey   - the previous-year baseline (the benchmark every model is compared with).
* Amber  - Decision Tree; also "attention" notes about data quality.
* Teal   - Random Forest and secondary series such as revenue.
* Green / red - only for "lower / higher forecast error than the baseline", always together
  with a text label and a symbol, never for "spending went up or down".

Every model also has its own marker shape and line style, so charts stay readable without colour.
"""
from __future__ import annotations

import html
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_utils import PAIRED_SENSITIVITY, PRIMARY, PUC_SENSITIVITY
from ml_pipeline import BASELINE, model_family

# --------------------------------------------------------------------------- palette
NAVY = "#16324F"
BLUE = "#1F5A8A"
TEAL = "#12857A"
AMBER = "#C8780A"
GREY = "#5E6A75"
INK = "#1B2733"
MUTED = "#5E6A75"
GRID = "#E6EAEF"
SURFACE = "#F4F6F9"
BORDER = "#D9E0E8"
GOOD = "#2E7D4F"
WARN = "#A85F00"
BAD = "#B3261E"
LIGHT_NAVY = "#AFC3D6"

MODEL_ORDER = ["Baseline", "Linear Regression", "Decision Tree", "Random Forest"]
MODEL_STYLE = {
    "Baseline": {"color": GREY, "symbol": "diamond", "dash": "dash", "label": "Previous-year baseline"},
    "Linear Regression": {"color": BLUE, "symbol": "circle", "dash": "solid", "label": "Linear Regression"},
    "Decision Tree": {"color": AMBER, "symbol": "square", "dash": "dot", "label": "Decision Tree"},
    "Random Forest": {"color": TEAL, "symbol": "triangle-up", "dash": "dashdot", "label": "Random Forest"},
}
SCENARIO_STYLE = {
    PRIMARY: {"color": NAVY, "dash": "solid", "pattern": "", "symbol": "circle"},
    PUC_SENSITIVITY: {"color": AMBER, "dash": "dash", "pattern": "/", "symbol": "square"},
    PAIRED_SENSITIVITY: {"color": TEAL, "dash": "dot", "pattern": "x", "symbol": "triangle-up"},
}
FLOW_STYLE = {"SPENDING": {"color": NAVY, "dash": "solid", "label": "Spending"},
              "REVENUE": {"color": TEAL, "dash": "dash", "label": "Revenue"}}

PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
               "toImageButtonOptions": {"format": "png", "scale": 2}}
FONT_FAMILY = '"Source Sans Pro", "Source Sans 3", "Segoe UI", Arial, sans-serif'


def style_for(model_name: str) -> dict:
    """Colour, marker and line style of a model, from its family."""
    return MODEL_STYLE[model_family(model_name)]


def family_label(model_name: str) -> str:
    return MODEL_STYLE[model_family(model_name)]["label"]


def sort_models(frame: pd.DataFrame, column: str = "Model") -> pd.DataFrame:
    """Fixed model order: baseline, Linear Regression, Decision Tree, Random Forest."""
    order = frame[column].map(lambda name: MODEL_ORDER.index(model_family(name)))
    return frame.assign(_order=order).sort_values("_order").drop(columns="_order")


# --------------------------------------------------------------------------- number formats
def fmt_money(value, decimals: int | None = None) -> str:
    """$35.3m, $2.40bn, $9.7k, -$2.89bn. Missing values are shown as "n/a"."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    value = float(value)
    sign = "-" if value < 0 else ""
    size = abs(value)
    if size >= 1e9:
        return f"{sign}${size / 1e9:.{2 if decimals is None else decimals}f}bn"
    if size >= 1e6:
        return f"{sign}${size / 1e6:.{1 if decimals is None else decimals}f}m"
    if size >= 1e3:
        return f"{sign}${size / 1e3:.{1 if decimals is None else decimals}f}k"
    if size >= 100 or size == 0:
        return f"{sign}${size:,.0f}"
    return f"{sign}${size:,.2f}"


def fmt_date(text: str) -> str:
    """'2026/11/08 11:09:40 PM' -> '8 Nov 2026'."""
    try:
        date = pd.to_datetime(str(text)[:10])
        return f"{date.day} {date:%b %Y}"
    except (ValueError, TypeError):
        return str(text)[:10]


def fmt_int(value) -> str:
    return f"{int(value):,}"


def fmt_ratio(value) -> str:
    return f"{float(value):.2f}x"


def esc(text: str) -> str:
    """Escape dollar signs so Streamlit Markdown does not read them as LaTeX."""
    return str(text).replace("$", "\\$")


def versus_baseline(ratio: float) -> tuple[str, str, str]:
    """(tone, symbol, text) describing a model's MAE relative to the baseline MAE."""
    if ratio < 0.995:
        return "good", "▼", f"{(1 - ratio) * 100:.0f}% lower error than the baseline"
    if ratio <= 1.005:
        return "neutral", "=", "Same error as the baseline"
    if ratio < 1.25:
        return "warn", "▲", f"{(ratio - 1) * 100:.0f}% higher error than the baseline"
    return "bad", "▲", f"{ratio:.2f} times the baseline error"


# --------------------------------------------------------------------------- page chrome
_CSS = f"""
<style>
.block-container {{ padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1320px; }}
h1, h2, h3 {{ color: {NAVY}; letter-spacing: -0.01em; }}
.sf-eyebrow {{ font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: {TEAL}; margin-bottom: 0.15rem; }}
.sf-title {{ font-size: 2.0rem !important; font-weight: 700; color: {NAVY}; line-height: 1.18; margin: 0; }}
.sf-sub {{ font-size: 1.04rem !important; color: {MUTED}; margin: 0.35rem 0 1.1rem 0; max-width: 62rem; }}
.sf-section {{ font-size: 1.25rem !important; font-weight: 650; color: {NAVY}; margin: 1.5rem 0 0.1rem 0; }}
.sf-section-sub {{ font-size: 0.93rem !important; color: {MUTED}; margin: 0 0 0.6rem 0; max-width: 62rem; }}
.sf-chart-title {{ font-size: 1.0rem !important; font-weight: 650; color: {INK}; margin: 0.4rem 0 0 0; }}
.sf-chart-sub {{ font-size: 0.86rem !important; color: {MUTED}; margin: 0 0 0.1rem 0; }}
.sf-kpi {{ background: #FFFFFF; border: 1px solid {BORDER}; border-left: 4px solid {NAVY}; border-radius: 8px; padding: 0.8rem 0.95rem; height: 100%; min-height: 7.4rem; }}
.sf-kpi.good {{ border-left-color: {GOOD}; }} .sf-kpi.warn {{ border-left-color: {WARN}; }}
.sf-kpi.bad {{ border-left-color: {BAD}; }} .sf-kpi.neutral {{ border-left-color: {GREY}; }}
.sf-kpi .label {{ font-size: 0.74rem; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; color: {MUTED}; }}
.sf-kpi .value {{ font-size: 1.62rem; font-weight: 700; color: {INK}; line-height: 1.25; margin-top: 0.1rem; }}
.sf-kpi .note {{ font-size: 0.82rem; color: {MUTED}; line-height: 1.3; margin-top: 0.15rem; }}
.sf-callout {{ border: 1px solid {BORDER}; border-left: 4px solid {NAVY}; background: {SURFACE}; border-radius: 8px; padding: 0.8rem 1rem; margin: 0.4rem 0 0.9rem 0; }}
.sf-callout.good {{ border-left-color: {GOOD}; }} .sf-callout.warn {{ border-left-color: {WARN}; background: #FFF8EC; }}
.sf-callout.bad {{ border-left-color: {BAD}; background: #FDF3F2; }}
.sf-callout .head {{ font-weight: 650; color: {INK}; margin-bottom: 0.15rem; }}
.sf-callout .body {{ font-size: 0.95rem; color: {INK}; line-height: 1.45; }}
.sf-pill {{ display: inline-block; border-radius: 999px; padding: 0.08rem 0.6rem; font-size: 0.78rem; font-weight: 600; white-space: nowrap; border: 1px solid; }}
.sf-pill.good {{ color: {GOOD}; border-color: {GOOD}; background: #EEF7F1; }}
.sf-pill.warn {{ color: {WARN}; border-color: {WARN}; background: #FFF6E5; }}
.sf-pill.bad {{ color: {BAD}; border-color: {BAD}; background: #FCEEEC; }}
.sf-pill.neutral {{ color: {GREY}; border-color: {GREY}; background: #F1F3F5; }}
.sf-check {{ display: grid; grid-template-columns: 9.5rem 1fr; gap: 0.3rem 0.9rem; align-items: start; padding: 0.5rem 0; border-bottom: 1px solid {GRID}; }}
.sf-check .what {{ font-weight: 600; color: {INK}; }} .sf-check .detail {{ font-size: 0.92rem; color: {MUTED}; }}
.sf-foot {{ font-size: 0.82rem !important; color: {MUTED}; margin-top: -0.4rem; }}
[data-testid="stSidebar"] .sf-side {{ font-size: 0.84rem; color: {MUTED}; line-height: 1.45; }}
[data-testid="stSidebar"] .sf-side b {{ color: {INK}; }}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="sf-eyebrow">{html.escape(eyebrow)}</div>'
        f'<div class="sf-title">{html.escape(title)}</div>'
        f'<div class="sf-sub">{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    sub = f'<div class="sf-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="sf-section">{html.escape(title)}</div>{sub}', unsafe_allow_html=True)


def chart_title(title: str, subtitle: str = "") -> None:
    sub = f'<div class="sf-chart-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="sf-chart-title">{html.escape(title)}</div>{sub}', unsafe_allow_html=True)


def kpi(column, label: str, value: str, note: str = "", tone: str = "") -> None:
    column.markdown(
        f'<div class="sf-kpi {tone}"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div><div class="note">{html.escape(note)}</div></div>',
        unsafe_allow_html=True,
    )


def callout(tone: str, head: str, body: str) -> None:
    """tone: '', 'good', 'warn' or 'bad'. ``body`` may contain simple HTML written by the app itself."""
    st.markdown(
        f'<div class="sf-callout {tone}"><div class="head">{html.escape(head)}</div>'
        f'<div class="body">{body}</div></div>',
        unsafe_allow_html=True,
    )


_PILL_SYMBOL = {"good": "✓", "warn": "!", "bad": "✕", "neutral": "i"}


def pill(tone: str, text: str) -> str:
    return f'<span class="sf-pill {tone}">{_PILL_SYMBOL.get(tone, "")} {html.escape(text)}</span>'


def checks(rows: list[tuple[str, str, str, str]]) -> None:
    """Rows of (tone, status text, what was checked, detail)."""
    parts = []
    for tone, status, what, detail in rows:
        parts.append(
            f'<div class="sf-check"><div>{pill(tone, status)}</div>'
            f'<div><div class="what">{html.escape(what)}</div><div class="detail">{detail}</div></div></div>'
        )
    st.markdown("".join(parts), unsafe_allow_html=True)


def footnote(text: str) -> None:
    st.markdown(f'<div class="sf-foot">{text}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- charts
def style_figure(fig: go.Figure, height: int = 380, legend: bool = True, x_title: str | None = None,
                 y_title: str | None = None, margin_top: int = 30) -> go.Figure:
    """Apply the shared chart style: quiet grid, one font, legend above the plot."""
    fig.update_layout(
        template="plotly_white", height=height,
        font={"family": FONT_FAMILY, "size": 13, "color": INK},
        margin={"l": 10, "r": 16, "t": margin_top, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0,
                "title_text": "", "font": {"size": 12}},
        hoverlabel={"bgcolor": "#FFFFFF", "bordercolor": BORDER, "font": {"family": FONT_FAMILY, "size": 12, "color": INK}},
        bargap=0.28,
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=BORDER, ticks="outside",
                     tickcolor=BORDER, title_font={"size": 12, "color": MUTED})
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=BORDER,
                     title_font={"size": 12, "color": MUTED})
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    return fig


def show(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, config=PLOT_CONFIG, key=key)


def dept_label(code: str, names: dict[str, str]) -> str:
    name = names.get(code, "")
    return f"{code} · {name}" if name else code


def money_axis_m(values) -> list[float]:
    """Dollars to $ millions for chart axes."""
    return [v / 1e6 for v in values]


def baseline_first(models: list[str]) -> list[str]:
    return sorted(models, key=lambda name: (MODEL_ORDER.index(model_family(name)), name))


__all__ = [name for name in dir() if not name.startswith("_")] + ["BASELINE"]
