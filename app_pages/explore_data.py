"""Explore Data: source records, amounts, trends, departments and the link to the previous year."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import ui
from app_state import current_scenario, department_names, require_bundle
from data_utils import LAG_COLUMNS, summary_table

bundle = require_bundle()
meta = bundle["meta"]
scenario = current_scenario()
names = department_names(bundle)
panels = bundle["panels"]
panel = panels[panels["Scenario"] == scenario]
first_year, last_year = meta["first_fiscal_year"], meta["last_fiscal_year"]

ui.page_header(
    "Step 1 of 4",
    "Explore the data",
    "First the accounting records as published, then the annual departmental target that the models predict. "
    "Record-level charts use every record in the file; target-level charts follow the scenario chosen in the sidebar.",
)

tab_records, tab_amounts, tab_trends, tab_departments, tab_relationships = st.tabs(
    ["Source records", "Amounts", "Trends and categories", "Departments", "Relationship with last year"]
)

# ------------------------------------------------------------------ source records
with tab_records:
    profile = bundle["column_profile"]
    k1, k2, k3, k4 = st.columns(4)
    ui.kpi(k1, "Records", ui.fmt_int(meta["raw_rows"]), f"{meta['raw_columns']} columns, one row per accounting record")
    ui.kpi(k2, "Exact duplicate rows", ui.fmt_int(meta["exact_duplicates"]), "Checked over all columns",
           "good" if meta["exact_duplicates"] == 0 else "warn")
    ui.kpi(k3, "Amounts not converted", ui.fmt_int(meta["failed_amount_conversions"]),
           "Text such as 32 300,41 is parsed to a number", "good" if meta["failed_amount_conversions"] == 0 else "bad")
    ui.kpi(k4, "Columns with missing values", ui.fmt_int(int((profile["Missing"] > 0).sum())),
           f"Largest share: {profile['Missing_pct'].max():.2f}% of records", "neutral")

    ui.section("Column profile", "Data type, number of distinct values and missing values of every column.")
    st.dataframe(
        profile.sort_values("Missing", ascending=False),
        hide_index=True, width="stretch", height=390,
        column_config={
            "Missing": st.column_config.NumberColumn("Missing", format="%d"),
            "Missing_pct": st.column_config.ProgressColumn("Missing (%)", format="%.2f%%", min_value=0,
                                                           max_value=max(1.0, float(profile["Missing_pct"].max()))),
            "Unique": st.column_config.NumberColumn("Distinct values", format="%d"),
        },
    )
    ui.footnote("Missing values only occur in descriptive columns. The fields that define the target "
                "(fiscal year, department code, revenue or spending, related units, amount) are complete, "
                "so no record is dropped or filled because of a missing value.")

    ui.section("Sample of the source records", "1,000 randomly selected records (fixed seed), shown as published.")
    st.dataframe(bundle["raw_sample"], hide_index=True, width="stretch", height=330)

# ------------------------------------------------------------------ amounts
with tab_amounts:
    signs = meta["amount_signs"]
    summary = bundle["amount_summary"].set_index("Statistic")["Amount"]
    k1, k2, k3, k4 = st.columns(4)
    ui.kpi(k1, "Median record", ui.fmt_money(summary["50%"]), "Half of all records are smaller than this")
    ui.kpi(k2, "Mean record", ui.fmt_money(summary["mean"]),
           f"About {summary['mean'] / summary['50%']:.0f} times the median: a few records are very large")
    ui.kpi(k3, "Negative records", f"{signs['negative'] / meta['raw_rows']:.1%}",
           f"{signs['negative']:,} records. Corrections, refunds and adjustments are kept")
    ui.kpi(k4, "Largest single record", ui.fmt_money(summary["max"]),
           f"Smallest: {ui.fmt_money(summary['min'])}. Before any filtering")

    ui.section("Distribution of recorded amounts",
               "Amounts range from cents to billions, so the horizontal axis is logarithmic: each step to the right "
               "is ten times larger. Positive and negative records are shown separately; zero amounts are left out.")
    hist = bundle["amount_hist"]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=False, horizontal_spacing=0.09,
                        subplot_titles=(f"Positive amounts ({signs['positive']:,} records)",
                                        f"Negative amounts, absolute value ({signs['negative']:,} records)"))
    for column, (sign, colour) in enumerate([("Positive", ui.NAVY), ("Negative", ui.AMBER)], start=1):
        part = hist[hist["Sign"] == sign]
        fig.add_trace(go.Bar(
            x=(part["Bin_left"] + part["Bin_right"]) / 2, y=part["Records"], width=0.25, marker={"color": colour},
            customdata=np.stack([10 ** part["Bin_left"], 10 ** part["Bin_right"]], axis=1),
            hovertemplate="$%{customdata[0]:,.0f} to $%{customdata[1]:,.0f}<br>%{y:,} records<extra></extra>",
            name=sign), row=1, col=column)
    ui.style_figure(fig, height=380, legend=False, margin_top=50)
    ticks = list(range(-2, 11, 2))
    fig.update_xaxes(tickvals=ticks, ticktext=["$0.01", "$1", "$100", "$10k", "$1m", "$100m", "$10bn"],
                     title_text="Amount (log scale)")
    fig.update_yaxes(title_text="Number of records", col=1)
    fig.update_layout(bargap=0)
    ui.show(fig, key="amount_hist")

    ui.section("Summary statistics of the recorded amount", "All records, in dollars.")
    table = bundle["amount_summary"].copy()
    table["Value"] = [f"{v:,.0f}" if s in ("count",) else (f"{v:.2f}" if s == "skewness" else
                      (f"{v:,.3e}" if s == "variance" else f"${v:,.2f}")) for s, v in zip(table["Statistic"], table["Amount"])]
    left, right = st.columns([1, 1.4])
    left.dataframe(table[["Statistic", "Value"]], hide_index=True, width="stretch", height=492)
    with right:
        ui.callout("", "What this means for modelling",
                   "The distribution is extremely right-skewed: the mean is far above the median and the standard "
                   "deviation is more than twenty times the mean. Single records are therefore not modelled. "
                   "The target is the yearly total per department, which is much more stable.")
        variants = bundle["label_variants"]
        ui.callout("warn", "Labels are not written consistently",
                   "The column <b>Related Govt Units</b> contains " +
                   ", ".join(f"<b>{label}</b> ({count:,})" for label, count in zip(variants["Raw label"], variants["Records"])) +
                   ". Records up to FY2017 use the first spelling, records from FY2018 the upper-case one. Labels are therefore trimmed and "
                   "converted to upper case before filtering. Without this step a filter on <b>NO</b> would silently "
                   "lose every record before FY2018.")

# ------------------------------------------------------------------ trends and categories
with tab_trends:
    totals = bundle["year_totals"]
    ui.section("Recorded revenue and spending by fiscal year",
               "All records in the file, including transfers between funds and related government units. "
               "This describes the source data. It is not the modelling target.")
    include_partial = st.toggle(f"Show FY{meta['file_first_year']} and FY{meta['file_last_year']} (outside the analysis period)",
                                value=False, key="toggle_partial")
    shown = totals if include_partial else totals[totals["Fiscal Year"].between(first_year, last_year)]
    left, right = st.columns([1.6, 1])
    with left:
        ui.chart_title("Recorded amount", "$ billions")
        fig = go.Figure()
        for flow, style in ui.FLOW_STYLE.items():
            part = shown[shown["Flow"] == flow].sort_values("Fiscal Year")
            fig.add_trace(go.Scatter(x=part["Fiscal Year"], y=part["Amount"] / 1e9, mode="lines+markers", name=style["label"],
                                     line={"color": style["color"], "dash": style["dash"], "width": 2.4},
                                     marker={"size": 6, "symbol": "circle" if flow == "SPENDING" else "square"},
                                     hovertemplate=style["label"] + " FY%{x}<br>$%{y:.2f}bn<extra></extra>"))
        ui.style_figure(fig, height=360, x_title="Fiscal year", y_title="$ billions")
        fig.update_yaxes(rangemode="tozero", tickprefix="$", ticksuffix="bn")
        ui.show(fig, key="flow_trend")
    with right:
        ui.chart_title("Number of records", "Per fiscal year, revenue and spending together")
        counts = shown.groupby("Fiscal Year")["Records"].sum()
        colours = [ui.NAVY if first_year <= year <= last_year else ui.LIGHT_NAVY for year in counts.index]
        fig = go.Figure(go.Bar(x=counts.index, y=counts.values, marker={"color": colours},
                               hovertemplate="FY%{x}<br>%{y:,} records<extra></extra>"))
        ui.style_figure(fig, height=360, legend=False, x_title="Fiscal year", y_title="Records")
        ui.show(fig, key="record_counts")
    ui.footnote(f"FY{meta['file_last_year']} has far fewer records than the years before it because that fiscal year is still "
                f"in progress. It is excluded, as is FY{meta['file_first_year']}, which lies before the documented start of the data.")

    ui.section("Where the recorded spending goes",
               "Spending records only. Use the slider to compare periods.")
    years = st.slider("Fiscal years", first_year, last_year, (first_year, last_year), key="category_years")
    groups = bundle["org_group_year"]
    groups = groups[groups["Fiscal Year"].between(*years)].groupby("Organization Group")["Amount"].sum().sort_values()
    characters = bundle["character_year"]
    characters = characters[characters["Fiscal Year"].between(*years)].groupby("Character")["Amount"].sum()
    characters = characters.nlargest(10).sort_values()
    left, right = st.columns(2)
    for column, series, title, key in [(left, groups, "By organisation group", "by_group"),
                                       (right, characters, "Ten largest cost types (column Character)", "by_character")]:
        with column:
            ui.chart_title(title, f"Total recorded spending, FY{years[0]} to FY{years[1]}, $ billions")
            fig = go.Figure(go.Bar(y=series.index, x=series.values / 1e9, orientation="h", marker={"color": ui.NAVY},
                                   text=[ui.fmt_money(v) for v in series.values], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}<br>$%{x:.2f}bn<extra></extra>"))
            ui.style_figure(fig, height=390, legend=False, x_title="$ billions")
            fig.update_xaxes(range=[0, float(series.max()) / 1e9 * 1.18], tickprefix="$", ticksuffix="bn")
            fig.update_yaxes(showgrid=False)
            ui.show(fig, key=key)
    ui.footnote("Cost type names changed slightly in FY2018 (for example 'Non Personnel Services' became "
                "'Non-Personnel Services'), so one type can appear under two names when the period spans FY2018.")

# ------------------------------------------------------------------ departments (target level)
with tab_departments:
    ui.section("Annual spending per department: the modelling target",
               f"{scenario} scenario. One value per department and fiscal year, after all filters.")
    target = panel["Annual_Spending"]
    stats = summary_table(target, "value")["value"]
    k1, k2, k3, k4 = st.columns(4)
    ui.kpi(k1, "Department-years", ui.fmt_int(stats["count"]), f"{panel['Department_Code_norm'].nunique()} department codes")
    ui.kpi(k2, "Median", ui.fmt_money(stats["50%"]), f"Mean {ui.fmt_money(stats['mean'])}: strongly right-skewed")
    ui.kpi(k3, "Largest department-year", ui.fmt_money(stats["max"]), f"Smallest: {ui.fmt_money(stats['min'])}")
    ui.kpi(k4, "Skewness", f"{stats['skewness']:.2f}", f"Standard deviation {ui.fmt_money(stats['std'])}")

    left, right = st.columns([1, 1.25])
    with left:
        ui.chart_title("Distribution of the target", "Positive department-years, log scale")
        positive = target[target > 0]
        counts, edges = np.histogram(np.log10(positive), bins=np.arange(2, 10.01, 0.25))
        fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, width=0.25, marker={"color": ui.NAVY},
                               customdata=np.stack([10 ** edges[:-1], 10 ** edges[1:]], axis=1),
                               hovertemplate="$%{customdata[0]:,.0f} to $%{customdata[1]:,.0f}<br>%{y} department-years<extra></extra>"))
        ui.style_figure(fig, height=380, legend=False, x_title="Annual spending (log scale)", y_title="Department-years")
        fig.update_xaxes(tickvals=[2, 4, 6, 8, 10], ticktext=["$100", "$10k", "$1m", "$100m", "$10bn"])
        fig.update_layout(bargap=0)
        ui.show(fig, key="target_hist")
        ui.footnote(f"{int((target <= 0).sum())} department-years are zero or negative and cannot be shown on a log scale.")
    with right:
        ui.chart_title("Spread over the years, ten largest departments",
                       "Box: middle half of the years. Points: individual fiscal years. $ billions")
        top_codes = panel.groupby("Department_Code_norm")["Annual_Spending"].median().nlargest(10).index.tolist()
        fig = go.Figure()
        for code in top_codes:
            part = panel[panel["Department_Code_norm"] == code]
            fig.add_trace(go.Box(y=part["Annual_Spending"] / 1e9, name=code, boxpoints="all", jitter=0.35, pointpos=0,
                                 marker={"color": ui.NAVY, "size": 4, "opacity": 0.55}, line={"color": ui.NAVY, "width": 1.3},
                                 fillcolor="rgba(22,50,79,0.10)", customdata=part["Fiscal Year"],
                                 hovertemplate=f"{ui.dept_label(code, names)}<br>FY%{{customdata}}: $%{{y:.2f}}bn<extra></extra>"))
        ui.style_figure(fig, height=380, legend=False, x_title="Department code", y_title="$ billions")
        fig.update_yaxes(tickprefix="$", ticksuffix="bn", zeroline=True, zerolinecolor=ui.BORDER)
        ui.show(fig, key="target_box")
        ui.footnote("Isolated points far from a box are single unusual years, for example PUC and DPW in FY2018 "
                    "in the Primary scenario. They are examined on the Data Preparation page.")

    ui.section("Spending history of selected departments", "Compare how individual departments developed.")
    default = [code for code in ["DPH", "MTA", "PUC", "DPW"] if code in panel["Department_Code_norm"].unique()]
    chosen = st.multiselect("Departments", sorted(panel["Department_Code_norm"].unique()), default=default,
                            format_func=lambda code: ui.dept_label(code, names), max_selections=6, key="history_departments")
    if chosen:
        palette = [ui.NAVY, ui.TEAL, ui.AMBER, ui.GREY, "#6B4E9B", "#8A5A44"]
        dashes = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
        symbols = ["circle", "square", "triangle-up", "diamond", "cross", "x"]
        fig = go.Figure()
        for position, code in enumerate(chosen):
            part = panel[panel["Department_Code_norm"] == code].sort_values("Fiscal Year")
            fig.add_trace(go.Scatter(x=part["Fiscal Year"], y=part["Annual_Spending"] / 1e9, mode="lines+markers",
                                     name=ui.dept_label(code, names),
                                     line={"color": palette[position], "dash": dashes[position], "width": 2.2},
                                     marker={"size": 6, "symbol": symbols[position]},
                                     hovertemplate=f"{code} FY%{{x}}<br>$%{{y:.2f}}bn<extra></extra>"))
        ui.style_figure(fig, height=400, x_title="Fiscal year", y_title="$ billions")
        fig.update_yaxes(tickprefix="$", ticksuffix="bn", zeroline=True, zerolinecolor=ui.BORDER)
        ui.show(fig, key="history_lines")
    else:
        st.info("Select at least one department to draw its history.")

# ------------------------------------------------------------------ relationships
with tab_relationships:
    ui.section("How well does last year predict this year?",
               f"{scenario} scenario. Each point is one department in one fiscal year. Points on the dashed line "
               "spent exactly the same as in the year before.")
    pairs = panel.dropna(subset=["Spending_Lag_1"]).copy()
    pairs["Change"] = pairs["Annual_Spending"] - pairs["Spending_Lag_1"]
    positive = pairs[(pairs["Annual_Spending"] > 0) & (pairs["Spending_Lag_1"] > 0)].copy()
    positive["Ratio"] = positive["Annual_Spending"] / positive["Spending_Lag_1"]
    positive["Unusual"] = (positive["Ratio"] > 3) | (positive["Ratio"] < 1 / 3)
    left, right = st.columns([1.25, 1])
    with left:
        ui.chart_title("Annual spending against the previous year", "Both axes logarithmic, positive values only")
        fig = go.Figure()
        low, high = positive["Spending_Lag_1"].min(), positive["Spending_Lag_1"].max()
        fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Same as previous year",
                                 line={"color": ui.GREY, "dash": "dash", "width": 1.4}, hoverinfo="skip"))
        for flag, label, colour, symbol, size in [(False, "Department-year", ui.NAVY, "circle", 5),
                                                  (True, "More than three times higher or lower", ui.AMBER, "diamond", 9)]:
            part = positive[positive["Unusual"] == flag]
            fig.add_trace(go.Scatter(
                x=part["Spending_Lag_1"], y=part["Annual_Spending"], mode="markers", name=label,
                marker={"color": colour, "size": size, "symbol": symbol, "opacity": 0.55 if not flag else 0.95,
                        "line": {"width": 0.5, "color": "#FFFFFF"}},
                customdata=np.stack([part["Department_Code_norm"], part["Fiscal Year"]], axis=1),
                hovertemplate="%{customdata[0]} FY%{customdata[1]}<br>Previous year $%{x:,.0f}<br>This year $%{y:,.0f}<extra></extra>"))
        ui.style_figure(fig, height=470, x_title="Spending in the previous year ($, log scale)",
                        y_title="Annual spending ($, log scale)")
        fig.update_xaxes(type="log", tickprefix="$")
        fig.update_yaxes(type="log", tickprefix="$")
        ui.show(fig, key="lag_scatter")
        ui.footnote(f"{len(pairs) - len(positive)} department-years with a zero or negative value are not shown.")
    with right:
        ui.chart_title("Correlation between the target and its lags", "Rows with all three lags")
        method = st.segmented_control("Method", ["Pearson", "Spearman"], default="Pearson", key="corr_method",
                                      help="Pearson measures a linear relationship. Spearman uses ranks and is "
                                           "less affected by extreme values.")
        columns = ["Annual_Spending"] + LAG_COLUMNS + ["Fiscal Year"]
        labels = ["Spending", "Lag 1", "Lag 2", "Lag 3", "Fiscal year"]
        corr = panel.dropna(subset=LAG_COLUMNS)[columns].corr(method=(method or "Pearson").lower())
        fig = go.Figure(go.Heatmap(z=corr.values, x=labels, y=labels, zmin=-1, zmax=1,
                                   colorscale=[[0, ui.AMBER], [0.5, "#FFFFFF"], [1, ui.NAVY]],
                                   text=np.round(corr.values, 2), texttemplate="%{text:.2f}", textfont={"size": 12},
                                   colorbar={"thickness": 12, "len": 0.8, "title": ""},
                                   hovertemplate="%{y} and %{x}<br>%{z:.3f}<extra></extra>"))
        ui.style_figure(fig, height=360, legend=False)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False)
        ui.show(fig, key="corr_heatmap")
        pearson = panel.dropna(subset=LAG_COLUMNS)[["Annual_Spending", "Spending_Lag_1"]].corr().iloc[0, 1]
        spearman = panel.dropna(subset=LAG_COLUMNS)[["Annual_Spending", "Spending_Lag_1"]].corr(method="spearman").iloc[0, 1]
        ui.callout("", "Reading the two methods together",
                   f"With lag 1, Spearman is <b>{spearman:.2f}</b> and Pearson is <b>{pearson:.2f}</b>. "
                   "When Spearman is clearly higher, the ranking of departments is stable but a few extreme years "
                   "weaken the linear relationship. The three lags are also strongly correlated with each other, "
                   "so they carry overlapping information.")

    ui.section("Largest one-year changes", "Department-years that differ most from the year before, Primary scenario.")
    changes = bundle["largest_changes"].copy()
    changes["Department"] = [ui.dept_label(code, names) for code in changes["Department_Code_norm"]]
    st.dataframe(
        changes[["Fiscal Year", "Department", "Spending_Lag_1", "Annual_Spending", "Change"]].head(10),
        hide_index=True, width="stretch",
        column_config={
            "Fiscal Year": st.column_config.NumberColumn("Fiscal year", format="%d"),
            "Spending_Lag_1": st.column_config.NumberColumn("Previous year ($)", format="dollar"),
            "Annual_Spending": st.column_config.NumberColumn("This year ($)", format="dollar"),
            "Change": st.column_config.NumberColumn("Change ($)", format="dollar"),
        },
    )
    ratio = changes["Change"].abs().iloc[3] / changes["Change"].abs().iloc[4]
    ui.footnote(f"The four largest changes are PUC and DPW in FY2018 and FY2019. Each is at least {ratio:.0f} times larger than "
                "any other change in 27 years, and the two departments almost cancel each other. See Data Preparation.")
