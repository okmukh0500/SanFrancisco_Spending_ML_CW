"""Overview: what the project asks, the size of the data and the headline result."""
import plotly.graph_objects as go
import streamlit as st

import ui
from app_state import SELECTION_PRIMARY, best_model_row, current_scenario, department_names, require_bundle, test_rows
from data_utils import PRIMARY
from ml_pipeline import BASELINE, model_family

bundle = require_bundle()
meta = bundle["meta"]
scenario = current_scenario()
names = department_names(bundle)
panels = bundle["panels"]
panel = panels[panels["Scenario"] == scenario]

ui.page_header(
    "Machine Learning and Data Analytics coursework",
    "Can a model forecast next year's departmental spending better than last year's value?",
    "One-year-ahead forecasts of annual spending for San Francisco city departments, compared with the "
    "simplest possible benchmark: next year equals this year.",
)

# ------------------------------------------------------------------ KPI row
rows = test_rows(bundle, scenario, SELECTION_PRIMARY)
baseline_mae = float(rows.loc[rows["Model"] == BASELINE, "MAE"].iloc[0])
best = best_model_row(rows)
tone, symbol, verdict_text = ui.versus_baseline(float(best["MAE_vs_Baseline"]))
latest_year = meta["last_fiscal_year"]
latest_total = float(panel.loc[panel["Fiscal Year"] == latest_year, "Annual_Spending"].sum())

k1, k2, k3, k4, k5 = st.columns(5)
ui.kpi(k1, "Source records", ui.fmt_int(meta["raw_rows"]),
       f"Accounting records, FY{meta['file_first_year']} to FY{meta['file_last_year']} in the file")
ui.kpi(k2, "Analysis period", f"{meta['last_fiscal_year'] - meta['first_fiscal_year'] + 1} years",
       f"FY{meta['first_fiscal_year']} to FY{meta['last_fiscal_year']}, complete fiscal years (1 July to 30 June)")
ui.kpi(k3, "Departments", ui.fmt_int(meta["departments"]),
       f"{meta['panel_rows']:,} department-years, {meta['modelling_rows']:,} with three years of history")
ui.kpi(k4, f"Target total, FY{latest_year}", ui.fmt_money(latest_total),
       "Sum of departmental targets. Analyst-defined, not official net spending")
ui.kpi(k5, "Closest model vs baseline", f"{symbol} {ui.fmt_ratio(best['MAE_vs_Baseline'])}",
       f"{ui.family_label(best['Model'])}: test MAE {ui.fmt_money(best['MAE'])} against {ui.fmt_money(baseline_mae)}",
       tone)

# ------------------------------------------------------------------ headline
beats = float(best["MAE_vs_Baseline"]) < 0.995
if beats:
    head = f"{scenario}: {ui.family_label(best['Model'])} has a lower test error than the baseline"
    body = (f"Test years FY2022 to FY2026. {ui.family_label(best['Model'])} reaches a mean absolute error of "
            f"<b>{ui.fmt_money(best['MAE'])}</b>, the baseline <b>{ui.fmt_money(baseline_mae)}</b>.")
else:
    head = f"{scenario}: no model beats the previous-year baseline"
    body = (f"Test years FY2022 to FY2026. Repeating last year's spending gives a mean absolute error of "
            f"<b>{ui.fmt_money(baseline_mae)}</b>. The closest model, {ui.family_label(best['Model'])}, reaches "
            f"<b>{ui.fmt_money(best['MAE'])}</b> ({verdict_text.lower()}).")
if scenario == PRIMARY:
    body += (" Most of this gap comes from two department-years in the training data (PUC and DPW in FY2018). "
             "The sensitivity scenarios in the sidebar show how the picture changes without them.")
ui.callout("good" if beats else ("warn" if tone == "warn" else "bad"), head, body)

# ------------------------------------------------------------------ charts
left, right = st.columns([1.55, 1])
with left:
    ui.chart_title("Sum of departmental spending targets by fiscal year",
                   f"{scenario} scenario, $ billions. Shaded: validation years (FY2019 to FY2021) and test years (FY2022 to FY2026).")
    trend = panel.groupby("Fiscal Year")["Annual_Spending"].sum() / 1e9
    fig = go.Figure()
    fig.add_vrect(x0=2018.5, x1=2021.5, fillcolor=ui.AMBER, opacity=0.08, line_width=0,
                  annotation_text="Validation", annotation_position="top left", annotation_font_size=11)
    fig.add_vrect(x0=2021.5, x1=2026.5, fillcolor=ui.TEAL, opacity=0.08, line_width=0,
                  annotation_text="Test", annotation_position="top left", annotation_font_size=11)
    fig.add_trace(go.Scatter(x=trend.index, y=trend.values, mode="lines+markers", name="Sum of targets",
                             line={"color": ui.NAVY, "width": 2.5}, marker={"size": 6},
                             hovertemplate="FY%{x}<br>$%{y:.2f}bn<extra></extra>"))
    ui.style_figure(fig, height=360, legend=False, x_title="Fiscal year", y_title="$ billions")
    fig.update_yaxes(rangemode="tozero", tickprefix="$", ticksuffix="bn")
    fig.update_xaxes(dtick=2)
    ui.show(fig, key="overview_trend")

with right:
    ui.chart_title("Test error by model", "Mean absolute error, FY2022 to FY2026, $ millions. Lower is better.")
    ordered = ui.sort_models(rows).iloc[::-1]
    fig = go.Figure(go.Bar(
        y=[ui.family_label(m) for m in ordered["Model"]], x=ordered["MAE"] / 1e6, orientation="h",
        marker={"color": [ui.style_for(m)["color"] for m in ordered["Model"]]},
        text=[ui.fmt_money(v) for v in ordered["MAE"]], textposition="outside", cliponaxis=False,
        customdata=ordered[["Model", "MAE_vs_Baseline"]].to_numpy(),
        hovertemplate="%{customdata[0]}<br>MAE $%{x:.1f}m<br>%{customdata[1]:.2f} x baseline<extra></extra>",
    ))
    fig.add_vline(x=baseline_mae / 1e6, line_dash="dash", line_color=ui.GREY, line_width=1.5)
    ui.style_figure(fig, height=360, legend=False, x_title="MAE ($ millions)")
    fig.update_xaxes(range=[0, float(ordered["MAE"].max()) / 1e6 * 1.22])
    fig.update_yaxes(showgrid=False)
    ui.show(fig, key="overview_mae")
    ui.footnote("Dashed line: baseline. Models use the configurations selected on the Primary validation years.")

left, right = st.columns([1.55, 1])
with left:
    ui.chart_title(f"Ten largest departments in FY{latest_year}",
                   f"Annual spending target, {scenario} scenario, $ billions.")
    top = panel[panel["Fiscal Year"] == latest_year].nlargest(10, "Annual_Spending").iloc[::-1]
    fig = go.Figure(go.Bar(
        y=[ui.dept_label(c, names) for c in top["Department_Code_norm"]], x=top["Annual_Spending"] / 1e9,
        orientation="h", marker={"color": ui.NAVY},
        text=[ui.fmt_money(v) for v in top["Annual_Spending"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>$%{x:.2f}bn<extra></extra>",
    ))
    ui.style_figure(fig, height=380, legend=False, x_title="$ billions")
    fig.update_xaxes(range=[0, float(top["Annual_Spending"].max()) / 1e9 * 1.16], tickprefix="$", ticksuffix="bn")
    fig.update_yaxes(showgrid=False)
    ui.show(fig, key="overview_top")

with right:
    ui.chart_title("How to read this app")
    st.markdown(
        "**Explore Data** shows the source records, their distributions and how spending relates to the previous year.\n\n"
        "**Data Preparation** shows every filter, the quality checks and the records behind the sensitivity scenarios.\n\n"
        "**Model Training** trains one model for a chosen year, with the validated or with your own settings.\n\n"
        "**Model Evaluation** compares the three models with the baseline on validation and test years."
    )
    ui.callout("", "Three things to keep in mind",
               "The target is an analyst-defined departmental measure, not official net spending. "
               "The test years were looked at during development, so they are not a fully unseen test set. "
               "All errors are in dollars, so large departments dominate every metric.")
