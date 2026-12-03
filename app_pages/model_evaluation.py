"""Model Evaluation: the three models against the previous-year baseline on validation and test years."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import ui
from app_state import (SELECTION_PRIMARY, SELECTION_SCENARIO, best_model_row, current_scenario, department_names,
                       get_forecasts, require_bundle, test_rows)
from data_utils import PRIMARY, SCENARIOS
from ml_pipeline import BASELINE, TARGET, evaluate_scenario, model_family, run_validation

bundle = require_bundle()
meta = bundle["meta"]
scenario = current_scenario()
names = department_names(bundle)
test_label = f"FY{meta['test_years'][0]} to FY{meta['test_years'][1]}"

ui.page_header(
    "Step 4 of 4",
    "Model evaluation",
    f"Each model family is tuned on the validation years FY{meta['validation_years'][0]} to FY{meta['validation_years'][-1]}, "
    f"refitted on all years up to FY{meta['train_end_year']} and tested on {test_label}. Every result is shown next to the "
    "previous-year baseline.",
)

if scenario == PRIMARY:
    selection = SELECTION_PRIMARY
    st.caption("Model configurations: selected on the Primary validation years (lowest mean validation MAE per family).")
else:
    selection = st.radio(
        "Model configurations", [SELECTION_PRIMARY, SELECTION_SCENARIO], horizontal=True, key="eval_selection",
        help="The first option uses the same configurations in every scenario, so differences come from the data only "
             "(this is the notebook approach). The second repeats the selection on this scenario's own validation years.")

rows = ui.sort_models(test_rows(bundle, scenario, selection))
baseline = rows[rows["Model"] == BASELINE].iloc[0]
models = rows[rows["Model"] != BASELINE]
best = best_model_row(rows)
best_tone, best_symbol, best_text = ui.versus_baseline(float(best["MAE_vs_Baseline"]))
beats = models[models["MAE_vs_Baseline"] < 0.995]
predictions = bundle["predictions"]
predictions = predictions[(predictions["Scenario"] == scenario) & (predictions["Selection"] == selection)]
context = f"{scenario} scenario, test years {test_label}"

tab_summary, tab_validation, tab_errors, tab_scenarios, tab_verify = st.tabs(
    ["Summary", "Validation and tuning", "Errors in detail", "Across scenarios", "Verify and download"])

# ------------------------------------------------------------------ summary
with tab_summary:
    if beats.empty:
        ui.callout("warn" if best_tone == "warn" else "bad", "No model beats the previous-year baseline on MAE",
                   f"{context}. The baseline has a mean absolute error of <b>{ui.fmt_money(baseline['MAE'])}</b>. The closest model, "
                   f"{best['Model']}, reaches <b>{ui.fmt_money(best['MAE'])}</b> ({best_text.lower()}). "
                   "For a one-year-ahead forecast of departmental spending, last year's value is the better forecast here.")
    else:
        listed = ", ".join(f"{row['Model']} ({ui.fmt_money(row['MAE'])})" for _, row in beats.iterrows())
        ui.callout("good", "At least one model has a lower MAE than the baseline",
                   f"{context}. Baseline MAE <b>{ui.fmt_money(baseline['MAE'])}</b>. Lower: {listed}.")

    k1, k2, k3, k4 = st.columns(4)
    ui.kpi(k1, "Baseline MAE", ui.fmt_money(baseline["MAE"]), f"WAPE {baseline['WAPE_pct']:.1f}%, {int(baseline['Rows'])} department-years", "neutral")
    ui.kpi(k2, "Lowest model MAE", ui.fmt_money(best["MAE"]), ui.family_label(best["Model"]), best_tone)
    ui.kpi(k3, "Lowest model vs baseline", f"{best_symbol} {ui.fmt_ratio(best['MAE_vs_Baseline'])}", best_text, best_tone)
    rmse_best = models.sort_values("RMSE").iloc[0]
    rmse_ratio = float(rmse_best["RMSE"] / baseline["RMSE"])
    rmse_tone, rmse_symbol, _ = ui.versus_baseline(rmse_ratio)
    ui.kpi(k4, "Lowest model RMSE", ui.fmt_money(rmse_best["RMSE"]),
           f"{ui.family_label(rmse_best['Model'])}. Baseline {ui.fmt_money(baseline['RMSE'])} ({rmse_symbol} {rmse_ratio:.2f}x)", rmse_tone)

    ui.section("Test-period comparison", f"{context}. MAE, RMSE and WAPE measure error: lower is better. R² is explained variance: higher is better.")
    table = rows.copy()
    table["Family"] = [ui.family_label(name) for name in table["Model"]]
    table["Compared with baseline"] = [
        "Benchmark" if name == BASELINE else f"{ui.versus_baseline(ratio)[1]} {ui.versus_baseline(ratio)[2]}"
        for name, ratio in zip(table["Model"], table["MAE_vs_Baseline"])]
    table["MAE_m"], table["RMSE_m"] = table["MAE"] / 1e6, table["RMSE"] / 1e6
    st.dataframe(
        table[["Family", "Model", "MAE_m", "RMSE_m", "WAPE_pct", "R2", "MAE_vs_Baseline", "Compared with baseline"]],
        hide_index=True, width="stretch",
        column_config={"Family": "Model", "Model": "Configuration",
                       "MAE_m": st.column_config.NumberColumn("MAE ($m)", format="%.1f"),
                       "RMSE_m": st.column_config.NumberColumn("RMSE ($m)", format="%.1f"),
                       "WAPE_pct": st.column_config.NumberColumn("WAPE (%)", format="%.1f"),
                       "R2": st.column_config.NumberColumn("R²", format="%.3f"),
                       "MAE_vs_Baseline": st.column_config.NumberColumn("MAE / baseline MAE", format="%.2f")})

    ordered = rows.iloc[::-1]
    labels = [ui.family_label(name) for name in ordered["Model"]]
    colours = [ui.style_for(name)["color"] for name in ordered["Model"]]
    metric_specs = [("MAE", "MAE ($ millions)", 1e6, "${:,.1f}m"), ("RMSE", "RMSE ($ millions)", 1e6, "${:,.1f}m"),
                    ("WAPE_pct", "WAPE (%)", 1, "{:.1f}%")]
    cols = st.columns([1.55, 1, 1, 1])
    for column, (metric, title, scale, pattern) in zip(cols[:3], metric_specs):
        with column:
            ui.chart_title(title, "Lower is better")
            values = ordered[metric] / scale
            fig = go.Figure(go.Bar(y=labels, x=values, orientation="h", marker={"color": colours},
                                   text=[pattern.format(v) for v in values], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}<br>" + title + ": %{x:,.2f}<extra></extra>"))
            fig.add_vline(x=float(baseline[metric]) / scale, line_dash="dash", line_color=ui.GREY, line_width=1.4)
            ui.style_figure(fig, height=250, legend=False)
            fig.update_xaxes(range=[0, float(values.max()) * 1.32])
            fig.update_yaxes(showgrid=False, showticklabels=(metric == "MAE"))
            ui.show(fig, key=f"metric_{metric}")
    with cols[3]:
        ui.chart_title("R²", "Higher is better. Axis does not start at zero")
        fig = go.Figure(go.Scatter(
            y=labels, x=ordered["R2"], mode="markers+text",
            marker={"color": colours, "size": 14, "symbol": [ui.style_for(name)["symbol"] for name in ordered["Model"]]},
            text=[f"{v:.3f}" for v in ordered["R2"]], textposition="middle right", cliponaxis=False,
            hovertemplate="%{y}<br>R² %{x:.4f}<extra></extra>"))
        ui.style_figure(fig, height=250, legend=False)
        low = float(min(ordered["R2"].min(), 0.8))
        fig.update_xaxes(range=[low - 0.01, 1.04])
        fig.update_yaxes(showgrid=False, showticklabels=False)
        ui.show(fig, key="metric_R2")
    ui.footnote("Dashed line: baseline. R² is high for every method, including the baseline, because departments differ so much "
                "in size. It says little about forecast quality here and is not used to rank the models.")

    ui.section("Training and test error", "A model that is much better on training years than on test years has overfitted.")
    final = bundle["final_evaluation"]
    both = ui.sort_models(final[(final["Scenario"] == scenario) & (final["Selection"] == selection)])
    fig = go.Figure()
    for split, pattern in [("Train", "/"), ("Test", "")]:
        part = both[both["Split"] == split]
        fig.add_trace(go.Bar(x=[ui.family_label(name) for name in part["Model"]], y=part["MAE"] / 1e6,
                             name=f"{split} years", marker={"color": [ui.style_for(name)["color"] for name in part["Model"]],
                                                            "pattern": {"shape": pattern, "fgcolor": "#FFFFFF"}},
                             text=[f"${v / 1e6:,.1f}m" for v in part["MAE"]], textposition="outside", cliponaxis=False,
                             hovertemplate="%{x}<br>" + split + " MAE $%{y:.1f}m<extra></extra>"))
    ui.style_figure(fig, height=330, y_title="MAE ($ millions)")
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_xaxes(showgrid=False)
    ui.show(fig, key="train_test")
    ui.footnote(f"Hatched bars: training years (up to FY{meta['train_end_year']}). Solid bars: test years. The baseline has nothing to fit, "
                "so its two bars only differ because the years differ.")

# ------------------------------------------------------------------ validation and tuning
with tab_validation:
    validation = bundle["validation_results"]
    validation = validation[validation["Scenario"] == scenario]
    summary = bundle["validation_summary"]
    summary = summary[summary["Scenario"] == scenario].sort_values("Mean_MAE")
    chosen = rows["Model"].tolist()

    ui.section("Validation error by year", f"{scenario} scenario. Each year is predicted by models trained on earlier years only.")
    left, right = st.columns([1.4, 1])
    with left:
        fig = go.Figure()
        for name in chosen:
            part = validation[validation["Model"] == name].sort_values("Validation_Year")
            style = ui.style_for(name)
            fig.add_trace(go.Scatter(x=part["Validation_Year"], y=part["MAE"] / 1e6, mode="lines+markers", name=ui.family_label(name),
                                     line={"color": style["color"], "dash": style["dash"], "width": 2.3},
                                     marker={"symbol": style["symbol"], "size": 9},
                                     hovertemplate=name + "<br>FY%{x}: MAE $%{y:.1f}m<extra></extra>"))
        ui.style_figure(fig, height=340, x_title="Validation year", y_title="MAE ($ millions)")
        fig.update_xaxes(dtick=1)
        fig.update_yaxes(rangemode="tozero")
        ui.show(fig, key="validation_years")
    with right:
        base_years = validation[validation["Model"] == BASELINE].set_index("Validation_Year")["MAE"]
        if scenario == PRIMARY:
            ui.callout("warn", "FY2019 decides the selection",
                       f"The baseline error is <b>{ui.fmt_money(base_years.get(2019))}</b> in FY2019 but only "
                       f"{ui.fmt_money(base_years.get(2020))} and {ui.fmt_money(base_years.get(2021))} in the next two years. "
                       "FY2019 follows the PUC and DPW values of FY2018, which the baseline simply repeats. Averaged over the three "
                       "years the tree models look better than the baseline, but on the test years the baseline wins clearly. "
                       "The validation ranking in the Primary scenario therefore depends on two department-years.")
        else:
            ui.callout("", "Validation in this scenario",
                       f"Baseline validation MAE: {ui.fmt_money(base_years.get(2019))} (FY2019), {ui.fmt_money(base_years.get(2020))} (FY2020), "
                       f"{ui.fmt_money(base_years.get(2021))} (FY2021). Compare this with the Primary scenario, where FY2019 is several "
                       "times larger because the baseline repeats the FY2018 values of PUC and DPW.")
        st.dataframe(
            summary.groupby("Family").head(1)[["Mean_MAE", "Model"]].assign(Mean_MAE=lambda d: d["Mean_MAE"] / 1e6),
            hide_index=True, width="stretch",
            column_config={"Mean_MAE": st.column_config.NumberColumn("Mean MAE ($m)", format="%.1f", width="small"),
                           "Model": "Best configuration per family"})

    ui.section("Hyperparameter tuning", "Mean validation MAE of every tree configuration. Lower is better.")
    grid = summary[summary["Family"].isin(["Decision Tree", "Random Forest"])].copy()
    parts = grid["Model"].str.extract(r"\((level|change), depth=(\d+), leaf=(\d+)\)")
    grid["Target form"], grid["Depth"], grid["Leaf"] = parts[0], parts[1].astype(int), parts[2].astype(int)
    baseline_validation = float(summary.loc[summary["Family"] == "Baseline", "Mean_MAE"].iloc[0]) / 1e6
    leaf_colours = {3: "#8FB0CC", 5: ui.BLUE, 10: ui.NAVY}
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.05, subplot_titles=("Decision Tree", "Random Forest"))
    for column, family in enumerate(["Decision Tree", "Random Forest"], start=1):
        for form, dash, symbol in [("level", "solid", "circle"), ("change", "dash", "x")]:
            for leaf, colour in leaf_colours.items():
                part = grid[(grid["Family"] == family) & (grid["Target form"] == form) & (grid["Leaf"] == leaf)].sort_values("Depth")
                fig.add_trace(go.Scatter(
                    x=part["Depth"], y=part["Mean_MAE"] / 1e6, mode="lines+markers", name=f"{form}, min leaf {leaf}",
                    legendgroup=f"{form}{leaf}", showlegend=(column == 1),
                    line={"color": colour, "dash": dash, "width": 2}, marker={"symbol": symbol, "size": 8},
                    hovertemplate=family + f" ({form}, leaf {leaf})<br>depth %{{x}}: $%{{y:.1f}}m<extra></extra>"), row=1, col=column)
        fig.add_hline(y=baseline_validation, line_dash="dot", line_color=ui.GREY, line_width=1.6, row=1, col=column)
    ui.style_figure(fig, height=430, margin_top=40)
    fig.update_xaxes(title_text="Maximum depth", tickvals=meta["grid"]["max_depth"])
    fig.update_yaxes(title_text="Mean validation MAE ($ millions)", col=1)
    fig.update_layout(margin={"b": 100}, legend={"orientation": "h", "yanchor": "top", "y": -0.3, "xanchor": "left", "x": 0})
    ui.show(fig, key="tuning")
    ui.footnote("Solid lines: level form. Dashed lines: change form. Darker lines: larger minimum leaf size. Dotted grey line: baseline. "
                f"Grid: depth {meta['grid']['max_depth']}, minimum rows per leaf {meta['grid']['min_samples_leaf']}, "
                f"{meta['grid']['n_estimators']} trees for Random Forest. Linear Regression has no hyperparameters.")
    with st.expander("All validated configurations"):
        st.dataframe(summary.assign(Mean_MAE=summary["Mean_MAE"] / 1e6, Mean_RMSE=summary["Mean_RMSE"] / 1e6)
                     [["Family", "Model", "Mean_MAE", "Mean_RMSE", "Mean_WAPE_pct", "Mean_R2"]],
                     hide_index=True, width="stretch",
                     column_config={"Mean_MAE": st.column_config.NumberColumn("Mean MAE ($m)", format="%.1f"),
                                    "Mean_RMSE": st.column_config.NumberColumn("Mean RMSE ($m)", format="%.1f"),
                                    "Mean_WAPE_pct": st.column_config.NumberColumn("Mean WAPE (%)", format="%.1f"),
                                    "Mean_R2": st.column_config.NumberColumn("Mean R²", format="%.3f")})

# ------------------------------------------------------------------ errors in detail
with tab_errors:
    yearly = bundle["yearly_results"]
    yearly = yearly[(yearly["Scenario"] == scenario) & (yearly["Selection"] == selection)]
    left, right = st.columns([1.1, 1])
    with left:
        ui.section("Test error by fiscal year", f"{scenario} scenario, MAE in $ millions.")
        fig = go.Figure()
        for name in rows["Model"]:
            part = yearly[yearly["Model"] == name].sort_values("Fiscal Year")
            style = ui.style_for(name)
            fig.add_trace(go.Scatter(x=part["Fiscal Year"], y=part["MAE"] / 1e6, mode="lines+markers", name=ui.family_label(name),
                                     line={"color": style["color"], "dash": style["dash"], "width": 2.3},
                                     marker={"symbol": style["symbol"], "size": 9},
                                     hovertemplate=name + "<br>FY%{x}: MAE $%{y:.1f}m<extra></extra>"))
        ui.style_figure(fig, height=380, x_title="Fiscal year", y_title="MAE ($ millions)")
        fig.update_xaxes(dtick=1)
        fig.update_yaxes(rangemode="tozero")
        ui.show(fig, key="yearly_mae")
    with right:
        ui.section("Departments with the largest errors", "Mean absolute error over the test years, $ millions.")
        errors = predictions.assign(Error=(predictions[TARGET] - predictions["Predicted_Spending"]).abs())
        by_department = errors.pivot_table(index="Department_Code_norm", columns="Model", values="Error", aggfunc="mean")
        top = by_department.sort_values(BASELINE, ascending=False).head(8).iloc[::-1]
        fig = go.Figure()
        for name in rows["Model"]:
            style = ui.style_for(name)
            fig.add_trace(go.Bar(y=top.index, x=top[name] / 1e6, orientation="h", name=ui.family_label(name),
                                 marker={"color": style["color"]},
                                 hovertemplate="%{y}<br>" + name + ": $%{x:.1f}m<extra></extra>"))
        ui.style_figure(fig, height=380, x_title="Mean absolute error ($ millions)")
        fig.update_layout(barmode="group", bargap=0.2, legend={"traceorder": "normal"})
        fig.update_yaxes(showgrid=False)
        ui.show(fig, key="department_errors")
    ui.footnote("Departments are ordered by the baseline error. Because errors are in dollars, the largest departments decide every "
                "metric on this page.")

    ui.section("Actual and predicted spending", f"{context}. One point per department and year.")
    log_axes = st.toggle("Logarithmic axes (shows small departments)", value=False, key="eval_log")
    fig = make_subplots(rows=1, cols=4, shared_yaxes=True, horizontal_spacing=0.02,
                        subplot_titles=[ui.family_label(name) for name in rows["Model"]])
    scale = 1.0 if log_axes else 1e9
    for column, name in enumerate(rows["Model"], start=1):
        part = predictions[predictions["Model"] == name]
        if log_axes:
            part = part[(part[TARGET] > 0) & (part["Predicted_Spending"] > 0)]
        style = ui.style_for(name)
        low, high = float(part[TARGET].min()) / scale, float(part[TARGET].max()) / scale
        fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", line={"color": ui.INK, "dash": "dash", "width": 1},
                                 hoverinfo="skip", showlegend=False), row=1, col=column)
        fig.add_trace(go.Scatter(
            x=part[TARGET] / scale, y=part["Predicted_Spending"] / scale, mode="markers", showlegend=False,
            marker={"color": style["color"], "symbol": style["symbol"], "size": 7, "opacity": 0.7, "line": {"width": 0.5, "color": "#FFFFFF"}},
            customdata=np.stack([part["Department_Code_norm"], part["Fiscal Year"], part[TARGET], part["Predicted_Spending"]], axis=1),
            hovertemplate="%{customdata[0]} FY%{customdata[1]}<br>Actual $%{customdata[2]:,.0f}<br>Predicted $%{customdata[3]:,.0f}<extra></extra>"),
            row=1, col=column)
    ui.style_figure(fig, height=380, legend=False, margin_top=50)
    unit = "$, log scale" if log_axes else "$ billions"
    fig.update_xaxes(title_text=f"Actual ({unit})", type="log" if log_axes else "linear")
    fig.update_yaxes(type="log" if log_axes else "linear")
    fig.update_yaxes(title_text=f"Predicted ({unit})", col=1)
    ui.show(fig, key="actual_predicted")
    ui.footnote("Points on the dashed line are predicted exactly. In level form a tree model cannot predict more than the largest "
                "spending in its training years, which shows as a flat row of points on the right. The change form does not "
                "have this limit.")

# ------------------------------------------------------------------ across scenarios
with tab_scenarios:
    ui.section("Does the conclusion depend on the FY2018 records?",
               "MAE of each model divided by the baseline MAE, test years. Below 1.0 the model beats the baseline.")
    rule = st.radio("Model configurations used in every scenario", [SELECTION_PRIMARY, SELECTION_SCENARIO], horizontal=True,
                    key="scenario_rule",
                    format_func=lambda v: "Same as Primary (data effect only)" if v == SELECTION_PRIMARY else "Re-selected in each scenario")
    final = bundle["final_evaluation"]
    compare = final[(final["Split"] == "Test") & (final["Selection"] == rule) & (final["Model"] != BASELINE)].copy()
    compare["Family"] = compare["Model"].map(model_family)
    families = ["Linear Regression", "Decision Tree", "Random Forest"]
    fig = go.Figure()
    for name in SCENARIOS:
        part = compare[compare["Scenario"] == name].set_index("Family").reindex(families)
        fig.add_trace(go.Bar(
            x=families, y=part["MAE_vs_Baseline"], name=name,
            marker={"color": [ui.MODEL_STYLE[family]["color"] for family in families],
                    "pattern": {"shape": ui.SCENARIO_STYLE[name]["pattern"], "fgcolor": "#FFFFFF"},
                    "line": {"color": "#FFFFFF", "width": 1}},
            text=[f"{v:.2f}x" for v in part["MAE_vs_Baseline"]], textposition="outside", cliponaxis=False,
            customdata=part[["Model"]].to_numpy(),
            hovertemplate=name + "<br>%{customdata[0]}<br>%{y:.2f} x baseline MAE<extra></extra>"))
    fig.add_hline(y=1.0, line_dash="dash", line_color=ui.INK, line_width=1.4,
                  annotation_text="Baseline = 1.0", annotation_position="bottom left", annotation_font_size=11)
    ui.style_figure(fig, height=400, y_title="MAE / baseline MAE")
    fig.update_layout(barmode="group", bargap=0.28)
    fig.update_xaxes(showgrid=False)
    ui.show(fig, key="scenario_compare")
    ui.footnote("Colour: model. Fill pattern: scenario (solid Primary, striped PUC sensitivity, crossed PUC + DPW sensitivity). "
                "The baseline MAE on the test years is the same in all scenarios because no test-year record is changed.")

    paired = final[(final["Scenario"] == SCENARIOS[2]) & (final["Split"] == "Test") & (final["Selection"] == SELECTION_SCENARIO)
                   & (final["Model"] != BASELINE)]
    primary = final[(final["Scenario"] == PRIMARY) & (final["Split"] == "Test") & (final["Selection"] == SELECTION_PRIMARY)
                    & (final["Model"] != BASELINE)]
    ui.callout("", "What the comparison shows",
               f"In the Primary data the models have {primary['MAE_vs_Baseline'].min():.2f} to {primary['MAE_vs_Baseline'].max():.2f} times the "
               "baseline error. Removing only the two PUC records changes little, because DPW still carries the other side of the "
               f"offset. Removing both sides brings the models to {paired['MAE_vs_Baseline'].min():.2f} to {paired['MAE_vs_Baseline'].max():.2f} "
               "times the baseline error when the selection is repeated on that data. Two department-years in the training data "
               "therefore explain most of the gap. In no scenario does a model beat the baseline on MAE, so the main conclusion holds: "
               "for one-year-ahead forecasts the previous year's spending is very hard to improve on with these features.")
    with st.expander("All test results"):
        every = final[final["Split"] == "Test"].copy()
        every["MAE_m"], every["RMSE_m"] = every["MAE"] / 1e6, every["RMSE"] / 1e6
        st.dataframe(every.sort_values(["Scenario", "Selection", "MAE"])[
            ["Scenario", "Selection", "Model", "MAE_m", "RMSE_m", "WAPE_pct", "R2", "MAE_vs_Baseline"]],
            hide_index=True, width="stretch",
            column_config={"MAE_m": st.column_config.NumberColumn("MAE ($m)", format="%.1f"),
                           "RMSE_m": st.column_config.NumberColumn("RMSE ($m)", format="%.1f"),
                           "WAPE_pct": st.column_config.NumberColumn("WAPE (%)", format="%.1f"),
                           "R2": st.column_config.NumberColumn("R²", format="%.3f"),
                           "MAE_vs_Baseline": st.column_config.NumberColumn("MAE / baseline MAE", format="%.2f")})

# ------------------------------------------------------------------ verify and download
with tab_verify:
    ui.section("Where these numbers come from",
               "The results on this page were computed by the build script with the same functions the app uses for live training.")
    versions = meta["versions"]
    st.markdown(
        f"- Source file: `{meta['source_file']}` ({meta['raw_rows']:,} records), SHA-256 of the CSV content `{meta['source_sha256'][:16]}...`\n"
        f"- Prepared on {meta['built_at_utc']} UTC with Python {versions['python']}, pandas {versions['pandas']}, "
        f"scikit-learn {versions['scikit-learn']}\n"
        f"- Random seed 42 for the tree models. {ui.esc('Rebuild with')} `python build_app_data.py`"
    )
    ui.callout("", "The test years are not a fully unseen test set",
               f"{test_label} were looked at more than once while this project was developed. Hyperparameters were chosen on the "
               "validation years only, but the reported test errors may still be slightly optimistic.")

    ui.section("Recompute now", f"Repeats validation, selection and testing for the {scenario} scenario in this session (about half a minute) "
                                "and compares the result with the stored numbers.")
    if st.button(f"Recompute the {scenario} scenario", type="primary", key="recompute"):
        with st.status("Running validation on the full grid ...", expanded=True) as status:
            forecast = get_forecasts()[scenario]
            _, live_summary, live_selected, specs = run_validation(forecast)
            st.write("Selected: " + ", ".join(live_selected))
            status.update(label="Refitting the selected models and testing ...")
            live_results, _ = evaluate_scenario(forecast, scenario, live_selected, specs)
            status.update(label="Finished", state="complete")
        stored = test_rows(bundle, scenario, SELECTION_SCENARIO).set_index("Model")
        live = live_results[live_results["Split"] == "Test"].set_index("Model")
        same_models = sorted(stored.index) == sorted(live.index)
        difference = float((live.loc[stored.index, "MAE"] - stored["MAE"]).abs().max()) if same_models else float("nan")
        if same_models and difference < 1.0:
            ui.callout("good", "The live run reproduces the stored results",
                       f"Same selected configurations. Largest difference in test MAE: ${difference:,.4f}.")
        else:
            ui.callout("bad", "The live run differs from the stored results",
                       "The selected configurations or the test errors are not the same. Rebuild the data bundle with "
                       "<code>python build_app_data.py</code> in the environment described in the README.")
        st.dataframe(live[["MAE", "RMSE", "R2", "WAPE_pct", "MAE_vs_Baseline"]].reset_index(), hide_index=True, width="stretch")

    ui.section("Downloads")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Test comparison, all scenarios (CSV)",
                       bundle["final_evaluation"].to_csv(index=False).encode("utf-8"), "test_comparison.csv", "text/csv", key="dl_final")
    d2.download_button("Department-level test predictions (CSV)",
                       bundle["predictions"].to_csv(index=False).encode("utf-8"), "test_predictions.csv", "text/csv", key="dl_predictions")
    d3.download_button("Validation results, full grid (CSV)",
                       bundle["validation_results"].to_csv(index=False).encode("utf-8"), "validation_results.csv", "text/csv", key="dl_validation")
