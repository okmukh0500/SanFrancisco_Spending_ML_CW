"""Model Training: train one model for one forecast year, with validated or custom settings."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from app_state import SELECTION_SCENARIO, current_scenario, department_names, get_forecasts, require_bundle
from ml_pipeline import (BASELINE, FAMILIES, MAX_DEPTHS, MIN_SAMPLES_LEAF, N_ESTIMATORS, TARGET, build_model_specs,
                         fit_model, make_user_spec, predict_spending, regression_metrics, spec_name)

bundle = require_bundle()
meta = bundle["meta"]
scenario = current_scenario()
names = department_names(bundle)
forecast = get_forecasts()[scenario]

ui.page_header(
    "Step 3 of 4",
    "Model training and inference",
    "Train one model on all years before a chosen fiscal year and forecast that year for every department. "
    "The previous-year baseline is always shown next to the model.",
)


@st.cache_data(show_spinner="Training the model ...")
def train_and_predict(scenario_name: str, family: str, target_form: str, depth: int, leaf: int, trees: int, year: int):
    """Fit on fiscal years before ``year`` and predict ``year``. Cached per configuration."""
    data = get_forecasts()[scenario_name]
    train = data[data["Fiscal Year"] < year]
    target_year = data[data["Fiscal Year"] == year]
    spec = make_user_spec(family, target_form, depth, leaf, trees)
    model = fit_model(spec, train)
    result = target_year[["Fiscal Year", "Department_Code_norm", TARGET, "Spending_Lag_1"]].copy()
    result["Model_Prediction"] = predict_spending(model, spec, target_year)
    result["Baseline_Prediction"] = target_year["Spending_Lag_1"].to_numpy(dtype=float)

    estimator = model.named_steps["model"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    weights = getattr(estimator, "feature_importances_", None)
    kind = "importance"
    if weights is None:
        weights, kind = np.abs(estimator.coef_), "coefficient"
    drivers = pd.DataFrame({"Feature": feature_names, "Weight": weights})
    drivers["Group"] = drivers["Feature"].map(
        lambda name: "Department code (all dummies)" if name.startswith("department__")
        else name.replace("numeric__", "").replace("Spending_Lag_", "Spending lag "))
    return result, len(train), spec, drivers.groupby("Group", as_index=False)["Weight"].sum(), kind


# ------------------------------------------------------------------ configuration
selected = bundle["selected_models"]
validated = selected[(selected["Scenario"] == scenario) & (selected["Selection"] == SELECTION_SCENARIO)].set_index("Family")["Model"]
specs = build_model_specs()

config, results_area = st.columns([1, 2.5], gap="large")
with config:
    ui.section("Configuration")
    family = st.selectbox("Algorithm", FAMILIES, index=2, key="train_family",
                          help="Linear Regression fits one straight-line relationship. A Decision Tree splits the data "
                               "into groups. A Random Forest averages many trees.")
    mode = st.radio("Settings", ["Validation-selected", "Custom (experimental)"], key="train_mode",
                    help="Validation-selected uses the configuration with the lowest mean validation error for this "
                         "scenario. Custom lets you try other values. Custom results are for exploration only.")
    validated_spec = specs[validated[family]]
    if family == "Linear Regression":
        target_form, depth, leaf, trees = "level", 5, 5, N_ESTIMATORS
        st.caption("Linear Regression has no hyperparameters to tune. Numeric features are standardised and the "
                   "department code is one-hot encoded.")
    elif mode == "Validation-selected":
        target_form = validated_spec["target"]
        depth = validated_spec["params"]["max_depth"]
        leaf = validated_spec["params"]["min_samples_leaf"]
        trees = validated_spec["params"].get("n_estimators", N_ESTIMATORS)
        st.caption(f"Selected on the validation years of the {scenario} scenario: **{validated[family]}**.")
    else:
        target_form = st.selectbox(
            "Target form", ["level", "change"], key="train_target",
            format_func=lambda v: "Level: predict spending" if v == "level" else "Change: predict change from last year",
            help="A tree predicts the average of a group, so in level form it can never predict more than the largest "
                 "spending it saw in training. In change form it predicts the change and adds last year's spending.")
        depth = st.select_slider("Maximum tree depth", MAX_DEPTHS, value=5, key="train_depth",
                                 help="How many splits in a row a tree may make. Deeper trees fit the training data "
                                      "more closely and overfit more easily.")
        leaf = st.select_slider("Minimum rows per leaf", MIN_SAMPLES_LEAF, value=5, key="train_leaf",
                                help="The smallest group a tree may form. Larger values give smoother, more stable predictions.")
        trees = N_ESTIMATORS
        if family == "Random Forest":
            trees = st.select_slider("Number of trees", [100, 200, 300], value=N_ESTIMATORS, key="train_trees",
                                     help="More trees give more stable averages and take longer to train.")
    years = sorted(int(y) for y in forecast["Fiscal Year"].unique() if y >= meta["validation_years"][0])
    year = st.select_slider("Fiscal year to forecast", years, value=years[-1], key="train_year",
                            help="The model is trained on all earlier fiscal years only.")
    role = "a validation year" if year in meta["validation_years"] else "a test year"
    st.caption(f"FY{year} is {role}. Training uses FY{int(forecast['Fiscal Year'].min())} to FY{year - 1}.")

predictions, train_rows, spec, drivers, driver_kind = train_and_predict(scenario, family, target_form, depth, leaf, trees, year)
model_metrics = regression_metrics(predictions[TARGET], predictions["Model_Prediction"])
baseline_metrics = regression_metrics(predictions[TARGET], predictions["Baseline_Prediction"])
ratio = model_metrics["MAE"] / baseline_metrics["MAE"]
tone, symbol, verdict = ui.versus_baseline(ratio)
model_label = spec_name(spec)
is_validated = family == "Linear Regression" or mode == "Validation-selected"
style = ui.style_for(family)

with results_area:
    if is_validated:
        ui.callout("", f"Validated configuration: {model_label}",
                   f"{scenario} scenario, forecast for FY{year}, trained on {train_rows:,} department-years from earlier fiscal years.")
    else:
        ui.callout("warn", f"Experimental configuration: {model_label}",
                   "These settings were chosen by hand on this page. Trying settings and looking at validation or test years "
                   "is exploration. It is not the validated model selection reported on the Model Evaluation page.")
    k1, k2, k3, k4 = st.columns(4)
    ui.kpi(k1, "Model MAE", ui.fmt_money(model_metrics["MAE"]), f"{len(predictions)} departments, FY{year}")
    ui.kpi(k2, "Baseline MAE", ui.fmt_money(baseline_metrics["MAE"]), "Forecast = previous year's spending", "neutral")
    ui.kpi(k3, "Model vs baseline", f"{symbol} {ui.fmt_ratio(ratio)}", verdict, tone)
    ui.kpi(k4, "Model WAPE", f"{model_metrics['WAPE_pct']:.1f}%", f"Baseline {baseline_metrics['WAPE_pct']:.1f}%. Total error / total spending")

    tab_fit, tab_errors, tab_department, tab_drivers = st.tabs(
        ["Actual vs predicted", "Largest errors", "One department", "What the model uses"])

    with tab_fit:
        ui.chart_title(f"Actual and predicted spending, FY{year}",
                       "One point per department. Points on the dashed line are predicted exactly.")
        log_axes = st.toggle("Logarithmic axes (shows small departments)", value=False, key="train_log")
        shown = predictions[(predictions[TARGET] > 0) & (predictions["Model_Prediction"] > 0) & (predictions["Baseline_Prediction"] > 0)] \
            if log_axes else predictions
        scale = 1.0 if log_axes else 1e6
        fig = go.Figure()
        low = float(min(shown[TARGET].min(), shown["Model_Prediction"].min(), shown["Baseline_Prediction"].min())) / scale
        high = float(max(shown[TARGET].max(), shown["Model_Prediction"].max(), shown["Baseline_Prediction"].max())) / scale
        fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Perfect prediction",
                                 line={"color": ui.INK, "dash": "dash", "width": 1.2}, hoverinfo="skip"))
        base_style = ui.MODEL_STYLE["Baseline"]
        for column, label, st_ in [("Baseline_Prediction", base_style["label"], base_style), ("Model_Prediction", family, style)]:
            fig.add_trace(go.Scatter(
                x=shown[TARGET] / scale, y=shown[column] / scale, mode="markers", name=label,
                marker={"color": st_["color"], "symbol": st_["symbol"], "size": 9, "opacity": 0.8,
                        "line": {"width": 0.6, "color": "#FFFFFF"}},
                customdata=np.stack([shown["Department_Code_norm"], shown[TARGET], shown[column]], axis=1),
                hovertemplate="%{customdata[0]}<br>Actual $%{customdata[1]:,.0f}<br>Predicted $%{customdata[2]:,.0f}<extra>" + label + "</extra>"))
        unit = "$, log scale" if log_axes else "$ millions"
        ui.style_figure(fig, height=470, x_title=f"Actual annual spending ({unit})", y_title=f"Predicted annual spending ({unit})")
        if log_axes:
            fig.update_xaxes(type="log", tickprefix="$")
            fig.update_yaxes(type="log", tickprefix="$")
            ui.footnote(f"{len(predictions) - len(shown)} departments with a zero or negative value are hidden on logarithmic axes.")
        ui.show(fig, key="train_scatter")

    with tab_errors:
        ui.chart_title("Ten largest absolute errors of the model", f"FY{year}, $ millions, with the baseline error for the same department")
        errors = predictions.assign(
            Model_Error=(predictions[TARGET] - predictions["Model_Prediction"]).abs(),
            Baseline_Error=(predictions[TARGET] - predictions["Baseline_Prediction"]).abs(),
        ).nlargest(10, "Model_Error").iloc[::-1]
        labels = [ui.dept_label(code, names) for code in errors["Department_Code_norm"]]
        fig = go.Figure()
        fig.add_trace(go.Bar(y=labels, x=errors["Baseline_Error"] / 1e6, orientation="h", name=ui.MODEL_STYLE["Baseline"]["label"],
                             marker={"color": ui.GREY, "pattern": {"shape": "/", "fgcolor": "#FFFFFF"}},
                             hovertemplate="%{y}<br>Baseline error $%{x:.1f}m<extra></extra>"))
        fig.add_trace(go.Bar(y=labels, x=errors["Model_Error"] / 1e6, orientation="h", name=family, marker={"color": style["color"]},
                             hovertemplate="%{y}<br>Model error $%{x:.1f}m<extra></extra>"))
        ui.style_figure(fig, height=470, x_title="Absolute error ($ millions)")
        fig.update_layout(barmode="group", bargap=0.22)
        fig.update_yaxes(showgrid=False)
        ui.show(fig, key="train_errors")
        ui.footnote("Errors are in dollars, so the largest departments dominate. A small department can have a large "
                    "percentage error and still not appear here.")

    with tab_department:
        codes = sorted(predictions["Department_Code_norm"].unique())
        default = codes.index("DPH") if "DPH" in codes else 0
        code = st.selectbox("Department", codes, index=default, format_func=lambda c: ui.dept_label(c, names), key="train_department")
        row = predictions[predictions["Department_Code_norm"] == code].iloc[0]
        panel = bundle["panels"]
        history = panel[(panel["Scenario"] == scenario) & (panel["Department_Code_norm"] == code)
                        & (panel["Fiscal Year"] <= year)].sort_values("Fiscal Year")
        k1, k2, k3 = st.columns(3)
        ui.kpi(k1, f"Actual, FY{year}", ui.fmt_money(row[TARGET]), ui.dept_label(code, names))
        ui.kpi(k2, f"{family} forecast", ui.fmt_money(row["Model_Prediction"]),
               f"Error {ui.fmt_money(abs(row[TARGET] - row['Model_Prediction']))}")
        ui.kpi(k3, "Baseline forecast", ui.fmt_money(row["Baseline_Prediction"]),
               f"Error {ui.fmt_money(abs(row[TARGET] - row['Baseline_Prediction']))}", "neutral")
        ui.chart_title("History and one-year-ahead forecast", "$ millions")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=history["Fiscal Year"], y=history["Annual_Spending"] / 1e6, mode="lines+markers", name="Actual spending",
                                 line={"color": ui.NAVY, "width": 2.2}, marker={"size": 6},
                                 hovertemplate="FY%{x}<br>Actual $%{y:,.1f}m<extra></extra>"))
        fig.add_trace(go.Scatter(x=[year], y=[row["Baseline_Prediction"] / 1e6], mode="markers", name=ui.MODEL_STYLE["Baseline"]["label"],
                                 marker={"color": ui.GREY, "symbol": "diamond", "size": 14, "line": {"width": 1, "color": "#FFFFFF"}},
                                 hovertemplate="Baseline forecast FY%{x}<br>$%{y:,.1f}m<extra></extra>"))
        fig.add_trace(go.Scatter(x=[year], y=[row["Model_Prediction"] / 1e6], mode="markers", name=f"{family} forecast",
                                 marker={"color": style["color"], "symbol": style["symbol"], "size": 14, "line": {"width": 1, "color": "#FFFFFF"}},
                                 hovertemplate="Model forecast FY%{x}<br>$%{y:,.1f}m<extra></extra>"))
        ui.style_figure(fig, height=380, x_title="Fiscal year", y_title="$ millions")
        ui.show(fig, key="train_history")

    with tab_drivers:
        if driver_kind == "importance":
            ui.chart_title("Feature importance", "Share of the tree splits' error reduction, summed per feature group")
            note = ("Importance shows which features the trees split on most. It does not show the direction of an effect. "
                    "A dominant lag 1 means the model has mostly learned 'next year looks like this year'.")
        else:
            ui.chart_title("Size of the standardised coefficients", "Absolute values, summed per feature group, in dollars per standard deviation")
            note = ("The three lags are strongly correlated with each other, so their individual coefficients are unstable "
                    "and should not be read as separate effects.")
        ordered = drivers.sort_values("Weight")
        fig = go.Figure(go.Bar(y=ordered["Group"], x=ordered["Weight"], orientation="h", marker={"color": style["color"]},
                               hovertemplate="%{y}<br>%{x:,.3f}<extra></extra>"))
        ui.style_figure(fig, height=320, legend=False, x_title="Importance" if driver_kind == "importance" else "Absolute coefficient")
        fig.update_yaxes(showgrid=False)
        ui.show(fig, key="train_drivers")
        ui.footnote(note)

    table = predictions.assign(Department=[ui.dept_label(code, names) for code in predictions["Department_Code_norm"]])
    table["Model_Error"] = (table[TARGET] - table["Model_Prediction"]).abs()
    with st.expander("All department forecasts for this year"):
        st.dataframe(
            table[["Department", TARGET, "Model_Prediction", "Baseline_Prediction", "Model_Error"]].sort_values("Model_Error", ascending=False),
            hide_index=True, width="stretch",
            column_config={TARGET: st.column_config.NumberColumn("Actual ($)", format="dollar"),
                           "Model_Prediction": st.column_config.NumberColumn("Model forecast ($)", format="dollar"),
                           "Baseline_Prediction": st.column_config.NumberColumn("Baseline forecast ($)", format="dollar"),
                           "Model_Error": st.column_config.NumberColumn("Model absolute error ($)", format="dollar")})
    st.download_button("Download these forecasts (CSV)", predictions.to_csv(index=False).encode("utf-8"),
                       file_name=f"forecast_FY{year}_{family.replace(' ', '_').lower()}.csv", mime="text/csv", key="train_download")
