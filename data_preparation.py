"""Data Preparation: quality checks, the filter path, transfer adjustments, the FY2018 records and lag features."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from app_state import current_scenario, department_names, require_bundle
from data_utils import LAG_COLUMNS, PAIRED_SENSITIVITY, PRIMARY, PUC_SENSITIVITY, SCENARIOS

bundle = require_bundle()
meta = bundle["meta"]
scenario = current_scenario()
names = department_names(bundle)
panels = bundle["panels"]
panel = panels[panels["Scenario"] == scenario]
effect = bundle["scenario_effect"].set_index("Scenario")

ui.page_header(
    "Step 2 of 4",
    "Data preparation",
    "Every rule that turns 781,107 accounting records into one spending value per department and year, "
    "with the reason for each rule and the records it removes.",
)

tab_checks, tab_filters, tab_adjust, tab_fy2018, tab_lags = st.tabs(
    ["Quality checks", "From records to target", "Transfer adjustments", "FY2018: PUC and DPW", "Lag features and split"]
)

# ------------------------------------------------------------------ quality checks
with tab_checks:
    ui.section("Status of the checks", "Green: passed. Amber: handled, but worth knowing. Grey: information.")
    negatives = meta["negative_totals"]
    negative_text = "; ".join(f"{row['Department_Code_norm']} FY{row['Fiscal Year']}: {ui.fmt_money(row['Annual_Spending'])}"
                              for row in negatives)
    variants = bundle["label_variants"]
    ui.checks([
        ("good" if meta["failed_amount_conversions"] == 0 else "bad", "Passed" if meta["failed_amount_conversions"] == 0 else "Failed",
         "Amount conversion",
         f"Amounts are stored as text with a space for thousands and a decimal comma (32 300,41). "
         f"{meta['failed_amount_conversions']:,} of {meta['raw_rows']:,} values could not be converted."),
        ("good" if meta["exact_duplicates"] == 0 else "warn", "Passed" if meta["exact_duplicates"] == 0 else "Check",
         "Duplicate records", f"{meta['exact_duplicates']:,} exact duplicate rows over all {meta['raw_columns']} columns."),
        ("good" if meta["target_field_missing"] == 0 else "bad", "Passed" if meta["target_field_missing"] == 0 else "Failed",
         "Missing values in target fields",
         f"{meta['target_field_missing']:,} missing values in fiscal year, department code or amount among the records "
         "used for the target. Missing values exist only in descriptive columns, so nothing is dropped or filled."),
        ("good", "Handled", "Inconsistent labels",
         "Related Govt Units is written as " + ", ".join(f"{label} ({count:,})" for label, count in zip(variants["Raw label"], variants["Records"])) +
         ". Labels are trimmed and upper-cased before filtering."),
        ("warn", "Kept", "Negative and zero department-year totals",
         f"{len(negatives)} negative totals ({negative_text}) and {meta['zero_totals']} zero totals stay in the Primary data. "
         "Negative amounts are normal in accounting data (corrections and refunds)."),
        ("warn", "Open", "PUC and DPW in FY2018",
         f"Two PUC records of {ui.fmt_money(meta['puc_record_amount'])} booked as travel costs are offset by DPW in the same fund. "
         "They stay in the Primary data and are tested in two sensitivity scenarios (tab FY2018: PUC and DPW)."),
        ("warn", "Limitation", "Department codes changed in FY2018",
         f"{len(bundle['code_changes'])} department codes were replaced by other codes in FY2018. "
         "The models treat old and new codes as different departments (tab FY2018: PUC and DPW)."),
        ("neutral", "Note", "Incomplete years",
         f"FY{meta['file_first_year']} and FY{meta['file_last_year']} are in the file but outside the analysis period "
         f"(FY{meta['first_fiscal_year']} to FY{meta['last_fiscal_year']})."),
    ])

# ------------------------------------------------------------------ filter path
with tab_filters:
    steps = bundle["filter_steps"]
    ui.section("From 781,107 records to the target",
               "Each bar shows how many records remain after a rule. The rules are applied in this order.")
    left, right = st.columns([1.15, 1])
    with left:
        ordered = steps.iloc[::-1]
        fig = go.Figure(go.Bar(
            y=ordered["Step"], x=ordered["Rows"], orientation="h", marker={"color": ui.NAVY},
            text=[f"{rows:,}" for rows in ordered["Rows"]], textposition="outside", cliponaxis=False,
            customdata=ordered[["Rows_removed"]].to_numpy(),
            hovertemplate="%{y}<br>%{x:,} records remain<br>%{customdata[0]:,} removed by this rule<extra></extra>"))
        ui.style_figure(fig, height=330, legend=False, x_title="Records remaining")
        fig.update_xaxes(range=[0, steps["Rows"].max() * 1.16])
        fig.update_yaxes(showgrid=False)
        ui.show(fig, key="filter_funnel")
    with right:
        table = steps.copy()
        table["Removed"] = table["Rows_removed"]
        st.dataframe(table[["Step", "Rows", "Removed"]], hide_index=True, width="stretch",
                     column_config={"Rows": st.column_config.NumberColumn("Records", format="%d"),
                                    "Removed": st.column_config.NumberColumn("Removed", format="%d")})
    ui.section("Why each rule exists")
    for _, row in steps.iloc[1:].iterrows():
        with st.expander(f"{row['Step']}: removes {row['Rows_removed']:,} records"):
            st.write(row["Reason"])
    ui.callout("", "Result",
               f"{meta['primary_rows']:,} records are summed into <b>{meta['panel_rows']:,} department-years</b> "
               f"for {meta['departments']} department codes. This sum is an analyst-defined departmental measure. "
               "It is higher than the City's official net spending because citywide eliminations are not subtracted.")

# ------------------------------------------------------------------ transfer adjustments
with tab_adjust:
    ui.section("Citywide transfer adjustments (ELIMUC)",
               "Why these records are left out of a departmental target, and what that costs.")
    adjustments = bundle["transfer_adjustments"].set_index("Type")
    k1, k2, k3 = st.columns(3)
    ui.kpi(k1, "Citywide adjustments, excluded", ui.fmt_money(meta["citywide_amount"]),
           f"{meta['citywide_rows']:,} records, FY2000 to FY2026", "warn")
    ui.kpi(k2, "Departmental adjustments, kept", ui.fmt_money(meta["kept_adjustment_amount"]),
           f"{meta['kept_adjustment_rows']:,} records inside single departments", "neutral")
    by_year = bundle["citywide_by_year"]
    latest = by_year[by_year["Fiscal Year"] == meta["last_fiscal_year"]].iloc[0]
    ui.kpi(k3, f"Effect in FY{meta['last_fiscal_year']}",
           f"{ui.fmt_money(latest['Target_sum'])} vs {ui.fmt_money(latest['Target_sum'] + latest['Citywide_adjustments'])}",
           "Sum of targets without and with the citywide adjustments")

    left, right = st.columns([1.2, 1])
    with left:
        ui.callout("", "Rationale",
                   "When one department pays another, the same money appears as spending in both. The City adds "
                   "negative <b>transfer adjustment</b> records so that citywide totals count it once. There are two kinds. "
                   "<b>Departmental</b> adjustments (ELIMUD) cancel transfers inside one department and are part of that "
                   "department's figures, so they are kept. <b>Citywide</b> adjustments (ELIMUC) cancel transfers between "
                   "departments for the citywide total. Half of their value is booked to one code, General City "
                   "Responsibility, and they do not describe what any department spent. They are therefore excluded.")
        ui.callout("warn", "Cost of this choice",
                   "Money that moves between departments is counted in both, so the sum of the targets is higher than a "
                   f"citywide net total: by about $1bn per year in the 2000s and by {ui.fmt_money(-latest['Citywide_adjustments'])} "
                   f"in FY{meta['last_fiscal_year']}. The target must not be presented as official net spending of the City.")
    with right:
        ui.chart_title("Sum of targets with and without the citywide adjustments", "$ billions per fiscal year")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=by_year["Fiscal Year"], y=by_year["Target_sum"] / 1e9, mode="lines", name="Target (ELIMUC excluded)",
                                 line={"color": ui.NAVY, "width": 2.4}, hovertemplate="FY%{x}<br>$%{y:.2f}bn<extra></extra>"))
        fig.add_trace(go.Scatter(x=by_year["Fiscal Year"], y=(by_year["Target_sum"] + by_year["Citywide_adjustments"]) / 1e9,
                                 mode="lines", name="If ELIMUC were included",
                                 line={"color": ui.GREY, "width": 2, "dash": "dash"}, hovertemplate="FY%{x}<br>$%{y:.2f}bn<extra></extra>"))
        ui.style_figure(fig, height=330, x_title="Fiscal year", y_title="$ billions")
        fig.update_yaxes(rangemode="tozero", tickprefix="$", ticksuffix="bn")
        ui.show(fig, key="elimuc_effect")

    left, right = st.columns(2)
    with left:
        ui.chart_title("Departments that carry the citywide adjustments", "Ten largest, total FY2000 to FY2026, $ billions")
        by_department = bundle["citywide_by_department"].nsmallest(10, "Amount").iloc[::-1]
        fig = go.Figure(go.Bar(y=[ui.dept_label(code, names) for code in by_department["Department_Code_norm"]],
                               x=by_department["Amount"] / 1e9, orientation="h", marker={"color": ui.GREY},
                               text=[ui.fmt_money(v) for v in by_department["Amount"]], textposition="auto", cliponaxis=False,
                               insidetextfont={"color": "#FFFFFF"},
                               hovertemplate="%{y}<br>$%{x:.2f}bn<extra></extra>"))
        ui.style_figure(fig, height=360, legend=False, x_title="$ billions")
        fig.update_xaxes(range=[float(by_department["Amount"].min()) / 1e9 * 1.05, 0], tickprefix="$", ticksuffix="bn")
        fig.update_yaxes(showgrid=False)
        ui.show(fig, key="elimuc_departments")
    with right:
        ui.chart_title("Records identified by the filter", "Two spellings: before and after the system change in FY2018")
        summary = bundle["citywide_summary"]
        st.dataframe(summary[["Character", "Sub-object Code", "Sub-object", "Records", "Amount", "First_Year", "Last_Year"]],
                     hide_index=True, width="stretch",
                     column_config={"Amount": st.column_config.NumberColumn("Amount ($)", format="dollar"),
                                    "Records": st.column_config.NumberColumn(format="%d"),
                                    "First_Year": st.column_config.NumberColumn("First year", format="%d"),
                                    "Last_Year": st.column_config.NumberColumn("Last year", format="%d")})
        ui.footnote("In the full file the citywide spending adjustments are mirrored by revenue adjustments (ELIMSC) with "
                    "exactly the same number of records and the same total in every fiscal year. They are bookkeeping "
                    "eliminations, not payments.")

# ------------------------------------------------------------------ FY2018
with tab_fy2018:
    ui.section("Two departments offset each other in FY2018",
               "The largest changes in 27 years are PUC and DPW in FY2018. They sit in one fund and almost cancel out.")
    fund = bundle["fund_reconciliation"]
    row_2018 = fund[fund["Fiscal Year"] == 2018].iloc[0]
    others = fund[fund["Fiscal Year"] != 2018]
    k1, k2, k3, k4 = st.columns(4)
    ui.kpi(k1, "PUC in this fund, FY2018", ui.fmt_money(row_2018["PUC"]),
           f"Other years: {ui.fmt_money(others['PUC'].min())} to {ui.fmt_money(others['PUC'].max())}", "warn")
    ui.kpi(k2, "DPW in this fund, FY2018", ui.fmt_money(row_2018["DPW"]),
           f"Other years: {ui.fmt_money(others['DPW'].min())} to {ui.fmt_money(others['DPW'].max())}", "warn")
    ui.kpi(k3, "Fund total, FY2018", ui.fmt_money(row_2018["Fund total"]),
           f"Other years: {ui.fmt_money(others['Fund total'].min())} to {ui.fmt_money(others['Fund total'].max())}", "good")
    travel = meta["travel_subobject_by_year"]
    other_travel = max(abs(v) for year, v in travel.items() if str(year) != "2018")
    ui.kpi(k4, "Travel sub-object citywide", ui.fmt_money(travel.get("2018", travel.get(2018, 0.0))),
           f"FY2018. Never above {ui.fmt_money(other_travel)} in any other year", "warn")

    left, right = st.columns([1.3, 1])
    with left:
        ui.chart_title("Clean Water capital projects fund by department", "Spending recorded in fund ENT_FUND~CWP_CPTL_PRJ, $ billions")
        fig = go.Figure()
        for column, colour, pattern in [("PUC", ui.NAVY, ""), ("DPW", ui.AMBER, "/")]:
            fig.add_trace(go.Bar(x=fund["Fiscal Year"], y=fund[column] / 1e9, name=column,
                                 marker={"color": colour, "pattern": {"shape": pattern, "fgcolor": "#FFFFFF"}},
                                 hovertemplate=column + " FY%{x}<br>$%{y:.2f}bn<extra></extra>"))
        fig.add_trace(go.Scatter(x=fund["Fiscal Year"], y=fund["Fund total"] / 1e9, name="Fund total (all departments)",
                                 mode="lines+markers", line={"color": ui.TEAL, "width": 2.4}, marker={"size": 7, "symbol": "diamond"},
                                 hovertemplate="Fund total FY%{x}<br>$%{y:.2f}bn<extra></extra>"))
        ui.style_figure(fig, height=390, x_title="Fiscal year", y_title="$ billions")
        fig.update_layout(barmode="group", bargap=0.25)
        fig.update_yaxes(tickprefix="$", ticksuffix="bn", zeroline=True, zerolinecolor=ui.INK, zerolinewidth=1)
        fig.update_xaxes(dtick=1)
        ui.show(fig, key="fund_reconciliation")
    with right:
        ui.callout("warn", "What the evidence shows",
                   f"In FY2018 PUC shows <b>{ui.fmt_money(row_2018['PUC'])}</b> and DPW <b>{ui.fmt_money(row_2018['DPW'])}</b> "
                   f"in this fund, while the fund as a whole ({ui.fmt_money(row_2018['Fund total'])}) is in line with the years after it. "
                   "The two PUC records are booked as <i>Travel Costs Paid To Employees</i>, a sub-object that is below "
                   f"{ui.fmt_money(other_travel)} citywide in every other year. FY2018 is also the year in which fund codes, "
                   "department codes and label spellings change throughout the file, which points to a change of financial "
                   "system. The pattern fits a balancing entry between the two departments, not real travel spending or a "
                   "real DPW project of $4.5bn.")
        ui.callout("", "What it does not show",
                   "The dataset does not say which records are wrong or how they should be corrected. "
                   "The Primary analysis therefore keeps every record. The two sensitivity scenarios only show how much "
                   "the results depend on these records.")

    ui.section("The three scenarios", "The scenario selected in the sidebar is used on every page.")
    table = bundle["scenario_effect"].copy()
    table["Scenario"] = [f"{name} (selected)" if name == scenario else name for name in table["Scenario"]]
    for column in ["Amount_removed", "PUC_FY2018", "DPW_FY2018"]:
        table[column] = table[column].map(ui.fmt_money)
    st.dataframe(
        table[["Scenario", "Records_removed", "Amount_removed", "PUC_FY2018", "DPW_FY2018", "Note"]],
        hide_index=True, width="stretch",
        column_config={
            "Records_removed": st.column_config.NumberColumn("Records removed", format="%d"),
            "Amount_removed": "Net amount removed",
            "PUC_FY2018": "PUC target, FY2018",
            "DPW_FY2018": "DPW target, FY2018",
            "Note": st.column_config.TextColumn("What is removed", width="large"),
        },
    )
    ui.footnote("The PUC sensitivity corrects PUC but leaves DPW at $5.15bn, the largest value in the whole panel. "
                "The PUC + DPW sensitivity removes both sides of the offset, including about $0.3bn of ordinary spending "
                "of the two departments in that fund in FY2018.")

    left, right = st.columns(2)
    for column, code in [(left, "PUC"), (right, "DPW")]:
        with column:
            ui.chart_title(f"{ui.dept_label(code, names)}: annual target by scenario", "FY2012 to FY2024, $ billions")
            fig = go.Figure()
            for name in SCENARIOS:
                part = panels[(panels["Scenario"] == name) & (panels["Department_Code_norm"] == code)
                              & panels["Fiscal Year"].between(2012, 2024)].sort_values("Fiscal Year")
                style = ui.SCENARIO_STYLE[name]
                fig.add_trace(go.Scatter(x=part["Fiscal Year"], y=part["Annual_Spending"] / 1e9, mode="lines+markers", name=name,
                                         line={"color": style["color"], "dash": style["dash"], "width": 2.2},
                                         marker={"size": 7, "symbol": style["symbol"]},
                                         hovertemplate=name + " FY%{x}<br>$%{y:.2f}bn<extra></extra>"))
            ui.style_figure(fig, height=340, x_title="Fiscal year", y_title="$ billions")
            fig.update_yaxes(tickprefix="$", ticksuffix="bn", zeroline=True, zerolinecolor=ui.INK, zerolinewidth=1)
            fig.update_xaxes(dtick=2)
            ui.show(fig, key=f"scenario_{code}")

    with st.expander("The two PUC records removed in the PUC sensitivity"):
        st.dataframe(bundle["puc_records"], hide_index=True, width="stretch",
                     column_config={"Amount_numeric": st.column_config.NumberColumn("Amount ($)", format="dollar"),
                                    "Fiscal Year": st.column_config.NumberColumn(format="%d")})
    with st.expander("Records removed in the PUC + DPW sensitivity, by department and cost type"):
        paired = bundle["paired_summary"].sort_values(["Department_Code_norm", "Amount"])
        st.dataframe(paired, hide_index=True, width="stretch",
                     column_config={"Department_Code_norm": "Department", "Amount": st.column_config.NumberColumn("Amount ($)", format="dollar")})

    ui.section("Department codes changed in FY2018",
               "A second break in the same year. It is documented here and not corrected.")
    codes = bundle["code_changes"].copy()
    for column in [c for c in codes.columns if c.startswith("Spending")]:
        codes[column] = codes[column].map(lambda v: "no such code yet" if pd.isna(v) else ui.fmt_money(v))
    codes = codes.rename(columns={"Spending FY2017 (old code)": "Old code, FY2017", "Spending FY2017 (new code)": "New code, FY2017",
                                  "Spending FY2019 (new code)": "New code, FY2019", "Last year of old code": "Last year"})
    st.dataframe(codes, hide_index=True, width="stretch",
                 column_config={"Last year": st.column_config.NumberColumn(format="%d")})
    ui.callout("warn", "Why this matters for the models",
               "From FY2018 the water, wastewater, Hetch Hetchy and CleanPowerSF codes are reported under PUC, so the PUC "
               "series jumps from about $0.4bn to about $1.6bn without any real change in spending. Human Services (DSS to HSA), "
               "Emergency Management and the Board of Appeals start again under new codes and have no three-year history "
               "until FY2021. The department-year panel follows the published codes, so these breaks remain in all three "
               "scenarios. Linking old and new codes is listed as future work.")

# ------------------------------------------------------------------ lags and split
with tab_lags:
    ui.section("Lag features", f"{scenario} scenario. Spending of the previous one, two and three fiscal years of the same department.")
    with_lags = int(panel[LAG_COLUMNS].notna().all(axis=1).sum())
    missing = {column: int(panel[column].isna().sum()) for column in LAG_COLUMNS}
    k1, k2, k3, k4 = st.columns(4)
    ui.kpi(k1, "Department-years", ui.fmt_int(len(panel)), "Before requiring history")
    ui.kpi(k2, "With all three lags", ui.fmt_int(with_lags), "Rows used for modelling", "good")
    ui.kpi(k3, "Removed", ui.fmt_int(len(panel) - with_lags), "First three years of each code and years after a gap", "neutral")
    ui.kpi(k4, "Missing lag 1 / 2 / 3", " / ".join(str(v) for v in missing.values()), "Never filled with zero", "neutral")
    left, right = st.columns([1, 1.1])
    with left:
        ui.callout("", "How the lags are built",
                   "Each lag is joined by department code and exact fiscal year. If a department has no record for a "
                   "year, the lag stays empty. It is not taken from an older year and not replaced by zero, because zero "
                   "would look like a real spending value. Every lag comes from an earlier fiscal year, so nothing from "
                   "the predicted year is used as a feature.")
        ui.callout("", "Features used by the models",
                   "Fiscal year, lag 1, lag 2, lag 3 and the department code (one-hot encoded). Numeric features are "
                   "standardised for Linear Regression only. The scaler and the encoder are part of the model pipeline "
                   "and are fitted on training rows only.")
    with right:
        ui.chart_title("Example: lag features of one department", "All fiscal years of the selected department")
        code = st.selectbox("Department", sorted(panel["Department_Code_norm"].unique()),
                            index=sorted(panel["Department_Code_norm"].unique()).index("CTA") if "CTA" in panel["Department_Code_norm"].values else 0,
                            format_func=lambda c: ui.dept_label(c, names), key="lag_example")
        example = panel[panel["Department_Code_norm"] == code].sort_values("Fiscal Year")
        st.dataframe(example[["Fiscal Year", "Annual_Spending"] + LAG_COLUMNS], hide_index=True, width="stretch", height=300,
                     column_config={"Fiscal Year": st.column_config.NumberColumn("Fiscal year", format="%d"),
                                    "Annual_Spending": st.column_config.NumberColumn("Annual spending ($)", format="dollar"),
                                    **{column: st.column_config.NumberColumn(column.replace("Spending_", "").replace("_", " ") + " ($)", format="dollar")
                                       for column in LAG_COLUMNS}})

    ui.section("Chronological split", "Rows with all three lags, by fiscal year and role. The split is by time, never random.")
    rows = panel[panel[LAG_COLUMNS].notna().all(axis=1)].groupby("Fiscal Year").size()
    roles = {"Training only": (ui.NAVY, ""), "Training, also used as validation year": (ui.AMBER, "/"), "Test": (ui.TEAL, "x")}

    def role(year: int) -> str:
        if year in meta["validation_years"]:
            return "Training, also used as validation year"
        return "Test" if year >= meta["test_years"][0] else "Training only"

    fig = go.Figure()
    for name, (colour, pattern) in roles.items():
        years = [year for year in rows.index if role(year) == name]
        fig.add_trace(go.Bar(x=years, y=[rows[year] for year in years], name=name,
                             marker={"color": colour, "pattern": {"shape": pattern, "fgcolor": "#FFFFFF"}},
                             hovertemplate="FY%{x}<br>%{y} departments<extra></extra>"))
    ui.style_figure(fig, height=320, x_title="Fiscal year", y_title="Departments with three lags")
    fig.update_xaxes(dtick=1)
    ui.show(fig, key="split_chart")
    ui.footnote(f"Validation: each of FY{meta['validation_years'][0]} to FY{meta['validation_years'][-1]} is predicted by models trained on "
                f"earlier years only. Final models are trained on all rows up to FY{meta['train_end_year']} and tested on "
                f"FY{meta['test_years'][0]} to FY{meta['test_years'][1]}. The validation years fall directly after the FY2018 changes, "
                "which is why validation and test results differ so much in the Primary scenario.")
