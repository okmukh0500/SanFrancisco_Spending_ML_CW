"""San Francisco departmental spending forecast: Streamlit entry point.

Run with:  streamlit run app.py
"""
import streamlit as st

import ui
from app_state import require_bundle
from data_utils import PRIMARY, SCENARIO_NOTES, SCENARIOS

st.set_page_config(page_title="SF Departmental Spending Forecast", page_icon=":material/account_balance:",
                   layout="wide", initial_sidebar_state="expanded")
ui.inject_css()

pages = [
    st.Page("app_pages/overview.py",
            title="Overview",
            icon=":material/dashboard:",
            default=True),

    st.Page("app_pages/explore_data.py",
            title="Explore Data",
            icon=":material/query_stats:"),

    st.Page("app_pages/data_preparation.py",
            title="Data Preparation",
            icon=":material/rule:"),

    st.Page("app_pages/model_training.py",
            title="Model Training",
            icon=":material/model_training:"),

    st.Page("app_pages/model_evaluation.py",
            title="Model Evaluation",
            icon=":material/monitoring:"),
]
selected_page = st.navigation(pages)

bundle = require_bundle()
meta = bundle["meta"]

with st.sidebar:
    st.radio(
        "Data scenario",
        SCENARIOS,
        key="scenario",
        help="Primary is the main analysis. The two sensitivity scenarios remove specific FY2018 records "
             "to show how much the results depend on them. They do not prove that those records are wrong.",
    )
    st.caption(SCENARIO_NOTES[st.session_state.get("scenario", PRIMARY)])
    st.divider()
    st.markdown(
        '<div class="sf-side">'
        "<b>Source</b><br>Spending and Revenue, San Francisco Controller's Office (DataSF)<br>"
        f"<b>Records</b> {meta['raw_rows']:,}<br>"
        f"<b>Data as of</b> {ui.fmt_date(meta['data_as_of'])}<br>"
        f"<b>Prepared</b> {meta['built_at_utc']} UTC<br><br>"
        "Annual spending here is an analyst-defined departmental measure. "
        "It is not the City's official net spending, and the forecasts are not budget advice."
        "</div>",
        unsafe_allow_html=True,
    )

selected_page.run()
