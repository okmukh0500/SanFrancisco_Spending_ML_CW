"""Shared app state: the cached data bundle and small lookups used by every page."""
from __future__ import annotations

import streamlit as st

import app_data
from data_utils import PRIMARY, SCENARIOS
from ml_pipeline import BASELINE, SELECTION_PRIMARY, SELECTION_SCENARIO


@st.cache_data(show_spinner="Loading the prepared data ...")
def get_bundle() -> dict:
    return app_data.load_bundle()


@st.cache_data(show_spinner=False)
def get_forecasts() -> dict:
    """Modelling rows per scenario (target plus three lags)."""
    return app_data.forecast_frames(get_bundle()["panels"])


def require_bundle() -> dict:
    """Return the bundle or stop the page with instructions."""
    if not app_data.bundle_exists():
        st.error("The prepared data in `app_data/` was not found.")
        st.markdown(
            "Create it once from the raw DataSF export:\n\n"
            "```bash\npython build_app_data.py\n```\n\n"
            "The script needs `Spending_and_Revenue.csv` or `Spending_and_Revenue.csv.gz` next to `app.py`."
        )
        st.stop()
    return get_bundle()


def current_scenario() -> str:
    scenario = st.session_state.get("scenario", PRIMARY)
    return scenario if scenario in SCENARIOS else PRIMARY


def department_names(bundle: dict) -> dict[str, str]:
    departments = bundle["departments"]
    return dict(zip(departments["Department_Code_norm"], departments["Department_Name"]))


def test_rows(bundle: dict, scenario: str, selection: str = SELECTION_PRIMARY):
    """Test-period rows of the stored evaluation for one scenario and one selection rule."""
    final = bundle["final_evaluation"]
    return final[(final["Scenario"] == scenario) & (final["Selection"] == selection) & (final["Split"] == "Test")]


def best_model_row(rows):
    """The trained model with the lowest test MAE (the baseline is excluded)."""
    models = rows[rows["Model"] != BASELINE]
    return models.sort_values("MAE").iloc[0]


__all__ = ["get_bundle", "get_forecasts", "require_bundle", "current_scenario", "department_names",
           "test_rows", "best_model_row", "SELECTION_PRIMARY", "SELECTION_SCENARIO"]
