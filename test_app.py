"""Smoke tests of the Streamlit pages with Streamlit's own test client. Run with:  pytest -q"""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app_data  # noqa: E402
from data_utils import SCENARIOS  # noqa: E402

pytestmark = pytest.mark.skipif(not app_data.bundle_exists(), reason="app_data bundle not built")
PAGES = ["overview", "explore_data", "data_preparation", "model_training", "model_evaluation"]


def open_page(page: str, scenario: str = SCENARIOS[0]) -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    app.session_state["scenario"] = scenario
    app.run()
    if page != "overview":
        app.switch_page(f"app_pages/{page}.py").run()
    return app


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_page_renders_in_every_scenario(page, scenario):
    app = open_page(page, scenario)
    assert not app.exception, [e.value for e in app.exception]


@pytest.mark.parametrize("family", ["Linear Regression", "Decision Tree", "Random Forest"])
def test_training_page_with_custom_settings(family):
    app = open_page("model_training")
    app.selectbox(key="train_family").set_value(family).run()
    app.radio(key="train_mode").set_value("Custom (experimental)").run()
    if family != "Linear Regression":
        app.selectbox(key="train_target").set_value("change").run()
        app.select_slider(key="train_depth").set_value(3).run()
    app.select_slider(key="train_year").set_value(2022).run()
    assert not app.exception, [e.value for e in app.exception]


def test_evaluation_page_reselection_and_recompute():
    app = open_page("model_evaluation", SCENARIOS[2])
    app.radio(key="eval_selection").set_value(app.radio(key="eval_selection").options[1]).run()
    assert not app.exception
    app.button(key="recompute").click().run(timeout=300)
    assert not app.exception
    assert "reproduces the stored results" in " ".join(m.value for m in app.markdown)
