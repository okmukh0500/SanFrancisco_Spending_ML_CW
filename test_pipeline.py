"""Checks of the shared preparation and modelling code. Run with:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app_data  # noqa: E402
import data_utils as du  # noqa: E402
import ml_pipeline as ml  # noqa: E402


def test_amount_parsing_handles_both_formats():
    amounts = pd.Series(["32 300,41", "-80,96", "1 234 567,00", "32300.41", "abc", None])
    parsed = du.parse_amount(amounts)
    assert parsed.iloc[0] == pytest.approx(32300.41)
    assert parsed.iloc[1] == pytest.approx(-80.96)
    assert parsed.iloc[2] == pytest.approx(1234567.0)
    assert parsed.iloc[3] == pytest.approx(32300.41)
    assert parsed.iloc[4:].isna().all()          # unparseable values are never turned into zero


def test_lags_use_exact_years_and_never_the_future():
    panel = pd.DataFrame({
        "Fiscal Year": [2000, 2001, 2002, 2004, 2005],          # 2003 is missing
        "Department_Code_norm": ["AAA"] * 5,
        "Annual_Spending": [10.0, 20.0, 30.0, 50.0, 60.0],
        "Record_Count": [1] * 5,
    })
    features = du.add_lag_features(panel).set_index("Fiscal Year")
    assert features.loc[2002, "Spending_Lag_1"] == 20.0 and features.loc[2002, "Spending_Lag_2"] == 10.0
    assert np.isnan(features.loc[2004, "Spending_Lag_1"])       # gap year: empty, not the 2002 value
    assert features.loc[2004, "Spending_Lag_2"] == 30.0
    assert features.loc[2005, "Spending_Lag_1"] == 50.0
    assert len(du.modelling_rows(features.reset_index())) == 0  # no row has three consecutive lags


def test_metrics_match_hand_calculation():
    metrics = ml.regression_metrics([100.0, 200.0, 300.0], [110.0, 180.0, 330.0])
    assert metrics["MAE"] == pytest.approx(20.0)
    assert metrics["RMSE"] == pytest.approx(np.sqrt((100 + 400 + 900) / 3))
    assert metrics["WAPE_pct"] == pytest.approx(100 * 60 / 600)
    assert metrics["R2"] == pytest.approx(1 - 1400 / 20000)


def test_change_form_adds_last_year_back():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"Fiscal Year": np.repeat(np.arange(2003, 2013), 4),
                          "Department_Code_norm": ["A", "B", "C", "D"] * 10})
    frame["Spending_Lag_1"] = rng.uniform(50, 100, len(frame))
    frame["Spending_Lag_2"] = frame["Spending_Lag_1"] * 0.97
    frame["Spending_Lag_3"] = frame["Spending_Lag_1"] * 0.94
    frame["Annual_Spending"] = frame["Spending_Lag_1"] * 1.04
    level = ml.make_user_spec("Linear Regression")
    change = {"family": "Linear Regression", "target": "change", "params": {}}
    train, test = frame[frame["Fiscal Year"] < 2012], frame[frame["Fiscal Year"] == 2012]
    level_prediction = ml.predict_spending(ml.fit_model(level, train), level, test)
    change_prediction = ml.predict_spending(ml.fit_model(change, train), change, test)
    # For least squares with lag 1 as a feature the two target forms give the same predictions.
    assert np.allclose(level_prediction, change_prediction)


@pytest.fixture(scope="module")
def bundle():
    return app_data.load_bundle()


@pytest.mark.skipif(not app_data.bundle_exists(), reason="app_data bundle not built")
class TestBundle:

    def test_panel_shape(self, bundle):
        panels = bundle["panels"]
        assert set(panels["Scenario"]) == set(du.SCENARIOS)
        primary = panels[panels["Scenario"] == du.PRIMARY]
        assert not primary.duplicated(["Fiscal Year", "Department_Code_norm"]).any()
        assert primary["Fiscal Year"].between(du.FIRST_FISCAL_YEAR, du.LAST_COMPLETE_FISCAL_YEAR).all()

    def test_scenarios_only_change_fy2018_of_puc_and_dpw(self, bundle):
        panels = bundle["panels"].set_index(["Scenario", "Department_Code_norm", "Fiscal Year"])["Annual_Spending"]
        primary = panels.loc[du.PRIMARY]
        for scenario in (du.PUC_SENSITIVITY, du.PAIRED_SENSITIVITY):
            other = panels.loc[scenario]
            changed = set(primary.index[~np.isclose(primary, other.reindex(primary.index))])
            assert changed <= {("PUC", 2018), ("DPW", 2018)}

    def test_no_training_row_comes_from_the_test_period(self, bundle):
        forecast = app_data.forecast_frames(bundle["panels"])[du.PRIMARY]
        train = forecast[forecast["Fiscal Year"] <= ml.TRAIN_END_YEAR]
        test = forecast[forecast["Fiscal Year"].between(ml.TEST_START_YEAR, ml.TEST_END_YEAR)]
        assert train["Fiscal Year"].max() < test["Fiscal Year"].min()
        assert len(train) + len(test) == len(forecast)

    def test_baseline_test_error_is_recomputed_exactly(self, bundle):
        forecast = app_data.forecast_frames(bundle["panels"])[du.PRIMARY]
        test = forecast[forecast["Fiscal Year"].between(ml.TEST_START_YEAR, ml.TEST_END_YEAR)]
        expected = ml.regression_metrics(test["Annual_Spending"], test["Spending_Lag_1"])["MAE"]
        final = bundle["final_evaluation"]
        stored = final[(final["Scenario"] == du.PRIMARY) & (final["Model"] == ml.BASELINE) & (final["Split"] == "Test")]["MAE"].iloc[0]
        assert stored == pytest.approx(expected, rel=1e-12)

    def test_stored_model_results_are_reproducible(self, bundle):
        """Refit the validated Primary configurations and compare with the stored test errors."""
        forecast = app_data.forecast_frames(bundle["panels"])[du.PRIMARY]
        selected = bundle["selected_models"]
        names = selected[(selected["Scenario"] == du.PRIMARY) & (selected["Selection"] == ml.SELECTION_PRIMARY)]["Model"].tolist()
        results, _ = ml.evaluate_scenario(forecast, du.PRIMARY, names, ml.build_model_specs())
        final = bundle["final_evaluation"]
        stored = final[(final["Scenario"] == du.PRIMARY) & (final["Selection"] == ml.SELECTION_PRIMARY)]
        merged = results.merge(stored, on=["Model", "Split"], suffixes=("_live", "_stored"))
        assert len(merged) == len(results)
        assert np.allclose(merged["MAE_live"], merged["MAE_stored"], rtol=1e-9)
