"""Modelling, validation and evaluation functions shared by the build script and the app.

The logic follows the coursework notebook: one-year-ahead forecasts of annual departmental
spending, expanding-window validation on FY2019 to FY2021 and a chronological test on FY2022 to FY2026.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from data_utils import LAG_COLUMNS, PRIMARY

RANDOM_STATE = 42
TRAIN_END_YEAR = 2021
TEST_START_YEAR = 2022
TEST_END_YEAR = 2026
VALIDATION_YEARS = [2019, 2020, 2021]
TARGET = "Annual_Spending"
NUMERIC_FEATURES = ["Fiscal Year"] + LAG_COLUMNS
CATEGORICAL_FEATURES = ["Department_Code_norm"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MAX_DEPTHS = [3, 5, 8, 10, 15]
MIN_SAMPLES_LEAF = [3, 5, 10]
N_ESTIMATORS = 200

BASELINE = "Previous-Year Baseline"
FAMILIES = ["Linear Regression", "Decision Tree", "Random Forest"]
SELECTION_PRIMARY = "Selected on Primary validation"
SELECTION_SCENARIO = "Selected on this scenario's validation"


# --------------------------------------------------------------------------- model specifications
def build_model_specs() -> dict[str, dict]:
    """The validation grid. Linear Regression has no hyperparameters."""
    specs = {"Linear Regression": {"family": "Linear Regression", "target": "level", "params": {}}}
    for family in ["Decision Tree", "Random Forest"]:
        for target_form in ["level", "change"]:
            for depth in MAX_DEPTHS:
                for leaf in MIN_SAMPLES_LEAF:
                    name = f"{family} ({target_form}, depth={depth}, leaf={leaf})"
                    specs[name] = make_user_spec(family, target_form, depth, leaf, N_ESTIMATORS)
    return specs


def make_user_spec(family, target_form="level", max_depth=5, min_samples_leaf=5, n_estimators=N_ESTIMATORS):
    """One model configuration. ``n_estimators`` only applies to Random Forest."""
    if family == "Linear Regression":
        return {"family": family, "target": "level", "params": {}}
    params = {"max_depth": int(max_depth), "min_samples_leaf": int(min_samples_leaf)}
    if family == "Random Forest":
        params["n_estimators"] = int(n_estimators)
    return {"family": family, "target": target_form, "params": params}


def spec_name(spec: dict) -> str:
    """Readable name of a configuration, in the same format as the validation grid."""
    if spec["family"] == "Linear Regression":
        return "Linear Regression"
    params = spec["params"]
    return f"{spec['family']} ({spec['target']}, depth={params['max_depth']}, leaf={params['min_samples_leaf']})"


def model_family(model_name: str) -> str:
    """Family of a model name ('Baseline' for the previous-year baseline)."""
    if model_name == BASELINE:
        return "Baseline"
    for family in FAMILIES:
        if model_name.startswith(family):
            return family
    return model_name


def make_pipeline(spec: dict) -> Pipeline:
    """Preprocessing and model in one pipeline, so preprocessing is fitted on training rows only."""
    family = spec["family"]
    if family == "Linear Regression":
        numeric_step = StandardScaler()
        estimator = LinearRegression()
    elif family == "Decision Tree":
        numeric_step = "passthrough"  # trees split on thresholds, so scaling has no effect
        estimator = DecisionTreeRegressor(
            max_depth=spec["params"]["max_depth"],
            min_samples_leaf=spec["params"]["min_samples_leaf"],
            random_state=RANDOM_STATE,
        )
    elif family == "Random Forest":
        numeric_step = "passthrough"
        estimator = RandomForestRegressor(
            n_estimators=spec["params"].get("n_estimators", N_ESTIMATORS),
            max_depth=spec["params"]["max_depth"],
            min_samples_leaf=spec["params"]["min_samples_leaf"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model family: {family}")

    preprocessor = ColumnTransformer([
        ("numeric", numeric_step, NUMERIC_FEATURES),
        ("department", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def fit_model(spec: dict, data: pd.DataFrame) -> Pipeline:
    """Fit one configuration. In the 'change' form the model learns the change from last year."""
    y = data[TARGET].astype(float)
    if spec["target"] == "change":
        y = y - data["Spending_Lag_1"].astype(float)
    return make_pipeline(spec).fit(data[FEATURES], y)


def predict_spending(model: Pipeline, spec: dict, data: pd.DataFrame) -> np.ndarray:
    """Predictions in dollars of annual spending for both target forms."""
    predicted = model.predict(data[FEATURES])
    if spec["target"] == "change":
        predicted = predicted + data["Spending_Lag_1"].to_numpy(dtype=float)
    return np.asarray(predicted, dtype=float)


def regression_metrics(actual, predicted) -> dict[str, float]:
    """MAE, RMSE, R2 and WAPE. WAPE divides total absolute error by total absolute actual spending."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = np.abs(actual).sum()
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)) if len(actual) >= 2 else np.nan,
        "WAPE_pct": float(100 * np.abs(actual - predicted).sum() / denominator) if denominator else np.nan,
    }


# --------------------------------------------------------------------------- validation and test
def run_validation(forecast: pd.DataFrame):
    """Expanding-window validation: train on all earlier years, score FY2019, FY2020 and FY2021.

    Returns the per-year results, the mean per configuration, the selected configuration
    names (lowest mean MAE per family) and the grid of specifications.
    """
    specs = build_model_specs()
    rows = []
    for year in VALIDATION_YEARS:
        train_fold = forecast[forecast["Fiscal Year"] < year]
        valid_fold = forecast[forecast["Fiscal Year"] == year]
        if train_fold.empty or valid_fold.empty:
            continue
        rows.append({
            "Validation_Year": year, "Family": "Baseline", "Model": BASELINE,
            **regression_metrics(valid_fold[TARGET], valid_fold["Spending_Lag_1"]),
        })
        for name, spec in specs.items():
            model = fit_model(spec, train_fold)
            rows.append({
                "Validation_Year": year, "Family": spec["family"], "Model": name,
                **regression_metrics(valid_fold[TARGET], predict_spending(model, spec, valid_fold)),
            })
    validation_results = pd.DataFrame(rows)
    if validation_results.empty:
        raise ValueError("No validation rows were available for FY2019 to FY2021.")
    validation_summary = (
        validation_results.groupby(["Family", "Model"], as_index=False)
        .agg(Mean_MAE=("MAE", "mean"), Mean_RMSE=("RMSE", "mean"),
             Mean_R2=("R2", "mean"), Mean_WAPE_pct=("WAPE_pct", "mean"))
        .sort_values("Mean_MAE")
        .reset_index(drop=True)
    )
    selected_names = ["Linear Regression"]
    for family in ["Decision Tree", "Random Forest"]:
        candidates = validation_summary[validation_summary["Family"] == family]
        selected_names.append(candidates.sort_values("Mean_MAE").iloc[0]["Model"])
    return validation_results, validation_summary, selected_names, specs


def evaluate_scenario(forecast: pd.DataFrame, scenario_name: str, selected_names: list[str], specs: dict):
    """Fit the selected configurations on all rows up to FY2021 and score train and test periods."""
    train = forecast[forecast["Fiscal Year"] <= TRAIN_END_YEAR]
    test = forecast[forecast["Fiscal Year"].between(TEST_START_YEAR, TEST_END_YEAR)]
    if train.empty or test.empty:
        raise ValueError("Training or test rows are missing. Check the fiscal-year range of the data.")
    rows, prediction_parts = [], []

    def record(model_name, split_name, part, predicted):
        rows.append({
            "Scenario": scenario_name, "Model": model_name, "Split": split_name, "Rows": len(part),
            **regression_metrics(part[TARGET], predicted),
        })
        if split_name == "Test":
            out = part[["Fiscal Year", "Department_Code_norm", TARGET, "Spending_Lag_1"]].copy()
            out["Scenario"] = scenario_name
            out["Model"] = model_name
            out["Predicted_Spending"] = predicted
            prediction_parts.append(out)

    for split_name, part in [("Train", train), ("Test", test)]:
        record(BASELINE, split_name, part, part["Spending_Lag_1"].to_numpy(dtype=float))
    for name in selected_names:
        model = fit_model(specs[name], train)
        for split_name, part in [("Train", train), ("Test", test)]:
            record(name, split_name, part, predict_spending(model, specs[name], part))

    results = pd.DataFrame(rows)
    baseline_mae = results[results["Model"] == BASELINE].set_index("Split")["MAE"]
    results["MAE_vs_Baseline"] = results["MAE"] / results["Split"].map(baseline_mae)
    return results, pd.concat(prediction_parts, ignore_index=True)


def yearly_metrics(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Metrics per fiscal year (or any other grouping) from a long prediction table."""
    rows = []
    for keys, group in predictions.groupby(by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(by, keys)), "Rows": len(group),
                     **regression_metrics(group[TARGET], group["Predicted_Spending"])})
    return pd.DataFrame(rows)


def run_all_scenarios(forecasts: dict[str, pd.DataFrame], progress=None) -> dict[str, pd.DataFrame]:
    """Validate and test every scenario.

    Each scenario is evaluated twice:
      * with the configurations selected on the Primary validation years (the notebook approach,
        so differences between scenarios come from the data only), and
      * with the configurations selected on the scenario's own validation years.
    For the Primary scenario the two are identical.
    """
    validation_parts, summary_parts, final_parts, prediction_parts, selected_rows = [], [], [], [], []
    primary_selected = None
    order = [PRIMARY] + [name for name in forecasts if name != PRIMARY]
    for step, scenario in enumerate(order):
        if progress:
            progress(step / len(order), f"Validating and testing: {scenario}")
        forecast = forecasts[scenario]
        validation_results, validation_summary, selected, specs = run_validation(forecast)
        if scenario == PRIMARY:
            primary_selected = selected
        validation_parts.append(validation_results.assign(Scenario=scenario))
        summary_parts.append(validation_summary.assign(Scenario=scenario))
        selections = {SELECTION_PRIMARY: primary_selected, SELECTION_SCENARIO: selected}
        for selection_name, names in selections.items():
            results, predictions = evaluate_scenario(forecast, scenario, names, specs)
            final_parts.append(results.assign(Selection=selection_name))
            prediction_parts.append(predictions.assign(Selection=selection_name))
            for name in names:
                selected_rows.append({"Scenario": scenario, "Selection": selection_name,
                                      "Family": model_family(name), "Model": name})
    if progress:
        progress(1.0, "Done")
    predictions = pd.concat(prediction_parts, ignore_index=True)
    return {
        "validation_results": pd.concat(validation_parts, ignore_index=True),
        "validation_summary": pd.concat(summary_parts, ignore_index=True),
        "selected_models": pd.DataFrame(selected_rows),
        "final_evaluation": pd.concat(final_parts, ignore_index=True),
        "predictions": predictions,
        "yearly_results": yearly_metrics(predictions, ["Scenario", "Selection", "Fiscal Year", "Model"]),
    }
