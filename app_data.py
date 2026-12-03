"""Build and load the compact data bundle used by the Streamlit app.

The raw DataSF export has 781k rows (about 286 MB as CSV, more than 4 GB in memory once every
intermediate frame is kept). The app therefore does not load it. ``build_bundle`` runs the full
preparation and modelling pipeline once and stores small Parquet tables in ``app_data/``;
the app reads those tables in a fraction of a second, also on Streamlit Community Cloud.

Rebuild the bundle with:  python build_app_data.py
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import data_utils as du
import ml_pipeline as ml

PROJECT_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = PROJECT_DIR / "app_data"

TABLES = [
    "raw_sample", "column_profile", "amount_summary", "year_totals", "org_group_year",
    "character_year", "amount_hist", "label_variants", "panels", "departments", "filter_steps",
    "citywide_summary", "citywide_by_year", "citywide_by_department", "transfer_adjustments",
    "puc_records", "paired_summary", "fund_reconciliation", "largest_changes", "code_changes",
    "scenario_effect", "validation_results", "validation_summary", "selected_models",
    "final_evaluation", "predictions", "yearly_results",
]

# Department codes that changed with the new financial system in FY2018 (old code -> new code).
CODE_CHANGES = {"WTR": "PUC", "HHP": "PUC", "CWP": "PUC", "CLP": "PUC",
                "DSS": "HSA", "ECD": "DEM", "PAB": "BOA", "UNA": "GEN"}


def _sha256(path: Path) -> str:
    """SHA-256 of the CSV content. A ``.csv.gz`` file is hashed after decompression,
    so the plain and the compressed copy of the same export give the same value."""
    import gzip  # noqa: PLC0415
    digest = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_name(label: str, code: str) -> str:
    """'PUC Public Utilities Commsn' -> 'Public Utilities Commsn'."""
    label = str(label).strip()
    parts = label.split(" ", 1)
    if len(parts) == 2 and parts[0].isupper() and len(parts[0]) == 3:
        return parts[1].strip()
    return label


# --------------------------------------------------------------------------- build
def build_bundle(csv_path: Path, out_dir: Path = BUNDLE_DIR, log=print) -> dict:
    """Run preparation and modelling on the raw CSV and write the bundle. Returns the metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}

    log(f"Reading {csv_path.name} ...")
    raw = du.load_raw_csv(csv_path)
    n_raw = len(raw)

    # ---- raw profile
    tables["raw_sample"] = raw.sample(n=min(1000, n_raw), random_state=42).sort_index().astype("string")
    tables["column_profile"] = pd.DataFrame({
        "Column": raw.columns,
        "Type": [str(t) for t in raw.dtypes],
        "Missing": raw.isna().sum().to_numpy(),
        "Missing_pct": (raw.isna().mean() * 100).to_numpy(),
        "Unique": raw.nunique(dropna=True).to_numpy(),
    })
    exact_duplicates = int(raw.duplicated().sum())
    data_as_of = str(raw["data_as_of"].max()) if "data_as_of" in raw.columns else ""
    tables["label_variants"] = (
        raw["Related Govt Units"].value_counts(dropna=False).rename_axis("Raw label")
        .reset_index(name="Records").assign(Column="Related Govt Units")
    )

    log("Cleaning records ...")
    analysis = du.clean_records(raw)
    failed_amounts = int((raw["Amount"].notna() & analysis["Amount_numeric"].isna()).sum())
    del raw

    amount = analysis["Amount_numeric"]
    tables["amount_summary"] = du.summary_table(amount, "Amount").rename_axis("Statistic").reset_index()
    sign_counts = {"zero": int((amount == 0).sum()), "negative": int((amount < 0).sum()),
                   "positive": int((amount > 0).sum())}

    tables["year_totals"] = (
        analysis.groupby(["Fiscal Year", "Revenue_or_Spending_norm"], as_index=False)
        .agg(Amount=("Amount_numeric", "sum"), Records=("Amount_numeric", "size"))
        .rename(columns={"Revenue_or_Spending_norm": "Flow"})
    )
    tables["year_totals"]["Fiscal Year"] = tables["year_totals"]["Fiscal Year"].astype("int64")

    masks = du.target_masks(analysis)
    in_range, spending, not_related = masks["in_year_range"], masks["is_spending"], masks["not_related_unit"]

    spending_rows = analysis.loc[in_range & spending]
    tables["org_group_year"] = (
        spending_rows.groupby(["Fiscal Year", "Organization Group"], as_index=False)["Amount_numeric"].sum()
        .rename(columns={"Amount_numeric": "Amount"})
    )
    tables["character_year"] = (
        spending_rows.groupby(["Fiscal Year", "Character"], as_index=False)["Amount_numeric"].sum()
        .rename(columns={"Amount_numeric": "Amount"})
    )
    for name in ("org_group_year", "character_year"):
        tables[name]["Fiscal Year"] = tables[name]["Fiscal Year"].astype("int64")

    # log10 histogram of recorded amounts (all records), positive and negative separately
    edges = np.arange(-2.0, 10.01, 0.25)
    hist_rows = []
    for sign, values in [("Positive", amount[amount > 0]), ("Negative", -amount[amount < 0])]:
        counts, _ = np.histogram(np.log10(values.to_numpy(dtype=float)), bins=edges)
        hist_rows.append(pd.DataFrame({"Sign": sign, "Bin_left": edges[:-1], "Bin_right": edges[1:], "Records": counts}))
    tables["amount_hist"] = pd.concat(hist_rows, ignore_index=True)

    # ---- target population
    base_mask = in_range & spending & not_related
    citywide_mask = base_mask & masks["citywide_adjustment"]
    primary_source = analysis.loc[base_mask & ~masks["citywide_adjustment"]]
    citywide = analysis.loc[citywide_mask]
    kept_adjustments = analysis.loc[base_mask & masks["is_transfer_use"] & ~masks["citywide_adjustment"]]

    steps = [
        ("All records in the file", n_raw, "FY1999 to FY2027, revenue and spending."),
        ("Fiscal years 2000 to 2026", int(in_range.sum()),
         "FY1999 is before the documented start of the data. FY2027 is still in progress."),
        ("Spending records", int((in_range & spending).sum()), "Revenue records are not part of the target."),
        ("Related Govt Units = NO", int(base_mask.sum()),
         "Related units such as the retirement system are separate entities, not City departments."),
        ("Without citywide transfer adjustments (ELIMUC)", len(primary_source),
         "Citywide eliminations remove double counting between departments in citywide totals. "
         "They are not a department's own spending."),
    ]
    filter_steps = pd.DataFrame(steps, columns=["Step", "Rows", "Reason"])
    filter_steps["Rows_removed"] = (-filter_steps["Rows"].diff()).fillna(0).astype(int)
    tables["filter_steps"] = filter_steps

    tables["citywide_summary"] = (
        citywide.groupby(["Character", "Object", "Sub-object Code", "Sub-object"], dropna=False)
        .agg(Records=("Amount_numeric", "size"), Amount=("Amount_numeric", "sum"),
             First_Year=("Fiscal Year", "min"), Last_Year=("Fiscal Year", "max"))
        .reset_index().astype({"First_Year": "int64", "Last_Year": "int64"})
    )
    for column in ["Character", "Object", "Sub-object Code", "Sub-object"]:
        tables["citywide_summary"][column] = tables["citywide_summary"][column].astype("string")
    tables["citywide_by_year"] = (
        pd.DataFrame({
            "Target_sum": primary_source.groupby("Fiscal Year")["Amount_numeric"].sum(),
            "Citywide_adjustments": citywide.groupby("Fiscal Year")["Amount_numeric"].sum(),
            "Departmental_adjustments_kept": kept_adjustments.groupby("Fiscal Year")["Amount_numeric"].sum(),
        }).fillna(0.0).rename_axis("Fiscal Year").reset_index().astype({"Fiscal Year": "int64"})
    )
    tables["citywide_by_department"] = (
        citywide.groupby("Department_Code_norm").agg(Records=("Amount_numeric", "size"), Amount=("Amount_numeric", "sum"))
        .reset_index().sort_values("Amount")
    )
    tables["transfer_adjustments"] = pd.DataFrame([
        {"Type": "Citywide (ELIMUC), excluded", "Records": len(citywide), "Amount": float(citywide["Amount_numeric"].sum())},
        {"Type": "Departmental (ELIMUD), kept", "Records": len(kept_adjustments),
         "Amount": float(kept_adjustments["Amount_numeric"].sum())},
    ])

    # ---- department lookup
    latest = (
        analysis.loc[base_mask].sort_values("Fiscal Year")
        .groupby("Department_Code_norm").agg(Label=("Department", "last"), Group=("Organization Group", "last"),
                                             First_Year=("Fiscal Year", "min"), Last_Year=("Fiscal Year", "max"),
                                             Years=("Fiscal Year", "nunique"))
        .reset_index()
    )
    latest["Department_Name"] = [_clean_name(l, c) for l, c in zip(latest["Label"], latest["Department_Code_norm"])]
    tables["departments"] = latest.drop(columns="Label").astype(
        {"First_Year": "int64", "Last_Year": "int64", "Years": "int64", "Department_Code_norm": "string",
         "Group": "string", "Department_Name": "string"})

    # ---- unusual records and scenarios
    detail_columns = ["Fiscal Year", "Department Code", "Department", "Character", "Object", "Sub-object Code",
                      "Sub-object", "Fund Code", "Fund", "Amount_numeric"]
    puc_mask = du.puc_record_mask(primary_source)
    paired_mask = du.paired_record_mask(primary_source)
    tables["puc_records"] = primary_source.loc[puc_mask, detail_columns].astype(
        {c: "string" for c in detail_columns if c not in ("Fiscal Year", "Amount_numeric")}).astype({"Fiscal Year": "int64"})
    tables["paired_summary"] = (
        primary_source.loc[paired_mask].groupby(["Department_Code_norm", "Character"])
        .agg(Records=("Amount_numeric", "size"), Amount=("Amount_numeric", "sum")).reset_index()
    )
    fund_rows = primary_source.loc[primary_source["Fund_Code_norm"].eq(du.PAIRED_FUND_CODE)]
    fund = fund_rows.groupby(["Fiscal Year", "Department_Code_norm"])["Amount_numeric"].sum().unstack(fill_value=0.0)
    reconciliation = pd.DataFrame({
        "PUC": fund.get("PUC", 0.0), "DPW": fund.get("DPW", 0.0),
        "Other departments": fund.drop(columns=[c for c in ["PUC", "DPW"] if c in fund.columns]).sum(axis=1),
    })
    reconciliation["Fund total"] = reconciliation.sum(axis=1)
    tables["fund_reconciliation"] = reconciliation.rename_axis("Fiscal Year").reset_index().astype({"Fiscal Year": "int64"})
    travel = primary_source.loc[primary_source["Sub_object_Code_norm"].eq("521010")]
    travel_by_year = (travel.groupby("Fiscal Year")["Amount_numeric"].sum()).astype(float)

    log("Building department-year panels ...")
    sources = du.scenario_sources(primary_source)
    panel_parts, forecasts, effect_rows = [], {}, []
    for scenario, source in sources.items():
        panel = du.aggregate_department_year(source)
        features = du.add_lag_features(panel)
        features = features.merge(panel[["Fiscal Year", "Department_Code_norm", "Record_Count"]],
                                  on=["Fiscal Year", "Department_Code_norm"], how="left")
        features["Has_All_Lags"] = features[du.LAG_COLUMNS].notna().all(axis=1)
        forecasts[scenario] = du.modelling_rows(features.drop(columns=["Record_Count", "Has_All_Lags"]))
        panel_parts.append(features.assign(Scenario=scenario))
        lookup = panel.set_index(["Department_Code_norm", "Fiscal Year"])["Annual_Spending"]
        effect_rows.append({
            "Scenario": scenario, "Records": len(source), "Records_removed": len(primary_source) - len(source),
            "Amount_removed": float(primary_source["Amount_numeric"].sum() - source["Amount_numeric"].sum()),
            "PUC_FY2018": float(lookup.get(("PUC", 2018), np.nan)), "DPW_FY2018": float(lookup.get(("DPW", 2018), np.nan)),
            "Panel_rows": len(panel), "Modelling_rows": len(forecasts[scenario]),
            "Note": du.SCENARIO_NOTES[scenario],
        })
    tables["panels"] = pd.concat(panel_parts, ignore_index=True)
    tables["scenario_effect"] = pd.DataFrame(effect_rows)

    primary_features = panel_parts[0]
    changes = primary_features.dropna(subset=["Spending_Lag_1"]).copy()
    changes["Change"] = changes["Annual_Spending"] - changes["Spending_Lag_1"]
    tables["largest_changes"] = (
        changes.reindex(changes["Change"].abs().sort_values(ascending=False).index).head(15)
        [["Fiscal Year", "Department_Code_norm", "Spending_Lag_1", "Annual_Spending", "Change"]].reset_index(drop=True)
    )

    primary_panel = primary_features.set_index(["Department_Code_norm", "Fiscal Year"])["Annual_Spending"]
    dept = tables["departments"].set_index("Department_Code_norm")
    code_rows = []
    for old, new in CODE_CHANGES.items():
        if old in dept.index and new in dept.index:
            code_rows.append({
                "Old code": old, "Old name": dept.loc[old, "Department_Name"], "Last year of old code": int(dept.loc[old, "Last_Year"]),
                "Spending FY2017 (old code)": float(primary_panel.get((old, 2017), np.nan)),
                "New code": new, "New name": dept.loc[new, "Department_Name"],
                "Spending FY2017 (new code)": float(primary_panel.get((new, 2017), np.nan)),
                "Spending FY2019 (new code)": float(primary_panel.get((new, 2019), np.nan)),
            })
    tables["code_changes"] = pd.DataFrame(code_rows)

    # ---- modelling
    log("Running validation and test for every scenario (about one to two minutes) ...")
    results = ml.run_all_scenarios(forecasts, progress=lambda fraction, text: log(f"  {text}"))
    tables.update(results)

    # ---- metadata and checks
    target_missing = int(analysis.loc[base_mask, ["Fiscal Year", "Amount_numeric", "Department_Code_norm"]].isna().sum().sum())
    primary_panel_frame = panel_parts[0]
    negative_totals = primary_panel_frame.loc[primary_panel_frame["Annual_Spending"] < 0,
                                              ["Fiscal Year", "Department_Code_norm", "Annual_Spending"]]
    zero_totals = int((primary_panel_frame["Annual_Spending"] == 0).sum())
    import sklearn  # noqa: PLC0415
    meta = {
        "source_file": csv_path.name,
        "source_sha256": _sha256(csv_path),
        "source_size_mb": round(csv_path.stat().st_size / 1e6, 1),
        "data_as_of": data_as_of,
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__},
        "raw_rows": n_raw,
        "raw_columns": int(len(tables["column_profile"])),
        "file_first_year": int(tables["year_totals"]["Fiscal Year"].min()),
        "file_last_year": int(tables["year_totals"]["Fiscal Year"].max()),
        "first_fiscal_year": du.FIRST_FISCAL_YEAR,
        "last_fiscal_year": du.LAST_COMPLETE_FISCAL_YEAR,
        "exact_duplicates": exact_duplicates,
        "failed_amount_conversions": failed_amounts,
        "amount_signs": sign_counts,
        "target_field_missing": target_missing,
        "base_rows": int(base_mask.sum()),
        "citywide_rows": len(citywide),
        "citywide_amount": float(citywide["Amount_numeric"].sum()),
        "kept_adjustment_rows": len(kept_adjustments),
        "kept_adjustment_amount": float(kept_adjustments["Amount_numeric"].sum()),
        "primary_rows": len(primary_source),
        "puc_record_count": int(puc_mask.sum()),
        "puc_record_amount": float(primary_source.loc[puc_mask, "Amount_numeric"].sum()),
        "paired_record_count": int(paired_mask.sum()),
        "paired_record_amount": float(primary_source.loc[paired_mask, "Amount_numeric"].sum()),
        "travel_subobject_by_year": {int(k): float(v) for k, v in travel_by_year.items()},
        "departments": int(primary_panel_frame["Department_Code_norm"].nunique()),
        "panel_rows": int(len(primary_panel_frame)),
        "modelling_rows": int(len(forecasts[du.PRIMARY])),
        "negative_totals": negative_totals.to_dict("records"),
        "zero_totals": zero_totals,
        "missing_lags": {c: int(primary_panel_frame[c].isna().sum()) for c in du.LAG_COLUMNS},
        "scenarios": du.SCENARIOS,
        "scenario_notes": du.SCENARIO_NOTES,
        "train_end_year": ml.TRAIN_END_YEAR,
        "validation_years": ml.VALIDATION_YEARS,
        "test_years": [ml.TEST_START_YEAR, ml.TEST_END_YEAR],
        "grid": {"max_depth": ml.MAX_DEPTHS, "min_samples_leaf": ml.MIN_SAMPLES_LEAF, "n_estimators": ml.N_ESTIMATORS,
                 "target_forms": ["level", "change"]},
    }

    log("Writing bundle ...")
    for name in TABLES:
        tables[name].to_parquet(out_dir / f"{name}.parquet", index=False)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    size_kb = sum(f.stat().st_size for f in out_dir.iterdir()) / 1024
    log(f"Bundle written to {out_dir} ({size_kb:,.0f} KB, {len(TABLES)} tables)")
    return meta


# --------------------------------------------------------------------------- load
def bundle_exists(bundle_dir: Path = BUNDLE_DIR) -> bool:
    return (bundle_dir / "meta.json").exists() and all((bundle_dir / f"{name}.parquet").exists() for name in TABLES)


def load_bundle(bundle_dir: Path = BUNDLE_DIR) -> dict:
    """Read every table of the bundle plus the metadata."""
    bundle = {name: pd.read_parquet(bundle_dir / f"{name}.parquet") for name in TABLES}
    bundle["meta"] = json.loads((bundle_dir / "meta.json").read_text(encoding="utf-8"))
    return bundle


def forecast_frames(panels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Modelling rows (target and all three lags) per scenario, from the stored panels."""
    frames = {}
    for scenario, part in panels.groupby("Scenario", sort=False):
        columns = ["Fiscal Year", "Department_Code_norm", "Annual_Spending"] + du.LAG_COLUMNS
        frames[scenario] = du.modelling_rows(part[columns]).reset_index(drop=True)
    return frames
