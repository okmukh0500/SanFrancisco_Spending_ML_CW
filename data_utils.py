"""Data loading and preparation shared by the notebook-style pipeline, the build script and the app.

Target definition (unchanged from the coursework notebook)
----------------------------------------------------------
Annual departmental spending = sum of ``Amount`` over rows that are
  * spending (``Revenue or Spending``),
  * not a related government unit (``Related Govt Units = NO``),
  * in fiscal years 2000 to 2026,
  * not a citywide transfer-adjustment row (``ELIMUC``).

This is an analyst-defined departmental measure. It is not the City's official net spending.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

FIRST_FISCAL_YEAR = 2000
LAST_COMPLETE_FISCAL_YEAR = 2026

LAG_COLUMNS = ["Spending_Lag_1", "Spending_Lag_2", "Spending_Lag_3"]

REQUIRED_COLUMNS = [
    "Fiscal Year", "Amount", "Revenue or Spending", "Related Govt Units",
    "Department Code", "Department", "Organization Group", "Character", "Object",
    "Sub-object", "Sub-object Code", "Fund Code", "Fund",
]

NORMALISATION_MAP = {
    "Revenue or Spending": "Revenue_or_Spending_norm",
    "Related Govt Units": "Related_Govt_Units_norm",
    "Department Code": "Department_Code_norm",
    "Character": "Character_norm",
    "Object": "Object_norm",
    "Sub-object": "Sub_object_norm",
    "Sub-object Code": "Sub_object_Code_norm",
    "Fund Code": "Fund_Code_norm",
}

# Scenario names are used as keys everywhere (data bundle, charts, tables).
PRIMARY = "Primary"
PUC_SENSITIVITY = "PUC sensitivity"
PAIRED_SENSITIVITY = "PUC + DPW sensitivity"
SCENARIOS = [PRIMARY, PUC_SENSITIVITY, PAIRED_SENSITIVITY]

SCENARIO_NOTES = {
    PRIMARY: "All records that meet the target definition, exactly as published.",
    PUC_SENSITIVITY: (
        "Primary data without the two PUC FY2018 records booked as travel costs "
        "(about -$4.67bn in total)."
    ),
    PAIRED_SENSITIVITY: (
        "Primary data without the FY2018 records of PUC and DPW in the Clean Water capital "
        "projects fund, where the two departments offset each other."
    ),
}

# Fund in which PUC and DPW offset each other in FY2018 (see `fund_reconciliation`).
PAIRED_FUND_CODE = "ENT_FUND~CWP_CPTL_PRJ"
PAIRED_FISCAL_YEAR = 2018
PAIRED_DEPARTMENTS = ["PUC", "DPW"]


# --------------------------------------------------------------------------- loading and cleaning
def find_source_csv(folder: Path) -> Path | None:
    """Return the raw CSV in ``folder`` (plain or gzip-compressed), or None."""
    for name in ("Spending_and_Revenue.csv", "Spending_and_Revenue.csv.gz"):
        candidate = Path(folder) / name
        if candidate.exists():
            return candidate
    return None


def load_raw_csv(path: Path | str) -> pd.DataFrame:
    """Read the DataSF export. pandas reads ``.csv.gz`` files directly."""
    raw = pd.read_csv(path, low_memory=False)
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError("The CSV is missing required columns: " + ", ".join(missing))
    return raw


def parse_amount(amount: pd.Series) -> pd.Series:
    """Convert amounts such as ``32 300,41`` (space thousands, decimal comma) to float.

    Plain decimals such as ``32300.41`` pass through unchanged. Unparseable values become NaN
    so that they can be counted; they are never turned into zero.
    """
    text = (
        amount.astype("string")
        .str.normalize("NFKC")                # non-breaking spaces -> normal spaces
        .str.replace(r"\s+", "", regex=True)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(text, errors="coerce")


def clean_records(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the analysis frame: numeric amount, integer year and upper-case filter labels.

    Only the columns needed downstream are copied, which keeps memory use low.
    """
    keep = [c for c in REQUIRED_COLUMNS if c != "Amount"] + [
        c for c in ["Fund Category", "Fund Type"] if c in raw.columns
    ]
    analysis = raw[keep].copy()
    analysis["Fiscal Year"] = pd.to_numeric(analysis["Fiscal Year"], errors="coerce").astype("Int64")
    analysis["Amount_numeric"] = parse_amount(raw["Amount"])
    for source_column, normalised_column in NORMALISATION_MAP.items():
        analysis[normalised_column] = analysis[source_column].astype("string").str.strip().str.upper()
    return analysis


# --------------------------------------------------------------------------- target filters
def target_masks(analysis: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks for each inclusion rule, aligned with ``analysis``."""
    in_year_range = analysis["Fiscal Year"].between(FIRST_FISCAL_YEAR, LAST_COMPLETE_FISCAL_YEAR).fillna(False)
    is_spending = analysis["Revenue_or_Spending_norm"].eq("SPENDING").fillna(False)
    not_related_unit = analysis["Related_Govt_Units_norm"].eq("NO").fillna(False)

    is_transfer_use = analysis["Character_norm"].str.contains(
        r"\bTRANSFER\s+ADJUSTMENTS?\s*[-–]?\s*USES\b", regex=True, na=False
    )
    citywide_marker = (
        analysis["Sub_object_Code_norm"].eq("ELIMUC").fillna(False)
        | analysis["Object_norm"].str.contains(r"\bELIMUC\b|CITYWIDE", regex=True, na=False)
        | analysis["Sub_object_norm"].str.contains(r"\bELIMUC\b|CITYWIDE", regex=True, na=False)
    )
    return {
        "in_year_range": in_year_range.astype(bool),
        "is_spending": is_spending.astype(bool),
        "not_related_unit": not_related_unit.astype(bool),
        "is_transfer_use": is_transfer_use.astype(bool),
        "citywide_adjustment": (is_transfer_use & citywide_marker).astype(bool),
    }


def puc_record_mask(source: pd.DataFrame) -> pd.Series:
    """The two PUC FY2018 records booked as 'Travel Costs Paid To Employees' (about -$4.67bn)."""
    return (
        source["Fiscal Year"].eq(2018)
        & source["Department_Code_norm"].eq("PUC")
        & source["Sub_object_Code_norm"].eq("521010")
        & source["Fund_Code_norm"].eq(PAIRED_FUND_CODE)
        & source["Amount_numeric"].lt(-100_000_000)
    ).fillna(False).astype(bool)


def paired_record_mask(source: pd.DataFrame) -> pd.Series:
    """FY2018 records of PUC and DPW in the Clean Water capital projects fund.

    In this fund the two departments offset each other in FY2018 (PUC about -$4.18bn,
    DPW about +$4.50bn) while the fund total stays in line with the years around it.
    """
    return (
        source["Fiscal Year"].eq(PAIRED_FISCAL_YEAR)
        & source["Fund_Code_norm"].eq(PAIRED_FUND_CODE)
        & source["Department_Code_norm"].isin(PAIRED_DEPARTMENTS)
    ).fillna(False).astype(bool)


def scenario_sources(primary_source: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Record-level source for each scenario. The primary source is never modified."""
    return {
        PRIMARY: primary_source,
        PUC_SENSITIVITY: primary_source.loc[~puc_record_mask(primary_source)],
        PAIRED_SENSITIVITY: primary_source.loc[~paired_record_mask(primary_source)],
    }


# --------------------------------------------------------------------------- panel and features
def aggregate_department_year(source: pd.DataFrame) -> pd.DataFrame:
    """Create one annual spending target per fiscal year and department code."""
    panel = (
        source.groupby(["Fiscal Year", "Department_Code_norm"], as_index=False)
        .agg(Annual_Spending=("Amount_numeric", "sum"), Record_Count=("Amount_numeric", "size"))
        .sort_values(["Department_Code_norm", "Fiscal Year"])
        .reset_index(drop=True)
    )
    panel["Fiscal Year"] = panel["Fiscal Year"].astype("int64")
    panel["Department_Code_norm"] = panel["Department_Code_norm"].astype(str)
    return panel


def add_lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Join prior-year targets by exact department and fiscal-year keys.

    A missing year leaves the lag empty; it is never taken from an older year or filled with zero.
    Every lag comes from an earlier fiscal year, so no information from the predicted year is used.
    """
    features = panel[["Fiscal Year", "Department_Code_norm", "Annual_Spending"]].copy()
    for lag in [1, 2, 3]:
        lagged = panel[["Fiscal Year", "Department_Code_norm", "Annual_Spending"]].copy()
        lagged["Fiscal Year"] = lagged["Fiscal Year"] + lag
        lagged = lagged.rename(columns={"Annual_Spending": f"Spending_Lag_{lag}"})
        features = features.merge(
            lagged, on=["Fiscal Year", "Department_Code_norm"], how="left", validate="one_to_one"
        )
    return features


def modelling_rows(features: pd.DataFrame) -> pd.DataFrame:
    """Rows that have the target and all three lags."""
    return features.dropna(subset=["Annual_Spending"] + LAG_COLUMNS).copy()


def summary_table(series: pd.Series, name: str) -> pd.DataFrame:
    """describe() plus variance, interquartile range and skewness."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return pd.DataFrame({name: []})
    table = clean.describe(percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]).to_frame(name)
    table.loc["variance"] = clean.var()
    table.loc["IQR"] = clean.quantile(0.75) - clean.quantile(0.25)
    table.loc["skewness"] = clean.skew()
    return table
