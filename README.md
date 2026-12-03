# San Francisco departmental spending forecast

Coursework project for Machine Learning and Data Analytics (6COSC017C-n).

**Question:** can Linear Regression, a Decision Tree or a Random Forest forecast next year's spending of a
San Francisco city department better than simply repeating last year's value?

**Answer on this data:** no. On the test years FY2022 to FY2026 the previous-year baseline has a mean absolute
error of $35.3m. The best model on the data as published has $79.9m. Most of that gap comes from one accounting
offset between two departments in FY2018. Without it the models come within 1% to 17% of the baseline, but none
has a lower MAE.

The repository contains the analysis notebook, the shared Python modules and a multi-page Streamlit app.

## Contents

| Path | Purpose |
|---|---|
| `SanFrancisco_Spending_ML_CW.ipynb` | Analysis notebook: EDA, preparation, modelling, evaluation |
| `app.py`, `app_pages/` | Streamlit app: Overview, Explore Data, Data Preparation, Model Training, Model Evaluation |
| `data_utils.py` | Amount parsing, filters, scenarios, department-year panel, lag features |
| `ml_pipeline.py` | Models, metrics, expanding-window validation, test evaluation |
| `app_data.py`, `build_app_data.py` | Builds and loads the small data bundle the app reads |
| `app_data/` | The prepared bundle (Parquet tables, about 0.4 MB) |
| `ui.py`, `app_state.py` | Design system (colours, formats, chart style) and shared app state |
| `tests/` | Unit tests of the pipeline and smoke tests of every app page |
| `Spending_and_Revenue.csv.gz` | The DataSF export used in the project, gzip-compressed |
| `pyproject.toml`, `uv.lock` | Dependencies and the lock file |
| `requirements.txt`, `requirements-dev.txt` | Pinned exports of the lock file (app only / app, notebook and tests) |
| `Dockerfile` | Container for the app |

## Data

- **Source:** [Spending and Revenue](https://data.sf.gov/City-Management-and-Ethics/Spending-and-Revenue/bpnb-jwfb/about_data),
  San Francisco Controller's Office, DataSF. Licence: Open Data Commons Public Domain Dedication and License (PDDL 1.0).
- **File used:** 781,107 records, `data_as_of` 8 November 2026.
  SHA-256 of the CSV content: `c35ea687b76eb0f8efe1191042055098767a6748b86426879cbe2a8a4d482503`.
- The uncompressed CSV is 286 MB, which is above GitHub's 100 MB file limit. The repository therefore keeps
  `Spending_and_Revenue.csv.gz` (24 MB). pandas reads it directly; the content is identical.

### Target

Annual spending of one department in one fiscal year: the sum of `Amount` over records that are spending,
have `Related Govt Units = NO`, fall in FY2000 to FY2026 and are not citywide transfer adjustments (`ELIMUC`).
This is an analyst-defined departmental measure. It is not the City's official net spending.

### Scenarios

| Scenario | What is removed | Why |
|---|---|---|
| Primary | Nothing | Main analysis, data as published |
| PUC sensitivity | Two PUC FY2018 records booked as travel costs (-$4.67bn) | Implausible travel costs |
| PUC + DPW sensitivity | FY2018 records of PUC and DPW in fund `ENT_FUND~CWP_CPTL_PRJ` (360 records, net $0.32bn) | The two departments offset each other in this fund (-$4.18bn and +$4.50bn) while the fund total is normal |

The sensitivity scenarios show how much the results depend on these records. They do not prove that the records
are wrong.

## Run the app

Python 3.11, 3.12 or 3.13.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

With [uv](https://docs.astral.sh/uv/) the lock file is used directly:

```bash
uv sync --frozen
uv run streamlit run app.py
```

The app reads the prepared tables in `app_data/` and starts in a few seconds. It does not load the raw CSV.

## Rebuild the prepared data

```bash
python build_app_data.py
```

The script reads `Spending_and_Revenue.csv` or `Spending_and_Revenue.csv.gz`, applies every filter, builds the
three scenarios, runs validation and testing for each and writes `app_data/`. It needs about 2 GB of free memory
and takes about two minutes. The tree models use random seed 42, so the results are the same on every run.

## Run the notebook and the tests

```bash
python -m pip install -r requirements-dev.txt     # or: uv sync --frozen --group notebook --group test
jupyter notebook SanFrancisco_Spending_ML_CW.ipynb
pytest -q
```

The tests check the amount parser, the lag join, the metrics, the chronological split, that the stored model
results can be reproduced, and that every app page renders in every scenario.

## Docker

```bash
docker build -t sf-spending-forecast .
docker run --rm -p 8501:8501 sf-spending-forecast
```

Then open http://localhost:8501.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (the compressed CSV and `app_data/` are small enough to commit).
2. On https://share.streamlit.io choose **Create app**, select the repository and branch, and set the main file
   to `app.py`.
3. Under **Advanced settings** choose Python 3.12.
4. Deploy. No secrets are needed.

## Method in brief

- **Features:** fiscal year, spending of the previous one, two and three years, department code (one-hot).
  Lags are joined by exact fiscal year; a missing year is never filled.
- **Models:** Linear Regression, Decision Tree, Random Forest. Tree models are tried in two forms: predicting
  spending (`level`) or the change from last year (`change`).
- **Tuning:** grid over `max_depth` (3, 5, 8, 10, 15) and `min_samples_leaf` (3, 5, 10), expanding-window
  validation on FY2019 to FY2021, lowest mean MAE per family.
- **Test:** models refitted on all years up to FY2021, tested on FY2022 to FY2026.
- **Benchmark:** next year equals last year.
- **Metrics:** MAE (main), RMSE, WAPE, R² and MAE relative to the baseline.

## Known limitations

- The test years were looked at during development, so they are not a fully unseen test set.
- Department codes changed in FY2018 (for example water, wastewater and Hetch Hetchy became part of PUC, and
  DSS became HSA). Old and new codes are not linked.
- Errors are measured in dollars, so large departments dominate every metric.
- The features contain only past spending. Budgets, inflation and policy decisions are not included.

## Licence

Code: MIT, see `LICENSE`. Data: PDDL 1.0, published by the City and County of San Francisco.
