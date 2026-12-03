# Change log

## 1.0.0 (3 December 2026): technical audit and redesign

### Analysis

- **Unchanged:** target definition, filters, amount parsing, lag construction, model grid, validation years,
  test years, metrics and every Primary result. The new pipeline reproduces the previous Primary and PUC
  sensitivity numbers exactly (largest difference in test MAE: $0.00000006).
- **New evidence:** the two PUC FY2018 "travel" records (-$4.67bn) are offset by DPW in the same fund
  (`ENT_FUND~CWP_CPTL_PRJ`): PUC -$4.18bn, DPW +$4.50bn, fund total $0.33bn, in line with later years.
- **New scenario:** "PUC + DPW sensitivity" removes both sides of that offset (360 records). The previous
  sensitivity, now called "PUC sensitivity", is kept.
- **New comparison:** every scenario is evaluated with the configurations selected on the Primary validation
  years and with configurations re-selected on its own validation years.
- **Documented, not changed:** eight department codes were replaced in FY2018. The panel still follows the
  published codes.
- **Corrected wording:** citywide transfer adjustments remove double counting in citywide totals. Excluding
  them does not prevent double counting, as the earlier text said. It leaves transfers counted in both
  departments, which is acceptable for a departmental target and is now stated as a cost.

### App

- The app no longer loads the 286 MB CSV. A build script writes a 0.4 MB bundle of prepared tables.
  Server memory fell from 4.4 GB to about 0.3 GB, and the time until a page is ready from 6 to 18 seconds to
  under 5 seconds (both measured the same way in a headless browser).
- Charts moved from Matplotlib and the built-in Streamlit charts to Plotly with one shared style.
- One colour, marker and line style per model on every page: baseline grey diamond, Linear Regression blue
  circle, Decision Tree amber square, Random Forest teal triangle. Green and red are only used for "lower or
  higher forecast error than the baseline", always with a symbol and a text label.
- One data scenario selector in the sidebar that applies to every page.
- Overview: KPI cards, headline finding, trend, model comparison and largest departments.
- Explore Data: column profile, log-scale histograms, trends, categories, department box plots and histories,
  lag scatter plot and correlation heatmap.
- Data Preparation: status of the quality checks, filter path with reasons, transfer adjustments, the FY2018
  evidence, department code changes, lag features and the chronological split.
- Model Training: validated or custom settings, plain-English help for each hyperparameter, actual vs
  predicted, largest errors, single-department forecast and feature importance.
- Model Evaluation: honest headline, comparison table, metric charts, training vs test error, validation by
  year, tuning curves, errors by year and department, scenario comparison, live recomputation check, downloads.
- Fixed: dollar amounts in the "Main finding" text were rendered as LaTeX and became unreadable.
- Fixed: deprecated `use_container_width` arguments (45 warnings per session).
- Removed: the file uploader. Its 200 MB limit was below the size of the dataset.

### Reproducibility

- `pyproject.toml` and `uv.lock` (134 packages locked); `requirements.txt` and `requirements-dev.txt` exported
  from the lock.
- The notebook, the data bundle and the app now use the same package versions.
- `Spending_and_Revenue.csv.gz` replaces the uncompressed CSV (same content, SHA-256 recorded in the README).
- Added `LICENSE` (MIT), `.streamlit/config.toml`, a health check in the `Dockerfile` and 28 automated tests.

### Notebook

- Section 6: rationale for excluding citywide adjustments rewritten.
- Section 7: fund check added, PUC + DPW version defined.
- Sections 11 and 12: validation loop and selection wrapped in functions (same logic) so they can be reused.
- Section 13: third scenario evaluated. New section 13.1 repeats the selection on the PUC + DPW version.
- Section 14: interpretation rewritten with the actual results of the three versions.
- The load cell also accepts the compressed CSV.
