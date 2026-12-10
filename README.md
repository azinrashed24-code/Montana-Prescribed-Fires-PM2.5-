# Montana prescribed fire and wildfire PM2.5, 2014–2024

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25030029.svg)](https://doi.org/10.5281/zenodo.25030029)

Analysis code and derived tables for Montana prescribed fire and wildfire PM2.5, 2014–2024.

## Run order (one command)

From the repository root (the folder that contains `code/` and `data/`):

```
python -m pip install -r requirements.txt
python code/run_analysis.py
```

Paths are resolved from each script file, not from the working directory.
A reviewer who copies only this folder does not need leftover `(1)` files
and does not need to run reconstruct first.

That is the script that regenerates the tables and the automated check.
It reads `data/` (including the gzipped GAMM table and `data/map/`).
It writes tables and figures to `results/` and check reports to
`validation/`. It does not overwrite input data.
`data/modeling_station_with_date.csv` is shipped, so the event-date path
runs on a clean checkout. Reconstruct is optional regeneration only.

Required files in `data/`:

- `modeling_station.csv`
- `modeling_station_with_date.csv` (shipped; rebuilt from Stage B if absent)
- `max_daily.csv`
- `burned_area_fuel.csv`
- `stage_b_daily.csv`
- `stage_e_recovery.csv`
- `inventory_rx.csv`
- `inventory_wf.csv`
- `rx_distance_wind.csv`
- `bearing_panel.csv.gz`
- `gamm/csv/step05_gamm_model_data.csv.gz`
- `map/fire_points.csv`
- `map/monitors.csv`
- `map/montana.geojson`

Optional extras, same files:

```
python code/fit_adjusted_models.py
python code/fit_event_date.py
python code/report_event_date_covariate_provenance.py
python code/fit_event_id_sensitivity.py
python code/fit_type_by_log1p_area.py
python code/fit_distance_functional_form.py
python code/make_figure_1_maps.py
python code/make_figure_s1_rx_distance_wind.py
python code/make_figure_s2_distance_cutoffs.py
python code/make_figure_s3_bearing_screens.py
python code/gamm/check_gamm_n.py
python code/reconstruct_fire_date_from_stage_b.py
Rscript code/gamm/step05_fit_gamm_main.R
```

`python code/report_event_date_covariate_provenance.py` can be run
standalone (no OLS). Reconstruct optionally regenerates the shipped
dated table; it is not a required first step and does not overwrite
`data/modeling_station.csv`.
The one-command script already runs Figure 1, S1–S3, the GAMM n-check,
and covariate provenance. The R line is the only full M4 `bam()` refit
(needs R/mgcv; slow).

## Folder layout

| Path | Contents |
|---|---|
| `data/` | Derived analysis CSVs (not raw WFIGS/MTBS/DEQ/EPA/NOAA/LANDFIRE) |
| `code/` | Python/R scripts (`run_analysis.py` is the entry point) |
| `results/` | Regenerated tables and figure PNGs |
| `validation/` | `REPRODUCTION_CHECK.txt` and `.csv` |
| `derived/` | Previously fitted coefficient/AIC tables, including GAMM AIC |
| `tests/` | Asserts that the validation report is all PASS |

Five results CSVs:

- `results/Table_1_characteristics.csv`
- `results/Table_adjusted_wildfire_vs_rx.csv`
- `results/Table_S1_type_by_log1p_area.csv`
- `results/Table_recovery_and_hourly.csv`
- `results/unadjusted_means.csv`

Two check reports:

- `validation/REPRODUCTION_CHECK.txt`
- `validation/REPRODUCTION_CHECK.csv`

## Can the scripts be shared publicly?

Yes. Hardcoded local paths were removed. The files in `code/` and `data/` do not contain credentials.

## Can another researcher run them with only these files?

Yes, for the primary daily-cohort results and the SI grids.
A `PASS: 111/111` line in `validation/REPRODUCTION_CHECK.txt` means Table 1, unadjusted
means, adjusted coefficients, all six Table S1 interaction rows, recovery
times, recovery n, hourly exceedance percentages, GAMM hourly n
(379,433 / 761 / 21), and the S3 primary sample (4,186 / 1,547) matched
the primary targets in the `EXPECTED` constants.
A PASS means the regenerated numbers match those targets (name-year fire
identifier, 4.55). It does not establish that all original fire records
were linked correctly.

The hourly GAMM table is shipped **gzipped** as
`data/gamm/csv/step05_gamm_model_data.csv.gz` (~6 MB). The uncompressed CSV is
~62 MB and is not committed (GitHub warns above 50 MB). R `read.csv(gzfile())`
and pandas read the `.gz` directly. M4 is n-checked without `bam()` in the
one-command script. This validation checks sample counts only.
Coefficients, fitted smooths, and AIC were not refit by that n-check and
remain outside the primary-target verification. To refit M4:
`Rscript code/gamm/step05_fit_gamm_main.R`.
Primary M4 sample: **379,433 hours / 761 fires / 21 monitors**.
AIC is in `derived/gamm_aic_model_comparison.csv`. M4 uses univariate
smooths and random intercepts; there is no 2-D `ti()` in the main model.

## Primary daily-cohort results

| Result | Prescribed fire | Wildfire |
|---|---|---|
| Source inventory, n | 1,942 | 308 |
| Burned area, median (IQR), ha | 6.7 (0.4–28.3) | 1,427.3 (690–3,286) |
| Daily cohort linkages, n | 8,122 | 361 |
| Unique fires, n | 1,912 | 179 |
| Monitors, n | 25 | 16 |
| Unadjusted during − before, µg m⁻³ | 0.31 | 4.42 |
| Unadjusted peak daily, µg m⁻³ | 2.05 | 9.47 |
| Unadjusted after − before, µg m⁻³ | 0.33 | 9.48 |
| Recovery sample, n | 4,885 | 351 |
| Median recovery, days | 1 | 2 |
| Not recovered by day +10, % | 9.4 | 27.9 |
| Hours > 12 µg m⁻³ during days 0–2, % | 8.6 | 41.4 |
| Hours > 35.4 µg m⁻³ during days 0–2, % | 0.3 | 9.8 |

Recovery n is smaller than the daily cohort because Stage E requires usable
hourly PM2.5. Table 1 (8,122 / 361) is daily window means. Both samples are
primary analysis outputs. Stage E has 49 rows with missing
`censored_no_return_to_before` (48 prescribed, 1 wildfire); `fillna(1)`
counts those as censored and is the recipe that matches 9.4 / 27.9.
Excluding them gives 8.5 / 27.7. See `validation/recovery_censoring.txt`.

Adjusted wildfire − prescribed fire contrast (cluster-robust OLS by fire):

- During − before: **4.55** µg m⁻³ (95% CI 2.91–6.19), n = 4,186 / 1,547 fires
- Peak daily − before: **7.68** (5.24–10.12)
- After − before: **11.01** (6.61–15.40), n = 4,191 / 1,548 fires

Fire type × log(1+area) on during − before: **+0.26** (95% CI −0.70 to 1.23).
Common-support sizes 414–3,355 ha.

## Fire–monitor merge keys (name-year vs event-date)

Primary coefficients use name-year clustering
(`fire_id = cohort|name|year`) and the name-year join; that path
yields **4.55 / 7.68 / 11.01**. Uniqueness of the event-date table
(`data/modeling_station_with_date.csv`) is fire_cohort + Fire_Name +
Fire_Year + Fire_Date + aqs_code. `event_id` if used in Python is
derived as those fields joined, not a column in the CSV; that derived
id distinguishes same-name same-year burns. The known case is two 2021
CHL #12 fires (2021-04-17 and 2021-10-19) that share name+year and
inflate the name-year join by 48 rows (30 extra complete-case rows).
Event-date coefficients, clustered by `event_id`, use Stage B
event+monitor rows (`data/modeling_station_with_date.csv`) so size,
season, and RX wind belong to one date. That path is in
`results/Table_S_event_id_sensitivity.csv`: during **4.45** (2.82–6.09),
n = 4,165 / 1,549 events / 1,548 fires; peak **7.57** (5.14–10.00);
after **11.00** (6.60–15.40), n = 4,170 / 1,550 / 1,549. The name-year
4.55 table is the labeled primary path in this package. Both estimates
and their assumptions are in `results/event_vs_name_year_comparison.txt`.
Choosing a primary model requires methodological review; the comparison
script does not replace 4.55. Rebuild with `python code/run_analysis.py`.
The independent event-date command is `python code/fit_event_date.py`
(writes `results/Table_event_date_coefficients.csv` and
`validation/event_date_independent_refit.txt`). Covariate provenance
alone is `python code/report_event_date_covariate_provenance.py`.
The name-year vs event-date comparison is
`python code/fit_event_id_sensitivity.py`.
RX complete-case wind/downwind/season/area match Stage B (3,856 / 3,856).
WF wind (309 rows) is copied from the name-year modeling table because
Stage B stores no wildfire wind. Fuel is fire-year grain.
Diagnosis: `validation/merge_key_uniqueness.txt`,
`validation/stage_b_fire_date_reconstruction.txt`, and
`validation/event_date_covariate_provenance.txt`.

## Downwind missing values (do not change the primary analysis)

`data/modeling_station.csv` has **3,467** rows with missing `downwind_during`.
The primary loader still codes those as 0 (not downwind), matching the
complete-case recipe that produces 4.55 / 7.68 / 11.01. After the other
complete-case filters (outcome, fuel, area, distance, wind speed, season),
**none of those 3,467 rows remain in the 4,186-linkage sample**. No
observations in the primary adjusted complete-case sample had missing
downwind information. Excluding observations with missing alignment
therefore did not change the primary adjusted sample or coefficients.
Counts are in `validation/downwind_missingness.txt`. A sensitivity table
is in `results/Table_S_downwind_missing_sensitivity.csv` and does **not**
replace the primary table.

## Completeness sensitivity

`completeness_sensitivity/` holds the PM2.5 data-completeness sensitivity
analysis: `python completeness_sensitivity/run_completeness_sensitivity.py`.
Results are in `completeness_sensitivity/RESULTS.txt`,
`completeness_sensitivity_coefficients.csv` and `completeness_sensitivity.png`.

## Figure numbering

- Figure 1 — fire locations / screens (`python code/make_figure_1_maps.py`; `results/figures/Figure_1_fire_locations_and_screening.png`)
- Figure 2 — observed PM2.5 (`results/figures/Figure_2_observed_pm25.png`)
- Figure 3 — adjusted wildfire comparison (`Figure_3_adjusted_wildfire_comparison.png`)
- Figure 4 — recovery and hourly exceedance (`Figure_4_recovery_and_hourly.png`)
- Figure S1 — RX distance × wind descriptive (`python code/make_figure_s1_rx_distance_wind.py`; caps ≤50 / ≤100 / ≤200 / ≤300 km)
- Figure S2 — distance limits 50/100/150/200/300 km (`python code/make_figure_s2_distance_cutoffs.py`; Table S2 AIC is `fit_distance_functional_form.py`)
- Figure S3 — bearing screens 75–105 / 60–120 / 45–135 / 30–150 / 0–180 / none (`python code/make_figure_s3_bearing_screens.py`; primary 4,186 / 1,547 highlighted)
- Figure S4 — GAMM (`Rscript code/gamm/step05_fit_gamm_main.R`; AIC in `derived/`)
- Figure S5 — fuel / season (descriptive; can be drawn from Stage B + overlay fuel)
- Table S1 — type × log(1+area) + overlap
- Table S2 — distance-form AIC

## Public source data (raw layers, not stored here)

- Prescribed fires: WFIGS Incident Locations, National Interagency Fire Center  
  https://data-nifc.opendata.arcgis.com/pages/d6ef1367fadc4405b5f09c98e52ed972
- Wildfire perimeters: Monitoring Trends in Burn Severity (MTBS)  
  https://www.mtbs.gov/node/56
- PM2.5: Montana DEQ and U.S. EPA Air Quality System  
  https://deq.mt.gov/air/Programs/monitoring  
  https://www.epa.gov/aqs
- Meteorology: NOAA Integrated Surface Database  
  https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database
- Fuel: LANDFIRE FBFM13 (LF 2023)  
  https://landfire.gov/fuel/fbfm13

## Software

- Python 3.10+, pandas, numpy, statsmodels, matplotlib (versions recorded in `validation/software_versions.txt`)
- R 4.5.1, mgcv 1.9.3 (`bam`, fREML) — GAMM only

Main hourly GAMM (M4): fire–monitor pairs within 100 km; random intercepts for fire and monitor; no two-dimensional interaction terms.

## How to cite

Rashed, A., Powell, S., & Intemann, K. (2026). *Montana prescribed fire and wildfire PM2.5 analysis code, 2014–2024* (v1.1.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25030029

## License

MIT (see LICENSE)
