# Analysis files in this folder

These are derived fire–monitor tables used to regenerate the primary
analysis results. They are not the raw WFIGS, MTBS, DEQ, EPA, NOAA, or LANDFIRE
downloads. Public sources are listed in the repository README.

| File | Used for |
|---|---|
| `inventory_rx.csv` | Table 1 prescribed-fire source inventory (n = 1,942) and burned-area median |
| `inventory_wf.csv` | Table 1 wildfire source inventory (n = 308) and burned-area median |
| `stage_a_inventory_summary.csv` | Inventory layer counts |
| `stage_b_daily.csv` | Table 1 linked cohort (8,122 / 361); unadjusted during / peak / after means |
| `modeling_station.csv` | Name-year table for the 4.55 path (8,615 rows). `load_modeling()` ignores Fire_Date. Reconstruct does not overwrite this file. |
| `modeling_station_with_date.csv` | Shipped event-date table: one row per Stage B event+monitor. Reconstruct optionally regenerates it; not required before `run_analysis.py`. |
| `modeling_station_ambiguous_dates.csv` | Name-year-monitor keys with two Stage B dates |
| `max_daily.csv` | Peak daily minus Before outcome, merged onto the modeling table |
| `burned_area_fuel.csv` | Overlay LANDFIRE FBFM13 fuel group (overwrites centroid fuel) |
| `stage_e_recovery.csv` | Recovery time, censoring, and hourly % above 12 and 35.4 µg m⁻³ |
| `rx_distance_wind.csv` | Figure S1: prescribed-fire distance and wind-alignment angles |
| `bearing_panel.csv.gz` | Figure S3: ≤300 km fire–monitor pairs at all bearings (slim, gzipped) |
| `map/fire_points.csv` | Figure 1: 1,942 RX + 308 WF coordinates |
| `map/monitors.csv` | Figure 1: PM2.5 monitor coordinates |
| `map/montana.geojson` | Figure 1: simplified Montana outline (Natural Earth 110m extract) |
| `gamm/csv/step05_gamm_model_data.csv.gz` | Hourly GAMM M4 input (gzipped; do not commit the uncompressed CSV) |

## Why recovery n is smaller than Table 1

Table 1 daily cohort: 8,122 prescribed and 361 wildfire fire–monitor linkages
(daily window means). Recovery and hourly exceedance use `stage_e_recovery.csv`:
4,885 prescribed and 351 wildfire linkages. Stage E keeps linkages with usable
hourly PM2.5 for the After-window recovery clock and During-hour exceedance
percentages. Linkages with daily means but no hourly series are in Table 1 and
not in Stage E. Both counts are primary analysis samples; they are different
samples, not a coding error.

## Event-key duplicates in the modeling join

`modeling_station.csv` is the name-year table (8,615 rows, 8,461 keys).
The 4.55 loader joins on name+year+monitor only and ignores Fire_Date.
`modeling_station_with_date.csv` is the shipped event-date table.
Uniqueness is fire_cohort + Fire_Name + Fire_Year + Fire_Date + aqs_code.
event_id if used in Python is derived as those fields joined, not a
column in the CSV. A clean checkout can run
`python code/run_analysis.py` without reconstructing it. Optional
regeneration: `python code/reconstruct_fire_date_from_stage_b.py`
(does not overwrite `modeling_station.csv`).
`max_daily.csv` has six CHL #12 2021 monitor keys with two peak-daily
values and carries `Fire_Date`. `stage_b_daily.csv` is the date source
and event-level RX wind; it has no wildfire wind. Fuel in
`burned_area_fuel.csv` is unique on Fire_Name + Fire_Year (no date).
See `validation/stage_b_fire_date_reconstruction.txt`,
`validation/merge_key_uniqueness.txt`,
`validation/event_date_covariate_provenance.txt`, and
`results/Table_S_event_id_sensitivity.csv`.

## Downwind missingness

`modeling_station.csv` has 3,467 rows with missing `downwind_during`. The primary
loader codes those as 0 (not downwind), matching the complete-case recipe that
produces 4.55 / 7.68 / 11.01.
None of those 3,467 rows survive the other complete-case filters, so they are
not in the 4,186-linkage sample. No observations in the primary adjusted
complete-case sample had missing downwind information. Excluding observations
with missing alignment therefore did not change the primary adjusted sample
or coefficients. See `validation/downwind_missingness.txt`.

## Hourly GAMM

The hourly GAMM input is `gamm/csv/step05_gamm_model_data.csv.gz` (~6 MB).
The uncompressed table is ~62 MB and is gitignored. Primary M4
sample: 379,433 hours, 761 fires, 21 monitors. Check with
`python code/gamm/check_gamm_n.py` (sample counts only; coefficients,
fitted smooths, and AIC were not refit by that report). AIC is in
`derived/gamm_aic_model_comparison.csv`. M4 is univariate smooths
plus random intercepts; no 2-D `ti()` in the main model. Figure S4 is this GAMM.
To refit: `Rscript code/gamm/step05_fit_gamm_main.R`.
