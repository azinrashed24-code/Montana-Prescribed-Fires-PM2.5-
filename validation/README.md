Check reports from `python code/run_analysis.py` land here:

- REPRODUCTION_CHECK.txt
- REPRODUCTION_CHECK.csv
- WORKFLOW.txt
- software_versions.txt
- downwind_missingness.txt
- merge_key_uniqueness.txt
- stage_b_fire_date_reconstruction.txt
- figure1_hex_overlap.txt
- event_date_independent_refit.txt
- event_date_covariate_provenance.txt
- recovery_censoring.txt
- s3_expanded_sample_covariates.txt

The check is 111 items. It includes Table 1, adjusted 4.55 / 7.68 / 11.01, recovery,
hourly %, GAMM n (379,433 / 761 / 21), and S3 primary n (4,186 / 1,547).
The GAMM n-check is sample counts only; coefficients, fitted smooths, and
AIC were not refit by this report and remain outside the primary-target
checks. A PASS means regenerated numbers match the primary targets.

`merge_key_uniqueness.txt` compares the name-year join (primary;
+48 / +30 extras; unique-name-year 4.47) with the event-date
path (join extras = 0; both CHL #12 2021 dates are separate
events; during 4.45, n = 4,165 / 1,549 / 1,548). Event-date
coefficients are in `results/Table_S_event_id_sensitivity.csv`.
The name-year 4.55 path stays in that table.
`python code/fit_event_date.py` is the independent event-date
refit (command, software, estimates, extras=0, CHL rows in
`event_date_independent_refit.txt`; coefficients in
`results/Table_event_date_coefficients.csv`).
Covariate provenance can be run standalone:
`python code/report_event_date_covariate_provenance.py`
(writes `event_date_covariate_provenance.txt`; no OLS).
`python code/fit_event_id_sensitivity.py` rebuilds the name-year
vs event-date comparison from `data/modeling_station_with_date.csv`
(shipped; reconstruct is optional).
That comparison presents both estimates; it does not replace 4.55.
Stage B date match rates: `stage_b_fire_date_reconstruction.txt`.
RX vs Stage B meteorology and WF wind source:
`event_date_covariate_provenance.txt`. Recovery `fillna(1)` vs
excluding missing status: `recovery_censoring.txt`.

Figure 1 hexagon overlap (2.393% → 0.0000%, tolerance <0.05%) supports the
hexagon geometry; it does not by itself verify fire locations,
state boundaries, or final map appearance.

Tables and figures stay in `results/`.
