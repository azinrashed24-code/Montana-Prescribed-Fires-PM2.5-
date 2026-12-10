"""Clustered unadjusted tests for Figure 2 and Figure 4.

Same recipe as the Figure 2 tests already used: OLS of
outcome ~ fire type, cluster-robust SE by fire_id = cohort|name|year.
Prescribed fire is the reference, so the coefficient is wildfire minus
prescribed fire.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from paths import DATA, RESULTS, VALIDATION, ensure_results  # noqa: E402


def fire_id(df: pd.DataFrame) -> pd.Series:
    return (
        df["fire_cohort"].astype(str)
        + "|"
        + df["Fire_Name"].astype(str)
        + "|"
        + df["Fire_Year"].astype(str)
    )


def fit_one(d: pd.DataFrame, y: str) -> dict:
    sub = d.loc[d[y].notna(), ["fire_cohort", "fire_id", y]].copy()
    m = smf.ols(f"{y} ~ C(fire_cohort, Treatment('WFIGS_RX'))", data=sub).fit(
        cov_type="cluster", cov_kwds={"groups": sub["fire_id"]}
    )
    key = [k for k in m.params.index if "MTBS" in k][0]
    lo, hi = m.conf_int().loc[key]
    p = float(m.pvalues[key])
    rx = sub.loc[sub["fire_cohort"] == "WFIGS_RX", y]
    wf = sub.loc[sub["fire_cohort"] == "MTBS_wildfire", y]
    return {
        "outcome": y,
        "n_rx": int(len(rx)),
        "n_wf": int(len(wf)),
        "n_fires_rx": int(sub.loc[sub["fire_cohort"] == "WFIGS_RX", "fire_id"].nunique()),
        "n_fires_wf": int(sub.loc[sub["fire_cohort"] == "MTBS_wildfire", "fire_id"].nunique()),
        "mean_rx": float(rx.mean()),
        "mean_wf": float(wf.mean()),
        "est": float(m.params[key]),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p": p,
        "p_txt": "p < 0.001" if p < 0.001 else f"p = {p:.3f}",
    }


def fmt(rec: dict, digits: int = 2) -> str:
    return (
        f"{rec['est']:+.{digits}f} "
        f"(95% CI {rec['ci_lo']:.{digits}f} to {rec['ci_hi']:.{digits}f}; {rec['p_txt']})"
        f"  n={rec['n_rx']}/{rec['n_wf']} pairs, fires {rec['n_fires_rx']}/{rec['n_fires_wf']}"
        f"  means {rec['mean_rx']:.{digits}f} vs {rec['mean_wf']:.{digits}f}"
    )


def main() -> None:
    ensure_results()
    rows = []

    b = pd.read_csv(DATA / "stage_b_daily.csv", low_memory=False)
    b["fire_id"] = fire_id(b)
    for label, col in [
        ("Initial response (days 0-2 minus before)", "delta_During_minus_Before"),
        ("Peak daily response", "delta_MaxDailyDuring_minus_Before"),
        ("Later response (days +3 to +10 minus before)", "delta_After_minus_Before"),
    ]:
        rec = fit_one(b, col)
        rec["label"] = label
        rec["family"] = "Figure 2 unadjusted PM2.5"
        rows.append(rec)
        print("FIG2", label, fmt(rec, 2))

    e = pd.read_csv(DATA / "stage_e_recovery.csv", low_memory=False)
    e["fire_id"] = fire_id(e)
    hrs35 = pd.to_numeric(e.get("pct_hours_during_above_35.4"), errors="coerce")
    if hrs35.isna().all():
        hrs35 = pd.to_numeric(e.get("pct_hours_during_above_35"), errors="coerce")
    e["pct12"] = pd.to_numeric(e["pct_hours_during_above_12"], errors="coerce")
    e["pct35"] = hrs35
    e["not_recovered"] = (
        pd.to_numeric(e["censored_no_return_to_before"], errors="coerce").fillna(1) == 1
    ).astype(float)
    rec_flag = pd.to_numeric(e["censored_no_return_to_before"], errors="coerce").fillna(1) == 0
    e["recovery_days"] = pd.to_numeric(e["days_to_before_baseline_in_after"], errors="coerce")
    recovered = e.loc[rec_flag].copy()

    rec = fit_one(recovered, "recovery_days")
    rec["label"] = "Recovery days among recovered (day +3 = day 1)"
    rec["family"] = "Figure 4 recovery"
    rows.append(rec)
    print("REC days", fmt(rec, 2), "median RX/WF", recovered.groupby("fire_cohort")["recovery_days"].median().to_dict())

    rec = fit_one(e, "not_recovered")
    rec["label"] = "Not recovered by day +10 (proportion)"
    rec["family"] = "Figure 4 recovery"
    rows.append(rec)
    print("REC binary", fmt(rec, 3), "pct", rec["mean_rx"] * 100, rec["mean_wf"] * 100)

    rec = fit_one(e, "pct12")
    rec["label"] = "% of During hours > 12 ug m-3"
    rec["family"] = "Figure 4 hourly"
    rows.append(rec)
    print("H12", fmt(rec, 1))

    rec = fit_one(e, "pct35")
    rec["label"] = "% of During hours > 35.4 ug m-3"
    rec["family"] = "Figure 4 hourly"
    rows.append(rec)
    print("H35", fmt(rec, 1))

    out = pd.DataFrame(rows)
    dest = RESULTS / "Table_unadjusted_recovery_hourly_inference.csv"
    out.to_csv(dest, index=False)
    print("Wrote", dest)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
