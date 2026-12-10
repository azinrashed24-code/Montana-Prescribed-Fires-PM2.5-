"""Sensitivity: 18-hour daily completeness and 75% window completeness.

Section 2.2 keeps a DEQ daily mean if at least one valid hour exists, and a
window mean if at least one valid day exists. This script refits the adjusted
wildfire-minus-prescribed model (same covariates, cluster-robust by fire)
after:
  1. keeping a day only when it has at least 18 valid hours (75% of 24);
  2. keeping a window only when at least 75% of its days qualify
     (Before >= 8 of 10, Initial >= 3 of 3, Later >= 6 of 8).

DEQ hours are distinct America/Denver clock hours. If the DEQ day has fewer
than 18 hours, the EPA daily value is used only when its observation count
is also at least 18. The published one-hour rule is refit from the same days
so the comparison is on one pipeline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent
ROOT = TABLE.parent
sys.path.insert(0, str(TABLE))

from make_adjusted_comparison_table import (  # noqa: E402
    FORMULA,
    REQ,
    complete_case,
    load_data,
    wildfire_term,
)

OUTS = [
    HERE,
    Path(r"E:\Azin\New folder\Completeness_sensitivity"),
]
DEQ_CSV = ROOT.parent / "Montana_Air_Quality_Monitoring_Data_June_2026_Download.csv"
if not DEQ_CSV.exists():
    DEQ_CSV = Path(r"C:\Users\Yana\Desktop\Desk 2\Azin\9Dec_2025_data_Desktop") / (
        "Montana_Air_Quality_Monitoring_Data_June_2026_Download.csv"
    )
EPA_DIR = ROOT.parent / "EPA_AQS_PM25_Daily_MT"
if not EPA_DIR.exists():
    EPA_DIR = Path(r"C:\Users\Yana\Desktop\Desk 2\Azin\9Dec_2025_data_Desktop") / "EPA_AQS_PM25_Daily_MT"

KEY = ["fire_cohort", "Fire_Name", "Fire_Year", "aqs_code"]
OUTCOMES = [
    ("Initial response", "delta_During_minus_Before", "during"),
    ("Peak daily response", "delta_MaxDailyDuring_minus_Before", "during"),
    ("Later response", "delta_After_minus_Before", "after"),
]
# 75% of each window, rounded up to a whole day.
WIN_75 = {"before": 8, "during": 3, "after": 6}
WIN_LEN = {"before": 10, "during": 3, "after": 8}


def dedup(d: pd.DataFrame) -> pd.DataFrame:
    return d.sort_values(["Fire_Date"] + KEY).drop_duplicates(KEY, keep="first").copy()


def fit_contrast(d: pd.DataFrame, col: str) -> dict:
    use = complete_case(dedup(d), col)
    m = smf.ols(FORMULA.format(outcome=col), data=use).fit(
        cov_type="cluster", cov_kwds={"groups": use["fire_id"]}
    )
    term = wildfire_term(m)
    lo, hi = m.conf_int().loc[term]
    return {
        "estimate": float(m.params[term]),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": float(m.pvalues[term]),
        "n_pairs": int(len(use)),
        "n_fires": int(use["fire_id"].nunique()),
        "n_rx": int(use["fire_cohort"].astype(str).eq("WFIGS_RX").sum()),
        "n_wf": int(use["fire_cohort"].astype(str).eq("MTBS_wildfire").sum()),
    }


def load_deq_daily(aqs_keep: set[str]) -> pd.DataFrame:
    parts = []
    usecols = ["aqs_code", "datetime", "parameter", "aqs_value"]
    for ch in pd.read_csv(DEQ_CSV, usecols=usecols, chunksize=400_000, low_memory=False):
        pm = ch[ch["parameter"].astype(str).str.upper().eq("PM25")].copy()
        pm["aqs_code"] = pm["aqs_code"].astype(str).str.strip()
        pm = pm[pm["aqs_code"].isin(aqs_keep)]
        if pm.empty:
            continue
        pm["pm25"] = pd.to_numeric(pm["aqs_value"], errors="coerce")
        pm["dt"] = pd.to_datetime(pm["datetime"], utc=True, errors="coerce")
        pm = pm.dropna(subset=["pm25", "dt"])
        if pm.empty:
            continue
        local = pm["dt"].dt.tz_convert("America/Denver")
        pm["date_local"] = local.dt.date
        pm["hour_local"] = local.dt.hour
        parts.append(pm[["aqs_code", "date_local", "hour_local", "pm25"]])
    if not parts:
        return pd.DataFrame(columns=["aqs_code", "date_local", "pm25", "n_hours"])
    raw = pd.concat(parts, ignore_index=True)
    hourly = raw.groupby(["aqs_code", "date_local", "hour_local"], as_index=False)["pm25"].mean()
    daily = hourly.groupby(["aqs_code", "date_local"], as_index=False).agg(
        pm25=("pm25", "mean"), n_hours=("pm25", "size")
    )
    daily["source"] = "DEQ"
    return daily


def load_epa_daily(aqs_keep: set[str]) -> pd.DataFrame:
    parts = []
    for p in sorted(EPA_DIR.glob("daily_pm25_mt_*.csv")):
        df = pd.read_csv(p)
        df["aqs_code"] = (
            df["state_code"].astype(int).map(lambda v: f"{v:02d}")
            + "-"
            + df["county_code"].astype(int).map(lambda v: f"{v:03d}")
            + "-"
            + df["site_num"].astype(int).map(lambda v: f"{v:04d}")
        )
        df = df[df["aqs_code"].isin(aqs_keep)]
        if df.empty:
            continue
        df["date_local"] = pd.to_datetime(df["date_local"], errors="coerce").dt.date
        df["pm25"] = pd.to_numeric(df["arithmetic_mean"], errors="coerce")
        df["n_hours"] = pd.to_numeric(df["observation_count"], errors="coerce")
        df = df.dropna(subset=["date_local", "pm25", "n_hours"])
        parts.append(df[["aqs_code", "date_local", "pm25", "n_hours"]])
    if not parts:
        return pd.DataFrame(columns=["aqs_code", "date_local", "pm25", "n_hours", "source"])
    raw = pd.concat(parts, ignore_index=True)
    # One published daily value per monitor-day. Keep the row with more hours.
    raw = raw.sort_values("n_hours").drop_duplicates(["aqs_code", "date_local"], keep="last")
    raw["source"] = "EPA"
    return raw


def combine_daily(deq: pd.DataFrame, epa: pd.DataFrame, min_hours: int) -> pd.DataFrame:
    deq_ok = deq[deq["n_hours"] >= min_hours][["aqs_code", "date_local", "pm25", "n_hours", "source"]]
    epa_ok = epa[epa["n_hours"] >= min_hours][["aqs_code", "date_local", "pm25", "n_hours", "source"]]
    keys = deq_ok[["aqs_code", "date_local"]].drop_duplicates()
    epa_fill = epa_ok.merge(keys, on=["aqs_code", "date_local"], how="left", indicator=True)
    epa_fill = epa_fill[epa_fill["_merge"].eq("left_only")].drop(columns="_merge")
    return pd.concat([deq_ok, epa_fill], ignore_index=True)


def recompute(pairs: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    base = pairs.reset_index(drop=True).copy()
    base["pair_ix"] = np.arange(len(base))
    base["Fire_Date"] = pd.to_datetime(base["Fire_Date"])
    rel = pd.DataFrame({"rel": np.arange(-10, 11)})
    long = base[["pair_ix", "aqs_code", "Fire_Date"]].merge(rel, how="cross")
    long["date_local"] = (long["Fire_Date"] + pd.to_timedelta(long["rel"], unit="D")).dt.date
    hit = long.merge(daily, on=["aqs_code", "date_local"], how="inner")
    hit["win"] = np.where(hit["rel"] <= -1, "before", np.where(hit["rel"] <= 2, "during", "after"))
    g = hit.groupby(["pair_ix", "win"], as_index=False).agg(
        mean_pm=("pm25", "mean"), n_days=("pm25", "size"), mean_hours=("n_hours", "mean")
    )
    wide = g.pivot(index="pair_ix", columns="win", values="mean_pm")
    nd = g.pivot(index="pair_ix", columns="win", values="n_days")
    wide = wide.rename(columns={c: f"mean_{c}" for c in wide.columns})
    nd = nd.rename(columns={c: f"n_{c}" for c in nd.columns})
    peak = hit[hit["win"].eq("during")].groupby("pair_ix")["pm25"].max()
    out = base.join(wide, on="pair_ix").join(nd, on="pair_ix")
    out["peak_during"] = out["pair_ix"].map(peak)
    for col in ("mean_before", "mean_during", "mean_after", "n_before", "n_during", "n_after"):
        if col not in out.columns:
            out[col] = np.nan
    out["delta_During_minus_Before"] = out["mean_during"] - out["mean_before"]
    out["delta_After_minus_Before"] = out["mean_after"] - out["mean_before"]
    out["delta_MaxDailyDuring_minus_Before"] = out["peak_during"] - out["mean_before"]
    # Day-level diagnostics for days that actually entered a window.
    return out, hit


def apply_windows(d: pd.DataFrame, rule: str) -> pd.DataFrame:
    x = d.copy()
    if rule == "min1":
        return x
    need = WIN_75
    # Blank an outcome when its windows are too thin. complete_case then drops it.
    thin_before = x["n_before"].fillna(0) < need["before"]
    thin_during = x["n_during"].fillna(0) < need["during"]
    thin_after = x["n_after"].fillna(0) < need["after"]
    x.loc[thin_before | thin_during, "delta_During_minus_Before"] = np.nan
    x.loc[thin_before | thin_during, "delta_MaxDailyDuring_minus_Before"] = np.nan
    x.loc[thin_before | thin_after, "delta_After_minus_Before"] = np.nan
    return x


def apply_published_windows(d: pd.DataFrame) -> pd.DataFrame:
    x = d.copy()
    b = pd.to_numeric(x["N_days_Before"], errors="coerce").fillna(0)
    du = pd.to_numeric(x["N_days_During"], errors="coerce").fillna(0)
    a = pd.to_numeric(x["N_days_After"], errors="coerce").fillna(0)
    x.loc[(b < 8) | (du < 3), "delta_During_minus_Before"] = np.nan
    x.loc[(b < 8) | (du < 3), "delta_MaxDailyDuring_minus_Before"] = np.nan
    x.loc[(b < 8) | (a < 6), "delta_After_minus_Before"] = np.nan
    return x


def day_diagnostics(hit: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Hours on days that enter the published complete-case windows."""
    keep_ix = set()
    for _, col, _ in OUTCOMES:
        use = complete_case(dedup(pairs), col)
        keep_ix.update(use["pair_ix"].tolist())
    sub = hit[hit["pair_ix"].isin(keep_ix)].copy()
    rows = []
    for src, g in sub.groupby("source"):
        rows.append(
            {
                "source": src,
                "n_monitor_days": int(len(g)),
                "pct_of_days": 100 * len(g) / len(sub) if len(sub) else np.nan,
                "pct_hours_eq_1": 100 * (g["n_hours"] == 1).mean(),
                "pct_hours_lt_18": 100 * (g["n_hours"] < 18).mean(),
                "pct_hours_ge_18": 100 * (g["n_hours"] >= 18).mean(),
                "median_hours": float(g["n_hours"].median()),
            }
        )
    rows.append(
        {
            "source": "All days in analysis windows",
            "n_monitor_days": int(len(sub)),
            "pct_of_days": 100.0,
            "pct_hours_eq_1": 100 * (sub["n_hours"] == 1).mean(),
            "pct_hours_lt_18": 100 * (sub["n_hours"] < 18).mean(),
            "pct_hours_ge_18": 100 * (sub["n_hours"] >= 18).mean(),
            "median_hours": float(sub["n_hours"].median()),
        }
    )
    return pd.DataFrame(rows)


def window_diagnostics(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("Initial and peak", "delta_During_minus_Before", "N_days_Before", "N_days_During", 8, 3),
        ("Later", "delta_After_minus_Before", "N_days_Before", "N_days_After", 8, 6),
    ]
    for label, col, c1, c2, k1, k2 in specs:
        use = complete_case(dedup(pairs), col)
        a = pd.to_numeric(use[c1], errors="coerce")
        b = pd.to_numeric(use[c2], errors="coerce")
        rows.append(
            {
                "outcome": label,
                "n_pairs": int(len(use)),
                "pct_first_window_1_day": 100 * (a <= 1).mean(),
                "pct_second_window_1_day": 100 * (b <= 1).mean(),
                "pct_fail_75pct": 100 * ((a < k1) | (b < k2)).mean(),
                "n_kept_75pct": int(((a >= k1) & (b >= k2)).sum()),
            }
        )
    return pd.DataFrame(rows)


def draw(results: pd.DataFrame, path: Path) -> None:
    order = ["Initial response", "Peak daily response", "Later response"]
    specs = [
        ("Published, current rule", "#1B2559"),
        ("Days with ≥18 hours", "#0F766E"),
        ("≥18 hours and 75% of window days", "#6D28D9"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=200)
    ax.axvline(0, color="#94A3B8", lw=1)
    for i, outcome in enumerate(order):
        for j, (spec, color) in enumerate(specs):
            r = results[(results["outcome"] == outcome) & (results["spec"] == spec)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = i + (j - 1) * 0.22
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, lw=2.2, solid_capstyle="round")
            ax.scatter([r["estimate"]], [y], s=36, color=color, zorder=3)
    ax.set_yticks(range(3))
    ax.set_yticklabels(order, fontsize=11)
    ax.set_xlabel("Wildfire minus prescribed fire (µg m$^{-3}$)", fontsize=11)
    ax.set_title("Completeness sensitivity", fontsize=14, loc="left", color="#1B2559", pad=10)
    handles = [
        plt.Line2D([0], [0], color=c, marker="o", lw=2, label=lab) for lab, c in specs
    ]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    print("Loading published pairs...")
    published = dedup(load_data())
    published["aqs_code"] = published["aqs_code"].astype(str).str.strip()
    aqs_keep = set(published["aqs_code"].unique())
    print(f"  pairs {len(published):,}  monitors {len(aqs_keep)}")

    print("Reading DEQ hourly...")
    deq = load_deq_daily(aqs_keep)
    print(f"  DEQ monitor-days {len(deq):,}")
    print("Reading EPA daily...")
    epa = load_epa_daily(aqs_keep)
    print(f"  EPA monitor-days {len(epa):,}")

    current_days = combine_daily(deq, epa, min_hours=1)
    strict_days = combine_daily(deq, epa, min_hours=18)
    print("Recomputing windows...")
    rebuilt_current, hit_current = recompute(published, current_days)
    rebuilt_strict, _hit_strict = recompute(published, strict_days)

    # Agreement of the rebuilt current-rule outcome with the stored outcome.
    agree_rows = []
    for label, col, _ in OUTCOMES:
        a = pd.to_numeric(published[col], errors="coerce").to_numpy()
        b = pd.to_numeric(rebuilt_current[col], errors="coerce").to_numpy()
        m = np.isfinite(a) & np.isfinite(b)
        corr = float(pd.Series(a[m]).corr(pd.Series(b[m]))) if m.sum() > 5 else np.nan
        agree_rows.append(
            {
                "outcome": label,
                "n_both": int(m.sum()),
                "corr": corr,
                "median_abs_diff": float(np.nanmedian(np.abs(a[m] - b[m]))) if m.sum() else np.nan,
            }
        )
    agree = pd.DataFrame(agree_rows)

    published = published.copy()
    published["pair_ix"] = rebuilt_current["pair_ix"].to_numpy()
    day_diag = day_diagnostics(hit_current, published)
    win_diag = window_diagnostics(published)

    specs = []
    catalog = [
        ("Published, current rule", published, None),
        ("Published outcomes, 75% of window days", apply_published_windows(published), None),
        ("Rebuilt, current ≥1 hour rule", rebuilt_current, "min1"),
        ("Days with ≥18 hours", rebuilt_strict, "min1"),
        ("≥18 hours and 75% of window days", rebuilt_strict, "win75"),
    ]
    rows = []
    for spec, frame, win in catalog:
        use = frame if win != "win75" else apply_windows(frame, "win75")
        for label, col, _phase in OUTCOMES:
            fit = fit_contrast(use, col)
            rows.append({"spec": spec, "outcome": label, **fit})
            print(f"  {spec} | {label}: {fit['estimate']:+.2f} ({fit['ci_low']:.2f} to {fit['ci_high']:.2f}) n={fit['n_pairs']}")
    results = pd.DataFrame(rows)

    text = []
    text.append("Completeness sensitivity for the adjusted wildfire-minus-prescribed model.")
    text.append("Same covariates as the main model. Intervals are grouped by fire.")
    text.append("")
    text.append("What changed")
    text.append("Current day rule: a DEQ daily mean is kept if at least 1 hourly reading exists. EPA fills a day only when DEQ has none.")
    text.append("Strict day rule: a day is kept only with at least 18 valid hours (75% of 24). A short DEQ day is replaced by EPA when EPA also has at least 18 hours; otherwise that day is dropped.")
    text.append("Strict window rule: Before needs at least 8 of 10 days, the initial window needs all 3 days, and the later window needs at least 6 of 8 days.")
    text.append("")
    text.append("How often the current rule is thin")
    text.append(day_diag.to_string(index=False))
    text.append("")
    text.append(win_diag.to_string(index=False))
    text.append("")
    text.append("Check that rebuilding the current rule recovers the stored outcomes")
    text.append(agree.to_string(index=False))
    text.append("")
    text.append("Adjusted wildfire minus prescribed fire")
    show = results.copy()
    for c in ("estimate", "ci_low", "ci_high"):
        show[c] = show[c].map(lambda v: f"{v:.2f}")
    show["p_value"] = show["p_value"].map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}")
    text.append(show.to_string(index=False))
    text.append("")
    # Plain conclusion from the two reviewer specs vs published.
    pub = results[results["spec"].eq("Published, current rule")].set_index("outcome")
    s18 = results[results["spec"].eq("Days with ≥18 hours")].set_index("outcome")
    both = results[results["spec"].eq("≥18 hours and 75% of window days")].set_index("outcome")
    text.append("Reading")
    for outcome in pub.index:
        text.append(
            f"{outcome}: published {pub.loc[outcome, 'estimate']:+.2f} "
            f"({pub.loc[outcome, 'ci_low']:.2f} to {pub.loc[outcome, 'ci_high']:.2f}); "
            f"18-hour days {s18.loc[outcome, 'estimate']:+.2f} "
            f"({s18.loc[outcome, 'ci_low']:.2f} to {s18.loc[outcome, 'ci_high']:.2f}); "
            f"18-hour days and 75% windows {both.loc[outcome, 'estimate']:+.2f} "
            f"({both.loc[outcome, 'ci_low']:.2f} to {both.loc[outcome, 'ci_high']:.2f})."
        )
    report = "\n".join(text) + "\n"

    for folder in OUTS:
        folder.mkdir(parents=True, exist_ok=True)
        results.to_csv(folder / "completeness_sensitivity_coefficients.csv", index=False)
        day_diag.to_csv(folder / "day_hour_counts_in_analysis_windows.csv", index=False)
        win_diag.to_csv(folder / "window_day_counts_published_sample.csv", index=False)
        agree.to_csv(folder / "rebuild_vs_stored_agreement.csv", index=False)
        (folder / "RESULTS.txt").write_text(report, encoding="utf-8")
        draw(results, folder / "completeness_sensitivity.png")
    print(report)


if __name__ == "__main__":
    main()
