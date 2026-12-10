"""Assert validation/REPRODUCTION_CHECK.csv is complete and all PASS."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "validation" / "REPRODUCTION_CHECK.csv"
# Update this when run_analysis.py adds or removes _check() rows.
EXPECTED_N_CHECKS = 111
REQUIRED_ITEMS = {
    "Adjusted during",
    "Adjusted during n",
    "Event-join extras",
    "Event-join complete-case extras",
    "CHL #12 2021-04-17 is a separate event",
    "CHL #12 2021-10-19 is a separate event",
    "Event-ID during",
    "Event-ID during n",
    "Event-ID during events",
    "Event-ID peak",
    "Event-ID after",
    "Event-date regression independently refitted",
    "Independent event-date during",
    "Independent event-date during n",
    "Event-date RX Stage B wind match",
    "Event-date WF name-year wind match",
    "Recovery missing censored RX",
    "Figure S1 n distance caps",
}
REQUIRED_COLUMNS = {"Item", "Got", "Expected", "Status"}


def test_reproduction_check_exists_and_passes() -> None:
    assert CHECK.exists(), f"Missing {CHECK}; run python code/run_analysis.py first."
    df = pd.read_csv(CHECK)
    assert len(df) > 0, f"Empty report: {CHECK}"
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    assert not missing_cols, f"Incomplete report columns: {sorted(missing_cols)}"
    assert df["Item"].notna().all() and (df["Item"].astype(str).str.strip() != "").all(), (
        "Incomplete report: blank Item"
    )
    assert df["Status"].notna().all(), "Incomplete report: blank Status"
    n = len(df)
    assert n == EXPECTED_N_CHECKS, (
        f"Expected {EXPECTED_N_CHECKS} checks, got {n}. "
        "Update EXPECTED_N_CHECKS if checks were added or removed."
    )
    failed = df[df["Status"] != "PASS"]
    assert failed.empty, failed.to_string(index=False)
    missing = REQUIRED_ITEMS - set(df["Item"])
    assert not missing, f"Missing required checks: {sorted(missing)}"


if __name__ == "__main__":
    test_reproduction_check_exists_and_passes()
    print("PASS: validation/REPRODUCTION_CHECK.csv is all PASS")
