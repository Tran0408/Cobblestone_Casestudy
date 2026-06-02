"""Translate hourly forecasts into prompt-curve view + trading signals."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUB_PATH = ROOT / "outputs" / "submission.csv"
MERGED_PATH = ROOT / "data" / "processed" / "merged.parquet"
OUT_PATH = ROOT / "outputs" / "curve_signals.csv"


def is_peak(idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(
        ((idx.hour >= 8) & (idx.hour <= 20) & (idx.dayofweek < 5)),
        index=idx,
    )


def main() -> None:
    sub = pd.read_csv(SUB_PATH)
    sub["ts"] = pd.to_datetime(sub["id"], utc=True).dt.tz_convert("Europe/Berlin")
    sub = sub.set_index("ts").sort_index()

    hist = pd.read_parquet(MERGED_PATH)["price"].sort_index()

    # Rolling 30d historical mean — use ONLY data before each test day to avoid leakage
    rolling_hist = hist.rolling("30D").mean()

    # Weekly aggregation
    sub["is_peak"] = is_peak(sub.index).to_numpy()
    weekly = sub["y_pred"].resample("W-MON", label="left", closed="left").mean().rename("forecast_base")
    weekly_peak = (
        sub.loc[sub["is_peak"], "y_pred"]
        .resample("W-MON", label="left", closed="left")
        .mean()
        .rename("forecast_peak")
    )
    monthly_base = sub["y_pred"].resample("MS").mean().rename("forecast_base_monthly")

    rows = []
    print("\n=== TRADING NARRATIVE ===")
    for week_start, base in weekly.items():
        if pd.isna(base):
            continue
        # rolling hist mean as of the day BEFORE the week starts
        cutoff = week_start - pd.Timedelta(hours=1)
        hist_mean_series = rolling_hist.loc[:cutoff]
        hist_mean = float(hist_mean_series.iloc[-1]) if len(hist_mean_series) else float("nan")
        dev_pct = (base - hist_mean) / hist_mean * 100 if hist_mean else 0.0
        if base > hist_mean * 1.05:
            signal = "SELL"
        elif base < hist_mean * 0.95:
            signal = "BUY"
        else:
            signal = "NEUTRAL"
        peak = float(weekly_peak.get(week_start, float("nan")))
        rows.append({
            "week_start": week_start.date(),
            "signal": signal,
            "forecast_base": round(float(base), 2),
            "forecast_peak": round(peak, 2) if pd.notna(peak) else None,
            "hist_mean_30d": round(hist_mean, 2),
            "deviation_pct": round(float(dev_pct), 2),
        })

        print(f"\nWeek {week_start.date()}  signal={signal}")
        print(f"  forecast base: {base:.2f}  peak: {peak:.2f}  rolling-30d hist mean: {hist_mean:.2f}")
        print(f"  deviation: {dev_pct:+.2f}%")
        print("  Invalidation conditions:")
        print("    1. Unexpected nuclear outage announcement (tightens supply, lifts prices)")
        print("    2. Cold snap significantly above demand forecast (lifts residual load)")
        print("    3. Gas price spike passing through to power prices (raises marginal cost)")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_PATH, index=False)
    print(f"\n[curve] wrote {OUT_PATH} rows={len(out)}")

    print("\n=== MONTHLY BASE FORECAST ===")
    for ts, v in monthly_base.items():
        print(f"  {ts.strftime('%Y-%m')}: {v:.2f} EUR/MWh")


if __name__ == "__main__":
    main()
