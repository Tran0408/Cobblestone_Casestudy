"""Ingest DE-LU power market data from CSV or ENTSO-E API."""
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
# Normalize lowercase key variant
if "ENTSOE_API_KEY" not in os.environ and "entsoe_api_key" in os.environ:
    os.environ["ENTSOE_API_KEY"] = os.environ["entsoe_api_key"]
CSV_PATH = ROOT / "Data" / "time_series_60min_singleindex.csv"
OUT_PATH = ROOT / "data" / "processed" / "merged.parquet"

COLS = {
    "DE_LU_price_day_ahead": "price",
    "DE_LU_load_actual_entsoe_transparency": "load",
    "DE_LU_wind_generation_actual": "wind",
    "DE_LU_solar_generation_actual": "solar",
}


def load_from_csv() -> pd.DataFrame:
    print(f"[ingest] reading CSV: {CSV_PATH}")
    df = pd.read_csv(
        CSV_PATH,
        usecols=["utc_timestamp"] + list(COLS.keys()),
        parse_dates=["utc_timestamp"],
    )
    df = df.rename(columns=COLS)
    df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)
    df = df.set_index("utc_timestamp").sort_index()
    # Drop pre-Oct-2018 rows (all NaN for these series)
    df = df.loc[df.index >= pd.Timestamp("2018-10-01", tz="UTC")]
    # Convert to Europe/Berlin
    df.index = df.index.tz_convert("Europe/Berlin")
    df.index.name = "timestamp_berlin"
    return df


def _chunked(client, fn_name, cc, start_ts, end_ts, months=3):
    """Pull in N-month chunks to avoid ENTSO-E payload limits."""
    parts = []
    cur = start_ts
    while cur < end_ts:
        nxt = min(cur + pd.DateOffset(months=months), end_ts)
        print(f"  [{fn_name}] {cur.date()} -> {nxt.date()}")
        fn = getattr(client, fn_name)
        parts.append(fn(cc, start=cur, end=nxt))
        cur = nxt
    return pd.concat(parts).sort_index()


def load_from_entsoe(start: str, end: str) -> pd.DataFrame:
    from entsoe import EntsoePandasClient  # type: ignore

    key = os.environ.get("ENTSOE_API_KEY") or os.environ.get("entsoe_api_key")
    if not key:
        raise RuntimeError("ENTSOE_API_KEY not set")
    client = EntsoePandasClient(api_key=key)
    start_ts = pd.Timestamp(start, tz="Europe/Berlin")
    end_ts = pd.Timestamp(end, tz="Europe/Berlin")
    cc = "DE_LU"
    print(f"[ingest] pulling ENTSO-E {cc} {start} -> {end}")

    price = _chunked(client, "query_day_ahead_prices", cc, start_ts, end_ts, months=6)
    price = price[~price.index.duplicated(keep="first")].rename("price")

    load_raw = _chunked(client, "query_load", cc, start_ts, end_ts, months=3)
    load_raw = load_raw[~load_raw.index.duplicated(keep="first")]
    load = load_raw.iloc[:, 0].resample("1h").mean().rename("load")

    gen_raw = _chunked(client, "query_generation", cc, start_ts, end_ts, months=2)
    gen_raw = gen_raw[~gen_raw.index.duplicated(keep="first")]

    def pick(label_kw: str) -> pd.Series:
        cols = [c for c in gen_raw.columns if label_kw in str(c[0]) and c[1] == "Actual Aggregated"]
        return gen_raw[cols].sum(axis=1) if cols else pd.Series(dtype=float)

    wind = (pick("Wind Onshore") + pick("Wind Offshore")).resample("1h").mean().rename("wind")
    solar = pick("Solar").resample("1h").mean().rename("solar")

    df = pd.concat([price, load, wind, solar], axis=1)
    df = df.sort_index()
    df.index.name = "timestamp_berlin"
    return df


def check_dst(df: pd.DataFrame) -> None:
    counts = df.groupby(df.index.date).size()
    has_23 = (counts == 23).any()
    has_25 = (counts == 25).any()
    print(f"[ingest] DST 23h day present: {has_23}, 25h day present: {has_25}")


def fill_small_gaps(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    """Forward fill gaps shorter than max_gap hours, log larger ones."""
    for col in df.columns:
        s = df[col]
        is_na = s.isna()
        if not is_na.any():
            continue
        # Find runs of NaN
        group = (is_na != is_na.shift()).cumsum()
        runs = is_na.groupby(group).sum()
        big = runs[(runs > max_gap)]
        if len(big) > 0:
            print(f"[ingest] WARN: {col} has {len(big)} gaps > {max_gap}h, max={int(big.max())}h")
        df[col] = s.ffill(limit=max_gap)
    return df


def main() -> None:
    if os.environ.get("ENTSOE_API_KEY"):
        try:
            df = load_from_entsoe("2023-01-01", "2024-12-31")
            source = "entsoe_api"
        except Exception as e:
            print(f"[ingest] ENTSO-E pull failed ({e}); falling back to CSV")
            df = load_from_csv()
            source = "csv_fallback"
    else:
        df = load_from_csv()
        source = "csv"

    print(f"[ingest] source={source} rows={len(df)} range={df.index.min()} -> {df.index.max()}")
    print("[ingest] null counts before fill:")
    print(df.isna().sum().to_string())

    check_dst(df)
    df = fill_small_gaps(df, max_gap=3)

    print("[ingest] null counts after fill:")
    print(df.isna().sum().to_string())

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH)
    print(f"[ingest] wrote {OUT_PATH} ({len(df)} rows)")


if __name__ == "__main__":
    main()
