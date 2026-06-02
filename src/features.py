"""Engineer features for price forecasting. No-leakage by construction."""
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "processed" / "merged.parquet"
OUT_PATH = ROOT / "data" / "processed" / "features.parquet"


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index
    df["hour_of_day"] = idx.hour
    df["day_of_week"] = idx.dayofweek
    df["month"] = idx.month
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    years = range(idx.year.min(), idx.year.max() + 1)
    de_hols = holidays.country_holidays("DE", years=list(years))
    df["is_german_public_holiday"] = pd.Series(
        [d.date() in de_hols for d in idx], index=idx
    ).astype(int)
    return df


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    df["price_lag_24h"] = df["price"].shift(24)
    df["price_lag_48h"] = df["price"].shift(48)
    df["price_lag_168h"] = df["price"].shift(168)
    df["load_lag_24h"] = df["load"].shift(24)
    df["wind_lag_24h"] = df["wind"].shift(24)
    df["solar_lag_24h"] = df["solar"].shift(24)
    return df


def add_rolling(df: pd.DataFrame) -> pd.DataFrame:
    # Shift by 24h before rolling so only past data is used (avoid same-day leakage)
    shifted_price = df["price"].shift(24)
    df["price_rolling_7d_mean"] = shifted_price.rolling(7 * 24, min_periods=1).mean()
    df["price_rolling_7d_std"] = shifted_price.rolling(7 * 24, min_periods=1).std()
    shifted_load = df["load"].shift(24)
    df["load_rolling_3d_mean"] = shifted_load.rolling(3 * 24, min_periods=1).mean()
    return df


def add_fundamentals(df: pd.DataFrame) -> pd.DataFrame:
    df["residual_load"] = df["load"] - df["wind"] - df["solar"]
    df["wind_penetration"] = df["wind"] / df["load"]
    df["solar_penetration"] = df["solar"] / df["load"]
    df["residual_load_lag_24h"] = df["residual_load"].shift(24)
    return df


def main() -> None:
    df = pd.read_parquet(IN_PATH)
    print(f"[features] loaded {len(df)} rows")

    df = add_calendar(df)
    df = add_lags(df)
    df = add_rolling(df)
    df = add_fundamentals(df)

    # Replace inf produced by division on zero load
    df = df.replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df.dropna()
    print(f"[features] dropped {before - len(df)} rows with NaN; {len(df)} remain")

    feat_cols = [c for c in df.columns if c not in ("price", "load", "wind", "solar")]
    print(f"[features] feature count: {len(feat_cols)}")
    print(f"[features] features: {feat_cols}")
    print("[features] null counts:")
    print(df.isna().sum().to_string())

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH)
    print(f"[features] wrote {OUT_PATH} shape={df.shape}")


if __name__ == "__main__":
    main()
