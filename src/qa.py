"""Data QA checks. Reads merged.parquet, writes qa_report.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "processed" / "merged.parquet"
OUT_PATH = ROOT / "outputs" / "qa_report.json"


def check_missing(df: pd.DataFrame) -> dict:
    out = {}
    for col in df.columns:
        pct = float(df[col].isna().mean() * 100)
        out[col] = {"null_pct": round(pct, 4), "flag": pct > 1.0}
    return out


def check_duplicates(df: pd.DataFrame) -> dict:
    dup = df.index.duplicated().sum()
    return {"duplicate_timestamps": int(dup)}


def check_dst(df: pd.DataFrame) -> dict:
    counts = df.groupby(df.index.date).size()
    days_23 = counts[counts == 23].index.tolist()
    days_25 = counts[counts == 25].index.tolist()
    return {
        "has_23h_day": len(days_23) > 0,
        "has_25h_day": len(days_25) > 0,
        "days_23h": [str(d) for d in days_23],
        "days_25h": [str(d) for d in days_25],
    }


def check_outliers(df: pd.DataFrame) -> dict:
    out = {}
    for col in df.columns:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
        mask = (s < lo) | (s > hi)
        ex = s[mask].head(5)
        out[col] = {
            "count": int(mask.sum()),
            "lower_bound": round(float(lo), 3),
            "upper_bound": round(float(hi), 3),
            "examples": {str(k): round(float(v), 3) for k, v in ex.items()},
        }
    return out


def check_coverage(df: pd.DataFrame) -> dict:
    """Find runs of consecutive NaN > 3 hours in any series."""
    gaps = []
    for col in df.columns:
        is_na = df[col].isna()
        if not is_na.any():
            continue
        group = (is_na != is_na.shift()).cumsum()
        runs = is_na.groupby(group)
        for _, idx in runs.groups.items():
            sub = is_na.loc[idx]
            if sub.iloc[0] and len(sub) > 3:
                gaps.append({
                    "column": col,
                    "start": str(sub.index[0]),
                    "end": str(sub.index[-1]),
                    "length_h": int(len(sub)),
                })
    return {"gap_count": len(gaps), "gaps": gaps[:50]}


def check_alignment(df: pd.DataFrame) -> dict:
    idx = df.index
    expected_hours = (idx.max() - idx.min()).total_seconds() / 3600 + 1
    # Adjust for DST (CSV index is Berlin tz; actual unique hours present)
    actual = len(idx)
    return {
        "rows": int(actual),
        "min": str(idx.min()),
        "max": str(idx.max()),
        "freq_inferred": str(pd.infer_freq(idx[:50])) if len(idx) > 50 else None,
        "monotonic_increasing": bool(idx.is_monotonic_increasing),
    }


def main() -> None:
    df = pd.read_parquet(IN_PATH)
    print(f"[qa] loaded {len(df)} rows, {df.shape[1]} cols")

    report = {
        "missingness": check_missing(df),
        "duplicates": check_duplicates(df),
        "dst": check_dst(df),
        "outliers": check_outliers(df),
        "coverage": check_coverage(df),
        "alignment": check_alignment(df),
    }

    # Human summary
    print("\n=== QA SUMMARY ===")
    print("Missingness:")
    for c, v in report["missingness"].items():
        flag = " FLAG" if v["flag"] else ""
        print(f"  {c}: {v['null_pct']}%{flag}")
    print(f"Duplicates: {report['duplicates']['duplicate_timestamps']}")
    print(f"DST 23h: {report['dst']['has_23h_day']}, 25h: {report['dst']['has_25h_day']}")
    print("Outliers (>3*IQR):")
    for c, v in report["outliers"].items():
        print(f"  {c}: count={v['count']} bounds=[{v['lower_bound']}, {v['upper_bound']}]")
    print(f"Coverage gaps >3h: {report['coverage']['gap_count']}")
    print(f"Alignment: rows={report['alignment']['rows']} monotonic={report['alignment']['monotonic_increasing']}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n[qa] wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
