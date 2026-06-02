"""Daily market commentary via Groq LLM. Reads features + forecasts, logs to JSONL."""
import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

ROOT = Path(__file__).resolve().parents[1]
FEAT_PATH = ROOT / "data" / "processed" / "features.parquet"
SUB_PATH = ROOT / "outputs" / "submission.csv"
LOG_PATH = ROOT / "outputs" / "llm_log.jsonl"

MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")


def _select_test_window(idx) -> tuple:
    if idx.max() >= pd.Timestamp("2024-01-01", tz="Europe/Berlin"):
        return (
            pd.Timestamp("2024-07-01", tz="Europe/Berlin"),
            pd.Timestamp("2024-12-31 23:00", tz="Europe/Berlin"),
        )
    return (
        pd.Timestamp("2020-07-01", tz="Europe/Berlin"),
        pd.Timestamp("2020-09-30 23:00", tz="Europe/Berlin"),
    )


def build_daily_metrics(feat: pd.DataFrame, sub: pd.DataFrame, day: pd.Timestamp) -> dict:
    day_start = day.normalize()
    day_end = day_start + pd.Timedelta(hours=23)
    day_slice = feat.loc[day_start:day_end]
    if day_slice.empty:
        return {}

    price = float(day_slice["price"].mean())
    resid_gw = float(day_slice["residual_load"].mean() / 1000.0)
    wind_pen = float(day_slice["wind_penetration"].mean() * 100)
    solar_pen = float(day_slice["solar_penetration"].mean() * 100)
    seven_d_avg = float(day_slice["price_rolling_7d_mean"].mean())
    price_vs_7d = price - seven_d_avg

    # Next-day forecast from LightGBM submission
    next_start = day_start + pd.Timedelta(days=1)
    next_end = next_start + pd.Timedelta(hours=23)
    next_pred = sub.loc[next_start:next_end, "y_pred"]
    fc_tomorrow = float(next_pred.mean()) if len(next_pred) else float("nan")

    # Naive baseline tomorrow = price 7d before tomorrow
    naive_ref_start = next_start - pd.Timedelta(days=7)
    naive_ref_end = next_end - pd.Timedelta(days=7)
    naive_pred = feat.loc[naive_ref_start:naive_ref_end, "price"]
    naive_tomorrow = float(naive_pred.mean()) if len(naive_pred) else float("nan")
    fc_vs_naive = fc_tomorrow - naive_tomorrow if not np.isnan(fc_tomorrow) and not np.isnan(naive_tomorrow) else float("nan")

    return {
        "date": day_start.strftime("%Y-%m-%d"),
        "da_price_eur_mwh": round(price, 2),
        "residual_load_gw": round(resid_gw, 2),
        "wind_penetration_pct": round(wind_pen, 2),
        "solar_penetration_pct": round(solar_pen, 2),
        "price_vs_7d_avg": round(price_vs_7d, 2),
        "model_forecast_tomorrow": round(fc_tomorrow, 2),
        "forecast_vs_naive": round(fc_vs_naive, 2),
    }


def build_prompt(metrics: dict) -> str:
    return (
        "You are a European power market analyst at a trading desk.\n"
        "Using ONLY the following computed metrics (do not invent or assume any numbers not listed here), "
        "write exactly 3 sentences:\n"
        "DRIVERS: [what drove today's price based on the metrics]\n"
        "OUTLOOK: [tomorrow's forecast vs naive baseline]\n"
        "RISK: [key risk to the outlook]\n"
        f"Metrics: {json.dumps(metrics)}"
    )


def main() -> None:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("[llm] ERROR: GROQ_API_KEY not set in environment. Aborting.")
        return

    from groq import Groq  # local import so module imports w/o pkg

    client = Groq(api_key=api_key)

    feat = pd.read_parquet(FEAT_PATH)
    sub = pd.read_csv(SUB_PATH)
    sub["ts"] = pd.to_datetime(sub["id"], utc=True).dt.tz_convert("Europe/Berlin")
    sub = sub.set_index("ts").sort_index()

    test_start, test_end = _select_test_window(feat.index)
    print(f"[llm] test window {test_start.date()} -> {test_end.date()}")
    days = pd.date_range(test_start, test_end, freq="D", tz="Europe/Berlin")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    ok, fail = 0, 0
    with open(LOG_PATH, "a") as fh:
        for day in days:
            metrics = build_daily_metrics(feat, sub, day)
            if not metrics:
                print(f"Day {day.date()}: SKIP (no data)")
                continue
            prompt = build_prompt(metrics)
            try:
                resp = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=1200,
                )
                text = resp.choices[0].message.content
                tokens = getattr(resp.usage, "total_tokens", 0)
                rec = {
                    "timestamp": dt.datetime.utcnow().isoformat() + "Z",
                    "date": metrics["date"],
                    "model": MODEL,
                    "input_metrics": metrics,
                    "prompt": prompt,
                    "output": text,
                    "tokens_used": int(tokens),
                }
                fh.write(json.dumps(rec) + "\n")
                ok += 1
                print(f"Day {metrics['date']}: OK ({tokens} tok)")
            except Exception as e:
                fail += 1
                err = {
                    "timestamp": dt.datetime.utcnow().isoformat() + "Z",
                    "date": metrics["date"],
                    "model": MODEL,
                    "input_metrics": metrics,
                    "prompt": prompt,
                    "error": str(e),
                }
                fh.write(json.dumps(err) + "\n")
                print(f"Day {metrics['date']}: ERROR {e}")

    print(f"\n[llm] processed={ok + fail} ok={ok} fail={fail}")


if __name__ == "__main__":
    main()
