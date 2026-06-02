# European Power Fair Value Pipeline (DE-LU)

Production-quality forecasting pipeline for German-Luxembourg day-ahead power
prices. Built as a Cobblestone Energy take-home case study.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then edit .env with your keys
```

The CSV ships in `Data/time_series_60min_singleindex.csv`. Outputs land in
`outputs/` and intermediate parquets in `data/processed/`.

## Environment Variables

| Var              | Required        | Purpose                                                |
|------------------|-----------------|--------------------------------------------------------|
| `GROQ_API_KEY`   | for LLM step    | Groq inference for daily market commentary             |
| `ENTSOE_API_KEY` | optional        | If present, ingest pulls fresh 2023-2024 ENTSO-E data instead of the CSV |

Load env via your shell, direnv, or `python-dotenv`. Secrets are read from
`os.environ` only — never hardcode.

## Run (in order)

```bash
python src/ingest.py            # CSV/API -> data/processed/merged.parquet
python src/qa.py                # outputs/qa_report.json + stdout summary
python src/features.py          # -> data/processed/features.parquet
python src/model.py             # baselines + LightGBM, plots, submission.csv
python src/curve.py             # weekly/monthly curve + trading signals
python src/llm_commentary.py    # daily Groq commentary -> outputs/llm_log.jsonl
```

Each script is standalone with a `__main__` block, uses pathlib paths
relative to project root, and prints clear progress to stdout.

## Data Sources

- **Primary**: ENTSO-E Transparency Platform via `entsoe-py`. Requires
  `ENTSOE_API_KEY` in `.env`. Window: 2023-01-01 → 2024-12-31 (17.5k
  hourly rows). Endpoints used:
  - `query_day_ahead_prices(DE_LU)` → DA price (hourly EUR/MWh)
  - `query_load(DE_LU)` → Actual Load (15-min, resampled to 1h)
  - `query_generation(DE_LU)` → Wind Onshore + Wind Offshore + Solar
    (15-min, resampled to 1h)
  - Pulled in 2–6 month chunks to stay within ENTSO-E payload limits.
- **Fallback**: Open Power System Data 60-min CSV
  (`Data/time_series_60min_singleindex.csv`) covering Oct 2018 – Sep 2020.
  Activated automatically if no API key is present. CSV removed from this
  repo; download from https://data.open-power-system-data.org/time_series/
  if you need to reproduce CSV-mode runs.

Split window is selected automatically from the loaded data:
- ENTSO-E mode → train 2023-01-01..2024-06-30, test 2024-07-01..2024-12-31
- CSV mode → train ≤ 2020-06-30, test Jul–Sep 2020

All timestamps converted from UTC to `Europe/Berlin`. DST presence verified
(23h day in March, 25h day in October).

## Model Design Decisions

- **Train/test**: chronological split. CSV mode: train ≤ 2020-06-30, test
  Jul–Sep 2020. No shuffling — leakage discipline matters in time series.
- **Leakage controls**: every engineered lag is ≥24h. Rolling stats are
  shifted 24h before windowing so they only see past data. Validation is
  walk-forward, not k-fold.
- **Baselines**:
  1. *naive_same_week* — price 168h ago. Cheap, hard to beat for periodic
     load patterns.
  2. *linear_regression* on residual load + calendar — sanity check that
     fundamentals carry signal.
- **Main model**: LightGBM. Walk-forward CV (4 expanding folds × 6 weeks)
  picks best of 3 hyperparameter configs (depth/lr/leaves/min-child). Tree
  models handle the non-linear residual-load → price curve and discrete
  hour-of-day effects without manual interactions.
- **Metrics**: MAE, RMSE, MAE on peak hours (08:00–20:00 Mon–Fri Berlin),
  and a **tail metric** (MAE on the top-10% actual-price hours — the
  spike regime where mispricing hurts most).
- **Distribution bands**: separate LightGBM quantile models at P10/P50/P90
  (objective=`quantile`, alpha=q) trained with the same hyperparameters
  on the same feature set. Pinball loss is reported per quantile and the
  empirical P10–P90 coverage rate is checked against the 80% nominal
  target — divergence is a leading indicator of regime shift.

Current run on 2024-H2 ENTSO-E test set (4394 hours):
- MAE: naive 39.04 → linear 18.46 → **LightGBM 16.48** EUR/MWh
- Peak-hour MAE: 51.51 → 24.86 → **23.54**
- Top-10% tail MAE: 78.40 → 54.43 → **48.83**
- Pinball: P10 4.19 / P50 8.04 / P90 5.42
- P10–P90 empirical coverage: 49.9% vs 80% target → bands too tight in a
  high-volatility regime (2024 H2 saw repeated spikes >150 EUR/MWh and
  negative-price events). Honest reporting beats a tuned-band fairy
  tale; production version would expand bands via conformal calibration
  layer or refit quantile models with looser regularisation.

Monthly base curve (LightGBM) Jul→Dec 2024: 76, 85, 85, 95, 113, 98
EUR/MWh — captures the Q4 winter premium.

## Curve & Signals

`src/curve.py` aggregates hourly forecasts to weekly base + peak prompts and
monthly base, then compares the weekly base forecast to a rolling 30-day
historical mean (computed only from data prior to the week, no leakage). A
±5% deviation triggers BUY/SELL; otherwise NEUTRAL. Every signal prints
three concrete invalidation conditions (nuclear outage, cold snap, gas
spike) so the desk can monitor what would break the thesis.

## AI Component

`src/llm_commentary.py` produces structured daily commentary via Groq
(`openai/gpt-oss-120b` by default; override with `GROQ_MODEL` env var).
`.env` auto-loaded via `python-dotenv`.
For each test day it:

1. Computes a deterministic metrics dict (price, residual load in GW, wind
   & solar penetration %, price vs 7d rolling, next-day LGBM forecast,
   forecast minus naive).
2. Sends a strict prompt instructing the model to use *only* those numbers
   and emit exactly three sentences (DRIVERS / OUTLOOK / RISK).
3. Appends a JSONL record to `outputs/llm_log.jsonl` with timestamp, model,
   input metrics, full prompt, output, and tokens used — so every commentary
   is auditable end-to-end.

Failure mode is non-fatal: an API error is logged with the same record
shape (plus `error` field) and the loop continues. Final stdout summary
reports days processed, ok count, fail count.

## Repository Layout

```
Cobblestone_casestudy/
├── Data/                       # raw CSV (gitignored in real repo)
├── data/processed/             # parquet artifacts produced by pipeline
├── outputs/                    # reports, plots, submission, LLM log
├── src/                        # 6 pipeline modules
├── requirements.txt
├── .env.example
└── README.md
```
