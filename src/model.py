"""Train baselines + LightGBM. Walk-forward CV. Outputs metrics + plots + submission."""
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "processed" / "features.parquet"
OUT_DIR = ROOT / "outputs"

def _select_split(idx: pd.DatetimeIndex):
    """Pick split window based on data range. ENTSO-E (2023-24) vs CSV (2018-20)."""
    if idx.max() >= pd.Timestamp("2024-01-01", tz="Europe/Berlin"):
        return (
            pd.Timestamp("2024-06-30 23:00", tz="Europe/Berlin"),
            pd.Timestamp("2024-07-01 00:00", tz="Europe/Berlin"),
            pd.Timestamp("2024-12-31 23:00", tz="Europe/Berlin"),
        )
    return (
        pd.Timestamp("2020-06-30 23:00", tz="Europe/Berlin"),
        pd.Timestamp("2020-07-01 00:00", tz="Europe/Berlin"),
        pd.Timestamp("2020-09-30 23:00", tz="Europe/Berlin"),
    )


def rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def peak_mask(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((idx.hour >= 8) & (idx.hour <= 20) & (idx.dayofweek < 5))


def pinball(y, p, q: float) -> float:
    d = y - p
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def report(name: str, y, p, idx) -> dict:
    mae = mean_absolute_error(y, p)
    rm = rmse(y, p)
    pm = peak_mask(idx)
    mae_peak = mean_absolute_error(y[pm], p[pm]) if pm.any() else float("nan")
    # Tail metric: MAE on top-10% actual price hours (price spike regime)
    thresh = np.quantile(y, 0.90)
    tail_mask = y >= thresh
    mae_tail = mean_absolute_error(y[tail_mask], p[tail_mask]) if tail_mask.any() else float("nan")
    print(f"  {name:24s} MAE={mae:7.3f}  RMSE={rm:7.3f}  MAE_peak={mae_peak:7.3f}  MAE_top10={mae_tail:7.3f}")
    return {"model": name, "mae": mae, "rmse": rm, "mae_peak": mae_peak, "mae_top10": mae_tail}


def walk_forward_cv(X: pd.DataFrame, y: pd.Series, n_folds: int = 4, fold_weeks: int = 6) -> dict:
    """Simple expanding-window walk-forward CV inside train set."""
    fold_size = fold_weeks * 7 * 24
    n = len(X)
    cutoffs = [n - (n_folds - i) * fold_size for i in range(n_folds)]
    cutoffs = [c for c in cutoffs if c > fold_size]

    best_params = None
    best_mae = np.inf
    grid = [
        {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 64, "min_child_samples": 20},
        {"n_estimators": 800, "learning_rate": 0.03, "num_leaves": 128, "min_child_samples": 30},
        {"n_estimators": 400, "learning_rate": 0.08, "num_leaves": 32, "min_child_samples": 50},
    ]
    print(f"[model] walk-forward CV: {len(cutoffs)} folds x {len(grid)} configs")
    for params in grid:
        fold_maes = []
        for cut in cutoffs:
            X_tr, y_tr = X.iloc[:cut], y.iloc[:cut]
            X_va, y_va = X.iloc[cut:cut + fold_size], y.iloc[cut:cut + fold_size]
            if len(X_va) == 0:
                continue
            m = lgb.LGBMRegressor(**params, random_state=42, verbose=-1)
            m.fit(X_tr, y_tr)
            fold_maes.append(mean_absolute_error(y_va, m.predict(X_va)))
        avg = float(np.mean(fold_maes)) if fold_maes else np.inf
        print(f"  params={params} avg_MAE={avg:.3f}")
        if avg < best_mae:
            best_mae = avg
            best_params = params
    print(f"[model] best params: {best_params} (cv MAE={best_mae:.3f})")
    return best_params


def main() -> None:
    df = pd.read_parquet(IN_PATH)
    df = df.sort_index()
    TRAIN_END, TEST_START, TEST_END = _select_split(df.index)
    print(f"[model] split: train<= {TRAIN_END}, test {TEST_START}..{TEST_END}")

    train = df.loc[df.index <= TRAIN_END]
    test = df.loc[(df.index >= TEST_START) & (df.index <= TEST_END)]
    print(f"[model] train rows={len(train)}, test rows={len(test)}")

    feature_cols = [c for c in df.columns if c not in ("price", "load", "wind", "solar")]
    print(f"[model] {len(feature_cols)} feature cols")

    y_test = test["price"].to_numpy()
    test_idx = test.index

    print("\n=== METRICS (test set) ===")

    # Baseline 1: naive same-week (price 168h ago)
    naive_pred = test["price_lag_168h"].to_numpy()
    m_naive = report("naive_same_week", y_test, naive_pred, test_idx)

    # Baseline 2: linear regression
    lr_cols = ["residual_load", "hour_of_day", "day_of_week", "month", "is_weekend"]
    lr = LinearRegression().fit(train[lr_cols], train["price"])
    lr_pred = lr.predict(test[lr_cols])
    m_lr = report("linear_regression", y_test, lr_pred, test_idx)

    # Main: LightGBM with walk-forward CV
    X_tr = train[feature_cols]
    y_tr = train["price"]
    best_params = walk_forward_cv(X_tr, y_tr)
    final = lgb.LGBMRegressor(**best_params, random_state=42, verbose=-1)
    final.fit(X_tr, y_tr)
    lgb_pred = final.predict(test[feature_cols])
    m_lgb = report("lightgbm", y_test, lgb_pred, test_idx)

    # Quantile models for distribution bands (P10, P50, P90)
    print("\n[model] training quantile models P10/P50/P90 ...")
    quantile_preds = {}
    for q in (0.1, 0.5, 0.9):
        qm = lgb.LGBMRegressor(
            objective="quantile", alpha=q,
            **best_params, random_state=42, verbose=-1,
        )
        qm.fit(X_tr, y_tr)
        quantile_preds[q] = qm.predict(test[feature_cols])

    # Pinball losses
    pb = {q: pinball(y_test, quantile_preds[q], q) for q in (0.1, 0.5, 0.9)}
    print(f"  pinball P10={pb[0.1]:.3f}  P50={pb[0.5]:.3f}  P90={pb[0.9]:.3f}")
    # P10/P90 coverage (target ~80%)
    in_band = ((y_test >= quantile_preds[0.1]) & (y_test <= quantile_preds[0.9])).mean()
    print(f"  P10-P90 empirical coverage: {in_band*100:.1f}% (target 80%)")

    # Feature importance plot
    fi = pd.Series(final.feature_importances_, index=feature_cols).sort_values()
    fig, ax = plt.subplots(figsize=(8, 8))
    fi.plot.barh(ax=ax)
    ax.set_title("LightGBM Feature Importance")
    ax.set_xlabel("Importance (gain)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)
    print(f"[model] wrote {OUT_DIR / 'feature_importance.png'}")

    # Forecast vs actual plot (with P10-P90 band)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.fill_between(test_idx, quantile_preds[0.1], quantile_preds[0.9],
                    color="tab:blue", alpha=0.15, label="LGBM P10-P90 band")
    ax.plot(test_idx, y_test, label="actual", color="black", linewidth=1.0)
    ax.plot(test_idx, naive_pred, label="naive_same_week", alpha=0.5, linewidth=0.8)
    ax.plot(test_idx, lr_pred, label="linear_regression", alpha=0.6, linewidth=0.8)
    ax.plot(test_idx, lgb_pred, label="lightgbm (mean)", alpha=0.8, linewidth=1.0)
    ax.set_title("DE-LU Day-Ahead Price: Actual vs Forecasts (Jul-Sep 2020)")
    ax.set_ylabel("EUR/MWh")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "forecast_vs_actual.png", dpi=120)
    plt.close(fig)
    print(f"[model] wrote {OUT_DIR / 'forecast_vs_actual.png'}")

    # Submission (point + quantile bands)
    sub = pd.DataFrame({
        "id": [t.isoformat() for t in test_idx],
        "y_pred": lgb_pred,
        "y_pred_p10": quantile_preds[0.1],
        "y_pred_p50": quantile_preds[0.5],
        "y_pred_p90": quantile_preds[0.9],
    })
    sub.to_csv(OUT_DIR / "submission.csv", index=False)
    print(f"[model] wrote {OUT_DIR / 'submission.csv'} rows={len(sub)}")

    # Metrics dump
    metrics_rows = [m_naive, m_lr, m_lgb, {
        "model": "lightgbm_quantile",
        "pinball_p10": pb[0.1], "pinball_p50": pb[0.5], "pinball_p90": pb[0.9],
        "p10_p90_coverage": float(in_band),
    }]
    pd.DataFrame(metrics_rows).to_csv(OUT_DIR / "metrics.csv", index=False)
    print(f"[model] wrote {OUT_DIR / 'metrics.csv'}")


if __name__ == "__main__":
    main()
