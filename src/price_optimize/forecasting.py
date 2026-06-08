"""Demand forecasting with LightGBM.

Covers:
* FR-1  : time-series demand forecast using LightGBM with lag + calendar features.
* FR-3  : per-product daily demand forecast for a target horizon (default 30 days).
* FR-4  : confidence interval (lower/median/upper) via LightGBM quantile regression.
* FR-22 : price is a model feature, so changing the assumed future price changes
          the forecast (price -> demand elasticity is reflected).
* NFR-3 : backtest_metrics() reports MAPE / RMSE.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config

LAGS = [1, 7, 14, 28]
ROLL_WINDOWS = [7, 28]

FEATURE_COLUMNS = [
    "price",
    "promo",
    "temp_z",
    "dow",
    "month",
    "weekofyear",
    "day_of_year_sin",
    "day_of_year_cos",
    "trend_idx",
] + [f"lag_{l}" for l in LAGS] + [f"roll_mean_{w}" for w in ROLL_WINDOWS]


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar + lag + rolling features for a single product's history."""
    d = df.sort_values("date").copy().reset_index(drop=True)
    d["dow"] = d["date"].dt.dayofweek
    d["month"] = d["date"].dt.month
    d["weekofyear"] = d["date"].dt.isocalendar().week.astype(int)
    doy = d["date"].dt.dayofyear
    d["day_of_year_sin"] = np.sin(2 * np.pi * doy / 365.25)
    d["day_of_year_cos"] = np.cos(2 * np.pi * doy / 365.25)
    d["trend_idx"] = np.arange(len(d))

    if "temp_z" not in d.columns:
        d["temp_z"] = 0.0
    if "promo" not in d.columns:
        d["promo"] = 0

    for lag in LAGS:
        d[f"lag_{lag}"] = d["units_sold"].shift(lag)
    for w in ROLL_WINDOWS:
        d[f"roll_mean_{w}"] = d["units_sold"].shift(1).rolling(w, min_periods=1).mean()
    return d


def _fit_quantile(X: pd.DataFrame, y: pd.Series, alpha: float) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=config.SEED,
        verbose=-1,
    )
    model.fit(X, y)
    return model


@dataclass
class ForecastModel:
    """Fitted per-product quantile models + the product's recent history."""

    sku: str
    models: dict  # alpha -> LGBMRegressor
    history: pd.DataFrame
    unit_cost: float
    base_price: float
    elasticity: float


def train(
    df: pd.DataFrame,
    sku: str,
    quantiles: tuple[float, float, float] = (config.QUANTILE_LOWER, 0.5, config.QUANTILE_UPPER),
) -> ForecastModel:
    """Train lower/median/upper quantile LightGBM models for one product (FR-1, FR-4)."""
    prod_df = df[df["sku"] == sku].copy()
    if prod_df.empty:
        raise ValueError(f"No data for sku={sku}")

    feat = _build_features(prod_df)
    train_df = feat.dropna(subset=[f"lag_{max(LAGS)}"]).reset_index(drop=True)
    X = train_df[FEATURE_COLUMNS]
    y = train_df["units_sold"]

    models = {alpha: _fit_quantile(X, y, alpha) for alpha in quantiles}

    unit_cost = float(prod_df["unit_cost"].iloc[0]) if "unit_cost" in prod_df else config.product_by_sku(sku).unit_cost
    base_price = float(prod_df["base_price"].iloc[0]) if "base_price" in prod_df else config.product_by_sku(sku).base_price
    elasticity = float(prod_df["elasticity"].iloc[0]) if "elasticity" in prod_df else config.product_by_sku(sku).elasticity

    return ForecastModel(
        sku=sku,
        models=models,
        history=feat.reset_index(drop=True),
        unit_cost=unit_cost,
        base_price=base_price,
        elasticity=elasticity,
    )


def forecast(
    model: ForecastModel,
    horizon: int = config.HORIZON,
    future_price: float | None = None,
    future_promo: int = 0,
) -> pd.DataFrame:
    """Recursive multi-step forecast (FR-3) with lower/median/upper bands (FR-4).

    ``future_price`` lets callers see how a price assumption shifts demand
    (FR-22). When omitted, the last observed price is used.
    """
    quantiles = sorted(model.models.keys())
    lower_a, mid_a, upper_a = quantiles[0], quantiles[len(quantiles) // 2], quantiles[-1]

    hist = model.history.copy()
    last_date = hist["date"].max()
    # Seed the recursive buffer with the observed unit history.
    series = list(hist["units_sold"].to_numpy(dtype=float))
    last_temp_z = float(hist["temp_z"].iloc[-1]) if "temp_z" in hist else 0.0
    base_trend_idx = float(hist["trend_idx"].iloc[-1])
    price = float(future_price if future_price is not None else hist["price"].iloc[-1])

    out_rows = []
    for step in range(1, horizon + 1):
        fdate = last_date + pd.Timedelta(days=step)
        doy = fdate.dayofyear
        row = {
            "price": price,
            "promo": int(future_promo),
            "temp_z": last_temp_z,
            "dow": fdate.dayofweek,
            "month": fdate.month,
            "weekofyear": int(fdate.isocalendar().week),
            "day_of_year_sin": np.sin(2 * np.pi * doy / 365.25),
            "day_of_year_cos": np.cos(2 * np.pi * doy / 365.25),
            "trend_idx": base_trend_idx + step,
        }
        for lag in LAGS:
            row[f"lag_{lag}"] = series[-lag] if len(series) >= lag else series[0]
        for w in ROLL_WINDOWS:
            window = series[-w:] if len(series) >= 1 else [0.0]
            row[f"roll_mean_{w}"] = float(np.mean(window)) if window else 0.0

        Xf = pd.DataFrame([row])[FEATURE_COLUMNS]
        preds = {a: float(model.models[a].predict(Xf)[0]) for a in quantiles}

        median = max(preds[mid_a], 0.0)
        low = max(min(preds[lower_a], median), 0.0)
        high = max(preds[upper_a], median)

        out_rows.append(
            {
                "date": fdate,
                "sku": model.sku,
                "yhat_lower": low,
                "yhat": median,
                "yhat_upper": high,
                "price": price,
            }
        )
        # Advance the recursive buffer using the median forecast.
        series.append(median)

    return pd.DataFrame(out_rows)


def backtest_metrics(df: pd.DataFrame, sku: str, test_days: int = config.HORIZON) -> dict:
    """Hold out the last ``test_days`` and report MAPE / RMSE (NFR-3).

    Uses the actual observed prices/promos during the test window so the metric
    reflects one-step-ahead forecasting quality.
    """
    prod_df = df[df["sku"] == sku].sort_values("date").reset_index(drop=True)
    if len(prod_df) <= test_days + max(LAGS) + 5:
        test_days = max(7, len(prod_df) // 5)

    train_df = prod_df.iloc[:-test_days].copy()
    test_df = prod_df.iloc[-test_days:].copy()

    model = train(train_df, sku, quantiles=(0.5,))
    mid_model = model.models[0.5]

    # One-step-ahead: rebuild features over the full series, predict the test rows
    # using their true exogenous values and realised lags.
    full_feat = _build_features(prod_df)
    test_feat = full_feat.iloc[-test_days:].copy()
    test_feat = test_feat.dropna(subset=[f"lag_{max(LAGS)}"])
    if test_feat.empty:
        test_feat = full_feat.iloc[-test_days:].fillna(0.0)

    X = test_feat[FEATURE_COLUMNS]
    y_true = test_feat["units_sold"].to_numpy(dtype=float)
    y_pred = np.clip(mid_model.predict(X), 0, None)

    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = np.where(y_true == 0, 1.0, y_true)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

    return {"mape": mape, "rmse": rmse, "n_test": int(len(y_true))}
