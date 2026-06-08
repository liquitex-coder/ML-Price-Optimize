"""Tests for the LightGBM forecasting pipeline.

Traceability map:
* FR-1  : time-series demand forecast trains with lag + calendar features.
* FR-3  : per-product daily forecast for the target horizon (default 30 days).
* FR-4  : confidence interval (lower <= median <= upper) is returned.
* FR-22 : changing the assumed future price changes the forecast (elasticity).
* NFR-3 : backtest returns MAPE / RMSE.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from price_optimize import config
from price_optimize.forecasting import FEATURE_COLUMNS, backtest_metrics, forecast, train


# covers: FR-1
def test_train_uses_lag_and_calendar_features(sales_df, sku):
    model = train(sales_df, sku)
    assert any(c.startswith("lag_") for c in FEATURE_COLUMNS)
    assert "dow" in FEATURE_COLUMNS and "month" in FEATURE_COLUMNS
    # 3 quantile models fitted (lower / median / upper).
    assert set(model.models.keys()) == {config.QUANTILE_LOWER, 0.5, config.QUANTILE_UPPER}


# covers: FR-3
def test_forecast_horizon_default_30(sales_df, sku):
    model = train(sales_df, sku)
    fc = forecast(model)  # default horizon
    assert len(fc) == config.HORIZON == 30
    assert (fc["yhat"] >= 0).all()
    assert fc["sku"].eq(sku).all()


# covers: FR-4
def test_forecast_confidence_interval_ordered(sales_df, sku):
    model = train(sales_df, sku)
    fc = forecast(model, horizon=20)
    assert (fc["yhat_lower"] <= fc["yhat"] + 1e-6).all()
    assert (fc["yhat"] <= fc["yhat_upper"] + 1e-6).all()


# covers: FR-22
def test_price_changes_forecast(sales_df, sku):
    model = train(sales_df, sku)
    low_price = forecast(model, horizon=15, future_price=model.base_price * 0.8)
    high_price = forecast(model, horizon=15, future_price=model.base_price * 1.2)
    # A meaningfully higher price should not raise total demand (elasticity < 0).
    assert high_price["yhat"].sum() <= low_price["yhat"].sum() + 1e-6
    assert high_price["yhat"].sum() != low_price["yhat"].sum()


# covers: NFR-3
def test_backtest_metrics(sales_df, sku):
    m = backtest_metrics(sales_df, sku)
    assert "mape" in m and "rmse" in m
    assert m["mape"] >= 0 and m["rmse"] >= 0
    assert m["n_test"] > 0
