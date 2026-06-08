"""Edge-case robustness tests + remaining traceability anchors.

Traceability map:
* FR-21 : zero demand, zero inventory and missing price do not crash the pipeline.
* FR-9  : app exposes lead-time / stockout sliders (interactivity hooks present).
* FR-10 : app builds the three Plotly dashboard blocks; imports without starting
          a server.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import app as app_module  # importing must NOT start a Streamlit server
from price_optimize import config
from price_optimize.data_gen import generate_sales
from price_optimize.forecasting import forecast, train
from price_optimize.optimization import demand_at_price, optimize_order, optimize_price
from price_optimize.roi import simulate_before_after


# covers: FR-21
def test_zero_demand_does_not_crash():
    fc = pd.DataFrame({"sku": ["X"] * 5, "yhat": [0.0] * 5,
                       "yhat_lower": [0.0] * 5, "yhat_upper": [0.0] * 5})
    # Use a real SKU config for cost params but a zero forecast.
    res = optimize_order(fc.assign(sku=config.PRODUCT_SKUS[0]),
                         sku=config.PRODUCT_SKUS[0], unit_price=150, unit_cost=80)
    assert res.order_qty >= 0
    assert res.status == "Optimal"


# covers: FR-21
def test_missing_price_handled():
    # price=0 / base_price=0 must not raise (returns finite demand).
    d = demand_at_price(base_demand=100, base_price=0.0, elasticity=-1.5, price=0.0)
    assert np.isfinite(d) and d >= 0
    res = optimize_price(config.PRODUCT_SKUS[0], base_demand=0.0)
    assert np.isfinite(res.optimal_price)


# covers: FR-21
def test_zero_inventory_and_sparse_history():
    df = generate_sales(seed=7, history_days=200)
    sku = config.PRODUCT_SKUS[0]
    # Force a stretch of zero demand + zero inventory.
    mask = df["sku"] == sku
    idx = df[mask].index[:40]
    df.loc[idx, "units_sold"] = 0
    df.loc[idx, "inventory"] = 0
    model = train(df, sku)
    fc = forecast(model, horizon=15)
    assert len(fc) == 15
    res = simulate_before_after(df, sku, model=model, horizon=15)
    assert np.isfinite(res.after_profit)


# covers: FR-9
def test_app_has_slider_interactivity_hooks():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "Lead time" in src and "stockout" in src.lower()
    assert "st.sidebar.slider" in src


# covers: FR-10
def test_app_builds_three_dashboard_blocks():
    df = generate_sales(seed=config.SEED, history_days=300)
    sku = config.PRODUCT_SKUS[0]
    model = train(df, sku)
    fc = forecast(model, horizon=20)
    price_res = optimize_price(sku, base_demand=float(fc["yhat"].mean()),
                               base_price=model.base_price, unit_cost=model.unit_cost,
                               elasticity=model.elasticity)
    roi_res = simulate_before_after(df, sku, model=model, horizon=20)

    f1 = app_module.build_forecast_figure(df[df["sku"] == sku], fc)
    f2 = app_module.build_price_figure(price_res)
    line, bar = app_module.build_roi_figures(roi_res)
    # All three blocks produce Plotly figures with data.
    assert len(f1.data) >= 3       # actual + CI band + forecast
    assert len(f2.data) >= 1
    assert len(line.data) == 2 and len(bar.data) == 1
