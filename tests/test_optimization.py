"""Tests for the pricing & ordering optimisation engine.

Traceability map:
* FR-5 : optimize_price() returns a profit-maximising price from the elasticity model.
* FR-6 : optimize_order() returns a reorder point / order qty meeting the
         allowable stockout rate; tighter stockout rate -> more safety stock.
* FR-7 : the order LP is solved by PuLP and returns status == "Optimal".
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from price_optimize import config
from price_optimize.forecasting import forecast, train
from price_optimize.optimization import demand_at_price, optimize_order, optimize_price


# covers: FR-5
def test_optimize_price_maximises_profit(sku):
    product = config.product_by_sku(sku)
    res = optimize_price(sku, base_demand=product.base_demand)
    # Optimal profit is the max over the grid and >= naive baseline profit.
    assert res.expected_profit == res.profit_grid.max()
    assert res.expected_profit >= res.baseline_profit - 1e-6
    assert product.min_price <= res.optimal_price <= product.max_price


# covers: FR-5
def test_demand_decreases_with_price():
    d_low = demand_at_price(100, 150, -1.5, 120)
    d_high = demand_at_price(100, 150, -1.5, 180)
    assert d_high < d_low


# covers: FR-7
def test_order_lp_status_optimal(sales_df, sku):
    model = train(sales_df, sku)
    fc = forecast(model, horizon=30)
    res = optimize_order(fc, sku=sku, unit_price=model.base_price, unit_cost=model.unit_cost)
    assert res.status == "Optimal"
    assert res.order_qty >= 0


# covers: FR-6
def test_order_meets_stockout_and_holding_tradeoff(sales_df, sku):
    model = train(sales_df, sku)
    fc = forecast(model, horizon=30)
    lenient = optimize_order(fc, sku=sku, unit_price=model.base_price,
                             unit_cost=model.unit_cost, stockout_rate=0.20)
    strict = optimize_order(fc, sku=sku, unit_price=model.base_price,
                            unit_cost=model.unit_cost, stockout_rate=0.02)
    # A stricter allowable stockout rate demands more safety stock & a higher ROP.
    assert strict.safety_stock >= lenient.safety_stock
    assert strict.reorder_point >= lenient.reorder_point
    assert strict.status == "Optimal" and lenient.status == "Optimal"


# covers: FR-6
def test_longer_lead_time_raises_reorder_point(sales_df, sku):
    model = train(sales_df, sku)
    fc = forecast(model, horizon=30)
    short = optimize_order(fc, sku=sku, unit_price=model.base_price,
                           unit_cost=model.unit_cost, lead_time_days=2)
    long = optimize_order(fc, sku=sku, unit_price=model.base_price,
                          unit_cost=model.unit_cost, lead_time_days=10)
    assert long.reorder_point > short.reorder_point
