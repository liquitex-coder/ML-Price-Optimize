"""Tests for the ROI Before/After simulator.

Traceability map:
* FR-8 : simulate_before_after() returns Before vs After totals and the
         improvement amount + % plus per-day data for the line/bar charts.
* FR-9 : changing lead time / allowable stockout rate recomputes the result
         (the same inputs the Streamlit sliders feed).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from price_optimize.forecasting import train
from price_optimize.roi import simulate_before_after


# covers: FR-8
def test_roi_reports_before_after_and_improvement(sales_df, sku):
    model = train(sales_df, sku)
    res = simulate_before_after(sales_df, sku, model=model)
    assert res.before_profit > 0
    assert res.after_profit >= res.before_profit  # AI should not be worse
    assert abs(res.improvement_amount - (res.after_profit - res.before_profit)) < 1e-6
    # Per-day trajectory available for the line chart.
    assert {"cum_profit_before", "cum_profit_after"}.issubset(res.daily.columns)
    assert len(res.daily) > 0


# covers: FR-9
def test_roi_recomputes_with_slider_inputs(sales_df, sku):
    model = train(sales_df, sku)
    base = simulate_before_after(sales_df, sku, model=model,
                                 lead_time_days=3, stockout_rate=0.10)
    changed = simulate_before_after(sales_df, sku, model=model,
                                    lead_time_days=14, stockout_rate=0.02)
    # Different slider inputs => recomputed ordering => generally different profit.
    assert base.after_order != changed.after_order
