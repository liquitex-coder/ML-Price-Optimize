"""ROI simulator: Before (naive) vs After (AI-optimised).

Covers:
* FR-8 : simulate_before_after() returns Before vs After total profit and the
         improvement (amount + %), the data the dashboard renders as line + bar
         charts.

Before  = flat fixed list price + naive history-based ordering (order the recent
          average demand, no service-level buffer, no price optimisation).
After   = AI dynamic price (elasticity-optimised) + LP-optimised ordering.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
from .forecasting import ForecastModel, forecast, train
from .optimization import (
    OrderResult,
    demand_at_price,
    optimize_order,
    optimize_price,
)


@dataclass
class ROIResult:
    sku: str
    before_profit: float
    after_profit: float
    improvement_amount: float
    improvement_pct: float
    before_price: float
    after_price: float
    before_order: float
    after_order: float
    daily: pd.DataFrame = field(default_factory=pd.DataFrame)


def _profit_for_scenario(
    demand: np.ndarray,
    available: float,
    unit_price: float,
    unit_cost: float,
    horizon: int,
    cost_params: config.CostParams,
    perishable: bool,
) -> float:
    """Realised profit given demand, stock available, price and costs."""
    total_demand = float(np.sum(demand))
    sales = min(available, total_demand)
    leftover = max(available - total_demand, 0.0)
    margin = unit_price - unit_cost
    holding = cost_params.holding_cost_per_unit_per_day * horizon * leftover
    waste = (cost_params.waste_cost_per_unit if perishable else 0.0) * leftover
    return margin * sales - holding - waste


def simulate_before_after(
    df: pd.DataFrame,
    sku: str,
    model: ForecastModel | None = None,
    horizon: int = config.HORIZON,
    lead_time_days: int = config.COST.default_lead_time_days,
    stockout_rate: float = config.COST.default_stockout_rate,
    cost_params: config.CostParams = config.COST,
    perishable: bool = True,
) -> ROIResult:
    """Compare a naive baseline vs the AI-optimised policy (FR-8).

    "True" demand for scoring uses the elasticity model at whichever price each
    scenario charges, so the After scenario is rewarded for pricing smarter — not
    just for using a forecast.
    """
    product = config.product_by_sku(sku)
    prod_df = df[df["sku"] == sku].sort_values("date")
    unit_cost = float(prod_df["unit_cost"].iloc[0]) if "unit_cost" in prod_df and len(prod_df) else product.unit_cost
    base_price = float(prod_df["base_price"].iloc[0]) if "base_price" in prod_df and len(prod_df) else product.base_price

    if model is None:
        model = train(df, sku)

    # Forecast at the list price to get the demand baseline the optimiser sees.
    fc = forecast(model, horizon=horizon, future_price=base_price)
    base_daily_demand = float(np.mean(fc["yhat"])) if len(fc) else product.base_demand

    # ---- AFTER: AI dynamic price ----
    price_res = optimize_price(
        sku,
        base_demand=base_daily_demand,
        base_price=base_price,
        unit_cost=unit_cost,
        elasticity=model.elasticity,
    )
    after_price = price_res.optimal_price

    # Forecast again under the optimised price (FR-22 feedback into demand).
    fc_after = forecast(model, horizon=horizon, future_price=after_price)

    after_order_res: OrderResult = optimize_order(
        fc_after,
        sku=sku,
        unit_price=after_price,
        unit_cost=unit_cost,
        lead_time_days=lead_time_days,
        stockout_rate=stockout_rate,
        cost_params=cost_params,
        perishable=perishable,
    )

    # ---- BEFORE: flat list price + naive history-based daily ordering ----
    # The naive policy stocks a single trailing-average quantity every day with
    # no service buffer: it over-stocks on quiet days (holding/waste) and
    # stockouts on busy days (lost sales). It also leaves margin on the table by
    # never repricing.
    before_price = base_price
    recent = prod_df["units_sold"].tail(horizon)
    naive_daily = float(recent.mean()) if len(recent) else base_daily_demand

    # ---- Realised (elasticity-implied) demand per day for each scenario ----
    after_demand_daily = np.array(
        [demand_at_price(d, base_price, model.elasticity, after_price) for d in fc["yhat"].to_numpy()]
    )
    before_demand_daily = np.array(
        [demand_at_price(d, base_price, model.elasticity, before_price) for d in fc["yhat"].to_numpy()]
    )

    # After policy orders daily to its own forecast plus a small service buffer,
    # so leftover stays low; the LP order qty informs the window-level buffer.
    after_buffer = after_order_res.safety_stock / max(horizon, 1)
    after_daily_supply = np.array([d + after_buffer for d in fc_after["yhat"].to_numpy()])

    b_margin = before_price - unit_cost
    a_margin = after_price - unit_cost
    holding_per_unit = cost_params.holding_cost_per_unit_per_day
    waste_per_unit = cost_params.waste_cost_per_unit if perishable else 0.0

    cum_before, cum_after = [], []
    before_profit = after_profit = 0.0
    for i in range(horizon):
        # Before: flat daily supply.
        b_sale = min(before_demand_daily[i], naive_daily)
        b_left = max(naive_daily - before_demand_daily[i], 0.0)
        before_profit += b_sale * b_margin - b_left * (holding_per_unit + waste_per_unit)

        # After: supply tracks the forecast.
        a_supply = after_daily_supply[i]
        a_sale = min(after_demand_daily[i], a_supply)
        a_left = max(a_supply - after_demand_daily[i], 0.0)
        after_profit += a_sale * a_margin - a_left * (holding_per_unit + waste_per_unit)

        cum_before.append(before_profit)
        cum_after.append(after_profit)

    before_order = float(naive_daily * horizon)
    after_order = float(np.sum(after_daily_supply))

    improvement_amount = after_profit - before_profit
    improvement_pct = (improvement_amount / before_profit * 100.0) if before_profit not in (0, 0.0) else float("inf")

    daily = pd.DataFrame(
        {
            "date": fc["date"].to_numpy(),
            "cum_profit_before": cum_before,
            "cum_profit_after": cum_after,
        }
    )

    return ROIResult(
        sku=sku,
        before_profit=float(before_profit),
        after_profit=float(after_profit),
        improvement_amount=float(improvement_amount),
        improvement_pct=float(improvement_pct),
        before_price=float(before_price),
        after_price=float(after_price),
        before_order=float(before_order),
        after_order=float(after_order_res.order_qty),
        daily=daily,
    )
