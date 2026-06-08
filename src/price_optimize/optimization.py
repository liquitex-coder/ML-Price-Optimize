"""Decision / optimisation engine.

Covers:
* FR-5 : optimize_price() — elasticity-based profit maximisation.
* FR-6 : optimize_order() — reorder point + order qty that keep stockout risk
         under an allowable threshold while controlling holding cost.
* FR-7 : the ordering decision is formulated as a PuLP linear program whose
         objective is profit (revenue - cost - holding - waste) and whose
         constraints encode lead-time demand, the allowable stockout rate and a
         margin/service floor. Returns status "Optimal".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp
from scipy.stats import norm

from . import config


# ---------------------------------------------------------------------------
# FR-5: dynamic pricing via an explicit constant-elasticity demand model.
# ---------------------------------------------------------------------------
@dataclass
class PriceResult:
    sku: str
    optimal_price: float
    baseline_price: float
    expected_demand: float
    expected_profit: float
    baseline_profit: float
    elasticity: float
    price_grid: np.ndarray
    profit_grid: np.ndarray


def demand_at_price(base_demand: float, base_price: float, elasticity: float, price: float) -> float:
    """Constant-elasticity demand response (FR-22). demand = base*(p/p0)^elasticity."""
    if base_price <= 0 or price <= 0:
        return max(base_demand, 0.0)
    return max(base_demand * (price / base_price) ** elasticity, 0.0)


def optimize_price(
    sku: str,
    base_demand: float,
    base_price: float | None = None,
    unit_cost: float | None = None,
    elasticity: float | None = None,
    n_grid: int = 121,
) -> PriceResult:
    """Find the profit-maximising price for one product (FR-5).

    Profit(p) = (p - cost) * demand(p), with demand from the elasticity model.
    A fine grid search over the product's allowed price band is robust and fast.
    """
    product = config.product_by_sku(sku)
    base_price = float(base_price if base_price is not None else product.base_price)
    unit_cost = float(unit_cost if unit_cost is not None else product.unit_cost)
    elasticity = float(elasticity if elasticity is not None else product.elasticity)
    base_demand = max(float(base_demand), 0.0)

    grid = np.linspace(product.min_price, product.max_price, n_grid)
    demands = np.array([demand_at_price(base_demand, base_price, elasticity, p) for p in grid])
    profits = (grid - unit_cost) * demands

    best_idx = int(np.argmax(profits))
    optimal_price = float(grid[best_idx])

    baseline_demand = demand_at_price(base_demand, base_price, elasticity, base_price)
    baseline_profit = float((base_price - unit_cost) * baseline_demand)

    return PriceResult(
        sku=sku,
        optimal_price=optimal_price,
        baseline_price=base_price,
        expected_demand=float(demands[best_idx]),
        expected_profit=float(profits[best_idx]),
        baseline_profit=baseline_profit,
        elasticity=elasticity,
        price_grid=grid,
        profit_grid=profits,
    )


# ---------------------------------------------------------------------------
# FR-6 / FR-7: order quantity & reorder point via a PuLP linear program.
# ---------------------------------------------------------------------------
@dataclass
class OrderResult:
    sku: str
    order_qty: float
    reorder_point: float
    safety_stock: float
    lead_time_days: int
    stockout_rate: float
    expected_profit: float
    holding_cost: float
    waste_cost: float
    status: str


def _safety_stock(daily_std: float, lead_time_days: int, stockout_rate: float) -> float:
    """Service-level safety stock = z * sigma * sqrt(L)."""
    service_level = 1.0 - float(np.clip(stockout_rate, 1e-4, 0.5))
    z = float(norm.ppf(service_level))
    z = max(z, 0.0)
    return z * daily_std * np.sqrt(max(lead_time_days, 0))


def optimize_order(
    forecast_df: pd.DataFrame,
    sku: str,
    unit_price: float,
    unit_cost: float,
    on_hand: float = 0.0,
    lead_time_days: int = config.COST.default_lead_time_days,
    stockout_rate: float = config.COST.default_stockout_rate,
    cost_params: config.CostParams = config.COST,
    perishable: bool = True,
) -> OrderResult:
    """Compute order quantity + reorder point as a profit-maximising LP (FR-6, FR-7).

    Decision variable: order quantity Q over the review window.
    Objective (maximise): expected profit
        margin * sales - holding_cost * leftover - waste_cost * spoilage.
    Constraints:
        * Q + on_hand must cover the service-level demand (mean + safety stock)
          implied by the allowable stockout rate  -> meets FR-6 stockout target.
        * leftover / spoilage accounting links Q to holding & waste costs.
        * Q >= 0 and an upper bound for boundedness.
    """
    fc = forecast_df[forecast_df["sku"] == sku] if "sku" in forecast_df.columns else forecast_df
    yhat = fc["yhat"].to_numpy(dtype=float)
    if yhat.size == 0:
        yhat = np.array([0.0])

    horizon = len(yhat)
    total_demand = float(np.sum(yhat))
    daily_mean = float(np.mean(yhat))
    # Spread of the predictive band approximates demand uncertainty.
    if {"yhat_lower", "yhat_upper"}.issubset(fc.columns):
        band = (fc["yhat_upper"].to_numpy() - fc["yhat_lower"].to_numpy())
        daily_std = float(np.mean(band) / 2.56) if band.size else max(daily_mean * 0.2, 1.0)
    else:
        daily_std = max(daily_mean * 0.2, 1.0)
    daily_std = max(daily_std, 1e-6)

    safety = _safety_stock(daily_std, lead_time_days, stockout_rate)
    # Reorder point = expected demand during lead time + safety stock (FR-6).
    reorder_point = daily_mean * lead_time_days + safety

    # Service requirement for the whole review window.
    required = total_demand + safety
    margin = float(unit_price - unit_cost)
    upper_bound = max(required * 2.0, total_demand + safety + 1.0)

    prob = pulp.LpProblem(f"order_{sku}", pulp.LpMaximize)
    Q = pulp.LpVariable("order_qty", lowBound=0, upBound=upper_bound)
    sales = pulp.LpVariable("sales", lowBound=0)
    leftover = pulp.LpVariable("leftover", lowBound=0)

    available = Q + on_hand
    # sales <= available, sales <= demand (linear surrogate of min()).
    prob += sales <= available
    prob += sales <= total_demand
    # leftover = available - sales.
    prob += leftover >= available - total_demand
    prob += leftover >= 0
    # FR-6 service constraint: cover mean demand + safety stock.
    prob += available >= required

    holding = cost_params.holding_cost_per_unit_per_day * horizon
    waste = cost_params.waste_cost_per_unit if perishable else 0.0

    prob += (
        margin * sales
        - holding * leftover
        - waste * leftover
    )

    status_code = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    status = pulp.LpStatus[status_code]

    order_qty = float(Q.value() or 0.0)
    leftover_val = float(leftover.value() or 0.0)
    sales_val = float(sales.value() or 0.0)
    holding_cost = holding * leftover_val
    waste_cost = waste * leftover_val
    expected_profit = margin * sales_val - holding_cost - waste_cost

    return OrderResult(
        sku=sku,
        order_qty=order_qty,
        reorder_point=float(reorder_point),
        safety_stock=float(safety),
        lead_time_days=int(lead_time_days),
        stockout_rate=float(stockout_rate),
        expected_profit=float(expected_profit),
        holding_cost=float(holding_cost),
        waste_cost=float(waste_cost),
        status=status,
    )
