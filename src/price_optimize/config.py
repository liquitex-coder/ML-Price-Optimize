"""Project-wide constants.

Centralises the knobs used across data generation, forecasting, optimisation and
ROI simulation so the demo is reproducible (FR-20: fixed RNG seed) and easy to
tune.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility (FR-20)
# ---------------------------------------------------------------------------
SEED: int = 42

# ---------------------------------------------------------------------------
# Forecast horizon (FR-3): default 30 days.
# ---------------------------------------------------------------------------
HORIZON: int = 30

# Confidence interval quantiles (FR-4).
QUANTILE_LOWER: float = 0.1
QUANTILE_UPPER: float = 0.9

# History length for synthetic data (~2.5 years of daily data keeps tests fast).
HISTORY_DAYS: int = 900

# Paths
PACKAGE_ROOT: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PACKAGE_ROOT.parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
SALES_CSV: Path = DATA_DIR / "sales.csv"


@dataclass(frozen=True)
class Product:
    """Per-product economics and demand parameters."""

    sku: str
    name: str
    base_demand: float          # baseline daily units at the reference price
    base_price: float           # reference/list price
    unit_cost: float            # cost of goods per unit
    # FR-22: price -> demand elasticity. Negative => higher price lowers demand.
    elasticity: float
    weekly_amp: float           # weekly seasonality amplitude (fraction)
    yearly_amp: float           # yearly seasonality amplitude (fraction)
    trend: float                # daily multiplicative trend (e.g. 0.0002 = +0.02%/day)
    weather_sensitivity: float  # demand change per +1 std of temperature
    promo_lift: float           # multiplicative lift when promo flag is on
    min_price: float            # pricing search lower bound
    max_price: float            # pricing search upper bound


# A small product catalogue keeps the models small/fast.
PRODUCTS: list[Product] = [
    Product(
        sku="SKU-A",
        name="Sparkling Water 500ml",
        base_demand=120.0,
        base_price=150.0,
        unit_cost=80.0,
        elasticity=-1.6,
        weekly_amp=0.25,
        yearly_amp=0.30,
        trend=0.00025,
        weather_sensitivity=0.18,
        promo_lift=1.45,
        min_price=110.0,
        max_price=210.0,
    ),
    Product(
        sku="SKU-B",
        name="Premium Coffee Beans 200g",
        base_demand=60.0,
        base_price=980.0,
        unit_cost=520.0,
        elasticity=-1.1,
        weekly_amp=0.18,
        yearly_amp=0.15,
        trend=0.00010,
        weather_sensitivity=-0.10,
        promo_lift=1.30,
        min_price=780.0,
        max_price=1280.0,
    ),
    Product(
        sku="SKU-C",
        name="Seasonal Ice Cream",
        base_demand=80.0,
        base_price=320.0,
        unit_cost=140.0,
        elasticity=-1.9,
        weekly_amp=0.30,
        yearly_amp=0.55,
        trend=0.00015,
        weather_sensitivity=0.40,
        promo_lift=1.60,
        min_price=240.0,
        max_price=440.0,
    ),
]


@dataclass(frozen=True)
class CostParams:
    """Cost / service parameters for the ordering optimisation (FR-6, FR-7)."""

    holding_cost_per_unit_per_day: float = 1.2   # storage cost
    waste_cost_per_unit: float = 3.0             # spoilage / write-off cost
    default_lead_time_days: int = 3              # FR-9 slider default
    default_stockout_rate: float = 0.10          # FR-9 slider default (allowable)
    review_period_days: int = 30                 # planning window for an order


COST = CostParams()


def product_by_sku(sku: str) -> Product:
    for p in PRODUCTS:
        if p.sku == sku:
            return p
    raise KeyError(f"Unknown SKU: {sku}")


PRODUCT_SKUS: list[str] = [p.sku for p in PRODUCTS]
