"""Synthetic sales data generation.

Covers:
* FR-2  : produces daily sales qty, price, inventory, weather and promo flag.
* FR-20 : reproducible from a fixed RNG seed; a CLI script (scripts/generate_data.py)
          regenerates the committed sample.
* FR-22 : price -> demand elasticity is baked into the generator so that higher
          prices reduce realised quantity (the same coefficient the forecaster
          and optimiser reason about).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .config import Product


def _demand_for_day(
    product: Product,
    day_index: int,
    day_of_week: int,
    day_of_year: int,
    price: float,
    temp_z: float,
    promo: int,
    rng: np.random.Generator,
) -> float:
    """Expected demand for one product on one day given the drivers.

    The multiplicative structure mirrors the features the LightGBM model learns:
    trend * weekly * yearly * weather * promo * price-elasticity.
    """
    base = product.base_demand

    # Multiplicative trend over time.
    trend = (1.0 + product.trend) ** day_index

    # Weekly seasonality (weekend uplift for most retail items).
    weekly = 1.0 + product.weekly_amp * np.sin(2 * np.pi * (day_of_week + 1) / 7.0)

    # Yearly seasonality.
    yearly = 1.0 + product.yearly_amp * np.sin(2 * np.pi * day_of_year / 365.25)

    # Weather effect (temp_z is a standardised temperature).
    weather = 1.0 + product.weather_sensitivity * temp_z

    # Promotion lift.
    promo_factor = product.promo_lift if promo else 1.0

    # FR-22: constant-elasticity price response. demand ∝ (price/base_price)^elasticity
    price_factor = (price / product.base_price) ** product.elasticity

    mean = base * trend * max(weekly, 0.1) * max(yearly, 0.1) * max(weather, 0.1)
    mean *= promo_factor * price_factor

    # Negative-binomial-ish noise via Poisson with gamma-distributed rate.
    mean = max(mean, 0.0)
    if mean <= 0:
        return 0.0
    noisy = rng.poisson(mean)
    return float(noisy)


def generate_sales(seed: int = config.SEED, history_days: int = config.HISTORY_DAYS) -> pd.DataFrame:
    """Generate a tidy daily sales DataFrame for all products.

    Returns columns:
        date, sku, product, price, promo, temperature, temp_z, weather,
        units_sold, inventory, unit_cost, base_price, elasticity.
    """
    rng = np.random.default_rng(seed)

    start = pd.Timestamp("2022-01-01")
    dates = pd.date_range(start, periods=history_days, freq="D")

    # Shared exogenous weather series (seasonal temperature + noise), reused per SKU.
    doy = dates.dayofyear.to_numpy()
    seasonal_temp = 15.0 + 12.0 * np.sin(2 * np.pi * (doy - 100) / 365.25)
    temperature = seasonal_temp + rng.normal(0.0, 2.5, size=history_days)
    temp_z = (temperature - temperature.mean()) / temperature.std()
    weather_label = np.where(
        temperature >= 25, "hot",
        np.where(temperature <= 5, "cold", "mild"),
    )

    rows = []
    for product in config.PRODUCTS:
        # Promotions: ~12% of days, occasionally clustered.
        promo_flags = (rng.random(history_days) < 0.12).astype(int)

        # Daily price: list price with small day-to-day variation plus promo discounts.
        price_noise = rng.normal(0.0, product.base_price * 0.02, size=history_days)
        prices = product.base_price + price_noise
        prices = np.where(promo_flags == 1, prices * rng.uniform(0.82, 0.92, size=history_days), prices)
        prices = np.clip(prices, product.min_price, product.max_price)

        inventory = product.base_demand * rng.uniform(8, 14)  # opening stock

        for i, date in enumerate(dates):
            qty = _demand_for_day(
                product,
                day_index=i,
                day_of_week=int(date.dayofweek),
                day_of_year=int(date.dayofyear),
                price=float(prices[i]),
                temp_z=float(temp_z[i]),
                promo=int(promo_flags[i]),
                rng=rng,
            )

            # Track inventory: random replenishment, never below zero (FR-21 friendly).
            if inventory < product.base_demand * 3:
                inventory += product.base_demand * rng.uniform(5, 9)
            sold = min(qty, inventory)
            inventory = max(inventory - sold, 0.0)

            rows.append(
                {
                    "date": date,
                    "sku": product.sku,
                    "product": product.name,
                    "price": round(float(prices[i]), 2),
                    "promo": int(promo_flags[i]),
                    "temperature": round(float(temperature[i]), 2),
                    "temp_z": round(float(temp_z[i]), 4),
                    "weather": str(weather_label[i]),
                    "units_sold": int(qty),
                    "inventory": round(float(inventory), 1),
                    "unit_cost": product.unit_cost,
                    "base_price": product.base_price,
                    "elasticity": product.elasticity,
                }
            )

    df = pd.DataFrame(rows)
    df = df.sort_values(["sku", "date"]).reset_index(drop=True)
    return df


def write_sales(path=config.SALES_CSV, seed: int = config.SEED) -> pd.DataFrame:
    """Generate and persist the sample CSV used for an instant offline run (FR-20, NFR-2)."""
    df = generate_sales(seed=seed)
    path = config.Path(path) if not hasattr(path, "parent") else path
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_sales(path=config.SALES_CSV) -> pd.DataFrame:
    """Load the committed sample, generating it on the fly if it is missing."""
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return write_sales(path)
    df = pd.read_csv(path, parse_dates=["date"])
    return df


# --- User-supplied data (UI upload) -----------------------------------------
# Columns a user-uploaded sales CSV must carry. `promo`, `temp_z`, `temperature`,
# `weather` and `inventory` are optional (the pipeline fills sensible defaults),
# so they are intentionally not required. Per-product economics (unit_cost /
# base_price / elasticity) are read from the data itself, so an uploaded file
# may use any SKUs — it is not tied to the bundled catalog.
REQUIRED_SALES_COLUMNS: tuple[str, ...] = (
    "date", "sku", "product", "price", "units_sold", "unit_cost",
    "base_price", "elasticity",
)


def validate_sales_df(df: pd.DataFrame) -> list[str]:
    """Return the required columns missing from ``df`` (empty list = valid)."""
    return [c for c in REQUIRED_SALES_COLUMNS if c not in df.columns]


def read_sales_csv(source) -> pd.DataFrame:
    """Parse a user-uploaded sales CSV (path or file-like) with date coercion.

    Raises ``ValueError`` listing any missing required columns so the UI can show
    a precise, actionable message instead of a deep stack trace.
    """
    df = pd.read_csv(source)
    missing = validate_sales_df(df)
    if missing:
        raise ValueError(
            "アップロードされたCSVに必須列がありません / Missing required columns: "
            + ", ".join(missing)
        )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df
