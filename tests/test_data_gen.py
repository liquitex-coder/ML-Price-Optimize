"""Tests for synthetic data generation.

Traceability map:
* FR-2  : input columns (sales qty, price, inventory, weather, promo flag).
* FR-20 : reproducible from a fixed seed; generation script exists.
* FR-22 : price -> demand elasticity present in the generated data.
* NFR-1 : Python 3.10+.
* NFR-2 : synthetic data bundled / generated offline (no network).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from price_optimize import config
from price_optimize.data_gen import generate_sales, load_sales, write_sales


# covers: NFR-1
def test_python_version_supported():
    assert sys.version_info >= (3, 10)


# covers: FR-2
def test_required_input_columns_present(sales_df):
    required = {"units_sold", "price", "inventory", "weather", "promo"}
    assert required.issubset(set(sales_df.columns))
    assert sales_df["promo"].isin([0, 1]).all()
    assert (sales_df["units_sold"] >= 0).all()


# covers: FR-20
def test_reproducible_from_seed():
    a = generate_sales(seed=123, history_days=200)
    b = generate_sales(seed=123, history_days=200)
    pd.testing.assert_frame_equal(a, b)
    c = generate_sales(seed=999, history_days=200)
    assert not a.equals(c)


# covers: FR-20
def test_generation_script_exists():
    assert (ROOT / "scripts" / "generate_data.py").exists()


# covers: NFR-2
def test_offline_load_and_write(tmp_path):
    out = tmp_path / "sales.csv"
    df = write_sales(path=out, seed=config.SEED)
    assert out.exists()
    reloaded = load_sales(path=out)
    assert len(reloaded) == len(df)
    # All SKUs from config are represented.
    assert set(df["sku"].unique()) == set(config.PRODUCT_SKUS)


# covers: FR-22
def test_price_elasticity_in_data(sales_df):
    # Higher price should correlate with lower units within a product, holding
    # promo off (the elasticity coefficient is also stored as a column).
    assert "elasticity" in sales_df.columns
    assert (sales_df["elasticity"] < 0).all()
    sub = sales_df[(sales_df["sku"] == config.PRODUCT_SKUS[0]) & (sales_df["promo"] == 0)]
    corr = np.corrcoef(sub["price"], sub["units_sold"])[0, 1]
    assert corr < 0  # price up -> demand down
