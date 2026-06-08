"""UI data-input path: users can upload their own sales CSV or use the sample.

Covers the validation/read helpers behind the sidebar data-source selector
(サンプル / アップロード). The Streamlit widgets themselves are exercised by
AppTest; here we lock the deterministic parsing/validation contract.

    # covers: FR-2   accept user sales data (price/inventory/weather/promo/units)
    # covers: NFR-2  sample data remains usable with no upload
"""
from __future__ import annotations

import io

import pandas as pd
import pytest

from price_optimize import data_gen


def _sample() -> pd.DataFrame:
    return data_gen.load_sales()


def test_sample_df_is_valid():
    # covers: NFR-2
    assert data_gen.validate_sales_df(_sample()) == []


def test_validate_reports_missing_columns():
    # covers: FR-2
    bad = _sample().drop(columns=["unit_cost", "elasticity"])
    assert set(data_gen.validate_sales_df(bad)) == {"unit_cost", "elasticity"}


def test_read_sales_csv_roundtrip_parses_dates():
    # covers: FR-2
    buf = io.StringIO()
    _sample().to_csv(buf, index=False)
    buf.seek(0)
    df = data_gen.read_sales_csv(buf)
    assert str(df["date"].dtype).startswith("datetime64")
    assert data_gen.validate_sales_df(df) == []


def test_read_sales_csv_raises_on_missing_columns():
    # covers: FR-2
    bad = _sample().drop(columns=["base_price"])
    buf = io.StringIO()
    bad.to_csv(buf, index=False)
    buf.seek(0)
    with pytest.raises(ValueError, match="base_price"):
        data_gen.read_sales_csv(buf)


def test_uploaded_data_is_catalog_independent():
    # covers: FR-2
    # An uploaded file may use SKUs absent from the bundled catalog; the pipeline
    # reads economics from the data, so training must not depend on config.PRODUCTS.
    from price_optimize import forecasting

    df = _sample().copy()
    df["sku"] = df["sku"].str.replace("SKU-", "CUSTOM-", regex=False)
    sku = sorted(df["sku"].unique())[0]
    model = forecasting.train(df, sku)
    assert model.base_price > 0 and model.unit_cost > 0
