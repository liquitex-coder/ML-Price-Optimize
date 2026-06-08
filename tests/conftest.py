import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from price_optimize import config  # noqa: E402
from price_optimize.data_gen import generate_sales  # noqa: E402


@pytest.fixture(scope="session")
def sales_df() -> pd.DataFrame:
    # Smaller history keeps the test suite fast while exercising every code path.
    return generate_sales(seed=config.SEED, history_days=540)


@pytest.fixture(scope="session")
def sku() -> str:
    return config.PRODUCT_SKUS[0]
