"""price_optimize: AI Dynamic Pricing & Order Simulator.

A decision-maker demo that forecasts demand and computes the optimal price and
order quantity, proving ROI versus a naive baseline. See docs/requirements/ for
the machine-readable requirements (FR-1..FR-10, NFR-1..NFR-3, FR-20..FR-22).
"""

from . import config, data_gen, forecasting, optimization, roi

__all__ = ["config", "data_gen", "forecasting", "optimization", "roi"]
__version__ = "0.1.0"
