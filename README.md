# AI Dynamic Pricing & Order Simulator (ML-Price-Optimize)

> Forecast future demand from sales history and external drivers (seasonality,
> trend, weather, promotions), then compute the **profit-maximising dynamic price
> and optimal order quantity**. The demo **proves the ROI in monetary terms** of
> moving from gut-feel pricing/ordering to a data-driven, ML-based approach.

日本語版（主対象）: [README.ja.md](README.ja.md)

---

## Value proposition

| | Before | After (this demo) |
|---|---|---|
| Price | Flat fixed price | **Dynamic optimal price** from demand elasticity |
| Ordering | Gut-feel, history-average | **Mathematical optimisation (PuLP LP)** reorder point + qty |
| Outcome | Stockouts, overstock, lost margin | Stockout risk capped while profit is maximised |

The dashboard's *Financial Impact* block shows the **difference in total profit
(improvement amount + %)** between Before and After as line + bar charts.

---

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

A bundled synthetic `data/sales.csv` lets it run **offline immediately after
`git clone`** (NFR-2). Regenerate the data with:

```bash
python scripts/generate_data.py --seed 42
```

Run the tests:

```bash
python -m pytest -q
```

---

## Architecture

```
                +------------------------+
   synthetic    |  data_gen.py (FR-2,20,22)
  sales.csv  -->|  trend+seasonality+    |
                |  weather+promo+price   |
                |  elasticity            |
                +-----------+------------+
                            |
              +-------------v--------------+
              | forecasting.py (FR-1,3,4,22)|
              | LightGBM lag/calendar feats |
              | quantile regr. (10/50/90%)  |
              | backtest: MAPE/RMSE (NFR-3) |
              +-------------+--------------+
                            |  forecast (lower/median/upper)
              +-------------v--------------+
              | optimization.py (FR-5,6,7) |
              | - price opt (elasticity)   |
              | - order opt (PuLP LP)      |
              +-------------+--------------+
                            |
              +-------------v--------------+
              |     roi.py (FR-8)          |
              | Before vs After profit     |
              +-------------+--------------+
                            |
              +-------------v--------------+
              |  app.py (FR-9,10)          |
              | Streamlit + Plotly, 3 blocks|
              | sliders: lead time/stockout |
              +----------------------------+
```

Three dashboard blocks (FR-10):
1. **Demand forecast chart** with a confidence band (FR-3, FR-4)
2. **Optimal price & order suggestion** — price→profit curve, reorder point,
   safety stock, LP status (FR-5, FR-6, FR-7)
3. **Financial impact** — cumulative profit (line) + total profit (bar) for
   Before vs After (FR-8)

Sidebar **lead time** and **allowable stockout rate** sliders trigger instant
recomputation (FR-9).

---

## How the synthetic data works (FR-2 / FR-20 / FR-22)

`src/price_optimize/data_gen.py` multiplies per-product daily demand from:

- a gentle multiplicative **trend**,
- **weekly + yearly seasonality** (sine waves),
- a **weather effect** (sensitivity to standardised temperature — ice cream up
  in heat, coffee down),
- a **promotion lift** when the promo flag is on,
- **price elasticity**: `demand ∝ (price / base_price) ^ elasticity` (FR-22).

It is **fully reproducible** from a fixed RNG seed (default 42, FR-20); Poisson
noise adds realism. Columns: `date, sku, product, price, promo, temperature,
temp_z, weather, units_sold, inventory, unit_cost, base_price, elasticity`.

---

## Forecasting (FR-1 / FR-3 / FR-4 / NFR-3)

- **LightGBM** is the default (Prophet is not used in this environment).
- Features: price, promo, temperature, day-of-week, month, week, intra-year
  position (sin/cos), trend index, plus **lag features** (1/7/14/28 days) and
  rolling means (7/28 days).
- **Quantile regression** (α = 0.1 / 0.5 / 0.9) yields a lower/median/upper
  confidence interval in one pass (FR-4).
- Default horizon is **30 days**, per product, daily (FR-3).
- `backtest_metrics()` holds out the tail and reports **MAPE / RMSE** (NFR-3).

---

## Optimisation (FR-5 / FR-6 / FR-7)

- **Pricing (FR-5):** maximise `(p - cost) × demand(p)` over the price band
  using the constant-elasticity demand model.
- **Ordering (FR-6, FR-7):** formulated as a **PuLP linear program**.
  - Objective: profit = margin·sales − holding·leftover − waste·leftover
  - Constraints: cover lead-time demand + safety stock (`z·σ·√L` from the
    allowable stockout rate)
  - Returns solver `status` = **Optimal**.
- Tightening the allowable stockout rate raises safety stock and the reorder
  point; a longer lead time raises the reorder point.

---

## Edge cases (FR-21)

Zero demand, zero inventory, and missing price do **not** crash the app or
pipeline — verified in `tests/test_edgecases.py`.

---

## Requirements traceability

Machine-readable requirement anchors live in [`docs/requirements/`](docs/requirements/):
- [`A_requirements.md`](docs/requirements/A_requirements.md) — FR-1..FR-10, NFR-1..NFR-3
- [`B_acceptance.md`](docs/requirements/B_acceptance.md) — adds FR-20, FR-21, FR-22

Each test file opens with a traceability map and tags every anchor with a
`# covers: FR-x` / `# covers: NFR-x` marker.

| Req | Implementation | Test |
|---|---|---|
| FR-1 LightGBM forecast | `forecasting.train` | `test_forecasting.py` |
| FR-2 input data | `data_gen.generate_sales` | `test_data_gen.py` |
| FR-3 30-day forecast | `forecasting.forecast` | `test_forecasting.py` |
| FR-4 confidence interval | quantile regression | `test_forecasting.py` |
| FR-5 dynamic price | `optimization.optimize_price` | `test_optimization.py` |
| FR-6 reorder point | `optimization.optimize_order` | `test_optimization.py` |
| FR-7 PuLP LP | `optimization.optimize_order` | `test_optimization.py` |
| FR-8 ROI compare | `roi.simulate_before_after` | `test_roi.py` |
| FR-9 slider recompute | `app.py` / `roi` | `test_roi.py`, `test_edgecases.py` |
| FR-10 3-block dashboard | `app.py` | `test_edgecases.py` |
| NFR-1/2/3 | Python 3.11 / bundled data / backtest | all tests |
| FR-20/21/22 | fixed seed / robustness / elasticity | all tests |

---

## Project layout

```
ML-Price-Optimize/
  app.py                              # Streamlit dashboard
  scripts/generate_data.py            # synthetic data CLI
  data/sales.csv                      # bundled sample
  src/price_optimize/
    config.py  data_gen.py  forecasting.py  optimization.py  roi.py
  tests/                              # pytest (covers every anchor)
  docs/requirements/                 # A/B requirement docs
```

License: MIT
