"""Streamlit dashboard: AI Dynamic Pricing & Order Simulator.

Covers:
* FR-9  : sidebar sliders for lead time and allowable stockout rate trigger
          recomputation of order quantity and ROI.
* FR-10 : Streamlit + Plotly dashboard with three blocks —
          (1) demand-forecast chart with confidence band,
          (2) optimal price / order suggestion,
          (3) financial impact (Before vs After).

Importing this module does NOT start a server: all Streamlit calls live inside
``main()`` guarded by ``if __name__ == "__main__"``.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when run via `streamlit run app.py`.
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from price_optimize import config  # noqa: E402
from price_optimize.data_gen import load_sales  # noqa: E402
from price_optimize.forecasting import backtest_metrics, forecast, train  # noqa: E402
from price_optimize.optimization import optimize_order, optimize_price  # noqa: E402
from price_optimize.roi import simulate_before_after  # noqa: E402


def build_forecast_figure(history: pd.DataFrame, fc: pd.DataFrame) -> go.Figure:
    """Block 1: demand-forecast line chart with a CI band (FR-3, FR-4, FR-10)."""
    fig = go.Figure()
    hist_tail = history.sort_values("date").tail(90)
    fig.add_trace(
        go.Scatter(
            x=hist_tail["date"], y=hist_tail["units_sold"],
            mode="lines", name="実績 / Actual", line=dict(color="#4b5563"),
        )
    )
    # CI band.
    fig.add_trace(
        go.Scatter(
            x=fc["date"], y=fc["yhat_upper"], mode="lines",
            line=dict(width=0), showlegend=False, hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc["date"], y=fc["yhat_lower"], mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(37,99,235,0.18)",
            name="信頼区間 / CI (10–90%)", hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc["date"], y=fc["yhat"], mode="lines",
            name="予測 / Forecast", line=dict(color="#2563eb", width=2.5),
        )
    )
    fig.update_layout(
        title="需要予測 / Demand Forecast", xaxis_title="Date",
        yaxis_title="Units", template="plotly_white", height=420,
    )
    return fig


def build_price_figure(price_res) -> go.Figure:
    """Block 2 helper: profit vs price curve (FR-5)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=price_res.price_grid, y=price_res.profit_grid,
                   mode="lines", name="Profit", line=dict(color="#16a34a"))
    )
    fig.add_vline(x=price_res.optimal_price, line_dash="dash", line_color="#16a34a")
    fig.add_vline(x=price_res.baseline_price, line_dash="dot", line_color="#9ca3af")
    fig.update_layout(
        title="価格 → 期待利益 / Price → Expected Profit",
        xaxis_title="Price", yaxis_title="Daily Profit",
        template="plotly_white", height=360,
    )
    return fig


def build_roi_figures(roi_res):
    """Block 3: line (cumulative profit) + bar (totals) charts (FR-8, FR-10)."""
    line = go.Figure()
    line.add_trace(
        go.Scatter(x=roi_res.daily["date"], y=roi_res.daily["cum_profit_before"],
                   mode="lines", name="Before (固定価格・実績発注)", line=dict(color="#9ca3af"))
    )
    line.add_trace(
        go.Scatter(x=roi_res.daily["date"], y=roi_res.daily["cum_profit_after"],
                   mode="lines", name="After (AI最適化)", line=dict(color="#2563eb", width=2.5))
    )
    line.update_layout(title="累積利益 / Cumulative Profit",
                       template="plotly_white", height=360,
                       xaxis_title="Date", yaxis_title="Cumulative Profit")

    bar = go.Figure()
    bar.add_trace(
        go.Bar(x=["Before", "After"],
               y=[roi_res.before_profit, roi_res.after_profit],
               marker_color=["#9ca3af", "#2563eb"],
               text=[f"{roi_res.before_profit:,.0f}", f"{roi_res.after_profit:,.0f}"],
               textposition="outside")
    )
    bar.update_layout(title="総利益比較 / Total Profit", template="plotly_white",
                      height=360, yaxis_title="Total Profit")
    return line, bar


def main() -> None:  # pragma: no cover - exercised by Streamlit at runtime only.
    import streamlit as st

    st.set_page_config(page_title="AI Dynamic Pricing & Order Simulator", layout="wide")
    st.title("AI動的プライシング・発注シミュレーター")
    st.caption("AI Dynamic Pricing & Order Simulator — forecast demand, optimise price & order, prove ROI.")

    # ---- Data source: sample (default) or user upload ----
    from price_optimize.data_gen import REQUIRED_SALES_COLUMNS, read_sales_csv

    st.sidebar.header("データソース / Data source")
    source = st.sidebar.radio(
        "入力データ / Input data",
        ["サンプルデータ / Sample", "CSVアップロード / Upload CSV"],
        help="自社の販売実績CSVをアップロードするか、同梱のサンプルで試せます。",
    )
    sample_df = load_sales()
    df = sample_df
    if source.startswith("CSV"):
        st.sidebar.download_button(
            "テンプレCSVを取得 / Download template",
            sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sales_template.csv", mime="text/csv",
            help="この列構成に合わせてアップロードしてください。",
        )
        st.sidebar.caption("必須列: " + ", ".join(REQUIRED_SALES_COLUMNS))
        uploaded = st.sidebar.file_uploader("売上CSV / Sales CSV", type="csv")
        if uploaded is None:
            st.info("CSVをアップロードするか、左で『サンプルデータ』を選んでください。"
                    " / Upload a CSV or pick 'Sample'.")
            st.stop()
        try:
            df = read_sales_csv(uploaded)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        st.sidebar.success(f"読込 / Loaded: {len(df):,} 行 / {df['sku'].nunique()} SKU")

    skus = sorted(df["sku"].unique())

    # ---- Sidebar controls (FR-9) ----
    st.sidebar.header("設定 / Controls")
    sku = st.sidebar.selectbox("製品 / Product", skus,
                               format_func=lambda s: f"{s} — {df[df['sku']==s]['product'].iloc[0]}")
    horizon = st.sidebar.slider("予測期間 / Horizon (days)", 7, 60, config.HORIZON)
    lead_time = st.sidebar.slider("リードタイム / Lead time (days)", 1, 21,
                                  config.COST.default_lead_time_days)
    stockout_rate = st.sidebar.slider("許容欠品率 / Allowable stockout rate",
                                      0.01, 0.30, config.COST.default_stockout_rate, step=0.01)

    prod_hist = df[df["sku"] == sku]

    with st.spinner("Training model & optimising..."):
        model = train(df, sku)
        # Economics come from the data (model.*), so any uploaded SKU works —
        # no dependency on the bundled product catalog.
        fc = forecast(model, horizon=horizon, future_price=model.base_price)
        metrics = backtest_metrics(df, sku)
        price_res = optimize_price(sku, base_demand=float(fc["yhat"].mean()),
                                   base_price=model.base_price, unit_cost=model.unit_cost,
                                   elasticity=model.elasticity)
        fc_after = forecast(model, horizon=horizon, future_price=price_res.optimal_price)
        order_res = optimize_order(fc_after, sku=sku, unit_price=price_res.optimal_price,
                                   unit_cost=model.unit_cost, lead_time_days=lead_time,
                                   stockout_rate=stockout_rate)
        roi_res = simulate_before_after(df, sku, model=model, horizon=horizon,
                                        lead_time_days=lead_time, stockout_rate=stockout_rate)

    # ---- Block 1: demand forecast (FR-10) ----
    st.subheader("① 需要予測 / Demand Forecast")
    c1, c2, c3 = st.columns(3)
    c1.metric("Backtest MAPE", f"{metrics['mape']:.1f}%")
    c2.metric("Backtest RMSE", f"{metrics['rmse']:.1f}")
    c3.metric("Avg forecast / day", f"{fc['yhat'].mean():.0f}")
    st.plotly_chart(build_forecast_figure(prod_hist, fc), use_container_width=True)

    # ---- Block 2: optimal price / order (FR-10) ----
    st.subheader("② 最適価格・発注提案 / Optimal Price & Order")
    cc1, cc2 = st.columns([1, 1])
    with cc1:
        st.metric("最適価格 / Optimal price", f"¥{price_res.optimal_price:,.0f}",
                  delta=f"{price_res.optimal_price - price_res.baseline_price:+,.0f}")
        st.metric("最適発注量 / Order qty", f"{order_res.order_qty:,.0f}")
        st.metric("発注点 / Reorder point", f"{order_res.reorder_point:,.0f}")
        st.write(f"安全在庫 / Safety stock: {order_res.safety_stock:,.0f} ・ "
                 f"LP status: **{order_res.status}** ・ 弾力性 / elasticity: {model.elasticity}")
    with cc2:
        st.plotly_chart(build_price_figure(price_res), use_container_width=True)

    # ---- Block 3: financial impact (FR-8, FR-10) ----
    st.subheader("③ 財務インパクト / Financial Impact (Before vs After)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Before 総利益", f"¥{roi_res.before_profit:,.0f}")
    m2.metric("After 総利益", f"¥{roi_res.after_profit:,.0f}")
    m3.metric("改善 / Improvement", f"¥{roi_res.improvement_amount:,.0f}",
              delta=f"{roi_res.improvement_pct:+.1f}%")
    line_fig, bar_fig = build_roi_figures(roi_res)
    g1, g2 = st.columns([2, 1])
    g1.plotly_chart(line_fig, use_container_width=True)
    g2.plotly_chart(bar_fig, use_container_width=True)

    st.caption("Synthetic data · reproducible (seed). Requirements: docs/requirements/ (FR-1..FR-10, NFR-1..NFR-3, FR-20..FR-22).")


if __name__ == "__main__":
    main()
