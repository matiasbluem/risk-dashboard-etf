"""
Risk Analytics Dashboard
========================
A professional-grade portfolio risk analysis tool for finance professionals.
Calculates VaR, drawdowns, rolling volatility, and Monte Carlo simulations
using historical market data from Yahoo Finance.

Layout: Fully static — all controls visible inline (no collapsible sidebar).
Author: Portfolio Risk Analytics
"""

import streamlit as st
import pandas as pd
import numpy as np

# ── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="Portfolio Risk Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from utils.data_loader import load_price_data, get_available_assets, ASSET_UNIVERSE
from utils.risk_metrics import (
    compute_daily_returns,
    compute_portfolio_returns,
    compute_historical_var,
    compute_parametric_var,
    compute_max_drawdown,
    compute_rolling_volatility,
    compute_correlation_matrix,
    compute_portfolio_value,
    compute_drawdown_series,
    compute_skew_kurtosis,
    compute_sortino_ratio,
    compute_calmar_ratio,
    compute_component_var,
)
from utils.monte_carlo import run_monte_carlo
from utils.export import export_csv_report, export_pdf_report
from components.charts import (
    plot_portfolio_value,
    plot_drawdown,
    plot_var_histogram,
    plot_rolling_volatility,
    plot_correlation_heatmap,
    plot_monte_carlo,
)

# ── Custom CSS — Bloomberg-lite institutional dark theme ─────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

  :root {
    --bg-primary:   #0d1117;
    --bg-secondary: #161b22;
    --bg-card:      #1c2128;
    --border:       #30363d;
    --text-primary: #e6edf3;
    --text-muted:   #8b949e;
    --accent:       #1f6feb;
    --accent-light: #388bfd;
    --green:        #3fb950;
    --red:          #f85149;
    --amber:        #d29922;
  }

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary);
  }

  /* ── Hide sidebar toggle & default sidebar ── */
  [data-testid="collapsedControl"] { display: none !important; }
  [data-testid="stSidebar"]        { display: none !important; }
  section[data-testid="stSidebarContent"] { display: none !important; }

  /* ── Main container ── */
  .block-container {
    padding: 1.5rem 2.5rem !important;
    max-width: 1600px !important;
  }

  /* ── Header ── */
  .dash-header {
    padding: 0.75rem 0 1rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
    display: flex;
    align-items: baseline;
    gap: 1.5rem;
  }
  .dash-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.25rem;
    font-weight: 500;
    letter-spacing: 0.05em;
    color: var(--text-primary);
    margin: 0;
  }
  .dash-subtitle {
    font-size: 0.7rem;
    color: var(--text-muted);
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: 0.08em;
  }

  /* ── Section labels ── */
  .section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text-muted);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.4rem;
    margin: 1.5rem 0 0.9rem 0;
  }

  /* ── KPI metric cards ── */
  .metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.5rem;
  }
  .metric-label {
    font-size: 0.62rem;
    color: var(--text-muted);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    font-family: 'IBM Plex Mono', monospace;
    margin-bottom: 0.25rem;
  }
  .metric-value {
    font-size: 1.45rem;
    font-weight: 600;
    font-family: 'IBM Plex Mono', monospace;
  }
  .metric-green  { color: var(--green); }
  .metric-red    { color: var(--red); }
  .metric-blue   { color: var(--accent-light); }
  .metric-amber  { color: var(--amber); }
  .metric-white  { color: var(--text-primary); }

  /* ── Config panel (replaces sidebar) ── */
  .config-panel {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 1rem 1.25rem;
    margin-bottom: 1.25rem;
  }
  .config-panel-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
    margin-bottom: 0.9rem;
  }

  /* ── Chart containers ── */
  .chart-container {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.75rem;
    margin-bottom: 0.75rem;
  }

  /* ── Streamlit widget label overrides ── */
  label[data-testid="stWidgetLabel"] p,
  .stMultiSelect label,
  .stNumberInput label,
  .stSelectbox label,
  .stSlider label,
  .stDateInput label {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.7rem !important;
    color: var(--text-muted) !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
  }

  /* ── Input fields ── */
  .stTextInput input, .stNumberInput input {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-primary) !important;
    font-family: 'IBM Plex Mono', monospace !important;
  }
  .stSelectbox div[data-baseweb="select"] > div {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
  }

  /* ── Dataframe ── */
  .stDataFrame { border: 1px solid var(--border) !important; border-radius: 6px; }

  /* ── Download buttons ── */
  .stDownloadButton > button {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-muted) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.06em !important;
  }
  .stDownloadButton > button:hover {
    border-color: var(--accent-light) !important;
    color: var(--accent-light) !important;
  }

  /* ── Run button ── */
  .stButton > button[kind="primary"] {
    background: var(--accent) !important;
    border: none !important;
    color: white !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.08em !important;
    padding: 0.6rem 1.5rem !important;
    border-radius: 4px !important;
  }

  /* ── Weight sum status bar ── */
  .weight-status {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    padding: 0.3rem 0;
  }

  /* ── Divider ── */
  hr { border-color: var(--border) !important; }

  /* ── Hide Streamlit chrome ── */
  #MainMenu { visibility: hidden; }
  footer     { visibility: hidden; }
  header     { visibility: hidden; }

  /* ── Tab styling ── */
  .stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
  }
  .stTabs [data-baseweb="tab"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: var(--text-muted) !important;
    background: transparent !important;
    padding: 0.5rem 1rem !important;
    border: none !important;
  }
  .stTabs [aria-selected="true"] {
    color: var(--text-primary) !important;
    border-bottom: 2px solid var(--accent-light) !important;
  }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="dash-header">
  <span class="dash-title">PORTFOLIO RISK ANALYTICS</span>
  <span class="dash-subtitle">HISTORICAL · VAR · MONTE CARLO · DRAWDOWN</span>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION PANEL  (replaces the sidebar — fully static/visible)
# ═══════════════════════════════════════════════════════════════════════════════
from datetime import date, timedelta

universe = get_available_assets()

DEFAULT_ASSETS  = ["XEQT.TO", "VFV.TO", "XIU.TO", "ZEB.TO", "TD.TO", "RY.TO"]
DEFAULT_WEIGHTS = {
    "XEQT.TO": 25.0, "VFV.TO": 20.0, "XIU.TO": 15.0,
    "ZEB.TO": 15.0,  "TD.TO":  15.0,  "RY.TO":  10.0,
}

st.markdown('<div class="section-header">PORTFOLIO CONFIGURATION</div>', unsafe_allow_html=True)

with st.container():
    # Row 1: Asset selection + Date range
    col_assets, col_dates = st.columns([3, 2])

    with col_assets:
        selected_assets = st.multiselect(
            "Assets",
            options=list(universe.keys()),
            default=DEFAULT_ASSETS,
            format_func=lambda t: f"{t}  —  {universe[t]}",
            help="Choose 1–10 assets.",
        )

    with col_dates:
        dcol1, dcol2 = st.columns(2)
        with dcol1:
            start_date = st.date_input(
                "Start Date",
                value=date.today() - timedelta(days=365 * 7),
                min_value=date(2005, 1, 1),
                max_value=date.today() - timedelta(days=90),
            )
        with dcol2:
            end_date = st.date_input(
                "End Date",
                value=date.today(),
                min_value=date(2005, 1, 1),
                max_value=date.today(),
            )

    # Row 2: Weights
    if selected_assets:
        st.markdown(
            '<p style="font-family:\'IBM Plex Mono\',monospace;font-size:0.62rem;'
            'color:var(--text-muted);letter-spacing:0.1em;text-transform:uppercase;'
            'margin-bottom:0.4rem;margin-top:0.6rem">Portfolio Weights (%)</p>',
            unsafe_allow_html=True,
        )
        n = len(selected_assets)
        weight_cols = st.columns(min(n, 6))
        weights: dict[str, float] = {}
        for i, ticker in enumerate(selected_assets):
            with weight_cols[i % 6]:
                default_w = float(DEFAULT_WEIGHTS.get(ticker, round(100.0 / n, 1)))
                weights[ticker] = st.number_input(
                    label=ticker,
                    min_value=0.0,
                    max_value=100.0,
                    value=default_w,
                    step=1.0,
                    format="%.1f",
                    key=f"w_{ticker}",
                )

        total_w = sum(weights.values())
        if abs(total_w - 100.0) > 0.5:
            wcolor, wmsg = "#f85149", f"⚠  Sum = {total_w:.1f}%  (will be normalised to 100%)"
        else:
            wcolor, wmsg = "#3fb950", f"✓  Sum = {total_w:.1f}%"
        st.markdown(
            f'<p class="weight-status" style="color:{wcolor}">{wmsg}</p>',
            unsafe_allow_html=True,
        )
    else:
        weights = {}

    # Row 3: Risk parameters
    st.markdown(
        '<p style="font-family:\'IBM Plex Mono\',monospace;font-size:0.62rem;'
        'color:var(--text-muted);letter-spacing:0.1em;text-transform:uppercase;'
        'margin-bottom:0.4rem;margin-top:0.75rem">Risk Parameters</p>',
        unsafe_allow_html=True,
    )
    p1, p2, p3, p4, p5 = st.columns(5)

    with p1:
        conf_levels = st.multiselect(
            "Confidence Levels",
            options=[0.90, 0.95, 0.99],
            default=[0.95, 0.99],
            format_func=lambda x: f"{int(x*100)}%",
        )
        if not conf_levels:
            conf_levels = [0.95]

    with p2:
        rolling_window = st.selectbox(
            "Rolling Vol Window",
            options=[21, 30, 63, 90, 126],
            index=1,
            format_func=lambda x: f"{x} days",
        )

    with p3:
        initial_capital = st.number_input(
            "Initial Capital ($)",
            min_value=10_000,
            max_value=100_000_000,
            value=100_000,
            step=10_000,
            format="%d",
        )

    with p4:
        mc_simulations = st.select_slider(
            "MC Paths",
            options=[250, 500, 1_000, 2_000, 5_000],
            value=1_000,
        )

    with p5:
        mc_horizon = st.selectbox(
            "MC Horizon",
            options=[21, 63, 126, 252],
            index=2,
            format_func=lambda x: {21: "1 month", 63: "3 months",
                                    126: "6 months", 252: "1 year"}[x],
        )

st.markdown('<hr style="margin: 0.5rem 0 1rem 0">', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# GUARD: need at least one asset
# ═══════════════════════════════════════════════════════════════════════════════
if not selected_assets:
    st.info("Select at least one asset above to run the analysis.")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════
with st.spinner("Loading historical price data from Yahoo Finance…"):
    prices = load_price_data(selected_assets, str(start_date), str(end_date))

if prices is None or prices.empty:
    st.error("Could not retrieve price data. Check your internet connection or try different dates.")
    st.stop()

available   = [a for a in selected_assets if a in prices.columns]
weights_arr = np.array([weights.get(a, 0.0) for a in available], dtype=float)
if weights_arr.sum() == 0:
    st.error("All weights are zero — please adjust the weight inputs above.")
    st.stop()
weights_arr /= weights_arr.sum()


# ═══════════════════════════════════════════════════════════════════════════════
# RISK CALCULATIONS
# ═══════════════════════════════════════════════════════════════════════════════
returns      = compute_daily_returns(prices[available])
port_returns = compute_portfolio_returns(returns, weights_arr)
port_values  = compute_portfolio_value(port_returns, initial_capital)
drawdown_ser = compute_drawdown_series(port_values)
max_dd       = compute_max_drawdown(port_values)
roll_vol     = compute_rolling_volatility(port_returns, rolling_window)
corr_matrix  = compute_correlation_matrix(returns)

var_results = {}
for cl in conf_levels:
    var_results[cl] = {
        "historical": compute_historical_var(port_returns, cl),
        "parametric": compute_parametric_var(port_returns, cl),
    }

ann_vol    = port_returns.std() * np.sqrt(252)
ann_return = port_returns.mean() * 252
sharpe     = ann_return / ann_vol if ann_vol > 0 else float("nan")
total_ret  = (port_values.iloc[-1] / port_values.iloc[0] - 1)
skew, kurt = compute_skew_kurtosis(port_returns)
sortino    = compute_sortino_ratio(port_returns)
calmar     = compute_calmar_ratio(ann_return, max_dd)


# ═══════════════════════════════════════════════════════════════════════════════
# KPI STRIP
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">KEY METRICS</div>', unsafe_allow_html=True)

primary_cl = max(conf_levels)

def kpi(col, label, value, css_class="metric-white"):
    col.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value {css_class}">{value}</div>
    </div>""", unsafe_allow_html=True)

k1, k2, k3, k4, k5, k6, k7, k8 = st.columns(8)
kpi(k1, "Total Return",      f"{total_ret:+.1%}",
    "metric-green" if total_ret >= 0 else "metric-red")
kpi(k2, "Ann. Return",       f"{ann_return:+.1%}",
    "metric-green" if ann_return >= 0 else "metric-red")
kpi(k3, "Ann. Volatility",   f"{ann_vol:.2%}",    "metric-amber")
kpi(k4, "Sharpe Ratio",      f"{sharpe:.2f}",
    "metric-green" if sharpe >= 1 else ("metric-amber" if sharpe >= 0 else "metric-red"))
kpi(k5, "Sortino Ratio",     f"{sortino:.2f}" if not np.isnan(sortino) else "N/A",
    "metric-green" if (not np.isnan(sortino) and sortino >= 1) else "metric-amber")
kpi(k6, "Max Drawdown",      f"{max_dd:.2%}",     "metric-red")
kpi(k7, f"Hist VaR ({int(primary_cl*100)}%)",
    f"{var_results[primary_cl]['historical']:.2%}", "metric-blue")
kpi(k8, f"Para VaR ({int(primary_cl*100)}%)",
    f"{var_results[primary_cl]['parametric']:.2%}", "metric-blue")


# ═══════════════════════════════════════════════════════════════════════════════
# ROW 1: Portfolio value + Drawdown
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">PORTFOLIO PERFORMANCE</div>', unsafe_allow_html=True)

r1a, r1b = st.columns([3, 2])
with r1a:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.plotly_chart(plot_portfolio_value(port_values, initial_capital), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with r1b:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.plotly_chart(plot_drawdown(drawdown_ser), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ROW 2: VaR histogram + Rolling volatility
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">RISK DISTRIBUTION & VOLATILITY</div>', unsafe_allow_html=True)

r2a, r2b = st.columns(2)
with r2a:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.plotly_chart(plot_var_histogram(port_returns, var_results, conf_levels), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with r2b:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.plotly_chart(plot_rolling_volatility(roll_vol, rolling_window), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# CORRELATION MATRIX
# ═══════════════════════════════════════════════════════════════════════════════
if len(available) > 1:
    st.markdown('<div class="section-header">CORRELATION MATRIX</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.plotly_chart(plot_correlation_heatmap(corr_matrix), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MONTE CARLO SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">MONTE CARLO SIMULATION</div>', unsafe_allow_html=True)

with st.spinner(f"Running {mc_simulations:,} Monte Carlo paths…"):
    mc_paths, mc_var_dist = run_monte_carlo(
        port_returns, mc_simulations, mc_horizon, initial_capital
    )

mc_col1, mc_col2 = st.columns([3, 2])

with mc_col1:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.plotly_chart(plot_monte_carlo(mc_paths, initial_capital, mc_horizon), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with mc_col2:
    mc_p5   = np.percentile(mc_var_dist, 5)
    mc_p1   = np.percentile(mc_var_dist, 1)
    mc_med  = np.median(mc_var_dist)
    mc_mean = np.mean(mc_var_dist)

    st.markdown(f"""
    <div class="metric-card" style="margin-top:0">
      <div class="metric-label">SIMULATION PARAMETERS</div>
      <div style="font-family:'IBM Plex Mono',monospace;font-size:0.8rem;color:var(--text-muted);line-height:2.1">
        Paths &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; {mc_simulations:,}<br>
        Horizon &nbsp;&nbsp;&nbsp; {mc_horizon} trading days<br>
        Method &nbsp;&nbsp;&nbsp;&nbsp; Bootstrap resampling<br>
        Seed &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 42 (reproducible)
      </div>
    </div>
    <div class="metric-card">
      <div class="metric-label">PROJECTED VaR — {mc_horizon}-DAY HORIZON</div>
      <div style="font-family:'IBM Plex Mono',monospace;font-size:0.8rem;line-height:2.2">
        <span style="color:var(--text-muted)">95th pctile loss &nbsp;</span>
        <span style="color:var(--red)">{mc_p5:.2%}</span><br>
        <span style="color:var(--text-muted)">99th pctile loss &nbsp;</span>
        <span style="color:var(--red)">{mc_p1:.2%}</span><br>
        <span style="color:var(--text-muted)">Median outcome &nbsp;&nbsp;</span>
        <span style="color:var(--green)">{mc_med:+.2%}</span><br>
        <span style="color:var(--text-muted)">Mean outcome &nbsp;&nbsp;&nbsp;&nbsp;</span>
        <span style="color:var(--green)">{mc_mean:+.2%}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# DETAILED METRICS TABLE
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">DETAILED METRICS</div>', unsafe_allow_html=True)

tab_port, tab_assets = st.tabs(["Portfolio Metrics", "Per-Asset Breakdown"])

with tab_port:
    rows = {
        "Total Return":           f"{total_ret:+.4%}",
        "Annualised Return":      f"{ann_return:+.4%}",
        "Annualised Volatility":  f"{ann_vol:.4%}",
        "Sharpe Ratio":           f"{sharpe:.4f}",
        "Sortino Ratio":          f"{sortino:.4f}" if not np.isnan(sortino) else "N/A",
        "Calmar Ratio":           f"{calmar:.4f}"  if not np.isnan(calmar) else "N/A",
        "Maximum Drawdown":       f"{max_dd:.4%}",
        "Return Skewness":        f"{skew:.4f}",
        "Excess Kurtosis":        f"{kurt:.4f}",
    }
    for cl in sorted(conf_levels):
        h = var_results[cl]["historical"]
        p = var_results[cl]["parametric"]
        rows[f"Historical VaR ({int(cl*100)}%)"] = f"{h:.4%}"
        rows[f"Parametric VaR ({int(cl*100)}%)"] = f"{p:.4%}"
        rows[f"Hist VaR $ (100k, {int(cl*100)}%)"] = f"${h * 100_000:,.0f}"
        rows[f"Para VaR $ (100k, {int(cl*100)}%)"] = f"${p * 100_000:,.0f}"

    df_summary = pd.DataFrame(
        list(rows.items()), columns=["Metric", "Value"]
    ).set_index("Metric")
    st.dataframe(df_summary, use_container_width=True)

with tab_assets:
    comp_var  = compute_component_var(returns, weights_arr, primary_cl)
    rows_list = []
    for ticker, w in zip(available, weights_arr):
        r     = returns[ticker].dropna()
        a_ret = r.mean() * 252
        a_vol = r.std() * np.sqrt(252)
        a_shr = a_ret / a_vol if a_vol > 0 else float("nan")
        h_var = compute_historical_var(r, primary_cl)
        p_var = compute_parametric_var(r, primary_cl)
        c_var = comp_var.get(ticker, float("nan"))
        rows_list.append({
            "Ticker":                              ticker,
            "Weight":                              f"{w:.2%}",
            "Ann. Return":                         f"{a_ret:+.2%}",
            "Ann. Volatility":                     f"{a_vol:.2%}",
            "Sharpe":                              f"{a_shr:.2f}" if not np.isnan(a_shr) else "N/A",
            f"Hist VaR ({int(primary_cl*100)}%)":  f"{h_var:.3%}",
            f"Para VaR ({int(primary_cl*100)}%)":  f"{p_var:.3%}",
            f"Component VaR ({int(primary_cl*100)}%)": f"{c_var:.3%}" if not np.isnan(c_var) else "N/A",
        })
    st.dataframe(pd.DataFrame(rows_list).set_index("Ticker"), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# EXPORT
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">EXPORT REPORT</div>', unsafe_allow_html=True)

ex1, ex2, _spacer = st.columns([1, 1, 5])

with ex1:
    csv_data = export_csv_report(
        port_values, port_returns, drawdown_ser,
        roll_vol, returns, var_results, conf_levels,
        ann_vol, ann_return, sharpe, max_dd, total_ret,
    )
    st.download_button(
        label="Export CSV",
        data=csv_data,
        file_name="risk_report.csv",
        mime="text/csv",
        use_container_width=True,
    )

with ex2:
    pdf_data = export_pdf_report(
        available, weights_arr, var_results, conf_levels,
        ann_vol, ann_return, sharpe, max_dd, total_ret,
        str(start_date), str(end_date), initial_capital,
    )
    st.download_button(
        label="Export PDF",
        data=pdf_data,
        file_name="risk_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )


# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<hr style="margin-top:2rem">
<p style="text-align:center;font-family:'IBM Plex Mono',monospace;font-size:0.6rem;
   color:var(--text-muted);letter-spacing:0.1em">
  PORTFOLIO RISK ANALYTICS  ·  DATA VIA YAHOO FINANCE  ·
  FOR ILLUSTRATIVE PURPOSES ONLY  ·  NOT INVESTMENT ADVICE
</p>
""", unsafe_allow_html=True)
