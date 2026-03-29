"""
components/charts.py
====================
All Plotly visualisations for the Risk Analytics Dashboard.

Design language:
  - Dark background (#0d1117) matching the Streamlit theme
  - IBM Plex Mono axis labels, IBM Plex Sans annotations
  - Accent blue (#388bfd), green (#3fb950), red (#f85149), amber (#d29922)
  - Minimal gridlines, no legends unless necessary
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


# ── Shared theme ──────────────────────────────────────────────────────────────
_BG      = "#0d1117"
_CARD    = "#1c2128"
_BORDER  = "#30363d"
_TEXT    = "#e6edf3"
_MUTED   = "#8b949e"
_BLUE    = "#388bfd"
_GREEN   = "#3fb950"
_RED     = "#f85149"
_AMBER   = "#d29922"
_FONT    = "IBM Plex Mono"

_LAYOUT_BASE = dict(
    paper_bgcolor=_CARD,
    plot_bgcolor=_CARD,
    font=dict(family=_FONT, color=_MUTED, size=10),
    margin=dict(l=10, r=10, t=36, b=10),
    xaxis=dict(
        gridcolor=_BORDER,
        zerolinecolor=_BORDER,
        tickfont=dict(size=9),
    ),
    yaxis=dict(
        gridcolor=_BORDER,
        zerolinecolor=_BORDER,
        tickfont=dict(size=9),
    ),
    hovermode="x unified",
    hoverlabel=dict(
        bgcolor=_BG,
        bordercolor=_BORDER,
        font=dict(family=_FONT, size=9, color=_TEXT),
    ),
)


def _apply_base(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(
            text=title,
            font=dict(family=_FONT, size=11, color=_TEXT),
            x=0.0,
            xanchor="left",
        ),
    )
    return fig


# ── 1. Portfolio value ────────────────────────────────────────────────────────

def plot_portfolio_value(port_values: pd.Series, initial_capital: float) -> go.Figure:
    """Line chart of portfolio NAV over time with a fill below the line."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=port_values.index,
        y=port_values.values,
        mode="lines",
        line=dict(color=_BLUE, width=1.5),
        fill="tozeroy",
        fillcolor="rgba(56,139,253,0.07)",
        name="Portfolio Value",
        hovertemplate="$%{y:,.0f}<extra></extra>",
    ))

    # Reference line at initial capital
    fig.add_hline(
        y=initial_capital,
        line=dict(color=_MUTED, width=1, dash="dot"),
        annotation_text=f"Initial ${initial_capital:,.0f}",
        annotation_font=dict(size=8, color=_MUTED),
        annotation_position="bottom right",
    )

    _apply_base(fig, "PORTFOLIO VALUE")
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    return fig


# ── 2. Drawdown chart ─────────────────────────────────────────────────────────

def plot_drawdown(drawdown_ser: pd.Series) -> go.Figure:
    """Area chart of underwater equity curve."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=drawdown_ser.index,
        y=drawdown_ser.values * 100,
        mode="lines",
        line=dict(color=_RED, width=1.2),
        fill="tozeroy",
        fillcolor="rgba(248,81,73,0.12)",
        name="Drawdown",
        hovertemplate="%{y:.2f}%<extra></extra>",
    ))

    max_dd      = drawdown_ser.min()
    max_dd_date = drawdown_ser.idxmin()

    fig.add_annotation(
        x=max_dd_date,
        y=max_dd * 100,
        text=f"Max DD: {max_dd:.2%}",
        showarrow=True,
        arrowhead=2,
        arrowcolor=_RED,
        font=dict(size=8, color=_RED, family=_FONT),
        bgcolor=_CARD,
        bordercolor=_RED,
        borderwidth=1,
        ay=-30,
    )

    _apply_base(fig, "DRAWDOWN")
    fig.update_yaxes(ticksuffix="%")
    return fig


# ── 3. VaR histogram ─────────────────────────────────────────────────────────

def plot_var_histogram(
    port_returns: pd.Series,
    var_results:  dict,
    conf_levels:  list[float],
) -> go.Figure:
    """
    Histogram of daily return distribution with VaR threshold lines.
    """
    returns_pct = port_returns.dropna() * 100

    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=returns_pct,
        nbinsx=80,
        marker=dict(color=_BLUE, opacity=0.55, line=dict(color=_CARD, width=0.4)),
        name="Daily Returns",
        hovertemplate="Return: %{x:.2f}%<br>Count: %{y}<extra></extra>",
    ))

    # Colour cycle for VaR lines
    line_colors = [_RED, _AMBER, "#a371f7"]

    for i, cl in enumerate(sorted(conf_levels, reverse=True)):
        hist_var = var_results[cl]["historical"] * 100
        para_var = var_results[cl]["parametric"] * 100
        col      = line_colors[i % len(line_colors)]

        fig.add_vline(
            x=-hist_var,
            line=dict(color=col, width=1.5, dash="solid"),
            annotation_text=f"Hist {int(cl*100)}%: {hist_var:.2f}%",
            annotation_font=dict(size=7.5, color=col, family=_FONT),
            annotation_position="top left",
        )
        fig.add_vline(
            x=-para_var,
            line=dict(color=col, width=1.5, dash="dash"),
            annotation_text=f"Para {int(cl*100)}%: {para_var:.2f}%",
            annotation_font=dict(size=7.5, color=col, family=_FONT),
            annotation_position="bottom left",
        )

    _apply_base(fig, "RETURN DISTRIBUTION & VaR THRESHOLDS")
    fig.update_xaxes(title_text="Daily Return (%)", ticksuffix="%")
    fig.update_yaxes(title_text="Frequency")
    return fig


# ── 4. Rolling volatility ─────────────────────────────────────────────────────

def plot_rolling_volatility(roll_vol: pd.Series, window: int) -> go.Figure:
    """Line chart of annualised rolling volatility."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=roll_vol.index,
        y=roll_vol.values * 100,
        mode="lines",
        line=dict(color=_AMBER, width=1.5),
        fill="tozeroy",
        fillcolor="rgba(210,153,34,0.07)",
        name=f"{window}-day Rolling Vol",
        hovertemplate="%{y:.2f}%<extra></extra>",
    ))

    # Average line
    avg = roll_vol.mean() * 100
    fig.add_hline(
        y=avg,
        line=dict(color=_MUTED, width=1, dash="dot"),
        annotation_text=f"Avg {avg:.1f}%",
        annotation_font=dict(size=8, color=_MUTED),
        annotation_position="bottom right",
    )

    _apply_base(fig, f"ROLLING VOLATILITY ({window}-DAY, ANNUALISED)")
    fig.update_yaxes(ticksuffix="%")
    return fig


# ── 5. Correlation heatmap ────────────────────────────────────────────────────

def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """
    Annotated correlation heatmap.
    Uses a custom blue-white-red diverging scale centred at 0.
    """
    labels = corr_matrix.columns.tolist()
    z      = corr_matrix.values

    # Text annotations (correlation values)
    text = [[f"{v:.2f}" for v in row] for row in z]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=labels,
        y=labels,
        text=text,
        texttemplate="%{text}",
        textfont=dict(size=9, family=_FONT),
        colorscale=[
            [0.0, "#f85149"],    # strong negative → red
            [0.5, "#1c2128"],    # zero → card bg (neutral)
            [1.0, "#388bfd"],    # strong positive → blue
        ],
        zmin=-1,
        zmax=1,
        showscale=True,
        colorbar=dict(
            thickness=12,
            tickfont=dict(size=8, family=_FONT, color=_MUTED),
            tickformat=".1f",
            outlinewidth=0,
        ),
        hovertemplate="%{y} / %{x}<br>Correlation: %{z:.4f}<extra></extra>",
    ))

    _apply_base(fig, "ASSET CORRELATION MATRIX")
    fig.update_layout(
        height=max(320, len(labels) * 55),
        xaxis=dict(side="bottom", tickfont=dict(size=9)),
        yaxis=dict(tickfont=dict(size=9), autorange="reversed"),
    )
    return fig


# ── 6. Monte Carlo paths ──────────────────────────────────────────────────────

def plot_monte_carlo(
    mc_paths:       np.ndarray,
    initial_capital: float,
    horizon:         int,
    max_display:     int = 200,
) -> go.Figure:
    """
    Fan chart of Monte Carlo simulation paths.
    Shows a sample of individual paths + P5/P25/P50/P75/P95 bands.
    """
    fig = go.Figure()
    x   = list(range(horizon + 1))

    # Prepend initial capital so every path starts at t=0
    prefix = np.full((1, mc_paths.shape[1]), initial_capital)
    paths  = np.vstack([prefix, mc_paths])

    # Percentile bands
    p5   = np.percentile(paths, 5,  axis=1)
    p25  = np.percentile(paths, 25, axis=1)
    p50  = np.percentile(paths, 50, axis=1)
    p75  = np.percentile(paths, 75, axis=1)
    p95  = np.percentile(paths, 95, axis=1)

    # P5–P95 shaded band
    fig.add_trace(go.Scatter(
        x=x + x[::-1],
        y=list(p95) + list(p5[::-1]),
        fill="toself",
        fillcolor="rgba(56,139,253,0.06)",
        line=dict(color="rgba(0,0,0,0)"),
        name="P5–P95",
        hoverinfo="skip",
    ))

    # P25–P75 shaded band
    fig.add_trace(go.Scatter(
        x=x + x[::-1],
        y=list(p75) + list(p25[::-1]),
        fill="toself",
        fillcolor="rgba(56,139,253,0.13)",
        line=dict(color="rgba(0,0,0,0)"),
        name="P25–P75",
        hoverinfo="skip",
    ))

    # Sample of individual paths (thin, low opacity)
    n_display = min(max_display, paths.shape[1])
    idx       = np.random.default_rng(0).choice(paths.shape[1], n_display, replace=False)
    for j in idx:
        fig.add_trace(go.Scatter(
            x=x,
            y=paths[:, j],
            mode="lines",
            line=dict(color="rgba(56,139,253,0.08)", width=0.6),
            showlegend=False,
            hoverinfo="skip",
        ))

    # Median path (bold)
    fig.add_trace(go.Scatter(
        x=x,
        y=p50,
        mode="lines",
        line=dict(color=_BLUE, width=2),
        name="Median",
        hovertemplate="Day %{x}<br>Median: $%{y:,.0f}<extra></extra>",
    ))

    # P5 (worst-case) path
    fig.add_trace(go.Scatter(
        x=x,
        y=p5,
        mode="lines",
        line=dict(color=_RED, width=1.2, dash="dot"),
        name="5th Percentile",
        hovertemplate="Day %{x}<br>P5: $%{y:,.0f}<extra></extra>",
    ))

    # Initial capital reference
    fig.add_hline(
        y=initial_capital,
        line=dict(color=_MUTED, width=1, dash="dot"),
        annotation_text="Initial Capital",
        annotation_font=dict(size=8, color=_MUTED),
        annotation_position="right",
    )

    _apply_base(fig, f"MONTE CARLO SIMULATION — {horizon}-DAY FORECAST")
    fig.update_layout(
        legend=dict(
            orientation="h",
            y=-0.12,
            x=0,
            font=dict(size=8),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(title_text="Trading Days Ahead")
    return fig
