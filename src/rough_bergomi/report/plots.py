"""Plotly figures for rough Bergomi (dark theme to match the dashboards)."""

from __future__ import annotations

import numpy as np

_PALETTE = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3"]


def variance_paths_figure(t, v, n_show: int = 40):
    """Ensemble of rough Bergomi variance paths."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for i in range(min(n_show, v.shape[0])):
        fig.add_trace(go.Scatter(
            x=t, y=v[i], mode="lines", opacity=0.35,
            line=dict(width=1, color=_PALETTE[0]), showlegend=False))
    fig.update_layout(template="plotly_dark", height=420,
                      xaxis_title="Time (years)", yaxis_title="Instantaneous variance v_t")
    return fig


def skew_term_structure_figure(mats, rb_skew, heston_skew=None, target=None):
    """rBergomi vs Heston ATM-skew term structure (log-log)."""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=mats, y=rb_skew, mode="lines+markers",
                             name="rough Bergomi", line=dict(color=_PALETTE[0])))
    if heston_skew is not None:
        fig.add_trace(go.Scatter(x=mats, y=heston_skew, mode="lines+markers",
                                 name="Heston", line=dict(color=_PALETTE[1])))
    if target is not None:
        fig.add_trace(go.Scatter(x=mats, y=target, mode="markers",
                                 name="SPX (target)", marker=dict(color=_PALETTE[2], size=9,
                                 symbol="x")))
    fig.update_layout(template="plotly_dark", height=420,
                      xaxis_title="Maturity (years)", yaxis_title="ATM skew",
                      xaxis_type="log", yaxis_type="log")
    return fig


def hedging_error_figure(comparison):
    """Overlaid hedging-error distributions: deep vs model vs BS delta."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for name, key, col in [("Deep hedge", "pnl_deep", _PALETTE[2]),
                           ("Model delta", "pnl_model", _PALETTE[0]),
                           ("BS delta", "pnl_bs", _PALETTE[1])]:
        fig.add_trace(go.Histogram(x=getattr(comparison, key), name=name,
                                   opacity=0.55, marker_color=col, nbinsx=60))
    fig.update_layout(template="plotly_dark", height=420, barmode="overlay",
                      xaxis_title="Terminal hedging P&L", yaxis_title="Count")
    return fig
