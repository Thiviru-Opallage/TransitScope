"""Plotly figures with shared axes, contrast and hover behavior."""

import numpy as np
import plotly.graph_objects as go

from transitscope.domain import Ephemeris, View

FLUX = "#8bd5ff"
TRANSIT = "#ffc28d"
MUTED = "#a9b8d0"
PLOT = "#0d1527"
GRID = "#273651"


def _figure(x_title: str, y_title: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        height=380, margin=dict(l=13, r=22, t=28, b=16), paper_bgcolor=PLOT,
        plot_bgcolor=PLOT, font=dict(family="system-ui", color=MUTED, size=12),
        showlegend=False, dragmode="zoom", hoverlabel=dict(bgcolor="#243650", font_color="#f4f6fc"),
        xaxis=dict(title=x_title, gridcolor=GRID, zeroline=False, automargin=True,
                   fixedrange=False, ticks="outside", tickcolor="#536681"),
        yaxis=dict(title=y_title, gridcolor=GRID, zeroline=False, automargin=True),
    )
    return figure


def timeline(time, flux, *, raw: bool = False) -> go.Figure:
    figure = _figure("Time · BKJD (days)", "PDCSAP flux (e⁻/s)" if raw else "Relative flux (ppt)")
    values = flux if raw else (flux - 1) * 1000
    figure.add_trace(go.Scattergl(
        x=time, y=values, mode="markers", marker=dict(size=3, color=FLUX, opacity=0.62),
        hovertemplate="BKJD %{x:.4f}<br>Flux %{y:.4f}<extra></extra>",
    ))
    return figure


def folded(view: View, ephemeris: Ephemeris, *, local: bool = False) -> go.Figure:
    x = view.centers * (ephemeris.duration * 24 if local else 1)
    half_duration = ephemeris.duration * 12 if local else ephemeris.duration / (2 * ephemeris.period)
    figure = _figure("Hours from mid-transit" if local else "Orbital phase (cycles)",
                     "Relative flux (ppt)")
    figure.add_vrect(x0=-half_duration, x1=half_duration, fillcolor=TRANSIT, opacity=0.10,
                     line_width=0, layer="below")
    figure.add_vline(x=0, line_dash="dot", line_color="#987861", line_width=1, layer="below")
    figure.add_hline(y=0, line_dash="dot", line_color="#6f819e", line_width=1)
    figure.add_trace(go.Scatter(
        x=x, y=view.flux, customdata=view.counts, mode="lines+markers", connectgaps=False,
        line=dict(color=FLUX, width=2), marker=dict(size=5 if local else 4, color=FLUX),
        hovertemplate="%{x:.3f}<br>%{y:.3f} ppt<br>%{customdata} cadences<extra></extra>",
    ))
    return figure


def periodogram(periods, power, period: float) -> go.Figure:
    figure = _figure("Trial period (days)", "BLS log likelihood")
    figure.update_xaxes(type="log")
    figure.add_trace(go.Scattergl(x=periods, y=power, mode="lines", line=dict(color=FLUX, width=1)))
    figure.add_vline(x=period, line_color=TRANSIT, line_dash="dash")
    return figure


def attribution(phase, values) -> go.Figure:
    figure = _figure("Hours from mid-transit", "Contribution to planet logit")
    figure.add_trace(go.Bar(x=phase, y=values, marker_color=np.where(values >= 0, FLUX, TRANSIT)))
    return figure
