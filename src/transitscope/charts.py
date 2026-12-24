"""Plotly figures with shared axes, contrast and hover behavior."""

import numpy as np
import plotly.graph_objects as go

from transitscope.domain import Ephemeris, View

MINT = "#7cf4c7"
LILAC = "#c3b6f9"
MUTED = "#a2afa8"


def _figure(x_title: str, y_title: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        height=360, margin=dict(l=12, r=18, t=14, b=14), paper_bgcolor="#111a18",
        plot_bgcolor="#111a18", font=dict(family="system-ui", color=MUTED, size=12),
        showlegend=False, dragmode="zoom", hoverlabel=dict(bgcolor="#263934", font_color="#effaf5"),
        xaxis=dict(title=x_title, gridcolor="#25342f", zeroline=False, automargin=True,
                   fixedrange=False, ticks="outside", tickcolor="#53685e"),
        yaxis=dict(title=y_title, gridcolor="#25342f", zeroline=False, automargin=True),
    )
    return figure


def timeline(time, flux, *, raw: bool = False) -> go.Figure:
    figure = _figure("Time · BKJD (days)", "PDCSAP flux (e⁻/s)" if raw else "Relative flux (ppt)")
    values = flux if raw else (flux - 1) * 1000
    figure.add_trace(go.Scattergl(
        x=time, y=values, mode="markers", marker=dict(size=3, color=MINT, opacity=0.62),
        hovertemplate="BKJD %{x:.4f}<br>Flux %{y:.4f}<extra></extra>",
    ))
    return figure


def folded(view: View, ephemeris: Ephemeris, *, local: bool = False) -> go.Figure:
    x = view.centers * (ephemeris.duration * 24 if local else 1)
    half_duration = ephemeris.duration * 12 if local else ephemeris.duration / (2 * ephemeris.period)
    figure = _figure("Hours from mid-transit" if local else "Orbital phase (cycles)",
                     "Relative flux (ppt)")
    figure.add_vrect(x0=-half_duration, x1=half_duration, fillcolor=MINT, opacity=0.09,
                     line_width=0, layer="below")
    figure.add_hline(y=0, line_dash="dot", line_color="#4a6459", line_width=1)
    figure.add_trace(go.Scatter(
        x=x, y=view.flux, customdata=view.counts, mode="lines+markers", connectgaps=False,
        line=dict(color=MINT, width=2), marker=dict(size=5 if local else 4, color=MINT),
        hovertemplate="%{x:.3f}<br>%{y:.3f} ppt<br>%{customdata} cadences<extra></extra>",
    ))
    return figure


def periodogram(periods, power, period: float) -> go.Figure:
    figure = _figure("Trial period (days)", "BLS log likelihood")
    figure.update_xaxes(type="log")
    figure.add_trace(go.Scattergl(x=periods, y=power, mode="lines", line=dict(color=MINT, width=1)))
    figure.add_vline(x=period, line_color=LILAC, line_dash="dash")
    return figure


def attribution(phase, values) -> go.Figure:
    figure = _figure("Hours from mid-transit", "Contribution to planet logit")
    figure.add_trace(go.Bar(x=phase, y=values, marker_color=np.where(values >= 0, MINT, LILAC)))
    return figure
