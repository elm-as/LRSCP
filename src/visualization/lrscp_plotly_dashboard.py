"""Standalone HTML5 Plotly loss-reserving dashboard for LRSCP."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.lrscp_config import METHOD_NAMES, STOCHASTIC_NAMES, PlotThemeConfig
from src.core.lrscp_contracts import LrscpVisualizationPayload
from src.evaluation.reserve_evaluation import ALL_LINES


def generate_lrscp_dashboard(payload: LrscpVisualizationPayload, theme: PlotThemeConfig, output_path: Path) -> Path:
    """Build a self-contained dashboard: error distributions, outcome percentiles, coverage by line."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    totals = payload.estimates.totals
    stochastic = payload.estimates.stochastic
    calibration = payload.evaluation.calibration_df
    calibration = calibration[calibration["line"] != ALL_LINES]
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Signed reserve error per triangle (%)", "Percentile of the realized reserve", "90% interval coverage by line (%)"),
    )
    for method in METHOD_NAMES:
        part = totals[totals["method"] == method]
        fig.add_trace(go.Box(x=part["error_pct"].clip(-100, 200), name=method, boxpoints=False), row=1, col=1)
    for name in STOCHASTIC_NAMES:
        part = stochastic[stochastic["method"] == name]
        fig.add_trace(go.Histogram(x=part["percentile"], name=name, xbins={"start": 0, "end": 1, "size": 0.1}, opacity=0.7), row=1, col=2)
    for name in STOCHASTIC_NAMES:
        part = calibration[calibration["method"] == name]
        fig.add_trace(go.Bar(x=part["line"], y=part["coverage_pct"], name=f"{name} coverage"), row=1, col=3)
    fig.update_layout(
        title="LRSCP: Loss Reserving on 374 CAS Schedule P Triangles, 1997 Estimates vs Outcomes 10 Years Later",
        paper_bgcolor=theme.page_bg,
        plot_bgcolor=theme.surface_bg,
        height=620,
        barmode="group",
        font={"family": "Inter, Segoe UI, sans-serif", "color": theme.navy},
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    return output_path
