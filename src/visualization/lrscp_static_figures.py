"""300 DPI static Matplotlib figures for LRSCP reserve accuracy, interval calibration, and development paths."""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.lrscp_config import LINES, METHOD_NAMES, STOCHASTIC_NAMES, PlotThemeConfig
from src.core.lrscp_contracts import LossTriangle, LrscpVisualizationPayload
from src.evaluation.reserve_evaluation import ALL_LINES, compute_percentile_histogram
from src.modeling.chain_ladder_methods import project_chain_ladder

FIGURE_FILES: tuple[str, ...] = (
    "lrscp_error_by_line.png",
    "lrscp_interval_calibration.png",
    "lrscp_accident_year_paths.png",
)
BOX_CLIP = (-100.0, 200.0)


def _style_axis(ax: plt.Axes, theme: PlotThemeConfig) -> None:
    """Apply clean actuarial-report styling."""
    ax.set_facecolor(theme.surface_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#CBD5E1")


def _save(fig: plt.Figure, theme: PlotThemeConfig, out_path: Path) -> None:
    """Tight-layout, save at report DPI, and release memory."""
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _method_colors(theme: PlotThemeConfig) -> dict[str, str]:
    """One color per point method, in registry order."""
    return dict(zip(METHOD_NAMES, (theme.slate, theme.navy, theme.teal, theme.amber, theme.violet)))


def _plot_error_by_line(payload: LrscpVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Median absolute error by line and method, and the spread of signed errors over all triangles."""
    accuracy = payload.evaluation.accuracy_df
    colors = _method_colors(theme)
    groups = (*LINES, ALL_LINES)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), facecolor=theme.page_bg, gridspec_kw={"width_ratios": [1.35, 1]})
    pos = np.arange(len(groups))
    width = 0.16
    for k, method in enumerate(METHOD_NAMES):
        values = accuracy[accuracy["method"] == method].set_index("line").reindex(groups)["median_abs_error_pct"]
        axes[0].bar(pos + (k - 2) * width, values, width=width, color=colors[method], label=method)
    axes[0].set_xticks(pos)
    axes[0].set_xticklabels([textwrap.fill(LINES.get(g, g), 12) for g in groups], fontsize=8)
    axes[0].set_ylabel("Median absolute reserve error (% of realized reserve)")
    axes[0].set_title("Reserve Error at 1997, Scored Against Lag 10", fontweight="bold", color=theme.navy)
    axes[0].set_ylim(0, accuracy["median_abs_error_pct"].max() * 1.3)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")
    totals = payload.estimates.totals
    errors = [totals.loc[totals["method"] == m, "error_pct"].clip(*BOX_CLIP) for m in METHOD_NAMES]
    box = axes[1].boxplot(errors, vert=False, patch_artist=True, showfliers=False, widths=0.55)
    for patch, method in zip(box["boxes"], METHOD_NAMES):
        patch.set_facecolor(colors[method])
        patch.set_alpha(0.55)
    axes[1].axvline(0, color=theme.crimson, linestyle="--", linewidth=1.2)
    axes[1].set_yticklabels([textwrap.fill(m, 20) for m in METHOD_NAMES], fontsize=8)
    axes[1].set_xlabel("Signed reserve error, all 374 triangles (%; > 0 = over-reserved)")
    axes[1].set_title("Bias and Spread by Method", fontweight="bold", color=theme.navy)
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def _plot_interval_calibration(payload: LrscpVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Histogram of outcome percentiles under Mack and ODP, and 90% interval coverage by line."""
    stochastic = payload.estimates.stochastic
    calibration = payload.evaluation.calibration_df
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.3), facecolor=theme.page_bg)
    bins = 10
    centers = (np.arange(bins) + 0.5) / bins * 100
    for offset, (name, color) in zip((-2.2, 2.2), zip(STOCHASTIC_NAMES, (theme.navy, theme.teal))):
        shares = compute_percentile_histogram(stochastic.loc[stochastic["method"] == name, "percentile"], bins)
        axes[0].bar(centers + offset, shares * 100, width=4.2, color=color, label=name)
    axes[0].axhline(100 / bins, color=theme.crimson, linestyle="--", linewidth=1.2, label="Calibrated model (flat 10%)")
    axes[0].set_xlabel("Percentile of the realized reserve in the 1997 predictive distribution")
    axes[0].set_ylabel("Triangles (%)")
    axes[0].set_title("Where the Outcome Fell: Too Often in the Lower Tail", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=8)
    groups = (*LINES, ALL_LINES)
    pos = np.arange(len(groups))
    for offset, (name, color) in zip((-0.2, 0.2), zip(STOCHASTIC_NAMES, (theme.navy, theme.teal))):
        values = calibration[calibration["method"] == name].set_index("line").reindex(groups)["coverage_pct"]
        axes[1].bar(pos + offset, values, width=0.4, color=color, label=name)
    axes[1].axhline(90, color=theme.crimson, linestyle="--", linewidth=1.2, label="Nominal 90%")
    axes[1].set_xticks(pos)
    axes[1].set_xticklabels([textwrap.fill(LINES.get(g, g), 12) for g in groups], fontsize=8)
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("Realized reserves inside the 90% interval (%)")
    axes[1].set_title("Coverage of the Nominal 90% Interval", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def _largest_triangle(payload: LrscpVisualizationPayload, line: str) -> LossTriangle:
    """Triangle with the most net earned premium in a line."""
    candidates = [t for t in payload.selection.triangles if t.line == line]
    return max(candidates, key=lambda t: t.premium.sum())


def _plot_accident_years(payload: LrscpVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Aggregate error by accident year, and paid development of the largest workers' comp triangle."""
    years = payload.evaluation.year_error_df
    years = years[years["line"] == ALL_LINES]
    colors = _method_colors(theme)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.3), facecolor=theme.page_bg)
    for method in METHOD_NAMES:
        part = years[years["method"] == method]
        axes[0].plot(part["accident_year"], part["aggregate_error_pct"].clip(-60, 120), marker="o", color=colors[method], label=method)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylim(-60, 125)
    axes[0].set_xlabel("Accident year (in 1997, 1989 is at lag 9 and 1997 at lag 1)")
    axes[0].set_ylabel("Aggregate error, all triangles (%, clipped at 120)")
    axes[0].set_title("Error by Accident Year", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=7.5)
    triangle = _largest_triangle(payload, "wkcomp")
    projected = project_chain_ladder(triangle.paid)
    lags = np.arange(1, 11)
    for year in range(10):
        known = lags <= 10 - year
        ratio = 100 * triangle.paid[year] / triangle.premium[year]
        axes[1].plot(lags[known], ratio[known], color=theme.navy, linewidth=1.3)
        axes[1].plot(lags[9 - year :], ratio[9 - year :], color=theme.slate, linewidth=1.0, alpha=0.6)
        axes[1].plot(lags[9 - year :], 100 * projected[year, 9 - year :] / triangle.premium[year], color=theme.amber, linestyle="--", linewidth=1.1)
    axes[1].plot([], [], color=theme.navy, label="Known in 1997")
    axes[1].plot([], [], color=theme.amber, linestyle="--", label="Chain-ladder projection")
    axes[1].plot([], [], color=theme.slate, alpha=0.6, label="Realized 1998-2006")
    axes[1].set_xlabel("Development lag (years)")
    axes[1].set_ylabel("Cumulative paid / net earned premium (%)")
    axes[1].set_title(textwrap.fill(f"Paid Development: {triangle.company_name.strip()} (Workers' Comp)", 55), fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def render_lrscp_figures(payload: LrscpVisualizationPayload, theme: PlotThemeConfig, images_dir: Path) -> tuple[Path, ...]:
    """Render all LRSCP static figures at 300 DPI and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    renderers = (_plot_error_by_line, _plot_interval_calibration, _plot_accident_years)
    paths = tuple(images_dir / name for name in FIGURE_FILES)
    for renderer, path in zip(renderers, paths):
        renderer(payload, theme, path)
    return paths
