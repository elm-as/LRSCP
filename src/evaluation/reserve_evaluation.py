"""Reserve accuracy by line and method, accident-year errors, interval calibration, and paired comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kstest, wilcoxon

from src.core.lrscp_config import LINES, METHOD_NAMES, LrscpModelConfig
from src.core.lrscp_contracts import LrscpEvaluationReport, ReserveEstimates

ALL_LINES = "All lines"


def stack_all_lines(frame: pd.DataFrame) -> pd.DataFrame:
    """Append a copy of every row labelled as the pooled 'All lines' group."""
    return pd.concat([frame, frame.assign(line=ALL_LINES)], ignore_index=True)


def summarize_accuracy(totals: pd.DataFrame, tolerance_pct: float) -> pd.DataFrame:
    """Per line and method: median signed and absolute error, share within tolerance, aggregate error."""
    rows = []
    for (line, method), part in stack_all_lines(totals).groupby(["line", "method"], sort=False):
        errors = part["error_pct"]
        rows.append({
            "line": line, "method": method, "triangles": len(part),
            "median_error_pct": round(float(errors.median()), 2),
            "median_abs_error_pct": round(float(errors.abs().median()), 2),
            "within_tolerance_pct": round(float(100 * (errors.abs() <= tolerance_pct).mean()), 2),
            "aggregate_error_pct": round(float(100 * (part["estimate"].sum() / part["actual"].sum() - 1)), 2),
        })
    return pd.DataFrame(rows)


def summarize_year_errors(by_year: pd.DataFrame) -> pd.DataFrame:
    """Aggregate error per line, method, and accident year (open years only), as % of the realized reserve."""
    open_years = stack_all_lines(by_year[by_year["accident_year"] > by_year["accident_year"].min()])
    sums = open_years.groupby(["line", "method", "accident_year"], as_index=False)[["estimate", "actual"]].sum()
    sums["aggregate_error_pct"] = (100 * (sums["estimate"] / sums["actual"] - 1)).round(2)
    return sums


def summarize_interval_calibration(stochastic: pd.DataFrame, level: float) -> pd.DataFrame:
    """Coverage of the central interval, tail shares, median percentile, and KS test against uniform."""
    tail = 100 * (1 - level) / 2
    rows = []
    valid = stochastic.dropna(subset=["percentile"])
    for (line, method), part in stack_all_lines(valid).groupby(["line", "method"], sort=False):
        inside = (part["actual"] >= part["low"]) & (part["actual"] <= part["high"])
        rows.append({
            "line": line, "method": method, "triangles": len(part),
            "coverage_pct": round(float(100 * inside.mean()), 2),
            "below_low_pct": round(float(100 * (part["actual"] < part["low"]).mean()), 2),
            "above_high_pct": round(float(100 * (part["actual"] > part["high"]).mean()), 2),
            "median_percentile": round(float(part["percentile"].median()), 3),
            "ks_p_value": float(kstest(part["percentile"], "uniform").pvalue),
            "nominal_tail_pct": tail,
        })
    return pd.DataFrame(rows)


def compare_with_reference(totals: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Paired comparison of absolute error against `reference` over all triangles (Wilcoxon signed-rank)."""
    wide = totals.pivot_table(index=["line", "company_code"], columns="method", values="error_pct").abs()
    rows = []
    for method in METHOD_NAMES:
        if method == reference:
            continue
        diff = wide[method] - wide[reference]
        rows.append({
            "method": method, "reference": reference,
            "median_abs_error_gap_pp": round(float(diff.median()), 2),
            "method_closer_pct": round(float(100 * (diff < 0).mean()), 2),
            "wilcoxon_p_value": float(wilcoxon(diff).pvalue),
        })
    return pd.DataFrame(rows)


def count_closest_method(totals: pd.DataFrame) -> pd.DataFrame:
    """Share of triangles (per line) where each method has the smallest absolute error."""
    wide = totals.pivot_table(index=["line", "company_code"], columns="method", values="error_pct").abs()
    best = wide.idxmin(axis=1).rename("method").reset_index()
    shares = stack_all_lines(best).groupby("line")["method"].value_counts(normalize=True).mul(100).round(2)
    return shares.rename("closest_pct").reset_index()


def build_lrscp_evaluation_report(estimates: ReserveEstimates, config: LrscpModelConfig) -> LrscpEvaluationReport:
    """Assemble every evaluation table."""
    order = {name: k for k, name in enumerate((*LINES, ALL_LINES))}
    accuracy = summarize_accuracy(estimates.totals, config.tolerance_pct)
    accuracy = accuracy.sort_values(["line", "method"], key=lambda col: col.map(order) if col.name == "line" else col.map(
        {m: k for k, m in enumerate(METHOD_NAMES)}))
    return LrscpEvaluationReport(
        accuracy_df=accuracy.reset_index(drop=True),
        year_error_df=summarize_year_errors(estimates.by_year),
        calibration_df=summarize_interval_calibration(estimates.stochastic, config.interval_level),
        paired_df=compare_with_reference(estimates.totals, METHOD_NAMES[1]),
        winner_df=count_closest_method(estimates.totals),
    )


def compute_percentile_histogram(percentiles: pd.Series, bins: int) -> np.ndarray:
    """Share of outcomes per equal-width percentile bin (a calibrated model gives a flat 1 / bins)."""
    counts, _ = np.histogram(percentiles.dropna(), bins=bins, range=(0.0, 1.0))
    return counts / max(counts.sum(), 1)
