"""Run every reserving method on every triangle and collect estimates, actual outcomes, and percentiles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.lrscp_config import LINES, METHOD_NAMES, OUTCOME_BASIS, STOCHASTIC_NAMES, LrscpModelConfig
from src.core.lrscp_contracts import LossTriangle, ReserveEstimates, TriangleSelection
from src.features.triangle_builder import list_accident_years
from src.modeling.chain_ladder_methods import (
    compute_lognormal_interval,
    compute_lognormal_percentile,
    compute_mack_total_se,
    estimate_cape_cod_reserve,
    estimate_chain_ladder_reserve,
    extract_diagonal,
)
from src.modeling.odp_bootstrap import simulate_odp_reserves
from src.modeling.pooled_development_model import fit_pooled_development, predict_pooled_reserves, summarize_feature_gain


def estimate_point_reserves(triangle: LossTriangle, pooled_reserve: np.ndarray) -> dict[str, np.ndarray]:
    """Reserve per accident year for the five point methods."""
    paid_diagonal = extract_diagonal(triangle.paid)
    return {
        METHOD_NAMES[0]: extract_diagonal(triangle.booked) - paid_diagonal,
        METHOD_NAMES[1]: estimate_chain_ladder_reserve(triangle.paid, triangle.paid),
        METHOD_NAMES[2]: estimate_chain_ladder_reserve(triangle.reported, triangle.paid),
        METHOD_NAMES[3]: estimate_cape_cod_reserve(triangle.paid, triangle.premium),
        METHOD_NAMES[4]: pooled_reserve,
    }


def describe_predictive_distributions(triangle: LossTriangle, config: LrscpModelConfig) -> list[dict]:
    """Mean, interval, and percentile of the actual total reserve under Mack and the ODP bootstrap."""
    actual = float(triangle.compute_actual_reserve("paid").sum())
    mean = float(estimate_chain_ladder_reserve(triangle.paid, triangle.paid).sum())
    se = compute_mack_total_se(triangle.paid)
    low, high = compute_lognormal_interval(mean, se, config.interval_level)
    sims = simulate_odp_reserves(triangle.paid, config.bootstrap_sims, config.seed + triangle.company_code)
    tail = (1.0 - config.interval_level) / 2.0
    key = {"line": triangle.line, "company_code": triangle.company_code, "actual": actual}
    return [
        {**key, "method": STOCHASTIC_NAMES[0], "mean": mean, "se": se, "low": low, "high": high,
         "percentile": compute_lognormal_percentile(mean, se, actual)},
        {**key, "method": STOCHASTIC_NAMES[1], "mean": float(sims.mean()), "se": float(sims.std()),
         "low": float(np.quantile(sims, tail)), "high": float(np.quantile(sims, 1 - tail)),
         "percentile": float((sims < actual).mean() + 0.5 * (sims == actual).mean())},
    ]


def tabulate_year_estimates(triangle: LossTriangle, point: dict[str, np.ndarray]) -> pd.DataFrame:
    """Long table: one row per method and accident year with estimate, its own lag-10 outcome, and premium."""
    frames = [
        pd.DataFrame({
            "line": triangle.line, "company_code": triangle.company_code, "method": name,
            "accident_year": list_accident_years(), "estimate": values,
            "actual": triangle.compute_actual_reserve(OUTCOME_BASIS[name]), "premium": triangle.premium,
        })
        for name, values in point.items()
    ]
    return pd.concat(frames, ignore_index=True)


def estimate_all_reserves(selection: TriangleSelection, config: LrscpModelConfig) -> ReserveEstimates:
    """Fit the pooled model per line, then apply every method to every selected triangle."""
    year_frames: list[pd.DataFrame] = []
    stochastic_rows: list[dict] = []
    models = []
    for stem in LINES:
        line_triangles = tuple(t for t in selection.triangles if t.line == stem)
        model = fit_pooled_development(line_triangles, config)
        models.append(model)
        for triangle in line_triangles:
            point = estimate_point_reserves(triangle, predict_pooled_reserves(model, triangle))
            year_frames.append(tabulate_year_estimates(triangle, point))
            stochastic_rows.extend(describe_predictive_distributions(triangle, config))
    by_year = pd.concat(year_frames, ignore_index=True)
    totals = by_year.groupby(["line", "company_code", "method"], as_index=False)[["estimate", "actual"]].sum()
    premium = by_year.groupby(["line", "company_code", "method"], as_index=False)["premium"].sum()
    totals = totals.merge(premium, on=["line", "company_code", "method"])
    totals["error_pct"] = 100 * (totals["estimate"] - totals["actual"]) / totals["actual"]
    return ReserveEstimates(
        by_year=by_year,
        totals=totals,
        stochastic=pd.DataFrame(stochastic_rows),
        lgbm_importance=summarize_feature_gain(models),
    )
