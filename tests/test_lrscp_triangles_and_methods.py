"""Unit tests for LRSCP schema checks, triangle selection, chain-ladder, Mack, Cape Cod, ODP bootstrap, and leakage guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.core.lrscp_config import LrscpModelConfig
from src.core.lrscp_contracts import LossTriangle, LrscpDataError
from src.evaluation.reserve_evaluation import compute_percentile_histogram, summarize_accuracy
from src.features.triangle_builder import KNOWN_MASK, find_exclusion_reason
from src.ingestion.schedule_p_loader import normalize_schedule_p_columns
from src.modeling.chain_ladder_methods import (
    compute_development_factors,
    compute_lognormal_percentile,
    compute_mack_total_se,
    estimate_cape_cod_reserve,
    estimate_chain_ladder_reserve,
)
from src.modeling.odp_bootstrap import fit_incremental_means, simulate_odp_reserves
from src.modeling.pooled_development_model import TRAINING_CELLS, build_prediction_rows, build_training_rows

# Taylor and Ashe (1983) incremental paid triangle, the benchmark of Mack (1993).
TAYLOR_ASHE = [
    [357848, 766940, 610542, 482940, 527326, 574398, 146342, 139950, 227229, 67948],
    [352118, 884021, 933894, 1183289, 445745, 320996, 527804, 266172, 425046],
    [290507, 1001799, 926219, 1016654, 750816, 146923, 495992, 280405],
    [310608, 1108250, 776189, 1562400, 272482, 352053, 206286],
    [443160, 693190, 991983, 769488, 504851, 470639],
    [396132, 937085, 847498, 805037, 705960],
    [440832, 847631, 1131398, 1063269],
    [359480, 1061648, 1443370],
    [376686, 986608],
    [344014],
]


def _taylor_ashe_square() -> np.ndarray:
    """Cumulative Taylor-Ashe triangle in a 10x10 square, unknown cells set to zero."""
    square = np.zeros((10, 10))
    for year, row in enumerate(TAYLOR_ASHE):
        square[year, : len(row)] = np.cumsum(row)
    return square


def _deterministic_square() -> np.ndarray:
    """Square where every accident year develops with identical factors (chain-ladder is exact)."""
    pattern = np.array([0.30, 0.55, 0.70, 0.80, 0.87, 0.92, 0.95, 0.97, 0.99, 1.00])
    return np.outer(np.linspace(100, 190, 10), pattern)


def _cells(n_rows: int = 100) -> pd.DataFrame:
    """Synthetic company cells in the CAS layout with a clean, developing square."""
    years, lags = np.meshgrid(np.arange(1988, 1998), np.arange(1, 11), indexing="ij")
    paid = _deterministic_square()
    frame = pd.DataFrame({
        "line": "wkcomp", "GRCODE": 1, "GRNAME": "Test", "AccidentYear": years.ravel(), "DevelopmentLag": lags.ravel(),
        "CumPaidLoss": paid.ravel(), "IncurLoss": paid.ravel() * 1.2 + 5, "BulkLoss": 1.0, "EarnedPremNet": 250.0,
    })
    return frame.iloc[:n_rows]


def test_column_suffixes_are_normalized_and_schema_checked() -> None:
    raw = pd.DataFrame({
        "GRCODE": [1], "GRNAME": ["A"], "AccidentYear": [1988], "DevelopmentYear": [1988], "DevelopmentLag": [1],
        "IncurLoss_h1": [1], "CumPaidLoss_h1": [1], "BulkLoss_h1": [0], "EarnedPremDIR_h1": [1], "EarnedPremCeded_h1": [0],
        "EarnedPremNet_h1": [1], "Single": [0], "PostedReserve97_h1": [0],
    })
    with pytest.raises(LrscpDataError):
        normalize_schedule_p_columns(raw)
    full = pd.concat([raw.assign(AccidentYear=y) for y in range(1988, 1998)], ignore_index=True)
    assert "CumPaidLoss" in normalize_schedule_p_columns(full).columns
    with pytest.raises(LrscpDataError):
        normalize_schedule_p_columns(full.drop(columns="Single"))


def test_exclusion_reasons() -> None:
    assert find_exclusion_reason(_cells()) is None
    assert find_exclusion_reason(_cells(99)) == "incomplete square"
    assert find_exclusion_reason(_cells().assign(EarnedPremNet=0.0)) == "zero or negative net premium"


def test_chain_ladder_is_exact_on_a_deterministic_square() -> None:
    square = _deterministic_square()
    known = np.where(KNOWN_MASK, square, 0.0)
    reserve = estimate_chain_ladder_reserve(known, known)
    actual = square[:, 9] - square[np.arange(10), 9 - np.arange(10)]
    assert np.allclose(reserve, actual)
    assert reserve[0] == pytest.approx(0.0)
    assert compute_mack_total_se(known) == pytest.approx(0.0, abs=1e-6)


def test_mack_reproduces_the_taylor_ashe_benchmark() -> None:
    square = _taylor_ashe_square()
    assert estimate_chain_ladder_reserve(square, square).sum() == pytest.approx(18_680_856, rel=1e-5)
    assert compute_mack_total_se(square) == pytest.approx(2_447_095, rel=1e-3)


def test_development_factors_ignore_unknown_cells() -> None:
    square = _taylor_ashe_square()
    leaked = square.copy()
    leaked[~KNOWN_MASK] = 9e9
    assert np.allclose(compute_development_factors(square), compute_development_factors(leaked))


def test_cape_cod_matches_chain_ladder_when_loss_ratios_are_equal() -> None:
    square = np.where(KNOWN_MASK, _deterministic_square(), 0.0)
    premium = np.linspace(100, 190, 10) / 0.8
    assert np.allclose(estimate_cape_cod_reserve(square, premium), estimate_chain_ladder_reserve(square, square))


def test_odp_fitted_values_reproduce_row_totals_and_bootstrap_mean() -> None:
    square = _taylor_ashe_square()
    fitted = fit_incremental_means(square)
    assert np.allclose(fitted.sum(axis=1), square[np.arange(10), 9 - np.arange(10)])
    sims = simulate_odp_reserves(square, 2000, 7)
    assert sims.mean() == pytest.approx(18_680_856, rel=0.03)
    assert 2_000_000 < sims.std() < 3_400_000


def test_pooled_model_uses_only_known_cells() -> None:
    assert all(year + lag + horizon <= 9 for year, lag, horizon in TRAINING_CELLS)
    square = _deterministic_square()
    triangle = LossTriangle("wkcomp", 1, "Test", square, square * 1.1, square * 1.2, np.full(10, 250.0))
    rows = build_training_rows(triangle)
    assert len(rows) == len(TRAINING_CELLS)
    prediction = pd.DataFrame(build_prediction_rows(triangle))
    assert (prediction["lag"] + prediction["horizon"] == 10).all()


def test_actual_reserve_rejects_unknown_basis() -> None:
    square = _deterministic_square()
    triangle = LossTriangle("wkcomp", 1, "Test", square, square, square, np.ones(10))
    assert triangle.compute_actual_reserve("paid")[0] == pytest.approx(0.0)
    with pytest.raises(LrscpDataError):
        triangle.compute_actual_reserve("ultimate")


def test_lognormal_percentile_and_histogram() -> None:
    assert compute_lognormal_percentile(100.0, 10.0, 100.0) == pytest.approx(0.52, abs=0.02)
    assert np.isnan(compute_lognormal_percentile(-1.0, 10.0, 100.0))
    shares = compute_percentile_histogram(pd.Series(np.linspace(0.001, 0.999, 1000)), 10)
    assert np.allclose(shares, 0.1, atol=0.002)


def test_accuracy_summary_counts_tolerance() -> None:
    totals = pd.DataFrame({
        "line": ["ppauto"] * 4, "company_code": [1, 2, 3, 4], "method": ["m"] * 4,
        "estimate": [105.0, 80.0, 100.0, 150.0], "actual": [100.0] * 4, "error_pct": [5.0, -20.0, 0.0, 50.0],
    })
    summary = summarize_accuracy(totals, LrscpModelConfig().tolerance_pct)
    row = summary[summary["line"] == "ppauto"].iloc[0]
    assert row["within_tolerance_pct"] == 50.0
    assert row["aggregate_error_pct"] == pytest.approx(8.75)
