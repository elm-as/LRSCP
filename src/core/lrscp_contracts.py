"""Immutable domain contracts and custom exception for LRSCP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class LrscpDataError(ValueError):
    """Raised when a Schedule P file is missing or fails schema checks."""


@dataclass(frozen=True)
class LossTriangle:
    """Full 10x10 square for one company and line; rows are accident years, columns development lags.

    Only cells with row + column <= 9 were known at the 1997 valuation; the rest is the realized outcome.
    """

    line: str
    company_code: int
    company_name: str
    paid: np.ndarray
    reported: np.ndarray
    booked: np.ndarray
    premium: np.ndarray

    def compute_actual_reserve(self, basis: str) -> np.ndarray:
        """Outcome per accident year: the `basis` square ("paid", "reported" or "booked") at lag 10 minus paid at 1997."""
        if basis not in ("paid", "reported", "booked"):
            raise LrscpDataError(f"Unknown outcome basis: {basis}")
        diagonal = self.paid[np.arange(10), 9 - np.arange(10)]
        return getattr(self, basis)[:, 9] - diagonal


@dataclass(frozen=True)
class TriangleSelection:
    """Selected triangles and the count of companies excluded per line and reason."""

    triangles: tuple[LossTriangle, ...]
    exclusions: pd.DataFrame


@dataclass(frozen=True)
class ReserveEstimates:
    """Reserve per accident year for every point method, and stochastic percentiles of the actual outcome."""

    by_year: pd.DataFrame
    totals: pd.DataFrame
    stochastic: pd.DataFrame
    lgbm_importance: pd.Series


@dataclass(frozen=True)
class LrscpEvaluationReport:
    """Accuracy by line and method, accident-year errors, calibration of predictive distributions, paired tests."""

    accuracy_df: pd.DataFrame
    year_error_df: pd.DataFrame
    calibration_df: pd.DataFrame
    paired_df: pd.DataFrame
    winner_df: pd.DataFrame


@dataclass(frozen=True)
class LrscpVisualizationPayload:
    """Read-only bundle consumed by static PNG figures and the Plotly dashboard."""

    selection: TriangleSelection
    estimates: ReserveEstimates
    evaluation: LrscpEvaluationReport
