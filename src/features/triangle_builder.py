"""Square construction per company and line, upper-triangle mask, and data-quality selection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.lrscp_config import FIRST_ACCIDENT_YEAR, N_LAGS
from src.core.lrscp_contracts import LossTriangle, TriangleSelection

KNOWN_MASK = np.add.outer(np.arange(N_LAGS), np.arange(N_LAGS)) <= N_LAGS - 1


def build_square(cells: pd.DataFrame, column: str) -> np.ndarray:
    """Pivot one company's cells into a 10x10 array (accident year x development lag)."""
    square = cells.pivot(index="AccidentYear", columns="DevelopmentLag", values=column)
    return square.to_numpy(dtype=float)


def find_exclusion_reason(cells: pd.DataFrame) -> str | None:
    """Return why a company's square is unusable, or None when it passes every check.

    Checks, in order: a full 100-cell square, positive net premium in every accident year, positive paid
    losses at lag 10, no negative paid or non-positive incurred cells in the known triangle, and a positive
    realized reserve on the paid, reported, and booked bases.
    """
    if len(cells) != N_LAGS * N_LAGS:
        return "incomplete square"
    if (cells.groupby("AccidentYear")["EarnedPremNet"].first() <= 0).any():
        return "zero or negative net premium"
    paid = build_square(cells, "CumPaidLoss")
    if (paid[:, -1] <= 0).any():
        return "no paid loss at lag 10"
    if (paid[KNOWN_MASK] < 0).any() or (build_square(cells, "IncurLoss")[KNOWN_MASK] <= 0).any():
        return "negative paid or zero incurred in known triangle"
    diagonal = paid[np.arange(N_LAGS), N_LAGS - 1 - np.arange(N_LAGS)]
    reported = build_square(cells, "IncurLoss") - build_square(cells, "BulkLoss")
    outcomes = (paid[:, -1], reported[:, -1], build_square(cells, "IncurLoss")[:, -1])
    if min((outcome - diagonal).sum() for outcome in outcomes) <= 0:
        return "no realized reserve"
    return None


def build_triangle(cells: pd.DataFrame) -> LossTriangle:
    """Assemble paid, reported-incurred (case only), booked-incurred (case plus IBNR) squares and premiums."""
    first = cells.iloc[0]
    booked = build_square(cells, "IncurLoss")
    premium = cells.sort_values("AccidentYear").groupby("AccidentYear")["EarnedPremNet"].first().to_numpy(dtype=float)
    return LossTriangle(
        line=str(first["line"]),
        company_code=int(first["GRCODE"]),
        company_name=str(first["GRNAME"]),
        paid=build_square(cells, "CumPaidLoss"),
        reported=booked - build_square(cells, "BulkLoss"),
        booked=booked,
        premium=premium,
    )


def select_triangles(records: pd.DataFrame) -> TriangleSelection:
    """Keep every company-line square that passes the quality checks and tabulate the exclusions."""
    triangles: list[LossTriangle] = []
    excluded: list[dict] = []
    for (line, _), cells in records.groupby(["line", "GRCODE"], sort=True):
        reason = find_exclusion_reason(cells)
        if reason is None:
            triangles.append(build_triangle(cells))
            continue
        excluded.append({"line": line, "reason": reason})
    exclusions = pd.DataFrame(excluded, columns=["line", "reason"]).value_counts().rename("companies").reset_index()
    return TriangleSelection(triangles=tuple(triangles), exclusions=exclusions)


def list_accident_years() -> np.ndarray:
    """Accident years 1988 to 1997."""
    return FIRST_ACCIDENT_YEAR + np.arange(N_LAGS)
