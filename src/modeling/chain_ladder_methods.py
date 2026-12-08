"""Deterministic reserving: volume-weighted chain-ladder, Mack standard error, and Cape Cod."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.features.triangle_builder import KNOWN_MASK

N = KNOWN_MASK.shape[0]
ROWS = np.arange(N)
# FACTOR_MASK[i, j] is True when both lag j and lag j + 1 of accident year i were known at valuation.
FACTOR_MASK = np.add.outer(ROWS, ROWS[:-1]) + 1 <= N - 1


def extract_diagonal(square: np.ndarray) -> np.ndarray:
    """Latest known cumulative value per accident year (the 1997 calendar-year diagonal)."""
    return square[ROWS, N - 1 - ROWS]


def compute_development_factors(square: np.ndarray) -> np.ndarray:
    """Volume-weighted age-to-age factors f_0..f_8 from the known triangle.

    A column with no volume (all zeros) gets a factor of 1, so a company that paid nothing early is not
    projected to infinity.
    """
    numerator = np.where(FACTOR_MASK, square[:, 1:], 0.0).sum(axis=0)
    denominator = np.where(FACTOR_MASK, square[:, :-1], 0.0).sum(axis=0)
    return np.divide(numerator, denominator, out=np.ones(N - 1), where=denominator > 0)


def compute_cumulative_factors(factors: np.ndarray) -> np.ndarray:
    """Factor from each accident year's latest lag to lag 10 (1 for the oldest year)."""
    tail_products = np.append(np.cumprod(factors[::-1])[::-1], 1.0)
    return tail_products[N - 1 - ROWS]


def project_chain_ladder(square: np.ndarray) -> np.ndarray:
    """Fill the unknown cells of a cumulative square with chain-ladder projections."""
    factors = compute_development_factors(square)
    projected = np.where(KNOWN_MASK, square, 0.0)
    for lag in range(1, N):
        future = ROWS + lag > N - 1
        projected[future, lag] = projected[future, lag - 1] * factors[lag - 1]
    return projected


def estimate_chain_ladder_reserve(development: np.ndarray, paid: np.ndarray) -> np.ndarray:
    """Reserve per accident year: chain-ladder ultimate of `development` minus paid to date."""
    ultimate = extract_diagonal(development) * compute_cumulative_factors(compute_development_factors(development))
    return ultimate - extract_diagonal(paid)


def estimate_cape_cod_reserve(paid: np.ndarray, premium: np.ndarray) -> np.ndarray:
    """Stanard-Buhlmann reserve: one expected loss ratio from used-up premium, applied to the unreported share."""
    reported_share = 1.0 / compute_cumulative_factors(compute_development_factors(paid))
    expected_loss_ratio = extract_diagonal(paid).sum() / (premium * reported_share).sum()
    return expected_loss_ratio * premium * (1.0 - reported_share)


def _estimate_mack_sigmas(square: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Mack variance parameters sigma^2_j, with the last one extrapolated as in Mack (1993)."""
    sigmas = np.zeros(N - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(square[:, :-1] > 0, square[:, 1:] / square[:, :-1], 0.0)
    for lag in range(N - 2):
        rows = FACTOR_MASK[:, lag]
        weights = square[rows, lag]
        sigmas[lag] = (weights * (ratios[rows, lag] - factors[lag]) ** 2).sum() / max(rows.sum() - 1, 1)
    previous = sigmas[N - 4] if sigmas[N - 4] > 0 else np.inf
    sigmas[N - 2] = min(sigmas[N - 3] ** 2 / previous, sigmas[N - 3], sigmas[N - 4])
    return sigmas


def compute_mack_total_se(square: np.ndarray) -> float:
    """Mack (1993) standard error of the total chain-ladder reserve, process and parameter error combined."""
    factors = compute_development_factors(square)
    sigmas = _estimate_mack_sigmas(square, factors)
    projected = project_chain_ladder(square)
    volumes = np.where(FACTOR_MASK, square[:, :-1], 0.0).sum(axis=0)
    unit = np.divide(sigmas / factors**2, volumes, out=np.zeros(N - 1), where=volumes > 0)
    inverse_projected = np.divide(1.0, projected[:, :-1], out=np.zeros((N, N - 1)), where=projected[:, :-1] > 0)
    ultimate = projected[:, -1]
    total_mse = 0.0
    for year in range(1, N):
        lags = np.arange(N - 1 - year, N - 1)
        process = (sigmas[lags] / factors[lags] ** 2 * inverse_projected[year, lags]).sum()
        total_mse += ultimate[year] ** 2 * (process + unit[lags].sum())
        total_mse += 2.0 * ultimate[year] * ultimate[year + 1 :].sum() * unit[lags].sum()
    return float(np.sqrt(max(total_mse, 0.0)))


def compute_lognormal_percentile(mean: float, standard_error: float, outcome: float) -> float:
    """Percentile of `outcome` in a lognormal with the given mean and standard error (NaN if undefined)."""
    if mean <= 0 or standard_error <= 0 or outcome <= 0:
        return float("nan")
    sigma2 = np.log1p((standard_error / mean) ** 2)
    mu = np.log(mean) - sigma2 / 2.0
    return float(norm.cdf((np.log(outcome) - mu) / np.sqrt(sigma2)))


def compute_lognormal_interval(mean: float, standard_error: float, level: float) -> tuple[float, float]:
    """Central interval of a lognormal matched to a mean and standard error."""
    if mean <= 0 or standard_error <= 0:
        return float("nan"), float("nan")
    sigma2 = np.log1p((standard_error / mean) ** 2)
    mu = np.log(mean) - sigma2 / 2.0
    z = norm.ppf(0.5 + level / 2.0)
    return float(np.exp(mu - z * np.sqrt(sigma2))), float(np.exp(mu + z * np.sqrt(sigma2)))
