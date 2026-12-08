"""Over-dispersed Poisson bootstrap of the paid chain-ladder (England and Verrall, 2002), vectorized over simulations."""

from __future__ import annotations

import numpy as np

from src.features.triangle_builder import KNOWN_MASK
from src.modeling.chain_ladder_methods import FACTOR_MASK, N, ROWS, compute_development_factors, extract_diagonal

# Chain-ladder ODP has one parameter per accident year and per development factor.
N_PARAMETERS = 2 * N - 1
N_OBSERVED = int(KNOWN_MASK.sum())
# The two corner cells are fitted exactly, so their residuals are structurally zero and left out of the pool.
RESAMPLE_MASK = KNOWN_MASK.copy()
RESAMPLE_MASK[0, N - 1] = False
RESAMPLE_MASK[N - 1, 0] = False


def fit_incremental_means(paid: np.ndarray) -> np.ndarray:
    """Chain-ladder fitted incremental paid in the known triangle, rebuilt backwards from the diagonal."""
    factors = compute_development_factors(paid)
    fitted = np.zeros((N, N))
    fitted[ROWS, N - 1 - ROWS] = extract_diagonal(paid)
    for lag in range(N - 2, -1, -1):
        rows = ROWS <= N - 2 - lag
        fitted[rows, lag] = fitted[rows, lag + 1] / factors[lag]
    increments = np.diff(fitted, axis=1, prepend=0.0)
    return np.where(KNOWN_MASK, increments, 0.0)


def compute_pearson_residuals(paid: np.ndarray, fitted: np.ndarray) -> tuple[np.ndarray, float]:
    """Degrees-of-freedom-adjusted Pearson residuals and the ODP scale parameter phi."""
    observed = np.where(KNOWN_MASK, np.diff(paid, axis=1, prepend=0.0), 0.0)
    scale = np.sqrt(np.abs(fitted))
    raw = np.divide(observed - fitted, scale, out=np.zeros((N, N)), where=scale > 0)
    dof = N_OBSERVED - N_PARAMETERS
    phi = float((raw[KNOWN_MASK] ** 2).sum() / dof)
    return raw * np.sqrt(N_OBSERVED / dof), phi


def _simulate_factors(cumulative: np.ndarray) -> np.ndarray:
    """Volume-weighted factors for every simulated triangle at once (shape: sims x 9)."""
    numerator = np.where(FACTOR_MASK, cumulative[:, :, 1:], 0.0).sum(axis=1)
    denominator = np.where(FACTOR_MASK, cumulative[:, :, :-1], 0.0).sum(axis=1)
    return np.divide(numerator, denominator, out=np.ones_like(numerator), where=denominator > 0)


def _project_future_increments(cumulative: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Expected future incremental paid per simulation, accident year, and lag (zero in the known triangle)."""
    projected = np.where(KNOWN_MASK, cumulative, 0.0)
    for lag in range(1, N):
        future = ROWS + lag > N - 1
        projected[:, future, lag] = projected[:, future, lag - 1] * factors[:, lag - 1 : lag]
    increments = np.diff(projected, axis=2, prepend=0.0)
    return np.where(KNOWN_MASK, 0.0, increments)


def simulate_odp_reserves(paid: np.ndarray, n_sims: int, seed: int) -> np.ndarray:
    """Simulated total reserves: residual resampling for parameter error, gamma draws for process error."""
    rng = np.random.default_rng(seed)
    fitted = fit_incremental_means(paid)
    residuals, phi = compute_pearson_residuals(paid, fitted)
    pool = residuals[RESAMPLE_MASK]
    draws = rng.choice(pool, size=(n_sims, N, N))
    pseudo = np.where(KNOWN_MASK, fitted + draws * np.sqrt(np.abs(fitted)), 0.0)
    cumulative = np.cumsum(pseudo, axis=2)
    means = _project_future_increments(cumulative, _simulate_factors(cumulative))
    if phi <= 0:
        return means.sum(axis=(1, 2))
    magnitude = np.abs(means)
    shape = np.divide(magnitude, phi, out=np.zeros_like(magnitude), where=magnitude > 0)
    process = np.where(shape > 0, rng.gamma(np.maximum(shape, 1e-12), phi), 0.0)
    return (np.sign(means) * process).sum(axis=(1, 2))
