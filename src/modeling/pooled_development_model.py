"""Industry-pooled LightGBM: incremental paid loss ratio from any known lag to any later lag, per line."""

from __future__ import annotations

from itertools import product

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.core.lrscp_config import LrscpModelConfig
from src.core.lrscp_contracts import LossTriangle
from src.modeling.chain_ladder_methods import N

FEATURES: tuple[str, ...] = (
    "lag", "horizon", "paid_ratio", "reported_ratio", "booked_ratio", "case_to_paid", "log_premium",
)
# (accident year, lag index, horizon) triplets whose target cell was known at the 1997 valuation.
TRAINING_CELLS = tuple((i, j, h) for i, j, h in product(range(N), range(N), range(1, N)) if i + j + h <= N - 1)


def describe_cell(triangle: LossTriangle, year: int, lag: int) -> dict[str, float]:
    """Features of one accident year at one known lag, all scaled by that year's net earned premium."""
    premium = triangle.premium[year]
    paid = triangle.paid[year, lag]
    return {
        "lag": lag + 1,
        "paid_ratio": paid / premium,
        "reported_ratio": triangle.reported[year, lag] / premium,
        "booked_ratio": triangle.booked[year, lag] / premium,
        "case_to_paid": (triangle.reported[year, lag] - paid) / max(paid, 1.0),
        "log_premium": float(np.log(premium)),
    }


def build_training_rows(triangle: LossTriangle) -> list[dict[str, float]]:
    """One row per known (accident year, lag, horizon): target is paid growth over the horizon / premium."""
    rows = []
    for year, lag, horizon in TRAINING_CELLS:
        target = (triangle.paid[year, lag + horizon] - triangle.paid[year, lag]) / triangle.premium[year]
        rows.append({**describe_cell(triangle, year, lag), "horizon": horizon, "target": target})
    return rows


def build_prediction_rows(triangle: LossTriangle) -> list[dict[str, float]]:
    """One row per open accident year, from its 1997 lag to lag 10."""
    return [{**describe_cell(triangle, year, N - 1 - year), "horizon": year} for year in range(1, N)]


def fit_pooled_development(triangles: tuple[LossTriangle, ...], config: LrscpModelConfig) -> lgb.LGBMRegressor:
    """Fit one LightGBM on every known development cell of every company in a line."""
    train = pd.DataFrame([row for tri in triangles for row in build_training_rows(tri)])
    model = lgb.LGBMRegressor(
        n_estimators=config.lgbm_rounds,
        learning_rate=config.lgbm_learning_rate,
        num_leaves=config.lgbm_num_leaves,
        min_child_samples=config.lgbm_min_child_samples,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=config.seed,
        verbose=-1,
    )
    return model.fit(train[list(FEATURES)], train["target"])


def predict_pooled_reserves(model: lgb.LGBMRegressor, triangle: LossTriangle) -> np.ndarray:
    """Reserve per accident year (zero for the oldest year, already at lag 10)."""
    rows = pd.DataFrame(build_prediction_rows(triangle))[list(FEATURES)]
    ratios = model.predict(rows)
    return np.concatenate([[0.0], ratios * triangle.premium[1:]])


def summarize_feature_gain(models: list[lgb.LGBMRegressor]) -> pd.Series:
    """Share of total split gain per feature, summed over the per-line models (percent)."""
    gains = sum(pd.Series(m.booster_.feature_importance("gain"), index=FEATURES) for m in models)
    return (100 * gains / gains.sum()).round(2).sort_values(ascending=False)
