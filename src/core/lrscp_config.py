"""Frozen configuration dataclasses, line-of-business registry, and method settings for LRSCP."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# File stem -> display name for the six Schedule P lines in the CAS Loss Reserving Database.
LINES: dict[str, str] = {
    "ppauto": "Private passenger auto",
    "comauto": "Commercial auto",
    "wkcomp": "Workers' compensation",
    "othliab": "Other liability",
    "medmal": "Medical malpractice",
    "prodliab": "Product liability",
}
RAW_COLUMNS: tuple[str, ...] = (
    "GRCODE", "GRNAME", "AccidentYear", "DevelopmentYear", "DevelopmentLag", "IncurLoss", "CumPaidLoss",
    "BulkLoss", "EarnedPremDIR", "EarnedPremCeded", "EarnedPremNet", "Single", "PostedReserve97",
)
FIRST_ACCIDENT_YEAR = 1988
VALUATION_YEAR = 1997
N_LAGS = 10
METHOD_NAMES: tuple[str, ...] = (
    "Company booked reserve",
    "Chain-ladder, paid",
    "Chain-ladder, reported incurred",
    "Cape Cod, paid",
    "Pooled LightGBM, paid",
)
STOCHASTIC_NAMES: tuple[str, ...] = ("Mack, paid", "ODP bootstrap, paid")
# Each method forecasts a different quantity at lag 10 and is scored against that quantity: paid methods
# against paid at lag 10, the incurred chain-ladder against reported incurred at lag 10, and the company's
# 1997 booked reserve against its own booked estimate ten years later (Schedule P reserve development).
OUTCOME_BASIS: dict[str, str] = {
    METHOD_NAMES[0]: "booked",
    METHOD_NAMES[1]: "paid",
    METHOD_NAMES[2]: "reported",
    METHOD_NAMES[3]: "paid",
    METHOD_NAMES[4]: "paid",
}


@dataclass(frozen=True)
class LrscpPathConfig:
    """Filesystem paths for the CAS CSV files, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    images_dir: Path
    results_json_path: Path
    dashboard_html_path: Path


@dataclass(frozen=True)
class LrscpModelConfig:
    """Bootstrap size, LightGBM settings, interval level, and seed."""

    bootstrap_sims: int = 1000
    interval_level: float = 0.90
    lgbm_rounds: int = 300
    lgbm_learning_rate: float = 0.03
    lgbm_num_leaves: int = 15
    lgbm_min_child_samples: int = 30
    tolerance_pct: float = 10.0
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Actuarial reporting palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    violet: str = "#7C3AED"
    dpi: int = 300


@dataclass(frozen=True)
class LrscpPipelineConfig:
    """Master immutable configuration for LRSCP."""

    paths: LrscpPathConfig
    model: LrscpModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> LrscpPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        artifacts = root / "artifacts"
        paths = LrscpPathConfig(
            project_root=root,
            raw_dir=root / "data" / "raw",
            artifacts_dir=artifacts,
            images_dir=root / "images",
            results_json_path=artifacts / "results.json",
            dashboard_html_path=artifacts / "dashboard.html",
        )
        return cls(paths=paths, model=LrscpModelConfig(), theme=PlotThemeConfig())
