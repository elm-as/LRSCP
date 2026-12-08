"""CAS Loss Reserving Database ingestion: six Schedule P lines, column normalization, and schema checks."""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd

from src.core.lrscp_config import FIRST_ACCIDENT_YEAR, LINES, N_LAGS, RAW_COLUMNS
from src.core.lrscp_contracts import LrscpDataError

DOWNLOAD_HINT = 'curl.exe -L -o data/raw/{stem}_pos.csv "https://www.casact.org/sites/default/files/2021-04/{stem}_pos.csv"'
# Each file suffixes the loss columns with a Schedule P part letter (B, C, D, h1, ...); the meaning is identical.
SUFFIX_PATTERN = re.compile(r"_[A-Za-z0-9]+$")


def normalize_schedule_p_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop the Schedule P part suffix from loss and premium columns, and check the resulting schema."""
    names = {col: col if col in ("GRCODE", "GRNAME") else SUFFIX_PATTERN.sub("", col) for col in frame.columns}
    renamed = frame.rename(columns=names)
    if tuple(renamed.columns) != RAW_COLUMNS:
        raise LrscpDataError(f"Unexpected columns: {list(renamed.columns)}")
    years = renamed["AccidentYear"]
    if years.min() != FIRST_ACCIDENT_YEAR or years.max() != FIRST_ACCIDENT_YEAR + N_LAGS - 1:
        raise LrscpDataError("Accident years must run from 1988 to 1997.")
    if not renamed["DevelopmentLag"].between(1, N_LAGS).all():
        raise LrscpDataError("Development lags must run from 1 to 10.")
    if renamed.duplicated(["GRCODE", "AccidentYear", "DevelopmentLag"]).any():
        raise LrscpDataError("Duplicate (company, accident year, lag) cells.")
    return renamed


def read_schedule_p_line(raw_dir: Path, stem: str) -> pd.DataFrame:
    """Read one line of business and tag every row with its file stem."""
    path = raw_dir / f"{stem}_pos.csv"
    if not path.exists():
        raise LrscpDataError(f"Missing {path.name}. Download with: {DOWNLOAD_HINT.format(stem=stem)}")
    frame = normalize_schedule_p_columns(pd.read_csv(path))
    return frame.assign(line=stem)


def load_schedule_p(raw_dir: Path) -> pd.DataFrame:
    """Read and stack all six Schedule P lines (1988-1997 accident years, 10 development lags)."""
    return pd.concat([read_schedule_p_line(raw_dir, stem) for stem in LINES], ignore_index=True)
