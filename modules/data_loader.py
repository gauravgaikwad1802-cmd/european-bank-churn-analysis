"""Data loading and schema validation utilities for European Bank customer data.

This module keeps file discovery, CSV reading, and structural validation separate
from UI code so errors are caught early and clearly reported.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "CustomerId",
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited",
)

OPTIONAL_COLUMNS: tuple[str, ...] = ("Year", "Surname")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "European_Bank.csv"


class DatasetLoadError(Exception):
    """Raised when the customer CSV file cannot be located, read, or validated."""


def resolve_dataset_path(custom_path: str | Path | None = None) -> Path:
    """Resolve the path to European_Bank.csv without modifying any source files.

    Search order:
    1. Explicit ``custom_path`` if supplied.
    2. ``European_Bank.csv`` in the project root directory.
    3. ``European_Bank.csv`` in the parent directory (fallback).
    """
    if custom_path is not None:
        candidate = Path(custom_path)
        if candidate.is_file():
            return candidate
        raise DatasetLoadError(
            f"Dataset file not found at specified path: {candidate}"
        )

    candidates = (
        DEFAULT_DATA_PATH,
        PROJECT_ROOT.parent / "European_Bank.csv",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(path) for path in candidates)
    raise DatasetLoadError(
        f"Could not locate European_Bank.csv. Searched: {searched}"
    )


def validate_columns(
    df: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_COLUMNS,
) -> None:
    """Verify that all required columns are present and the DataFrame is non-empty."""
    if df.empty:
        raise DatasetLoadError(
            "European_Bank.csv was loaded but contains 0 rows."
        )

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise DatasetLoadError(
            "European_Bank.csv is missing required column(s): "
            + ", ".join(missing)
        )


def load_raw_bank_data(file_path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw European Bank CSV into a pandas DataFrame safely.

    Parameters
    ----------
    file_path:
        Optional custom path to the CSV file. If omitted, looks in the project
        root and parent folder.

    Returns
    -------
    pd.DataFrame
        Unmodified copy of the CSV records.
    """
    resolved_path = resolve_dataset_path(file_path)

    try:
        df = pd.read_csv(resolved_path)
    except pd.errors.EmptyDataError as exc:
        raise DatasetLoadError(
            f"The file '{resolved_path.name}' is empty or has no header row."
        ) from exc
    except pd.errors.ParserError as exc:
        raise DatasetLoadError(
            f"Could not parse '{resolved_path.name}' as a valid CSV: {exc}"
        ) from exc
    except OSError as exc:
        raise DatasetLoadError(
            f"Unable to read '{resolved_path}': {exc}"
        ) from exc

    # Normalize accidental leading/trailing whitespace in column headers.
    df.columns = [str(col).strip() for col in df.columns]
    validate_columns(df)
    return df
