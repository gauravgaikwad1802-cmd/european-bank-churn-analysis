"""Data cleaning, defensive validation, feature engineering, and filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

AGE_GROUP_ORDER: tuple[str, ...] = ("Below 30", "30–45", "46–60", "60+")
TENURE_BAND_ORDER: tuple[str, ...] = (
    "New (0–2 yrs)",
    "Mid-term (3–5 yrs)",
    "Long-term (6–10 yrs)",
)
CREDIT_TIER_ORDER: tuple[str, ...] = (
    "Poor (<580)",
    "Fair (580–669)",
    "Good (670–739)",
    "Very Good (740–799)",
    "Excellent (800+)",
)

NUMERIC_INT_COLUMNS: tuple[str, ...] = (
    "CustomerId",
    "CreditScore",
    "Age",
    "Tenure",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "Exited",
)
NUMERIC_FLOAT_COLUMNS: tuple[str, ...] = ("Balance", "EstimatedSalary")


@dataclass(frozen=True)
class CleaningReport:
    """Summary of data quality checks performed during preprocessing."""

    initial_rows: int
    final_rows: int
    dropped_invalid_target_rows: int
    duplicate_rows_removed: int
    imputed_numeric_cells: int
    imputed_categorical_cells: int
    unexpected_geographies: tuple[str, ...]
    unexpected_genders: tuple[str, ...]


def _clean_categorical_series(
    series: pd.Series,
    fallback: str = "Unknown",
) -> tuple[pd.Series, int]:
    """Strip whitespace and replace null/blank categorical entries safely."""
    missing_mask = series.isna()
    cleaned = series.astype("string").str.strip()
    blank_mask = missing_mask | (cleaned == "") | (cleaned.str.lower() == "nan")
    imputed_count = int(blank_mask.sum())
    cleaned = cleaned.mask(blank_mask, fallback)
    return cleaned.astype(str), imputed_count


def clean_and_prepare_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean raw banking records and engineer segmentation columns.

    Handles missing values, invalid numeric entries, duplicate CustomerIds,
    and unexpected category labels without modifying the source CSV.
    """
    df = raw_df.copy()
    initial_rows = len(df)

    # 1. Coerce numeric columns safely so corrupt strings become NaN instead of crashing.
    for col in NUMERIC_INT_COLUMNS + NUMERIC_FLOAT_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Year" in df.columns:
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

    # 2. Target column (Exited) and CustomerId must be valid (0 or 1 for Exited).
    valid_target_mask = df["Exited"].isin([0, 1]) & df["CustomerId"].notna()
    dropped_invalid_target_rows = int((~valid_target_mask).sum())
    df = df.loc[valid_target_mask].copy()

    # 3. Remove duplicate CustomerId entries, keeping the first occurrence.
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["CustomerId"], keep="first").copy()
    duplicate_rows_removed = before_dedup - len(df)

    # 4. Impute any missing numeric values safely using column medians (or 0 fallback).
    imputed_numeric_cells = 0
    for col in ("CreditScore", "Age", "Tenure", "NumOfProducts", "Balance", "EstimatedSalary"):
        na_count = int(df[col].isna().sum())
        if na_count > 0:
            median_val = df[col].median()
            fill_val = 0.0 if pd.isna(median_val) else float(median_val)
            df[col] = df[col].fillna(fill_val)
            imputed_numeric_cells += na_count

    for flag_col in ("HasCrCard", "IsActiveMember"):
        na_mask = ~df[flag_col].isin([0, 1])
        na_count = int(na_mask.sum())
        if na_count > 0:
            df.loc[na_mask, flag_col] = 0
            imputed_numeric_cells += na_count

    # Enforce sensible non-negative bounds for Balance and EstimatedSalary.
    df["Balance"] = df["Balance"].clip(lower=0.0)
    df["EstimatedSalary"] = df["EstimatedSalary"].clip(lower=0.0)

    # Convert integer columns back to clean int64.
    for col in NUMERIC_INT_COLUMNS:
        df[col] = df[col].round().astype("int64")

    if "Year" in df.columns:
        year_fill = df["Year"].median()
        df["Year"] = df["Year"].fillna(0 if pd.isna(year_fill) else year_fill).round().astype("int64")

    # 5. Clean categorical fields and record any unexpected categories.
    imputed_categorical_cells = 0
    df["Geography"], geo_imputed = _clean_categorical_series(df["Geography"])
    df["Gender"], gender_imputed = _clean_categorical_series(df["Gender"])
    imputed_categorical_cells += geo_imputed + gender_imputed

    if "Surname" in df.columns:
        df["Surname"], _ = _clean_categorical_series(df["Surname"], fallback="Redacted")

    expected_geos = {"France", "Germany", "Spain"}
    expected_genders = {"Female", "Male"}
    unexpected_geographies = tuple(sorted(set(df["Geography"].unique()) - expected_geos))
    unexpected_genders = tuple(sorted(set(df["Gender"].unique()) - expected_genders))

    # 6. Engineer analytical segments needed across the dashboard modules.
    df["ChurnStatus"] = np.where(df["Exited"] == 1, "Churned", "Retained")
    df["EngagementLabel"] = np.where(
        df["IsActiveMember"] == 1, "Active Member", "Inactive Member"
    )
    df["CardHolderLabel"] = np.where(
        df["HasCrCard"] == 1, "Credit Card Holder", "No Credit Card"
    )
    df["ZeroBalanceFlag"] = np.where(
        df["Balance"] == 0, "Zero Balance (€0)", "Positive Balance (>€0)"
    )

    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[-np.inf, 29, 45, 60, np.inf],
        labels=list(AGE_GROUP_ORDER),
        right=True,
    ).astype(str)

    df["TenureBand"] = pd.cut(
        df["Tenure"],
        bins=[-np.inf, 2, 5, np.inf],
        labels=list(TENURE_BAND_ORDER),
        right=True,
    ).astype(str)

    df["CreditTier"] = pd.cut(
        df["CreditScore"],
        bins=[-np.inf, 579, 669, 739, 799, np.inf],
        labels=list(CREDIT_TIER_ORDER),
        right=True,
    ).astype(str)

    report = CleaningReport(
        initial_rows=initial_rows,
        final_rows=len(df),
        dropped_invalid_target_rows=dropped_invalid_target_rows,
        duplicate_rows_removed=duplicate_rows_removed,
        imputed_numeric_cells=imputed_numeric_cells,
        imputed_categorical_cells=imputed_categorical_cells,
        unexpected_geographies=unexpected_geographies,
        unexpected_genders=unexpected_genders,
    )
    return df, report


def apply_global_filters(
    df: pd.DataFrame,
    geographies: Sequence[str],
    genders: Sequence[str],
    age_range: tuple[int, int],
    tenure_range: tuple[int, int],
    exit_status: str = "All",
) -> pd.DataFrame:
    """Apply sidebar global filters consistently to produce the working cohort."""
    if df.empty:
        return df.copy()

    mask = (
        df["Geography"].isin(geographies)
        & df["Gender"].isin(genders)
        & df["Age"].between(age_range[0], age_range[1])
        & df["Tenure"].between(tenure_range[0], tenure_range[1])
    )

    if exit_status == "Retained":
        mask = mask & (df["Exited"] == 0)
    elif exit_status == "Churned":
        mask = mask & (df["Exited"] == 1)

    return df.loc[mask].copy()
