"""Reusable KPI calculations and segment aggregations for European Bank churn data.

All metrics are computed dynamically from the supplied DataFrame, with safe
handling for empty DataFrames and zero denominators.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from modules.data_cleaning import AGE_GROUP_ORDER


def compute_overview_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute core executive KPIs for the currently selected customer cohort."""
    total_customers = int(len(df))
    if total_customers == 0:
        return {
            "total_customers": 0,
            "churned_customers": 0,
            "retained_customers": 0,
            "churn_rate": 0.0,
            "retention_rate": 0.0,
            "avg_balance": 0.0,
            "avg_credit_score": 0.0,
            "avg_age": 0.0,
        }

    churned_customers = int((df["Exited"] == 1).sum())
    retained_customers = total_customers - churned_customers
    churn_rate = (churned_customers / total_customers) * 100.0
    retention_rate = (retained_customers / total_customers) * 100.0

    return {
        "total_customers": total_customers,
        "churned_customers": churned_customers,
        "retained_customers": retained_customers,
        "churn_rate": round(churn_rate, 2),
        "retention_rate": round(retention_rate, 2),
        "avg_balance": round(float(df["Balance"].mean()), 2),
        "avg_credit_score": round(float(df["CreditScore"].mean()), 1),
        "avg_age": round(float(df["Age"].mean()), 1),
    }


def summarize_by_dimension(
    df: pd.DataFrame,
    group_col: str,
    category_order: Sequence[Any] | None = None,
    include_financials: bool = False,
) -> pd.DataFrame:
    """Aggregate customer counts, churn counts, and churn/retention rates by a column.

    Parameters
    ----------
    df:
        Cleaned (and optionally filtered) customer DataFrame.
    group_col:
        Column name to group by (e.g., ``Geography``, ``AgeGroup``, ``TenureBand``).
    category_order:
        Optional explicit ordering for the grouped categories.
    include_financials:
        When True, includes average Balance and average CreditScore per group.
    """
    base_columns = [
        group_col,
        "Total Customers",
        "Churned Customers",
        "Retained Customers",
        "Churn Rate (%)",
        "Retention Rate (%)",
        "Customer Share (%)",
    ]
    if include_financials:
        base_columns.extend(["Avg Balance (€)", "Avg Credit Score"])

    if df.empty or group_col not in df.columns:
        return pd.DataFrame(columns=base_columns)

    total_all = len(df)
    grouped = (
        df.groupby(group_col, dropna=False, observed=False)
        .agg(
            total_customers=("Exited", "count"),
            churned_customers=("Exited", "sum"),
            avg_balance=("Balance", "mean"),
            avg_credit_score=("CreditScore", "mean"),
        )
        .reset_index()
    )

    grouped["Retained Customers"] = (
        grouped["total_customers"] - grouped["churned_customers"]
    ).astype(int)
    grouped["Churn Rate (%)"] = np.where(
        grouped["total_customers"] > 0,
        (grouped["churned_customers"] / grouped["total_customers"]) * 100.0,
        0.0,
    ).round(2)
    grouped["Retention Rate (%)"] = np.where(
        grouped["total_customers"] > 0,
        (grouped["Retained Customers"] / grouped["total_customers"]) * 100.0,
        0.0,
    ).round(2)
    grouped["Customer Share (%)"] = np.where(
        total_all > 0,
        (grouped["total_customers"] / total_all) * 100.0,
        0.0,
    ).round(2)

    grouped = grouped.rename(
        columns={
            "total_customers": "Total Customers",
            "churned_customers": "Churned Customers",
            "avg_balance": "Avg Balance (€)",
            "avg_credit_score": "Avg Credit Score",
        }
    )
    grouped["Avg Balance (€)"] = grouped["Avg Balance (€)"].round(2)
    grouped["Avg Credit Score"] = grouped["Avg Credit Score"].round(1)

    if category_order is not None:
        order_map = {val: idx for idx, val in enumerate(category_order)}
        grouped["_sort_order"] = grouped[group_col].map(order_map).fillna(len(order_map))
        grouped = grouped.sort_values("_sort_order").drop(columns=["_sort_order"])
    else:
        grouped = grouped.sort_values("Total Customers", ascending=False)

    return grouped[base_columns].reset_index(drop=True)


def compute_age_gender_matrix(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Churn Rate (%) and Customer Count matrices across AgeGroup x Gender."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    rate_pivot = df.pivot_table(
        index="AgeGroup",
        columns="Gender",
        values="Exited",
        aggfunc=lambda s: round(float(s.mean()) * 100.0, 2) if len(s) > 0 else 0.0,
        observed=False,
    )
    count_pivot = df.pivot_table(
        index="AgeGroup",
        columns="Gender",
        values="Exited",
        aggfunc="count",
        fill_value=0,
        observed=False,
    )

    ordered_ages = [age for age in AGE_GROUP_ORDER if age in rate_pivot.index]
    extra_ages = [age for age in rate_pivot.index if age not in ordered_ages]
    full_age_index = ordered_ages + extra_ages

    rate_pivot = rate_pivot.reindex(full_age_index)
    count_pivot = count_pivot.reindex(full_age_index)
    return rate_pivot, count_pivot


def compute_cross_churn_matrix(
    df: pd.DataFrame,
    row_col: str,
    col_col: str,
    row_order: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Compute a generic Churn Rate (%) pivot table for heatmap visualizations."""
    if df.empty or row_col not in df.columns or col_col not in df.columns:
        return pd.DataFrame()

    pivot = df.pivot_table(
        index=row_col,
        columns=col_col,
        values="Exited",
        aggfunc=lambda s: round(float(s.mean()) * 100.0, 2) if len(s) > 0 else 0.0,
        observed=False,
    )

    if row_order is not None:
        ordered = [item for item in row_order if item in pivot.index]
        extras = [item for item in pivot.index if item not in ordered]
        pivot = pivot.reindex(ordered + extras)

    return pivot


def compute_high_balance_summary(
    df: pd.DataFrame,
    percentile: int = 75,
) -> tuple[pd.DataFrame, float, dict[str, float | int]]:
    """Identify high-balance customers using a configurable percentile threshold.

    Parameters
    ----------
    df:
        Filtered customer DataFrame.
    percentile:
        Percentile cutoff (between 50 and 99) applied to ``Balance`` within ``df``.

    Returns
    -------
    tuple
        ``(high_balance_df, threshold_amount, kpis_dict)``
    """
    if df.empty:
        return (
            df.copy(),
            0.0,
            {
                "total_high_balance": 0,
                "high_balance_churned": 0,
                "high_balance_retained": 0,
                "high_balance_churn_rate": 0.0,
                "high_balance_retention_rate": 0.0,
                "share_of_cohort": 0.0,
            },
        )

    bounded_pct = max(0, min(99, int(percentile)))
    threshold = float(np.percentile(df["Balance"], bounded_pct))
    high_bal_df = df.loc[df["Balance"] >= threshold].copy()

    total_hb = int(len(high_bal_df))
    churned_hb = int((high_bal_df["Exited"] == 1).sum()) if total_hb > 0 else 0
    retained_hb = total_hb - churned_hb
    churn_rate_hb = (churned_hb / total_hb) * 100.0 if total_hb > 0 else 0.0
    retention_rate_hb = (retained_hb / total_hb) * 100.0 if total_hb > 0 else 0.0
    share_of_cohort = (total_hb / len(df)) * 100.0 if len(df) > 0 else 0.0

    return (
        high_bal_df,
        round(threshold, 2),
        {
            "total_high_balance": total_hb,
            "high_balance_churned": churned_hb,
            "high_balance_retained": retained_hb,
            "high_balance_churn_rate": round(churn_rate_hb, 2),
            "high_balance_retention_rate": round(retention_rate_hb, 2),
            "share_of_cohort": round(share_of_cohort, 2),
        },
    )


def generate_dynamic_insights(df: pd.DataFrame) -> list[str]:
    """Generate factual, data-backed insight bullet points from the active DataFrame."""
    if df.empty:
        return ["No records match the current filter selection."]

    insights: list[str] = []

    # 1. Highest-churn country (when multiple geographies exist)
    geo_summary = summarize_by_dimension(df, "Geography")
    if not geo_summary.empty:
        top_geo = geo_summary.sort_values("Churn Rate (%)", ascending=False).iloc[0]
        insights.append(
            f"**Geography:** **{top_geo['Geography']}** has the highest churn rate at "
            f"**{top_geo['Churn Rate (%)']:.2f}%** "
            f"({int(top_geo['Churned Customers']):,} of {int(top_geo['Total Customers']):,} customers)."
        )

    # 2. Highest-churn age group
    age_summary = summarize_by_dimension(df, "AgeGroup", category_order=AGE_GROUP_ORDER)
    if not age_summary.empty:
        top_age = age_summary.sort_values("Churn Rate (%)", ascending=False).iloc[0]
        insights.append(
            f"**Age Segment:** Customers aged **{top_age['AgeGroup']}** show the highest churn at "
            f"**{top_age['Churn Rate (%)']:.2f}%** "
            f"({int(top_age['Churned Customers']):,} churned)."
        )

    # 3. Engagement impact
    eng_summary = summarize_by_dimension(df, "EngagementLabel")
    if len(eng_summary) >= 2:
        eng_map = eng_summary.set_index("EngagementLabel")["Churn Rate (%)"].to_dict()
        if "Inactive Member" in eng_map and "Active Member" in eng_map:
            insights.append(
                f"**Engagement:** Inactive members churn at **{eng_map['Inactive Member']:.2f}%** "
                f"compared with **{eng_map['Active Member']:.2f}%** for active members."
            )

    # 4. Product count contrast
    prod_summary = summarize_by_dimension(df, "NumOfProducts")
    if not prod_summary.empty:
        lowest_prod = prod_summary.sort_values("Churn Rate (%)", ascending=True).iloc[0]
        highest_prod = prod_summary.sort_values("Churn Rate (%)", ascending=False).iloc[0]
        if int(lowest_prod["NumOfProducts"]) != int(highest_prod["NumOfProducts"]):
            insights.append(
                f"**Product Holding:** Customers with **{int(lowest_prod['NumOfProducts'])}** product(s) "
                f"have the lowest churn (**{lowest_prod['Churn Rate (%)']:.2f}%**), while "
                f"**{int(highest_prod['NumOfProducts'])}** product(s) reaches "
                f"**{highest_prod['Churn Rate (%)']:.2f}%**."
            )

    # 5. Zero vs positive balance contrast
    bal_summary = summarize_by_dimension(df, "ZeroBalanceFlag")
    if len(bal_summary) >= 2:
        bal_map = bal_summary.set_index("ZeroBalanceFlag")["Churn Rate (%)"].to_dict()
        pos_key = "Positive Balance (>€0)"
        zero_key = "Zero Balance (€0)"
        if pos_key in bal_map and zero_key in bal_map:
            insights.append(
                f"**Account Balance:** Positive-balance customers churn at "
                f"**{bal_map[pos_key]:.2f}%** vs **{bal_map[zero_key]:.2f}%** for zero-balance accounts."
            )

    return insights
