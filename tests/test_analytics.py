"""Unit tests for data loading, cleaning, KPI calculations, and Plotly charts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from modules.data_cleaning import (
    AGE_GROUP_ORDER,
    TENURE_BAND_ORDER,
    apply_global_filters,
    clean_and_prepare_data,
)
from modules.data_loader import DatasetLoadError, load_raw_bank_data
from modules.kpi_calculations import (
    compute_age_gender_matrix,
    compute_high_balance_summary,
    compute_overview_kpis,
    generate_dynamic_insights,
    summarize_by_dimension,
)
from modules.visualizations import (
    plot_churn_distribution_bar,
    plot_churn_heatmap,
    plot_churn_share_donut,
    plot_country_distribution,
    plot_demographics_overview,
    plot_dimension_churn_rate,
    plot_geo_rates_comparison,
    plot_high_balance_comparison,
    plot_numeric_distribution_by_churn,
    plot_retained_vs_churned_grouped,
    plot_salary_vs_balance_scatter,
    plot_tenure_year_trend,
)


def test_load_actual_csv_and_overview_kpis() -> None:
    raw_df = load_raw_bank_data()
    df, report = clean_and_prepare_data(raw_df)

    assert len(df) == 10_000
    assert report.final_rows == 10_000
    assert report.dropped_invalid_target_rows == 0

    kpis = compute_overview_kpis(df)
    assert kpis["total_customers"] == 10_000
    assert kpis["churned_customers"] == 2_037
    assert kpis["retained_customers"] == 7_963
    assert kpis["churn_rate"] == 20.37
    assert kpis["retention_rate"] == 79.63


def test_missing_file_raises_dataset_load_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(DatasetLoadError):
        load_raw_bank_data(missing)


def test_cleaning_handles_missing_and_unexpected_values() -> None:
    sample = pd.DataFrame(
        {
            "Year": [2025, 2025, 2025, 2025],
            "CustomerId": [101, 101, 102, 103],
            "Surname": ["Smith", "Smith", None, "Doe"],
            "CreditScore": [650, 650, None, 720],
            "Geography": ["France", "France", "Italy", None],
            "Gender": ["Female", "Female", "Non-Binary", "Male"],
            "Age": [35, 35, 50, None],
            "Tenure": [3, 3, 7, 1],
            "Balance": [10000.0, 10000.0, -50.0, None],
            "NumOfProducts": [1, 1, 2, 3],
            "HasCrCard": [1, 1, None, 0],
            "IsActiveMember": [1, 1, 0, None],
            "EstimatedSalary": [50000.0, 50000.0, None, 80000.0],
            "Exited": [0, 0, 1, 99],  # 99 is invalid -> should be dropped
        }
    )

    cleaned, report = clean_and_prepare_data(sample)
    assert report.initial_rows == 4
    assert report.dropped_invalid_target_rows == 1
    assert report.duplicate_rows_removed == 1
    assert len(cleaned) == 2
    assert "Italy" in report.unexpected_geographies
    assert "Non-Binary" in report.unexpected_genders
    assert (cleaned["Balance"] >= 0).all()
    assert cleaned.isna().sum().sum() == 0


def test_empty_dataframe_handling_in_kpis_and_charts() -> None:
    raw_df = load_raw_bank_data()
    df, _ = clean_and_prepare_data(raw_df)
    empty_df = apply_global_filters(
        df,
        geographies=[],
        genders=["Male"],
        age_range=(18, 92),
        tenure_range=(0, 10),
        exit_status="All",
    )
    assert empty_df.empty

    kpis = compute_overview_kpis(empty_df)
    assert kpis["total_customers"] == 0
    assert kpis["churn_rate"] == 0.0

    hb_df, threshold, hb_kpis = compute_high_balance_summary(empty_df, percentile=75)
    assert hb_df.empty
    assert threshold == 0.0
    assert hb_kpis["total_high_balance"] == 0

    geo_empty = summarize_by_dimension(empty_df, "Geography")
    assert geo_empty.empty
    rate_empty, count_empty = compute_age_gender_matrix(empty_df)
    assert rate_empty.empty and count_empty.empty
    assert generate_dynamic_insights(empty_df)

    # All chart builders should return valid Plotly Figure placeholders on empty data
    figs = [
        plot_churn_distribution_bar(empty_df),
        plot_churn_share_donut(empty_df),
        plot_country_distribution(empty_df),
        plot_demographics_overview(empty_df, AGE_GROUP_ORDER),
        plot_geo_rates_comparison(geo_empty),
        plot_dimension_churn_rate(geo_empty, "Geography", "Empty", "Country"),
        plot_retained_vs_churned_grouped(geo_empty, "Geography", "Empty", "Country"),
        plot_churn_heatmap(rate_empty, "Empty", "X", "Y", count_empty),
        plot_tenure_year_trend(summarize_by_dimension(empty_df, "Tenure")),
        plot_numeric_distribution_by_churn(empty_df, "Balance", "Empty", "Balance"),
        plot_salary_vs_balance_scatter(empty_df),
        plot_high_balance_comparison(empty_df, 0.0),
    ]
    assert all(isinstance(fig, go.Figure) for fig in figs)


def test_dimension_summaries_and_high_balance_on_real_data() -> None:
    raw_df = load_raw_bank_data()
    df, _ = clean_and_prepare_data(raw_df)

    geo = summarize_by_dimension(df, "Geography")
    assert set(geo["Geography"]) == {"France", "Germany", "Spain"}
    germany = geo.loc[geo["Geography"] == "Germany"].iloc[0]
    assert germany["Churn Rate (%)"] == 32.44

    tenure = summarize_by_dimension(df, "TenureBand", category_order=TENURE_BAND_ORDER)
    assert list(tenure["TenureBand"]) == list(TENURE_BAND_ORDER)

    hb_df, threshold, hb_kpis = compute_high_balance_summary(df, percentile=75)
    assert threshold == pytest.approx(127644.24, abs=0.05)
    assert hb_kpis["total_high_balance"] == len(hb_df) == 2500
    assert hb_kpis["high_balance_churned"] + hb_kpis["high_balance_retained"] == 2500
