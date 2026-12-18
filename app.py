"""European Bank Customer Churn Analytics — Interactive Streamlit Dashboard.

Phase 3 Data Analyst Internship Application (Unified Mentor).
Separates data loading, cleaning, KPI calculations, and Plotly charts into
dedicated modules under ``modules/``.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.data_cleaning import (
    AGE_GROUP_ORDER,
    CREDIT_TIER_ORDER,
    TENURE_BAND_ORDER,
    CleaningReport,
    apply_global_filters,
    clean_and_prepare_data,
)
from modules.data_loader import DatasetLoadError, load_raw_bank_data
from modules.kpi_calculations import (
    compute_age_gender_matrix,
    compute_cross_churn_matrix,
    compute_high_balance_summary,
    compute_overview_kpis,
    generate_dynamic_insights,
    summarize_by_dimension,
)
from modules.visualizations import (
    BLUE_ACCENT,
    NAVY_PRIMARY,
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

MODULES: tuple[str, ...] = (
    "Executive Overview",
    "Geographic Analysis",
    "Demographic Analysis",
    "Customer Tenure Analysis",
    "Financial Risk Analysis",
    "Banking Product Analysis",
    "Customer Engagement Analysis",
    "Customer Explorer",
)

CUSTOMER_DISPLAY_COLUMNS: tuple[str, ...] = (
    "CustomerId",
    "Geography",
    "Gender",
    "Age",
    "AgeGroup",
    "CreditScore",
    "Tenure",
    "Balance",
    "EstimatedSalary",
    "NumOfProducts",
    "CardHolderLabel",
    "EngagementLabel",
    "ChurnStatus",
)

st.set_page_config(
    page_title="European Bank — Customer Churn Analytics",
    page_icon=":material/account_balance:",
    layout="wide",
)


@st.cache_data(ttl="1h")
def get_prepared_dataset() -> tuple[pd.DataFrame, CleaningReport]:
    """Load and clean European_Bank.csv once and cache the prepared DataFrame."""
    raw_df = load_raw_bank_data()
    return clean_and_prepare_data(raw_df)


def init_filter_state(df: pd.DataFrame) -> dict[str, object]:
    """Initialize sidebar global filter defaults in session state."""
    geos = sorted(df["Geography"].unique().tolist())
    genders = sorted(df["Gender"].unique().tolist())
    age_bounds = (int(df["Age"].min()), int(df["Age"].max()))
    tenure_bounds = (int(df["Tenure"].min()), int(df["Tenure"].max()))

    defaults: dict[str, object] = {
        "global_geos": geos,
        "global_genders": genders,
        "global_age_range": age_bounds,
        "global_tenure_range": tenure_bounds,
        "global_exit_status": "All",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    return defaults


def reset_global_filters(defaults: dict[str, object]) -> None:
    """Reset all global sidebar filters back to full dataset defaults."""
    for key, val in defaults.items():
        st.session_state[key] = val


def build_customer_column_config() -> dict[str, object]:
    """Configure readable column formatting for customer data tables."""
    return {
        "CustomerId": st.column_config.NumberColumn("Customer ID", format="%d"),
        "Geography": st.column_config.TextColumn("Country"),
        "Gender": st.column_config.TextColumn("Gender"),
        "Age": st.column_config.NumberColumn("Age", format="%d"),
        "AgeGroup": st.column_config.TextColumn("Age group"),
        "CreditScore": st.column_config.NumberColumn("Credit score", format="%d"),
        "Tenure": st.column_config.NumberColumn("Tenure", format="%d yrs"),
        "Balance": st.column_config.NumberColumn("Balance", format="€%.2f"),
        "EstimatedSalary": st.column_config.NumberColumn(
            "Estimated salary", format="€%.2f"
        ),
        "NumOfProducts": st.column_config.NumberColumn("Products", format="%d"),
        "CardHolderLabel": st.column_config.TextColumn("Credit card"),
        "EngagementLabel": st.column_config.TextColumn("Engagement"),
        "ChurnStatus": st.column_config.TextColumn("Status"),
    }


def render_kpi_cards(kpis: dict[str, float | int]) -> None:
    """Render the 5 primary executive KPI cards in a balanced grid."""
    with st.grid(5, gap="medium"):
        st.metric(
            "Total customers",
            f"{int(kpis['total_customers']):,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Churned customers",
            f"{int(kpis['churned_customers']):,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Retained customers",
            f"{int(kpis['retained_customers']):,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Overall churn rate",
            f"{kpis['churn_rate']:.2f}%",
            border=True,
            height="stretch",
        )
        st.metric(
            "Retention rate",
            f"{kpis['retention_rate']:.2f}%",
            border=True,
            height="stretch",
        )


def render_executive_overview(df: pd.DataFrame) -> None:
    """Module 1: Executive KPI summary, distribution charts, and data-driven findings."""
    st.subheader("Executive overview", icon=":material/dashboard:")
    kpis = compute_overview_kpis(df)
    render_kpi_cards(kpis)

    st.space("small")
    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.plotly_chart(
                plot_churn_distribution_bar(df),
                key="exec_churn_bar",
                alt="Bar chart comparing retained versus churned customer counts",
            )
    with col_right:
        with st.container(border=True):
            st.plotly_chart(
                plot_churn_share_donut(df),
                key="exec_churn_donut",
                alt="Donut chart showing percentage split of retained and churned customers",
            )

    col_geo, col_demo = st.columns(2)
    with col_geo:
        with st.container(border=True):
            st.plotly_chart(
                plot_country_distribution(df),
                key="exec_country_dist",
                alt="Stacked bar chart of customer distribution across France, Germany, and Spain",
            )
    with col_demo:
        with st.container(border=True):
            st.plotly_chart(
                plot_demographics_overview(df, AGE_GROUP_ORDER),
                key="exec_demo_dist",
                alt="Grouped bar chart of customer counts by age group and gender",
            )

    with st.container(border=True):
        st.markdown("**Key analytical findings (computed from active cohort)**")
        for insight in generate_dynamic_insights(df):
            st.markdown(f"- {insight}")


def render_geographic_analysis(df: pd.DataFrame) -> None:
    """Module 2: Country-level customer counts, churn rates, and comparison table."""
    st.subheader("Geographic analysis", icon=":material/public:")
    geo_summary = summarize_by_dimension(df, "Geography", include_financials=True)

    if not geo_summary.empty:
        top_country = geo_summary.sort_values("Churn Rate (%)", ascending=False).iloc[0]
        largest_country = geo_summary.sort_values("Total Customers", ascending=False).iloc[0]
        with st.grid(3, gap="medium"):
            st.metric(
                "Highest churn country",
                str(top_country["Geography"]),
                f"{top_country['Churn Rate (%)']:.2f}% churn rate",
                border=True,
                height="stretch",
            )
            st.metric(
                "Largest customer base",
                str(largest_country["Geography"]),
                f"{int(largest_country['Total Customers']):,} customers",
                border=True,
                height="stretch",
            )
            st.metric(
                "Markets represented",
                f"{len(geo_summary)}",
                f"{int(geo_summary['Churned Customers'].sum()):,} total churned",
                border=True,
                height="stretch",
            )

    st.space("small")
    col_rates, col_counts = st.columns(2)
    with col_rates:
        with st.container(border=True):
            st.plotly_chart(
                plot_geo_rates_comparison(geo_summary),
                key="geo_rates_chart",
                alt="Grouped bar chart comparing churn and retention percentages across countries",
            )
    with col_counts:
        with st.container(border=True):
            st.plotly_chart(
                plot_country_distribution(df),
                key="geo_counts_chart",
                alt="Stacked bar chart of retained and churned customer counts by country",
            )

    with st.container(border=True):
        st.markdown("**Geographic comparison table**")
        st.dataframe(
            geo_summary,
            hide_index=True,
            column_config={
                "Total Customers": st.column_config.NumberColumn(format="%d"),
                "Churned Customers": st.column_config.NumberColumn(format="%d"),
                "Retained Customers": st.column_config.NumberColumn(format="%d"),
                "Churn Rate (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Retention Rate (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Customer Share (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Avg Balance (€)": st.column_config.NumberColumn(format="€%.2f"),
                "Avg Credit Score": st.column_config.NumberColumn(format="%.1f"),
            },
            alt="Geographic comparison table showing counts, churn rates, and average balance by country",
        )


def render_demographic_analysis(df: pd.DataFrame) -> None:
    """Module 3: Age group and gender churn breakdown plus interactive heatmaps."""
    st.subheader("Demographic analysis", icon=":material/groups:")
    age_summary = summarize_by_dimension(df, "AgeGroup", category_order=AGE_GROUP_ORDER)
    gender_summary = summarize_by_dimension(df, "Gender")
    rate_matrix, count_matrix = compute_age_gender_matrix(df)
    geo_age_matrix = compute_cross_churn_matrix(
        df, "AgeGroup", "Geography", row_order=AGE_GROUP_ORDER
    )

    col_age, col_gender = st.columns(2)
    with col_age:
        with st.container(border=True):
            st.plotly_chart(
                plot_dimension_churn_rate(
                    age_summary,
                    x_col="AgeGroup",
                    title="Churn rate by age group (%)",
                    x_label="Age group",
                ),
                key="demo_age_churn",
                alt="Bar chart of customer churn percentage across age groups",
            )
    with col_gender:
        with st.container(border=True):
            st.plotly_chart(
                plot_dimension_churn_rate(
                    gender_summary,
                    x_col="Gender",
                    title="Churn rate by gender (%)",
                    x_label="Gender",
                    bar_color=NAVY_PRIMARY,
                ),
                key="demo_gender_churn",
                alt="Bar chart comparing churn percentage between female and male customers",
            )

    col_hm1, col_hm2 = st.columns(2)
    with col_hm1:
        with st.container(border=True):
            st.plotly_chart(
                plot_churn_heatmap(
                    rate_matrix,
                    title="Churn rate heatmap: age group vs gender (%)",
                    x_label="Gender",
                    y_label="Age group",
                    count_matrix=count_matrix,
                ),
                key="demo_age_gender_heatmap",
                alt="Heatmap of churn rate percentages across age groups and gender",
            )
    with col_hm2:
        with st.container(border=True):
            st.plotly_chart(
                plot_churn_heatmap(
                    geo_age_matrix,
                    title="Churn rate heatmap: age group vs country (%)",
                    x_label="Country",
                    y_label="Age group",
                ),
                key="demo_age_geo_heatmap",
                alt="Heatmap of churn rate percentages across age groups and countries",
            )

    with st.container(border=True):
        st.markdown("**Age group breakdown table**")
        st.dataframe(
            age_summary,
            hide_index=True,
            column_config={
                "Churn Rate (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Retention Rate (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Customer Share (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
            alt="Demographic summary table across age bands",
        )


def render_tenure_analysis(df: pd.DataFrame) -> None:
    """Module 4: Tenure bands (New, Mid-term, Long-term) and year-by-year retention."""
    st.subheader("Customer tenure analysis", icon=":material/schedule:")
    tenure_band_summary = summarize_by_dimension(
        df, "TenureBand", category_order=TENURE_BAND_ORDER
    )
    tenure_year_summary = summarize_by_dimension(df, "Tenure")

    if not tenure_band_summary.empty:
        with st.grid(3, gap="medium"):
            for _, row in tenure_band_summary.iterrows():
                st.metric(
                    str(row["TenureBand"]),
                    f"{row['Churn Rate (%)']:.2f}% churn",
                    f"{int(row['Total Customers']):,} customers ({row['Customer Share (%)']:.1f}%)",
                    border=True,
                    height="stretch",
                )

    st.space("small")
    col_dist, col_ret = st.columns(2)
    with col_dist:
        with st.container(border=True):
            st.plotly_chart(
                plot_dimension_churn_rate(
                    tenure_band_summary,
                    x_col="TenureBand",
                    title="Churn rate by tenure segment (%)",
                    x_label="Tenure segment",
                ),
                key="tenure_band_churn",
                alt="Bar chart comparing churn percentages across new, mid-term, and long-term customers",
            )
    with col_ret:
        with st.container(border=True):
            st.plotly_chart(
                plot_retained_vs_churned_grouped(
                    tenure_band_summary,
                    x_col="TenureBand",
                    title="Retention vs churn comparison by tenure band (%)",
                    x_label="Tenure segment",
                    as_percentage=True,
                ),
                key="tenure_band_retention",
                alt="Stacked bar chart comparing retention and churn percentages across tenure segments",
            )

    with st.container(border=True):
        st.plotly_chart(
            plot_tenure_year_trend(tenure_year_summary),
            key="tenure_year_trend",
            alt="Combined bar and line chart of customer volume and churn rate by tenure year",
        )


def render_financial_risk_analysis(df: pd.DataFrame) -> None:
    """Module 5: Balance, salary, credit score, and configurable high-balance explorer."""
    st.subheader("Financial risk analysis", icon=":material/account_balance_wallet:")
    st.caption(
        "Note: Account balance reflects customer deposits/holdings and estimated salary "
        "reflects customer income estimates; neither figure represents actual bank revenue."
    )

    with st.container(border=True):
        percentile = st.slider(
            "High-balance percentile threshold (calculated on active filtered cohort)",
            min_value=50,
            max_value=95,
            value=75,
            step=5,
            key="hb_percentile_slider",
            help=(
                "Customers whose account balance meets or exceeds this percentile cutoff "
                "are classified as High-Balance customers."
            ),
        )
        high_bal_df, threshold, hb_kpis = compute_high_balance_summary(df, percentile)
        st.caption(
            f"Current threshold: **P{percentile} = €{threshold:,.2f}** "
            f"({hb_kpis['share_of_cohort']:.1f}% of active cohort)"
        )

    with st.grid(4, gap="medium"):
        st.metric(
            "High-balance customers",
            f"{int(hb_kpis['total_high_balance']):,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "High-balance churned",
            f"{int(hb_kpis['high_balance_churned']):,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "High-balance churn rate",
            f"{hb_kpis['high_balance_churn_rate']:.2f}%",
            border=True,
            height="stretch",
        )
        st.metric(
            "High-balance retained",
            f"{int(hb_kpis['high_balance_retained']):,}",
            border=True,
            height="stretch",
        )

    st.space("small")
    col_hb, col_zero = st.columns(2)
    with col_hb:
        with st.container(border=True):
            st.plotly_chart(
                plot_high_balance_comparison(df, threshold),
                key="fin_hb_compare",
                alt="Bar chart comparing churn rates between high-balance and standard-balance customers",
            )
    with col_zero:
        zero_summary = summarize_by_dimension(df, "ZeroBalanceFlag")
        with st.container(border=True):
            st.plotly_chart(
                plot_dimension_churn_rate(
                    zero_summary,
                    x_col="ZeroBalanceFlag",
                    title="Zero-balance vs positive-balance churn rate (%)",
                    x_label="Account balance category",
                    bar_color=NAVY_PRIMARY,
                ),
                key="fin_zero_balance",
                alt="Bar chart comparing churn rate for zero-balance versus positive-balance accounts",
            )

    col_bal_hist, col_sal_hist = st.columns(2)
    with col_bal_hist:
        with st.container(border=True):
            st.plotly_chart(
                plot_numeric_distribution_by_churn(
                    df,
                    value_col="Balance",
                    title="Account balance distribution by churn status",
                    x_label="Account balance (€)",
                    tick_prefix="€",
                ),
                key="fin_balance_hist",
                alt="Histogram of account balances split by retained and churned customers",
            )
    with col_sal_hist:
        with st.container(border=True):
            st.plotly_chart(
                plot_numeric_distribution_by_churn(
                    df,
                    value_col="EstimatedSalary",
                    title="Estimated salary distribution by churn status",
                    x_label="Estimated salary (€)",
                    tick_prefix="€",
                ),
                key="fin_salary_hist",
                alt="Histogram of estimated salaries split by retained and churned customers",
            )

    col_scatter, col_credit = st.columns(2)
    with col_scatter:
        with st.container(border=True):
            st.plotly_chart(
                plot_salary_vs_balance_scatter(df),
                key="fin_salary_vs_balance",
                alt="Scatter plot of estimated salary against account balance colored by churn status",
            )
    with col_credit:
        credit_summary = summarize_by_dimension(
            df, "CreditTier", category_order=CREDIT_TIER_ORDER
        )
        with st.container(border=True):
            st.plotly_chart(
                plot_dimension_churn_rate(
                    credit_summary,
                    x_col="CreditTier",
                    title="Churn rate by credit score tier (%)",
                    x_label="Credit score tier",
                ),
                key="fin_credit_tier",
                alt="Bar chart of churn rate across credit score tiers",
            )

    with st.container(border=True):
        st.markdown("**High-value customer explorer (sorted by balance descending)**")
        explorer_cols = [col for col in CUSTOMER_DISPLAY_COLUMNS if col in high_bal_df.columns]
        preview_df = high_bal_df[explorer_cols].sort_values("Balance", ascending=False)
        st.dataframe(
            preview_df,
            hide_index=True,
            column_config=build_customer_column_config(),
            alt="Interactive table of high-balance customers exceeding the configured percentile",
        )


def render_product_analysis(df: pd.DataFrame) -> None:
    """Module 6: Product count vs churn/retention and credit card ownership impact."""
    st.subheader("Banking product analysis", icon=":material/credit_card:")
    prod_summary = summarize_by_dimension(df, "NumOfProducts")
    if not prod_summary.empty:
        prod_summary = prod_summary.sort_values("NumOfProducts").reset_index(drop=True)
    card_summary = summarize_by_dimension(df, "CardHolderLabel")

    col_prod_rate, col_prod_vol = st.columns(2)
    with col_prod_rate:
        with st.container(border=True):
            st.plotly_chart(
                plot_dimension_churn_rate(
                    prod_summary,
                    x_col="NumOfProducts",
                    title="Churn rate by number of bank products (%)",
                    x_label="Number of products",
                ),
                key="prod_churn_rate",
                alt="Bar chart showing customer churn rates by number of bank products held",
            )
    with col_prod_vol:
        with st.container(border=True):
            st.plotly_chart(
                plot_retained_vs_churned_grouped(
                    prod_summary,
                    x_col="NumOfProducts",
                    title="Product count: retained vs churned customers",
                    x_label="Number of products",
                    as_percentage=False,
                ),
                key="prod_retained_churned",
                alt="Grouped bar chart comparing retained and churned customer counts by product count",
            )

    col_card, col_matrix = st.columns(2)
    with col_card:
        with st.container(border=True):
            st.plotly_chart(
                plot_dimension_churn_rate(
                    card_summary,
                    x_col="CardHolderLabel",
                    title="Churn rate by credit card ownership (%)",
                    x_label="Credit card status",
                    bar_color=BLUE_ACCENT,
                ),
                key="prod_card_churn",
                alt="Bar chart comparing churn rate between credit card holders and non-holders",
            )
    with col_matrix:
        prod_card_matrix = compute_cross_churn_matrix(
            df, "NumOfProducts", "CardHolderLabel"
        )
        with st.container(border=True):
            st.plotly_chart(
                plot_churn_heatmap(
                    prod_card_matrix,
                    title="Churn rate heatmap: product count vs credit card (%)",
                    x_label="Credit card ownership",
                    y_label="Number of products",
                ),
                key="prod_card_heatmap",
                alt="Heatmap of churn rates across product count and credit card ownership",
            )

    with st.container(border=True):
        st.markdown("**Product holding summary table**")
        st.dataframe(
            prod_summary,
            hide_index=True,
            column_config={
                "Churn Rate (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Retention Rate (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Customer Share (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
            alt="Summary table of customer counts and churn percentages by product count",
        )


def render_engagement_analysis(df: pd.DataFrame) -> None:
    """Module 7: Active vs inactive member churn and cross-segment engagement patterns."""
    st.subheader("Customer engagement analysis", icon=":material/bolt:")
    eng_summary = summarize_by_dimension(df, "EngagementLabel")
    eng_map = (
        eng_summary.set_index("EngagementLabel").to_dict("index")
        if not eng_summary.empty
        else {}
    )
    active_stats = eng_map.get(
        "Active Member", {"Total Customers": 0, "Churn Rate (%)": 0.0, "Retention Rate (%)": 0.0}
    )
    inactive_stats = eng_map.get(
        "Inactive Member", {"Total Customers": 0, "Churn Rate (%)": 0.0, "Retention Rate (%)": 0.0}
    )

    with st.grid(4, gap="medium"):
        st.metric(
            "Active members",
            f"{int(active_stats['Total Customers']):,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Active churn rate",
            f"{active_stats['Churn Rate (%)']:.2f}%",
            border=True,
            height="stretch",
        )
        st.metric(
            "Inactive members",
            f"{int(inactive_stats['Total Customers']):,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Inactive churn rate",
            f"{inactive_stats['Churn Rate (%)']:.2f}%",
            border=True,
            height="stretch",
        )

    st.space("small")
    col_rate, col_ret = st.columns(2)
    with col_rate:
        with st.container(border=True):
            st.plotly_chart(
                plot_dimension_churn_rate(
                    eng_summary,
                    x_col="EngagementLabel",
                    title="Churn rate: active vs inactive members (%)",
                    x_label="Engagement status",
                ),
                key="eng_churn_rate",
                alt="Bar chart comparing churn rate between active and inactive banking members",
            )
    with col_ret:
        with st.container(border=True):
            st.plotly_chart(
                plot_retained_vs_churned_grouped(
                    eng_summary,
                    x_col="EngagementLabel",
                    title="Retention vs churn share by engagement status (%)",
                    x_label="Engagement status",
                    as_percentage=True,
                ),
                key="eng_retention_share",
                alt="Stacked bar chart of retention and churn percentages for active versus inactive members",
            )

    col_geo_eng, col_age_eng = st.columns(2)
    with col_geo_eng:
        geo_eng_matrix = compute_cross_churn_matrix(df, "Geography", "EngagementLabel")
        with st.container(border=True):
            st.plotly_chart(
                plot_churn_heatmap(
                    geo_eng_matrix,
                    title="Churn rate heatmap: country vs engagement (%)",
                    x_label="Engagement status",
                    y_label="Country",
                ),
                key="eng_geo_heatmap",
                alt="Heatmap of churn rates by country and member engagement status",
            )
    with col_age_eng:
        age_eng_matrix = compute_cross_churn_matrix(
            df, "AgeGroup", "EngagementLabel", row_order=AGE_GROUP_ORDER
        )
        with st.container(border=True):
            st.plotly_chart(
                plot_churn_heatmap(
                    age_eng_matrix,
                    title="Churn rate heatmap: age group vs engagement (%)",
                    x_label="Engagement status",
                    y_label="Age group",
                ),
                key="eng_age_heatmap",
                alt="Heatmap of churn rates by age group and member engagement status",
            )


def render_customer_explorer(df: pd.DataFrame) -> None:
    """Module 8: Interactive multi-filter customer explorer with privacy-safe CSV export."""
    st.subheader("Customer explorer", icon=":material/table_view:")
    st.caption(
        "Refines the global cohort further with record-level attributes. "
        "Customer surnames are excluded to protect personal privacy."
    )

    if df.empty:
        st.warning(
            "No records are available from the global sidebar filters to explore.",
            title="Empty cohort",
            icon=":material/info:",
        )
        return

    with st.container(border=True):
        st.markdown("**Explorer filters**")
        r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
        with r1_c1:
            geo_opts = sorted(df["Geography"].unique().tolist())
            exp_geos = st.multiselect(
                "Geography", geo_opts, default=geo_opts, key="exp_geos"
            )
        with r1_c2:
            gender_opts = sorted(df["Gender"].unique().tolist())
            exp_genders = st.multiselect(
                "Gender", gender_opts, default=gender_opts, key="exp_genders"
            )
        with r1_c3:
            prod_opts = sorted(df["NumOfProducts"].unique().tolist())
            exp_prods = st.multiselect(
                "Number of products", prod_opts, default=prod_opts, key="exp_prods"
            )
        with r1_c4:
            exp_status = st.selectbox(
                "Exited status",
                ["All", "Retained (0)", "Churned (1)"],
                key="exp_status",
            )

        r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
        age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
        cs_min, cs_max = int(df["CreditScore"].min()), int(df["CreditScore"].max())
        ten_min, ten_max = int(df["Tenure"].min()), int(df["Tenure"].max())
        bal_min, bal_max = float(df["Balance"].min()), float(df["Balance"].max())

        with r2_c1:
            if age_min < age_max:
                exp_age = st.slider(
                    "Age", age_min, age_max, (age_min, age_max), key="exp_age"
                )
            else:
                exp_age = (age_min, age_max)
                st.caption(f"Age: {age_min}")
        with r2_c2:
            if cs_min < cs_max:
                exp_cs = st.slider(
                    "Credit score", cs_min, cs_max, (cs_min, cs_max), key="exp_cs"
                )
            else:
                exp_cs = (cs_min, cs_max)
                st.caption(f"Credit score: {cs_min}")
        with r2_c3:
            if ten_min < ten_max:
                exp_ten = st.slider(
                    "Tenure (years)",
                    ten_min,
                    ten_max,
                    (ten_min, ten_max),
                    key="exp_ten",
                )
            else:
                exp_ten = (ten_min, ten_max)
                st.caption(f"Tenure: {ten_min} yrs")
        with r2_c4:
            if bal_min < bal_max:
                exp_bal = st.slider(
                    "Balance (€)",
                    float(bal_min),
                    float(bal_max),
                    (float(bal_min), float(bal_max)),
                    key="exp_bal",
                )
            else:
                exp_bal = (bal_min, bal_max)
                st.caption(f"Balance: €{bal_min:,.2f}")

    mask = (
        df["Geography"].isin(exp_geos)
        & df["Gender"].isin(exp_genders)
        & df["NumOfProducts"].isin(exp_prods)
        & df["Age"].between(exp_age[0], exp_age[1])
        & df["CreditScore"].between(exp_cs[0], exp_cs[1])
        & df["Tenure"].between(exp_ten[0], exp_ten[1])
        & df["Balance"].between(exp_bal[0], exp_bal[1])
    )
    if exp_status == "Retained (0)":
        mask = mask & (df["Exited"] == 0)
    elif exp_status == "Churned (1)":
        mask = mask & (df["Exited"] == 1)

    explorer_cols = [col for col in CUSTOMER_DISPLAY_COLUMNS if col in df.columns]
    result_df = df.loc[mask, explorer_cols].copy()

    if result_df.empty:
        st.warning(
            "No customer records match the selected explorer filters.",
            title="No matching records",
            icon=":material/search_off:",
        )
        return

    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"**Matching customer records:** `{len(result_df):,}`")
        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download filtered CSV",
            data=csv_bytes,
            file_name="european_bank_filtered_customers.csv",
            mime="text/csv",
            icon=":material/download:",
            type="primary",
            key="download_filtered_csv",
        )

    st.dataframe(
        result_df,
        hide_index=True,
        column_config=build_customer_column_config(),
        key="customer_explorer_table",
        alt="Filtered European Bank customer records table excluding surnames",
    )


def main() -> None:
    """Application entrypoint coordinating data loading, sidebar filters, and views."""
    try:
        full_df, cleaning_report = get_prepared_dataset()
    except DatasetLoadError as exc:
        st.error(
            f"{exc}\n\nVerify that `European_Bank.csv` is present in the project folder.",
            title="Dataset loading error",
            icon=":material/error:",
        )
        st.stop()

    defaults = init_filter_state(full_df)

    with st.sidebar:
        st.markdown("### European Bank Analytics")
        st.caption("Navigation & global cohort filters")

        selected_module = st.radio(
            "Dashboard module",
            options=list(MODULES),
            key="active_module",
        )

        st.markdown("#### Global filters")
        geo_options = sorted(full_df["Geography"].unique().tolist())
        selected_geos = st.multiselect(
            "Geography",
            options=geo_options,
            key="global_geos",
        )

        gender_options = sorted(full_df["Gender"].unique().tolist())
        selected_genders = st.multiselect(
            "Gender",
            options=gender_options,
            key="global_genders",
        )

        age_min = int(full_df["Age"].min())
        age_max = int(full_df["Age"].max())
        selected_age_range = st.slider(
            "Age range",
            min_value=age_min,
            max_value=age_max,
            key="global_age_range",
        )

        tenure_min = int(full_df["Tenure"].min())
        tenure_max = int(full_df["Tenure"].max())
        selected_tenure_range = st.slider(
            "Tenure range (years)",
            min_value=tenure_min,
            max_value=tenure_max,
            key="global_tenure_range",
        )

        selected_exit = (
            st.segmented_control(
                "Customer exit status",
                options=["All", "Retained", "Churned"],
                key="global_exit_status",
            )
            or "All"
        )

        st.button(
            "Reset filters",
            icon=":material/restart_alt:",
            on_click=reset_global_filters,
            args=(defaults,),
            width="stretch",
            key="reset_global_filters_btn",
        )

        st.caption(
            f"Source integrity: {cleaning_report.final_rows:,} valid records • "
            f"{cleaning_report.dropped_invalid_target_rows} dropped • "
            f"{cleaning_report.imputed_numeric_cells + cleaning_report.imputed_categorical_cells} imputed cells"
        )

    filtered_df = apply_global_filters(
        full_df,
        geographies=selected_geos,
        genders=selected_genders,
        age_range=selected_age_range,
        tenure_range=selected_tenure_range,
        exit_status=selected_exit,
    )

    st.title("European Bank — Customer Churn Analytics", anchor=False)
    st.caption(
        f"Customer Segmentation & Churn Pattern Analytics • "
        f"Active cohort: **{len(filtered_df):,}** of **{len(full_df):,}** customers"
    )

    if filtered_df.empty and selected_module != "Customer Explorer":
        st.warning(
            "No customer records match your current sidebar filters. "
            "Adjust your filter selection or click **Reset filters** in the sidebar.",
            title="Empty filter selection",
            icon=":material/filter_alt_off:",
        )

    if selected_module == "Executive Overview":
        render_executive_overview(filtered_df)
    elif selected_module == "Geographic Analysis":
        render_geographic_analysis(filtered_df)
    elif selected_module == "Demographic Analysis":
        render_demographic_analysis(filtered_df)
    elif selected_module == "Customer Tenure Analysis":
        render_tenure_analysis(filtered_df)
    elif selected_module == "Financial Risk Analysis":
        render_financial_risk_analysis(filtered_df)
    elif selected_module == "Banking Product Analysis":
        render_product_analysis(filtered_df)
    elif selected_module == "Customer Engagement Analysis":
        render_engagement_analysis(filtered_df)
    elif selected_module == "Customer Explorer":
        render_customer_explorer(filtered_df)


main()
