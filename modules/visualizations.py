"""Reusable interactive Plotly visualization builders for European Bank analytics.

Every chart shares a consistent navy-blue, white, and light-blue banking design
system and safely handles empty DataFrames without raising exceptions.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Consistent banking color tokens
NAVY_DARK = "#0F2744"
NAVY_PRIMARY = "#0F3D7A"
BLUE_ACCENT = "#2563EB"
LIGHT_BLUE = "#93C5FD"
SOFT_BG_BLUE = "#EFF6FF"
SLATE_TEXT = "#334155"
GRID_COLOR = "#E2E8F0"

CHURN_COLOR = "#DC2626"      # Highlight churn risk clearly
RETAINED_COLOR = "#0F3D7A"   # Corporate navy for retained customers

STATUS_COLOR_MAP = {
    "Retained": RETAINED_COLOR,
    "Churned": CHURN_COLOR,
}

GENDER_COLOR_MAP = {
    "Male": "#1D4ED8",
    "Female": "#0284C7",
    "Unknown": "#64748B",
}


def _empty_figure(title: str, message: str = "No data matches the current filters.") -> go.Figure:
    """Return a clean placeholder figure when filtered results are empty."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14, "color": SLATE_TEXT},
    )
    fig.update_layout(
        title={"text": title, "x": 0.0, "font": {"size": 16, "color": NAVY_DARK}},
        xaxis={"visible": False},
        yaxis={"visible": False},
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=340,
        margin={"l": 24, "r": 24, "t": 56, "b": 24},
    )
    return fig


def _apply_banking_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 380,
) -> go.Figure:
    """Apply uniform banking typography, spacing, and grid styling to any Plotly figure."""
    fig.update_layout(
        title={
            "text": title,
            "x": 0.0,
            "font": {"size": 16, "color": NAVY_DARK, "family": "Inter, sans-serif"},
        },
        font={"family": "Inter, sans-serif", "color": SLATE_TEXT, "size": 12},
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=height,
        margin={"l": 48, "r": 24, "t": 56, "b": 48},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "title_text": "",
        },
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        showgrid=False,
        linecolor="#CBD5E1",
        tickfont={"color": SLATE_TEXT},
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont={"color": SLATE_TEXT},
    )
    return fig


def plot_churn_distribution_bar(df: pd.DataFrame) -> go.Figure:
    """Module 1: Bar chart showing Retained vs Churned customer counts."""
    title = "Customer churn distribution (count)"
    if df.empty:
        return _empty_figure(title)

    counts = (
        df["ChurnStatus"]
        .value_counts()
        .reindex(["Retained", "Churned"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["Status", "Customers"]

    fig = px.bar(
        counts,
        x="Status",
        y="Customers",
        color="Status",
        color_discrete_map=STATUS_COLOR_MAP,
        text="Customers",
    )
    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Customers: %{y:,}<extra></extra>",
    )
    fig.update_layout(showlegend=False)
    fig.update_yaxes(range=[0, max(counts["Customers"].max() * 1.18, 10)])
    return _apply_banking_layout(fig, title, "Customer status", "Number of customers", height=360)


def plot_churn_share_donut(df: pd.DataFrame) -> go.Figure:
    """Module 1: Donut chart comparing Retained vs Churned percentage share."""
    title = "Churned vs retained share (%)"
    if df.empty:
        return _empty_figure(title)

    counts = (
        df["ChurnStatus"]
        .value_counts()
        .reindex(["Retained", "Churned"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["Status", "Customers"]

    fig = px.pie(
        counts,
        names="Status",
        values="Customers",
        hole=0.58,
        color="Status",
        color_discrete_map=STATUS_COLOR_MAP,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
    )
    return _apply_banking_layout(fig, title, height=360)


def plot_country_distribution(df: pd.DataFrame) -> go.Figure:
    """Module 1 & 2: Stacked bar chart of customer count by country and churn status."""
    title = "Country-wise customer distribution by churn status"
    if df.empty:
        return _empty_figure(title)

    grouped = (
        df.groupby(["Geography", "ChurnStatus"], observed=False)
        .size()
        .reset_index(name="Customers")
    )
    country_totals = (
        df.groupby("Geography", observed=False)
        .size()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig = px.bar(
        grouped,
        x="Geography",
        y="Customers",
        color="ChurnStatus",
        barmode="stack",
        category_orders={"Geography": country_totals, "ChurnStatus": ["Retained", "Churned"]},
        color_discrete_map=STATUS_COLOR_MAP,
        text="Customers",
    )
    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="inside",
        hovertemplate="<b>%{x}</b> — %{fullData.name}<br>Customers: %{y:,}<extra></extra>",
    )
    return _apply_banking_layout(fig, title, "Country", "Number of customers", height=370)


def plot_demographics_overview(df: pd.DataFrame, age_order: tuple[str, ...]) -> go.Figure:
    """Module 1: Customer demographic profile across Age Group and Gender."""
    title = "Customer demographics by age group and gender"
    if df.empty:
        return _empty_figure(title)

    grouped = (
        df.groupby(["AgeGroup", "Gender"], observed=False)
        .size()
        .reset_index(name="Customers")
    )

    fig = px.bar(
        grouped,
        x="AgeGroup",
        y="Customers",
        color="Gender",
        barmode="group",
        category_orders={"AgeGroup": list(age_order)},
        color_discrete_map=GENDER_COLOR_MAP,
        text="Customers",
    )
    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
        hovertemplate="<b>%{x}</b> (%{fullData.name})<br>Customers: %{y:,}<extra></extra>",
    )
    fig.update_yaxes(range=[0, max(grouped["Customers"].max() * 1.18, 10)])
    return _apply_banking_layout(fig, title, "Age group", "Number of customers", height=370)


def plot_geo_rates_comparison(geo_summary: pd.DataFrame) -> go.Figure:
    """Module 2: Country-wise churn rate vs retention rate grouped bar chart."""
    title = "Churn vs retention rate by country (%)"
    if geo_summary.empty:
        return _empty_figure(title)

    melted = geo_summary.melt(
        id_vars=["Geography"],
        value_vars=["Churn Rate (%)", "Retention Rate (%)"],
        var_name="Metric",
        value_name="Percentage",
    )
    melted["Metric"] = melted["Metric"].replace(
        {"Churn Rate (%)": "Churned", "Retention Rate (%)": "Retained"}
    )

    fig = px.bar(
        melted,
        x="Geography",
        y="Percentage",
        color="Metric",
        barmode="group",
        color_discrete_map=STATUS_COLOR_MAP,
        text="Percentage",
    )
    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        hovertemplate="<b>%{x}</b> — %{fullData.name}<br>Rate: %{y:.2f}%<extra></extra>",
    )
    fig.update_yaxes(range=[0, 112])
    return _apply_banking_layout(fig, title, "Country", "Percentage (%)", height=370)


def plot_dimension_churn_rate(
    summary_df: pd.DataFrame,
    x_col: str,
    title: str,
    x_label: str,
    bar_color: str = BLUE_ACCENT,
    highlight_max: bool = True,
) -> go.Figure:
    """Reusable interactive bar chart of Churn Rate (%) across any category column."""
    if summary_df.empty:
        return _empty_figure(title)

    plot_df = summary_df.copy()
    plot_df[x_col] = plot_df[x_col].astype(str)

    if highlight_max and len(plot_df) > 1:
        max_rate = plot_df["Churn Rate (%)"].max()
        colors = [
            CHURN_COLOR if rate == max_rate and max_rate > 0 else bar_color
            for rate in plot_df["Churn Rate (%)"]
        ]
    else:
        colors = [bar_color] * len(plot_df)

    fig = go.Figure(
        go.Bar(
            x=plot_df[x_col],
            y=plot_df["Churn Rate (%)"],
            marker_color=colors,
            text=plot_df["Churn Rate (%)"],
            texttemplate="%{text:.1f}%",
            textposition="outside",
            customdata=plot_df[["Total Customers", "Churned Customers"]].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Churn Rate: %{y:.2f}%<br>"
                "Churned: %{customdata[1]:,} of %{customdata[0]:,}<extra></extra>"
            ),
        )
    )
    max_y = float(plot_df["Churn Rate (%)"].max()) if not plot_df.empty else 0.0
    fig.update_yaxes(range=[0, max(max_y * 1.2, 10.0)])
    return _apply_banking_layout(fig, title, x_label, "Churn rate (%)", height=360)


def plot_retained_vs_churned_grouped(
    summary_df: pd.DataFrame,
    x_col: str,
    title: str,
    x_label: str,
    as_percentage: bool = False,
) -> go.Figure:
    """Compare Retained vs Churned counts or percentages across a category."""
    if summary_df.empty:
        return _empty_figure(title)

    plot_df = summary_df.copy()
    plot_df[x_col] = plot_df[x_col].astype(str)

    if as_percentage:
        value_cols = ["Retention Rate (%)", "Churn Rate (%)"]
        rename_map = {"Retention Rate (%)": "Retained", "Churn Rate (%)": "Churned"}
        y_label = "Share (%)"
        text_fmt = "%{text:.1f}%"
    else:
        value_cols = ["Retained Customers", "Churned Customers"]
        rename_map = {"Retained Customers": "Retained", "Churned Customers": "Churned"}
        y_label = "Number of customers"
        text_fmt = "%{text:,}"

    melted = plot_df.melt(
        id_vars=[x_col],
        value_vars=value_cols,
        var_name="Status",
        value_name="Value",
    )
    melted["Status"] = melted["Status"].replace(rename_map)

    fig = px.bar(
        melted,
        x=x_col,
        y="Value",
        color="Status",
        barmode="stack" if as_percentage else "group",
        color_discrete_map=STATUS_COLOR_MAP,
        text="Value",
    )
    fig.update_traces(
        texttemplate=text_fmt,
        textposition="inside" if as_percentage else "outside",
        hovertemplate="<b>%{x}</b> — %{fullData.name}<br>Value: %{y}<extra></extra>",
    )
    if as_percentage:
        fig.update_yaxes(range=[0, 108])
    else:
        fig.update_yaxes(range=[0, max(melted["Value"].max() * 1.18, 10)])
    return _apply_banking_layout(fig, title, x_label, y_label, height=360)


def plot_churn_heatmap(
    rate_matrix: pd.DataFrame,
    title: str,
    x_label: str,
    y_label: str,
    count_matrix: pd.DataFrame | None = None,
) -> go.Figure:
    """Module 3: Interactive Plotly heatmap of Churn Rate (%) across two segments."""
    if rate_matrix.empty:
        return _empty_figure(title)

    z_vals = rate_matrix.to_numpy()
    x_vals = [str(col) for col in rate_matrix.columns]
    y_vals = [str(idx) for idx in rate_matrix.index]

    text_grid: list[list[str]] = []
    hover_grid: list[list[str]] = []
    for r_idx, row_name in enumerate(y_vals):
        text_row: list[str] = []
        hover_row: list[str] = []
        for c_idx, col_name in enumerate(x_vals):
            rate_val = z_vals[r_idx, c_idx]
            if pd.isna(rate_val):
                text_row.append("N/A")
                hover_row.append(f"{row_name} / {col_name}<br>No customers")
            else:
                count_str = ""
                if count_matrix is not None and row_name in count_matrix.index and col_name in count_matrix.columns:
                    n_val = int(count_matrix.loc[row_name, col_name])
                    count_str = f"<br>Customers: {n_val:,}"
                    text_row.append(f"{rate_val:.1f}%<br>(n={n_val:,})")
                else:
                    text_row.append(f"{rate_val:.1f}%")
                hover_row.append(
                    f"<b>{row_name} × {col_name}</b><br>Churn Rate: {rate_val:.2f}%{count_str}"
                )
        text_grid.append(text_row)
        hover_grid.append(hover_row)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=x_vals,
            y=y_vals,
            text=text_grid,
            texttemplate="%{text}",
            customdata=hover_grid,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=[
                [0.0, "#EFF6FF"],
                [0.35, "#60A5FA"],
                [0.65, "#1D4ED8"],
                [1.0, "#DC2626"],
            ],
            zmin=0,
            zmax=max(float(pd.DataFrame(z_vals).max().max() or 0), 50.0),
            colorbar={"title": "Churn %"},
        )
    )
    return _apply_banking_layout(fig, title, x_label, y_label, height=380)


def plot_tenure_year_trend(tenure_summary: pd.DataFrame) -> go.Figure:
    """Module 4: Dual-axis chart showing customer volume and churn rate by Tenure year."""
    title = "Customer count and churn rate by tenure year"
    if tenure_summary.empty:
        return _empty_figure(title)

    ordered = tenure_summary.sort_values("Tenure")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=ordered["Tenure"].astype(str),
            y=ordered["Total Customers"],
            name="Total customers",
            marker_color=LIGHT_BLUE,
            hovertemplate="<b>Tenure %{x} yrs</b><br>Customers: %{y:,}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["Tenure"].astype(str),
            y=ordered["Churn Rate (%)"],
            name="Churn rate (%)",
            mode="lines+markers",
            line={"color": CHURN_COLOR, "width": 3},
            marker={"size": 8, "color": CHURN_COLOR},
            hovertemplate="<b>Tenure %{x} yrs</b><br>Churn Rate: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig = _apply_banking_layout(fig, title, "Tenure (years)", "Number of customers", height=370)
    fig.update_yaxes(
        title_text="Churn rate (%)",
        secondary_y=True,
        showgrid=False,
        range=[0, max(float(ordered["Churn Rate (%)"].max()) * 1.3, 30.0)],
    )
    return fig


def plot_numeric_distribution_by_churn(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    x_label: str,
    tick_prefix: str = "",
) -> go.Figure:
    """Module 5: Overlaid distribution histogram comparing Retained vs Churned."""
    if df.empty:
        return _empty_figure(title)

    fig = px.histogram(
        df,
        x=value_col,
        color="ChurnStatus",
        barmode="overlay",
        nbins=35,
        opacity=0.68,
        category_orders={"ChurnStatus": ["Retained", "Churned"]},
        color_discrete_map=STATUS_COLOR_MAP,
    )
    fig.update_xaxes(tickprefix=tick_prefix)
    return _apply_banking_layout(fig, title, x_label, "Number of customers", height=360)


def plot_salary_vs_balance_scatter(df: pd.DataFrame) -> go.Figure:
    """Module 5: Interactive scatter plot comparing Estimated Salary vs Account Balance."""
    title = "Estimated salary vs account balance by churn status"
    if df.empty:
        return _empty_figure(title)

    fig = px.scatter(
        df,
        x="EstimatedSalary",
        y="Balance",
        color="ChurnStatus",
        category_orders={"ChurnStatus": ["Retained", "Churned"]},
        color_discrete_map=STATUS_COLOR_MAP,
        opacity=0.55,
        render_mode="webgl",
        hover_data={
            "Geography": True,
            "Age": True,
            "NumOfProducts": True,
            "EstimatedSalary": ":,.0f",
            "Balance": ":,.0f",
        },
    )
    fig.update_xaxes(tickprefix="€")
    fig.update_yaxes(tickprefix="€")
    return _apply_banking_layout(
        fig,
        title,
        "Estimated salary (€)",
        "Account balance (€)",
        height=400,
    )


def plot_high_balance_comparison(df: pd.DataFrame, threshold: float) -> go.Figure:
    """Module 5: Compare churn rates between High-Balance and Standard-Balance segments."""
    title = f"Churn rate: high-balance (>= €{threshold:,.0f}) vs standard-balance"
    if df.empty:
        return _empty_figure(title)

    segment_series = df["Balance"].apply(
        lambda val: "High-Balance" if val >= threshold else "Standard-Balance"
    )
    temp = df.assign(BalanceSegment=segment_series)
    grouped = (
        temp.groupby("BalanceSegment", observed=False)
        .agg(total=("Exited", "count"), churned=("Exited", "sum"))
        .reset_index()
    )
    grouped["Churn Rate (%)"] = (grouped["churned"] / grouped["total"] * 100.0).round(2)
    grouped = grouped.rename(
        columns={"total": "Total Customers", "churned": "Churned Customers"}
    )
    return plot_dimension_churn_rate(
        grouped,
        x_col="BalanceSegment",
        title=title,
        x_label="Balance segment",
        bar_color=NAVY_PRIMARY,
    )
