# European Bank — Customer Churn Analytics Dashboard

Interactive Phase 3 Streamlit web application for analyzing customer churn patterns across European banking customers (`France`, `Germany`, and `Spain`).

## Project Structure

```text
streamlite project/
├── .streamlit/
│   └── config.toml           # Navy blue, white, and light blue banking theme
├── modules/
│   ├── __init__.py
│   ├── data_loader.py        # Safe CSV discovery, loading, and schema checks
│   ├── data_cleaning.py      # Missing value handling, segmentation, global filtering
│   ├── kpi_calculations.py   # Reusable KPIs, cross-tabs, high-balance analytics
│   └── visualizations.py     # Interactive Plotly chart builders
├── outputs/                  # Exported reports/summaries directory
├── tests/                    # Automated unit & Streamlit AppTest suite
├── European_Bank.csv         # Unmodified source dataset (10,000 records)
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

## Key Analytical Modules

1. **Executive Overview**: Core KPIs (Total, Churned, Retained, Churn Rate, Retention Rate), churn distribution, country breakdown, demographics, and dynamic insights.
2. **Geographic Analysis**: Country-level comparison across France, Germany, and Spain with interactive charts and summary table.
3. **Demographic Analysis**: Age group (`Below 30`, `30–45`, `46–60`, `60+`) and Gender churn rates plus interactive heatmaps.
4. **Customer Tenure Analysis**: New (`0–2 yrs`), Mid-term (`3–5 yrs`), and Long-term (`6–10 yrs`) segments plus year-by-year churn trends.
5. **Financial Risk Analysis**: Balance, estimated salary, credit score tiers, and a configurable percentile-based High-Value Customer Explorer.
6. **Banking Product Analysis**: Product count (`1–4`) vs churn/retention and credit card ownership patterns.
7. **Customer Engagement Analysis**: Active vs inactive member churn comparisons across markets and age bands.
8. **Customer Explorer**: Multi-filter interactive table (with customer surnames excluded for privacy) and CSV download.

## How to Run Locally

1. Install dependencies (if not already installed):

   ```bash
   pip install -r requirements.txt
   ```

2. Launch the Streamlit dashboard:

   ```bash
   streamlit run app.py
   ```

3. Run the automated verification suite:

   ```bash
   pytest
   ```
