"""Streamlit AppTest integration tests for app.py."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import MODULES

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_loads_and_renders_all_modules() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    # Executive Overview KPI metrics match European_Bank.csv
    assert at.metric[0].value == "10,000"
    assert at.metric[1].value == "2,037"
    assert at.metric[2].value == "7,963"
    assert at.metric[3].value == "20.37%"
    assert at.metric[4].value == "79.63%"

    for module_name in MODULES:
        at.sidebar.radio(key="active_module").set_value(module_name).run()
        assert not at.exception, f"Module '{module_name}' raised an exception"


def test_global_filters_empty_state_and_reset() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    # Filter to Germany only
    at.sidebar.multiselect(key="global_geos").set_value(["Germany"]).run()
    assert not at.exception
    assert at.metric[0].value == "2,509"
    assert at.metric[3].value == "32.44%"

    # Clear Geography -> empty filter state should render warning cleanly without crash
    at.sidebar.multiselect(key="global_geos").set_value([]).run()
    assert not at.exception
    assert len(at.warning) >= 1
    assert at.metric[0].value == "0"

    # Reset filters restores full 10,000 cohort
    at.sidebar.button(key="reset_global_filters_btn").click().run()
    assert not at.exception
    assert at.metric[0].value == "10,000"


def test_customer_explorer_excludes_surname_and_provides_csv() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sidebar.radio(key="active_module").set_value("Customer Explorer").run()
    assert not at.exception

    assert len(at.dataframe) == 1
    df_out = at.dataframe[0].value
    assert len(df_out) == 10_000
    assert "Surname" not in df_out.columns

    # Verify download button exists (download_button node type)
    dl_buttons = at.get("download_button")
    assert len(dl_buttons) == 1

    # Filter Explorer to Churned only
    at.selectbox(key="exp_status").select("Churned (1)").run()
    assert not at.exception
    filtered_out = at.dataframe[0].value
    assert len(filtered_out) == 2_037
    assert (filtered_out["ChurnStatus"] == "Churned").all()


def test_financial_risk_high_balance_threshold() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sidebar.radio(key="active_module").set_value("Financial Risk Analysis").run()
    assert not at.exception
    assert at.metric[0].value == "2,500"

    at.slider(key="hb_percentile_slider").set_value(90).run()
    assert not at.exception
    assert at.metric[0].value == "1,000"
