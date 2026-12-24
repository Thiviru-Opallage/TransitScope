from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_simulated_workbench_exposes_charts_and_labeled_state():
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert "Simulated transit" in [item.value.removeprefix("### ") for item in app.markdown]
    assert app.metric[0].label == "Orbital period"
    assert app.get("plotly_chart")
    app.radio[0].set_value("Original").run()
    assert not app.exception
    assert app.get("plotly_chart")


def test_invalid_kic_stays_on_existing_target():
    app = AppTest.from_file(str(APP)).run()
    app.text_input[0].set_value("not-a-kic")
    app.button[0].click().run()
    assert app.error[0].value.startswith("Enter a valid KIC ID")
    assert app.metric[0].value == "3.5247 d"
