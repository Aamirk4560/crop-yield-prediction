import pytest
from streamlit.testing.v1 import AppTest

from model import FEATURES, evaluate, load_data, predict, prepare, train_model


def test_model_quality():
    assert evaluate()["r2"] > 0.9


def test_gaps_are_filled():
    data = load_data().head(5)
    data.loc[0, "Rainfall_mm"] = None
    prepared = prepare(data)
    assert not prepared[list(FEATURES)].isna().any().any()
    assert len(predict(train_model(), prepared)) == 5


def test_missing_column_is_reported():
    with pytest.raises(ValueError, match="Rainfall_mm"):
        prepare(load_data().drop(columns="Rainfall_mm"))


def test_app_runs_on_sample_data(monkeypatch):
    monkeypatch.setattr("llm.ask", lambda prompt: "Add irrigation.")
    app = AppTest.from_file("app.py", default_timeout=60).run()
    app.number_input[0].set_value(3999).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.main.markdown[-1].value == "Add irrigation."
