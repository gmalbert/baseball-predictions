import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.api.decision_view import DecisionView
from src.ui.components import baseball_date

ROOT = Path(__file__).resolve().parents[2]


def test_home_has_native_empty_state_and_no_unrelated_model_metrics(monkeypatch, tmp_path):
    monkeypatch.setenv("BASEBALL_GOLD_ROOT", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "predictions.py"), default_timeout=30).run()
    assert not app.exception
    assert app.date_input[0].value == baseball_date()
    assert any("Awaiting a published" in message.value for message in app.info)
    assert not app.metric


def test_home_filters_exact_published_rows_and_discloses_receipt(
    monkeypatch, tmp_path, decision_release_factory
):
    release = decision_release_factory(tmp_path)
    view = DecisionView(release)
    monkeypatch.setenv("BASEBALL_GOLD_ROOT", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "predictions.py"), default_timeout=30).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 4
    assert [metric.value for metric in app.metric] == ["1", "4", "2"]
    assert len(app.get("download_button")) == 2
    receipt = json.loads(app.json[0].value)
    assert receipt == view.receipt(app.selectbox[0].value)
    assert receipt["release_id"] == release.release_id

    app.multiselect[0].set_value(["Beta"]).run()
    assert not app.exception
    displayed = app.dataframe[0].value
    assert len(displayed) == 2 and set(displayed.bookmaker_id) == {"Beta"}
    assert set(displayed.selection) == {"home", "away"}
    app.toggle[0].set_value(False).run()
    assert not app.exception
    displayed = app.dataframe[0].value
    assert len(displayed) == 1 and displayed.iloc[0].selection == "away"
    assert displayed.iloc[0].price_decimal == 2.0
    assert json.loads(app.json[0].value)["quote"]["quote_id"] == "q_beta"


def test_home_verification_failure_is_distinct_from_missing_release(
    monkeypatch, tmp_path, decision_release_factory
):
    release = decision_release_factory(tmp_path)
    (release.directory / "predictions.parquet").write_bytes(b"corrupt fixture")
    monkeypatch.setenv("BASEBALL_GOLD_ROOT", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "predictions.py"), default_timeout=30).run()
    assert not app.exception
    assert any("could not be verified" in message.value for message in app.error)
    assert not app.dataframe
