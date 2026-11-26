"""
Tests of the app page (main.py) with Streamlit's own test tool, AppTest.

AppTest runs main.py as a browser visit would, without opening a browser,
and lets a test set widgets and press buttons. Uploading a file cannot be
simulated, so these tests start after step 1, with the measurements
already in st.session_state.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PROJECT = Path(__file__).resolve().parents[1]
STALE_MESSAGE = "The filtered data have changed since the pretreatment"


@pytest.fixture
def app(monkeypatch):
    """The app after step 1 (measurements loaded), run once."""
    monkeypatch.chdir(PROJECT)  # main.py loads BfR_Logo.png from the project folder
    rng = np.random.default_rng(0)
    values = pd.DataFrame(rng.random((12, 6)) * (rng.random((12, 6)) > 0.3),
                          columns=[f"v{i}" for i in range(6)])
    at = AppTest.from_file(str(PROJECT / "main.py"), default_timeout=60)
    at.session_state["df_vals_no_filter"] = values
    at.session_state["step_1_ok"] = True
    return at.run()


def widget(widgets, label):
    """The widget with this label."""
    return next(w for w in widgets if w.label == label)


def submit(at, form):
    """Press the Submit button of one form and run the page again."""
    button = next(b for b in at.button if b.proto.form_id == form)
    return button.click().run()


def shows_umap_step(at):
    """True if the UMAP settings form is on the page."""
    return any(b.proto.form_id == "umap_params" for b in at.button)


def shows_stale_message(at):
    """True if the page says the pretreatment must be run again."""
    return any(STALE_MESSAGE in info.value for info in at.info)


def test_new_threshold_hides_old_results_until_pretreatment_runs_again(app):
    """
    Note 5: after a new threshold, UMAP must not use the SpImp result of
    the old filtered data. The later steps are hidden with a message until
    the pretreatment is submitted again.
    """
    widget(app.selectbox, "Select an action").set_value("SpImp")
    submit(app, "data_normalise_form")
    assert not app.exception
    assert shows_umap_step(app) and not shows_stale_message(app)

    widget(app.slider, "% of feature value considered as noise").set_value(10)
    submit(app, "noise filter")
    assert not app.exception
    assert shows_stale_message(app) and not shows_umap_step(app)

    submit(app, "data_normalise_form")
    assert not app.exception
    assert shows_umap_step(app) and not shows_stale_message(app)
    assert app.session_state["pretreated_data"].equals(app.session_state["df_vals"])
