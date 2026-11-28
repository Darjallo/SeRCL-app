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

import src.forms as f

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

    widget(app.slider, f.THRESHOLD_LABEL).set_value(10)
    submit(app, "threshold")
    assert not app.exception
    assert shows_stale_message(app) and not shows_umap_step(app)

    submit(app, "data_normalise_form")
    assert not app.exception
    assert shows_umap_step(app) and not shows_stale_message(app)
    assert app.session_state["pretreated_data"].equals(app.session_state["df_vals"])


# Input checks at the column settings (note 11) ----------------------------

START_COLUMN = "start_column_input"
MAIN_LABEL = "Select the column that shall be used as the main label"


def raw_table(n_variables=8):
    """An uploaded table: Sample, Group, Year, then the measurements v1, v2, ..."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"Sample": [f"S{i:02d}" for i in range(30)],
                       "Group": list("ABC") * 10,
                       "Year": list(range(1990, 2020))})
    for j in range(n_variables):
        df[f"v{j + 1}"] = rng.random(30) * (rng.random(30) > 0.3)
    return df


@pytest.fixture
def uploaded(monkeypatch):
    """The app right after a file was uploaded, before the column settings."""
    monkeypatch.chdir(PROJECT)
    at = AppTest.from_file(str(PROJECT / "main.py"), default_timeout=60)
    at.session_state["df_raw"] = raw_table()
    return at.run()


def error_texts(at):
    """All error messages on the page."""
    return [error.value for error in at.error]


def test_missing_main_label_gives_a_message_not_a_crash(uploaded):
    """Submit without a main label: a message, and the next steps wait."""
    uploaded.number_input(key=START_COLUMN).set_value(4)
    submit(uploaded, "confirm_form")
    assert not uploaded.exception
    assert any("Choose the main label" in text for text in error_texts(uploaded))
    assert not uploaded.session_state["step_1_ok"]

    widget(uploaded.selectbox, MAIN_LABEL).set_value("Year")
    submit(uploaded, "confirm_form")
    assert not uploaded.exception and not error_texts(uploaded)
    assert uploaded.session_state["step_1_ok"]


def test_text_in_measurements_gives_a_message_not_a_crash(uploaded):
    """Start column 2 takes the text column "Group" as measurements: a message."""
    widget(uploaded.selectbox, MAIN_LABEL).set_value("Sample")
    submit(uploaded, "confirm_form")

    assert not uploaded.exception
    assert any("'Group' (e.g. 'A')" in text for text in error_texts(uploaded))
    assert not uploaded.session_state["step_1_ok"]


def test_start_column_is_kept_for_the_next_file(uploaded):
    """A new file keeps the start column (limited to the new file's columns)."""
    uploaded.number_input(key=START_COLUMN).set_value(4).run()

    uploaded.session_state["df_raw"] = raw_table(n_variables=10)   # more columns
    uploaded.run()
    assert uploaded.number_input(key=START_COLUMN).value == 4

    uploaded.session_state["df_raw"] = raw_table(n_variables=0)    # only 3 columns
    uploaded.run()
    assert uploaded.number_input(key=START_COLUMN).value == 3
    assert not uploaded.exception


def test_too_few_samples_give_a_message_not_a_crash(uploaded):
    """UMAP needs at least 4 samples: a table with 3 gets a message at once."""
    uploaded.session_state["df_raw"] = raw_table().head(3)
    uploaded.run()
    uploaded.number_input(key=START_COLUMN).set_value(4).run()
    widget(uploaded.selectbox, MAIN_LABEL).set_value("Year")
    submit(uploaded, "confirm_form")

    assert not uploaded.exception
    assert any("UMAP needs at least 4" in text for text in error_texts(uploaded))
    assert not uploaded.session_state["step_1_ok"]


# Custom colours (note 13) -----------------------------------------------

def run_to_final_plot(at):
    """Click through columns (main label: Group), SpImp, UMAP and HDBSCAN."""
    at.number_input(key=START_COLUMN).set_value(4).run()
    widget(at.selectbox, MAIN_LABEL).set_value("Group")
    submit(at, "confirm_form")
    widget(at.selectbox, "Select an action").set_value("SpImp")
    submit(at, "data_normalise_form")
    submit(at, "umap_params")
    submit(at, "hdbscan_params")
    assert not at.exception
    return at


def test_reset_all_colours(uploaded):
    """A custom colour can be taken back with "Reset all colours"."""
    at = run_to_final_plot(uploaded)
    at.text_input(key="custom_colour_A").input("red").run()
    assert at.session_state["custom_group_colors"] == {"A": "red"}

    next(b for b in at.button if b.label == "Reset all colours").click().run()
    assert not at.exception
    assert at.session_state["custom_group_colors"] == {}
    assert at.text_input(key="custom_colour_A").value == ""


# 3D view (note 3) -----------------------------------------------------------

def three_d_switches(at):
    """The "3D view" switches of the UMAP plot and the final plot."""
    return [toggle for toggle in at.toggle if toggle.label == f.THREE_D_LABEL]


def test_3d_view_needs_3_components(uploaded):
    """
    With 2 UMAP components the 3D switches are off and greyed out. With 3,
    switching them on adds a z axis choice and draws both plots in 3D, with
    the note about the 8 marker shapes under the final plot.
    """
    at = run_to_final_plot(uploaded)
    switches = three_d_switches(at)
    assert len(switches) == 2
    assert all(switch.disabled and not switch.value for switch in switches)

    widget(at.number_input, "Number of components (dimensions)").set_value(3)
    submit(at, "umap_params")
    submit(at, "hdbscan_params")
    for switch in three_d_switches(at):
        assert not switch.disabled
        switch.set_value(True)
    at.run()

    assert not at.exception
    assert [box.label for box in at.selectbox].count("z axis") == 2
    charts_3d = [chart for chart in at.get("plotly_chart") if '"scatter3d"' in chart.proto.spec]
    assert len(charts_3d) == 2
    assert any("8 marker shapes" in caption.value for caption in at.caption)
