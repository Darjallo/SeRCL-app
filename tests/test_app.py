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

import src.customtools as ct
import src.forms as f

PROJECT = Path(__file__).resolve().parents[1]
STALE_MESSAGE = "The filtered data have changed since the feature selection"


@pytest.fixture
def app(monkeypatch):
    """The app after step 1 (measurements loaded), run once."""
    monkeypatch.chdir(PROJECT)  # run from the project folder, as Streamlit does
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


def test_header_shows_the_logo_for_each_theme_and_the_title(app):
    """
    The header holds both logos (white for dark mode, colour otherwise) and
    the title with Se, R and Cl in bold; the BfR logo is not shown (3.10).
    """
    header = next(md.value for md in app.markdown if "Pipeline for Feature" in md.value)

    assert ('<source srcset="data:image/svg+xml;base64,' in header
            and 'media="(prefers-color-scheme: dark)"' in header)
    assert '<img src="data:image/svg+xml;base64,' in header and 'alt="SeRCL logo"' in header
    assert ("Pipeline for Feature <b>Se</b>lection, Dimension <b>R</b>eduction "
            "and <b>Cl</b>ustering") in header
    assert len(app.get("image")) == 0   # no st.image (the BfR logo was one)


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


SAMPLE_SLIDER = "Select a sample to display"


def test_feature_selection_shows_the_formula_and_the_sample_slider(app):
    """
    Choosing SpImp shows its formula at once (before Submit). The sample
    slider only appears with the SpImp plot, after Submit. The table heading
    names the action applied at Submit, also if the choice is changed later
    without pressing Submit.
    """
    assert not app.get("latex")
    assert SAMPLE_SLIDER not in [s.label for s in app.slider]

    widget(app.selectbox, "Select an action").set_value("SpImp").run()
    assert "SpImp" in app.get("latex")[0].proto.body
    assert SAMPLE_SLIDER not in [s.label for s in app.slider]

    submit(app, "data_normalise_form")
    assert SAMPLE_SLIDER in [s.label for s in app.slider]
    assert any("Updated Dataset after SpImp" in h.value for h in app.subheader)

    widget(app.slider, SAMPLE_SLIDER).set_value(3).run()   # redraws, no Submit
    assert not app.exception

    widget(app.selectbox, "Select an action").set_value("None").run()   # no Submit
    assert not app.get("latex")
    assert any("Updated Dataset after SpImp" in h.value for h in app.subheader)


def test_threshold_help_has_no_noise_level_note(app):
    """The threshold's help text (the ⓘ) no longer has the 'not a noise level' sentences."""
    help_text = widget(app.slider, f.THRESHOLD_LABEL).help

    assert "scaled to 1 again" in help_text
    assert "noise level" not in help_text and "0 % sets no value" not in help_text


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


LABEL_CHOICE = "Choose a label for your data:"
WHOLE_FILE = "File successfully uploaded"
MEASUREMENTS = "Uploaded Dataset"


def upload_table_shows(at):
    """Which table is under the upload: "whole file" or "measurements"."""
    whole_file = any(WHOLE_FILE in box.value for box in at.success)
    measurements = any(MEASUREMENTS in header.value for header in at.subheader)
    assert whole_file != measurements   # always exactly one of them
    return "whole file" if whole_file else "measurements"


def test_one_table_under_the_upload_updates(uploaded):
    """
    Under the upload there is one table: the whole file, replaced by the
    measurements once the column settings are submitted. It stays until
    a new file is uploaded (before, a second table was added below the first
    one, and it disappeared at the next click).
    """
    assert upload_table_shows(uploaded) == "whole file"

    uploaded.number_input(key=START_COLUMN).set_value(4).run()
    widget(uploaded.selectbox, MAIN_LABEL).set_value("Group")
    submit(uploaded, "confirm_form")
    assert upload_table_shows(uploaded) == "measurements"

    widget(uploaded.slider, f.THRESHOLD_LABEL).set_value(10)
    submit(uploaded, "threshold")   # any other click
    assert not uploaded.exception
    assert upload_table_shows(uploaded) == "measurements"


def test_upload_table_holds_every_row(uploaded):
    """The table under the upload has all rows of the file (before: only the first 5)."""
    assert uploaded.dataframe[0].value.equals(raw_table())
    assert any("30 rows, 11 columns" in box.value for box in uploaded.success)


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


# Scaling before UMAP, distance default, clustering metrics --------------------

SCALING = "Scaling before UMAP"


def test_scaling_can_be_changed_at_any_time(uploaded):
    """
    Changing the scaler recalculates UMAP at once (no Submit), and hides the
    final plot until HDBSCAN runs again. Every scaler starts from the
    unscaled data: the map after None -> Pareto -> Standard is the map
    calculated directly from the SpImp data with Standard, and going back to
    None gives the first map again.
    """
    at = run_to_final_plot(uploaded)
    assert widget(at.selectbox, SCALING).value == "None"
    assert at.session_state["umap_min_dist"] == 0.1   # new default distance
    unscaled = at.session_state["df_norm"].copy()
    first_map = at.session_state["df_dimred"].copy()

    for scaler in ("Pareto", "Standard"):
        widget(at.selectbox, SCALING).set_value(scaler).run()
        assert not at.exception
        assert at.session_state["df_norm"].equals(unscaled)   # never overwritten
        expected = ct.apply_umap(
            ct.normal(unscaled, scaler), at.session_state["umap_neigh"],
            at.session_state["umap_min_dist"], at.session_state["umap_ncomp"],
            at.session_state["umap_metric"], at.session_state["umap_seed"])
        assert np.array_equal(at.session_state["df_dimred"], expected)
        assert not np.array_equal(at.session_state["df_dimred"], first_map)
        assert any("clustering no longer matches" in info.value for info in at.info)

    submit(at, "hdbscan_params")
    final_plot = next(chart.proto.spec for chart in at.get("plotly_chart")
                      if "HDBSCAN parameters, step 2" in chart.proto.spec)
    assert "Scaling = Standard" in final_plot

    widget(at.selectbox, SCALING).set_value("None").run()
    assert np.array_equal(at.session_state["df_dimred"], first_map)


def test_scaling_choice_is_kept_when_the_data_change(uploaded):
    """After a new threshold the scaling box starts from the scaler used last."""
    at = run_to_final_plot(uploaded)
    widget(at.selectbox, SCALING).set_value("Pareto").run()

    widget(at.slider, f.THRESHOLD_LABEL).set_value(10)
    submit(at, "threshold")
    assert SCALING not in [box.label for box in at.selectbox]   # hidden meanwhile
    submit(at, "data_normalise_form")
    assert not at.exception
    assert widget(at.selectbox, SCALING).value == "Pareto"
    assert at.session_state["umap_scaler"] == "Pareto"


def test_clustering_metrics_box_under_the_final_plot(uploaded):
    """After HDBSCAN: the metrics box with the clusters, silhouette and agreement with the label."""
    at = run_to_final_plot(uploaded)
    texts = " ".join(md.value for md in at.markdown)

    assert "Clustering Metrics" in texts
    assert "Silhouette score" in texts
    assert "Agreement with 'Group'" in texts and "Adjusted Rand index" in texts


# 3D view (note 3) -----------------------------------------------------------

def three_d_switches(at):
    """The "3D view" switches of the UMAP plot and the final plot."""
    return [toggle for toggle in at.toggle if toggle.label == f.THREE_D_LABEL]


def image_button_pages(at):
    """The HTML pages of the 2D and the 3D image buttons, in this order."""
    pages = [frame.proto.srcdoc for frame in at.get("iframe")]
    assert len(pages) == 2
    return pages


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


def test_image_buttons_offer_2d_always_and_3d_while_shown(uploaded):
    """
    Left box: 2D images of both plots, always (also while the 3D view is
    on). Right box: 3D images, greyed out until a plot is shown in 3D.
    """
    at = run_to_final_plot(uploaded)
    page_2d, page_3d = image_button_pages(at)
    assert " disabled>" not in page_2d and page_3d.count(" disabled>") == 4
    assert any(":gray[**3D images**" in md.value for md in at.markdown)

    widget(at.number_input, "Number of components (dimensions)").set_value(3)
    submit(at, "umap_params")
    submit(at, "hdbscan_params")
    at.toggle(key="final_3d").set_value(True).run()   # final plot only

    page_2d, page_3d = image_button_pages(at)
    assert '"scatter3d"' not in page_2d and " disabled>" not in page_2d
    assert '"scatter3d"' in page_3d and page_3d.count(" disabled>") == 2   # UMAP row
    assert '"SeRCL_final_plot_3D"' in page_3d and '"wide-plot-final"' in page_3d
    assert not any(":gray[**3D images**" in md.value for md in at.markdown)


# A new file (labels of the file before) ----------------------------------------

def upload(at, df, name="data.csv"):
    """Choose a file in the upload form and press its Submit, as a user does."""
    at.file_uploader[0].set_value((name, df.to_csv(index=False).encode("utf-8"), "text/csv"))
    return submit(at, "data_upload_form")


def choose_columns_and_spimp(at, main_label):
    """Submit the column settings and the feature selection (SpImp)."""
    at.number_input(key=START_COLUMN).set_value(4).run()
    widget(at.selectbox, MAIN_LABEL).set_value(main_label)
    submit(at, "confirm_form")
    widget(at.selectbox, "Select an action").set_value("SpImp")
    return submit(at, "data_normalise_form")


def test_new_file_forgets_the_labels_of_the_file_before(uploaded):
    """
    The colouring label chosen for one file must not be used for the next:
    without that column the app crashed (KeyError in current_groups). The
    later steps wait until the columns of the new file are submitted.
    """
    at = uploaded
    upload(at, raw_table())
    at.number_input(key=START_COLUMN).set_value(4).run()
    widget(at.multiselect, "Select column(s) that shall be used as additional labels, "
                           "groups or unique identifiers").set_value(["Year"])
    run_to_final_plot(at)
    widget(at.selectbox, LABEL_CHOICE).set_value("Year")
    submit(at, "clustering label")
    assert at.session_state["cluster_label"] == "Year"

    new_file = raw_table(n_variables=9).rename(columns={"Group": "Origin", "Year": "Batch"})
    upload(at, new_file)
    assert not at.exception
    assert at.session_state["cluster_label"] == "" and at.session_state["main_label"] == []
    assert not at.session_state["step_1_ok"]
    assert not at.get("plotly_chart")   # no plot of the old file's data

    choose_columns_and_spimp(at, "Origin")
    submit(at, "umap_params")
    submit(at, "hdbscan_params")
    assert not at.exception
    assert widget(at.selectbox, LABEL_CHOICE).value == ""
    assert any("Agreement with 'Origin'" in md.value for md in at.markdown)


# Signal intensity lost ------------------------------------------------------------

THRESHOLD_BOX = "Signal intensity lost by the threshold"
SPIMP_BOX = "Intensity in variables found in every sample (weight 0)"


def test_intensity_boxes_for_threshold_and_spimp(uploaded):
    """
    Threshold and SpImp each show a box; without feature selection ("None")
    there is no SpImp box.
    """
    at = uploaded
    choose_columns_and_spimp(at, "Group")
    assert {box.label: box.value for box in at.metric} == {THRESHOLD_BOX: "0.0 % lost",
                                                          SPIMP_BOX: "0.0 %"}

    widget(at.slider, f.THRESHOLD_LABEL).set_value(50)
    submit(at, "threshold")
    before = at.session_state["df_vals_no_filter"].to_numpy()
    after = at.session_state["df_vals"].to_numpy()
    lost = 100 * (before * (after == 0)).sum(axis=1) / before.sum(axis=1)
    assert lost.mean() > 1
    assert [box.value for box in at.metric] == [f"{lost.mean():.1f} % lost"]   # SpImp is stale
    assert any(c.value == f"samples: {lost.min():.1f} to {lost.max():.1f} %" for c in at.caption)

    widget(at.selectbox, "Select an action").set_value("None")
    submit(at, "data_normalise_form")
    assert not at.exception
    assert [box.label for box in at.metric] == [THRESHOLD_BOX]


def test_spimp_box_shows_the_intensity_of_variables_in_every_sample(uploaded):
    """v1 is above 0 in all 30 samples: the box shows its share of the intensity."""
    data = raw_table()
    data["v1"] = 1.0
    uploaded.session_state["df_raw"] = data
    choose_columns_and_spimp(uploaded.run(), "Group")

    share = 100 / data.iloc[:, 3:].sum(axis=1)
    assert widget(uploaded.metric, SPIMP_BOX).value == f"{share.mean():.1f} %"
