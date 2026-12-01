"""Tests for the results table, the report and the plot images (src.export)."""

import io
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import src.export as ex

METADATA = pd.DataFrame({"Sample": ["S1", "S2", "S3"],
                         "Herkunft": ["Köln", "Müllheim", "Würzburg"]},
                        index=[5, 7, 9])          # an index with gaps, as after removing rows
CATEGORIES = np.array([0, -1, 1])
PROBABILITIES = np.array([1.0, 0.0, 0.8])
EMBEDDING = np.array([[1.0, 2.0, 3.0],
                      [4.0, 5.0, 6.0],
                      [7.0, 8.0, 9.0]])


def make_table():
    """The results table for the small example above."""
    return ex.results_table(METADATA, CATEGORIES, PROBABILITIES, EMBEDDING)


def test_results_table_column_order():
    """Metadata first, then the HDBSCAN result, then the UMAP dimensions."""
    assert list(make_table().columns) == [
        "Sample", "Herkunft", "HDBSCAN cluster", "HDBSCAN probability",
        "UMAP1", "UMAP2", "UMAP3"]


def test_results_table_rows_belong_together():
    """Each row keeps its own sample, cluster and coordinates."""
    table = make_table()

    assert table["Sample"].tolist() == ["S1", "S2", "S3"]
    assert table["HDBSCAN cluster"].tolist() == [0, -1, 1]
    assert table["UMAP2"].tolist() == [2.0, 5.0, 8.0]


def test_excel_file_reads_back_identically():
    """The .xlsx download contains exactly the table, including umlauts."""
    table = make_table()

    read_back = pd.read_excel(io.BytesIO(ex.to_excel_bytes(table)))

    pd.testing.assert_frame_equal(read_back, table, check_dtype=False)


def test_csv_file_has_bom_for_excel_and_reads_back():
    """The .csv download starts with a byte-order mark so Excel shows ä, ö, ü."""
    data = ex.to_csv_bytes(make_table())

    assert data.startswith("﻿".encode("utf-8"))
    read_back = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    assert read_back["Herkunft"].tolist() == ["Köln", "Müllheim", "Würzburg"]


def test_cluster_summary_counts_clusters_and_noise():
    """2 clusters of 2 and 1 samples, plus 1 noise point."""
    summary = dict(ex.cluster_summary([0, 0, 1, -1]))

    assert summary["Clusters"] == "2 (class 0: 2, class 1: 1)"
    assert summary["Noise points (-1)"] == 1


SETTINGS = {
    "file_name": "wine.xlsx", "data_type": "German", "n_samples": 3,
    "metadata_columns": ["Sample", "Herkunft"], "main_label": "Herkunft",
    "extra_labels": [], "threshold_percent": 5, "pretreatment": "SpImp",
    "spimp_weight_zero": 14, "n_variables": 20, "scaling": "Standard",
    "umap": {"n_neighbors": 15, "min_dist": 0.5, "n_components": 2,
             "metric": "euclidean", "random_state (seed)": 25973},
    "hdbscan": {"min_cluster_size": 5, "min_samples": 5},
}


def test_analysis_report_contains_every_step():
    """The full report names the file, every step and its settings, and the results."""
    report = ex.analysis_report(SETTINGS, CATEGORIES, created=datetime(2026, 11, 26, 9, 30))

    for expected in ["File", "wine.xlsx", "comma (German)",
                     "Measurement variables", "20 (from column 3)",
                     "5 %", "SpImp (Species Importance)", "14 of 20",
                     "StandardScaler", "n_neighbors", "random_state (seed)",
                     "25973", "min_samples", "Clusters", "Noise points (-1)",
                     "scikit-learn"]:
        assert expected in report, expected


def test_report_names_the_scaler_and_the_cluster_measures():
    """The chosen scaler is described, and the cluster measures are listed under Results."""
    settings = dict(SETTINGS, scaling="Pareto",
                    metrics=[("Silhouette score (without noise)", "0.812")])
    report = ex.analysis_report(settings, CATEGORIES)
    results = report.split("Results", 1)[1]

    assert "Pareto (each variable minus its mean" in report
    assert "StandardScaler" not in report
    assert "Silhouette score (without noise) : 0.812" in results


def test_report_lists_sections_and_values():
    """The report contains every section title and every setting."""
    sections = [("4. UMAP (umap-learn)", [("n_neighbors", 15), ("random_state (seed)", 42)]),
                ("Software", ex.package_versions())]

    report = ex.format_report(sections, created=datetime(2026, 11, 26, 9, 30))

    assert report.startswith("SeRCL analysis report")
    assert "Created: 2026-11-26 09:30" in report
    assert "4. UMAP (umap-learn)" in report
    assert "n_neighbors" in report and ": 15" in report
    assert "random_state (seed) : 42" in report
    assert "umap-learn" in report


def test_camera_icon_saves_an_svg_with_the_file_name():
    """The camera icon saves an SVG, drawn at 1600 x 900 (16:9) and scaled 1.5 times, unless size=None."""
    config = ex.plot_config("SeRCL_final_plot")

    assert config["responsive"] is True
    assert config["toImageButtonOptions"] == {
        "format": "svg", "filename": "SeRCL_final_plot", "width": 1600, "height": 900, "scale": 1.5}
    assert "width" not in ex.plot_config("SeRCL_SpImp_plot", size=None)["toImageButtonOptions"]


def test_image_buttons_offer_svg_and_png_for_each_plot():
    """One SVG and one PNG button per plot; the page holds each figure and file name."""
    umap_fig = go.Figure(go.Scatter(x=[1, 2], y=[3, 4], name="Köln"))
    final_fig = go.Figure(go.Scatter(x=[5, 6], y=[7, 8], name="class 0"))
    page = ex.image_buttons_html([("UMAP plot", "SeRCL_UMAP_plot", umap_fig, "wide-plot-umap"),
                                  ("Final plot", "SeRCL_final_plot", final_fig, None)])

    for label in ("UMAP plot (.svg)", "UMAP plot (.png)",
                  "Final plot (.svg)", "Final plot (.png)"):
        assert label in page
    assert umap_fig.to_json() in page and final_fig.to_json() in page
    assert '["SeRCL_UMAP_plot", "SeRCL_final_plot"]' in page
    assert 'const PAGE_KEYS = ["wide-plot-umap", null];' in page
    assert "const WIDTH = 1600;" in page and "const HEIGHT = 900;" in page
    assert "const SCALE = 1.5;" in page
    for placeholder in ("__BUTTONS__", "__FIGURES__", "__FILE_NAMES__",
                        "__PAGE_KEYS__", "__WIDTH__", "__HEIGHT__", "__SCALE__"):
        assert placeholder not in page


def test_plots_without_a_figure_get_greyed_out_buttons():
    """A plot with figure None (e.g. not shown in 3D) gets disabled buttons."""
    fig = go.Figure(go.Scatter(x=[1], y=[1]))
    page = ex.image_buttons_html([("UMAP plot", "SeRCL_UMAP_plot_3D", None, "wide-plot-umap"),
                                  ("Final plot", "SeRCL_final_plot_3D", fig, None)])

    assert 'aria-label="UMAP plot (.svg)" disabled>' in page
    assert 'aria-label="Final plot (.svg)">' in page
    assert page.count(" disabled>") == 2
    assert "const FIGURES = [null," in page


def test_3d_images_use_the_angle_shown_in_the_app():
    """The page reads the camera of the plot in the app and puts it in the saved figure."""
    page = ex.image_buttons_html(
        [("UMAP plot", "SeRCL_UMAP_plot", go.Figure(), "wide-plot-umap")])

    assert '".st-key-" + key + " .js-plotly-plot"' in page
    assert "figure.layout.scene.camera = " in page


def test_2d_images_get_equal_scales_at_the_image_size():
    """
    Before saving, the page draws a 2D figure off screen at the image size,
    measures the drawing area and sets the axes from layout.meta.extent with
    the same formula as visual.axis_ranges (5 % margin).
    """
    page = ex.image_buttons_html([("Final plot", "SeRCL_final_plot", go.Figure(), None)])

    for expected in ("figure.layout.meta.extent", "width: WIDTH, height: HEIGHT, scale: SCALE",
                     "holder._fullLayout._size", "* 1.05",
                     "await setEqualScales(plotly, figure);"):
        assert expected in page, expected


def test_text_in_a_plot_cannot_break_the_image_buttons():
    """A sample name such as '</script>' must not end the page's script early."""
    fig = go.Figure(go.Scatter(x=[1], y=[1], name="</script><script>alert(1)</script>"))
    page = ex.image_buttons_html([("Final plot", "SeRCL_final_plot", fig, None)])

    assert page.count("</script>") == 1   # only the real end of the script


def test_plot_images_need_no_kaleido():
    """Images are made in the browser, so kaleido is not needed (To-Do 3.7)."""
    root = Path(__file__).resolve().parents[1]

    assert "kaleido" not in (root / "requirements.txt").read_text(encoding="utf-8").lower()
    for path in [root / "main.py", *sorted((root / "src").glob("*.py"))]:
        code = path.read_text(encoding="utf-8")
        assert ".to_image(" not in code and ".write_image(" not in code, path.name
