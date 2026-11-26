"""Tests for the results table and the report (src.export)."""

import io
from datetime import datetime

import numpy as np
import pandas as pd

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
    "spimp_weight_zero": 14, "n_variables": 20,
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


def test_report_lists_sections_and_values():
    """The report contains every section title and every setting."""
    sections = [("4. UMAP (umap-learn)", [("n_neighbors", 15), ("random_state (seed)", 42)]),
                ("Software", ex.package_versions())]

    report = ex.format_report(sections, created=datetime(2026, 11, 26, 9, 30))

    assert report.startswith("SeRCl analysis report")
    assert "Created: 2026-11-26 09:30" in report
    assert "4. UMAP (umap-learn)" in report
    assert "n_neighbors" in report and ": 15" in report
    assert "random_state (seed) : 42" in report
    assert "umap-learn" in report
