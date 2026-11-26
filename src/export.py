"""
Export of the results: the results table (as Excel or CSV) and a text
report of every step and setting.

This module only builds tables and text. It does not use Streamlit, so it
can be tested and reused outside the app; main.py collects the settings
and offers the files for download.
"""

import io
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

# Packages whose versions are listed in the report
REPORTED_PACKAGES = ["streamlit", "numpy", "pandas", "scikit-learn",
                     "scipy", "umap-learn", "pynndescent", "numba", "plotly"]


def results_table(metadata, categories, probabilities, embedding):
    """
    Combine sample information, HDBSCAN result and UMAP coordinates.

    Column order: all metadata columns, then "HDBSCAN cluster" (the same
    number as in the plot legend; -1 = noise) and "HDBSCAN probability",
    then one column per UMAP dimension (UMAP1, UMAP2, ...).

    Args:
        metadata (pd.DataFrame): The metadata columns, one row per sample.
        categories (array-like): HDBSCAN cluster of each sample.
        probabilities (array-like): HDBSCAN probability of each sample.
        embedding (array-like): UMAP coordinates, one row per sample.

    Returns:
        pd.DataFrame: The results table, one row per sample.
    """
    embedding = np.asarray(embedding)
    table = metadata.reset_index(drop=True).copy()
    table["HDBSCAN cluster"] = np.asarray(categories)
    table["HDBSCAN probability"] = np.asarray(probabilities)
    for i in range(embedding.shape[1]):
        table[f"UMAP{i + 1}"] = embedding[:, i]
    return table


def to_excel_bytes(table, sheet_name="SeRCl results"):
    """
    Turn a table into an Excel (.xlsx) file in memory, ready to download.

    Excel files open correctly in every language version of Excel, unlike
    CSV files, whose separators depend on the computer's settings.

    Args:
        table (pd.DataFrame): The table to save.
        sheet_name (str): Name of the worksheet.

    Returns:
        bytes: The .xlsx file.
    """
    buffer = io.BytesIO()
    table.to_excel(buffer, index=False, sheet_name=sheet_name)
    return buffer.getvalue()


def to_csv_bytes(table):
    """
    Turn a table into a CSV file in memory, ready to download.

    The file is UTF-8 with a byte-order mark, so that Excel shows
    characters such as ä, ö, ü and ß correctly.

    Args:
        table (pd.DataFrame): The table to save.

    Returns:
        bytes: The .csv file (comma-separated, decimal point).
    """
    return table.to_csv(index=False).encode("utf-8-sig")


def cluster_summary(categories):
    """
    Count the clusters and noise points found by HDBSCAN.

    Args:
        categories (array-like): HDBSCAN cluster of each sample (-1 = noise).

    Returns:
        list[tuple]: (name, value) pairs for the report.
    """
    categories = np.asarray(categories)
    clusters = sorted(set(categories[categories != -1].tolist()))
    sizes = ", ".join(f"class {c}: {int((categories == c).sum())}" for c in clusters)
    return [
        ("Clusters", f"{len(clusters)}" + (f" ({sizes})" if sizes else "")),
        ("Noise points (-1)", int((categories == -1).sum())),
    ]


def package_versions():
    """
    The Python version and the versions of the main packages.

    Returns:
        list[tuple]: (name, version) pairs for the report.
    """
    versions = [("Python", sys.version.split()[0])]
    for package in REPORTED_PACKAGES:
        try:
            versions.append((package, version(package)))
        except PackageNotFoundError:
            versions.append((package, "not installed"))
    return versions


def analysis_report(settings, categories, created=None):
    """
    The .txt report of every step and setting of an analysis.

    UMAP and HDBSCAN settings use the umap-learn / scikit-learn parameter
    names, so the analysis can be repeated in code or described in a paper.

    Args:
        settings (dict): The values used, with the keys
            file_name, data_type ("American"/"German"), n_samples,
            metadata_columns, main_label, extra_labels, threshold_percent,
            pretreatment ("SpImp"/"None"), spimp_weight_zero, n_variables,
            umap (dict of UMAP parameters), hdbscan (dict of HDBSCAN parameters).
        categories (array-like): HDBSCAN cluster of each sample (-1 = noise).
        created (datetime): Time stamp; the current time if None.

    Returns:
        str: The report text.
    """
    s = settings
    spimp = s["pretreatment"] == "SpImp"
    metadata = [str(c) for c in s["metadata_columns"]]
    sections = [
        ("Data", [
            ("File", s["file_name"]),
            ("Decimal separator",
             "comma (German)" if s["data_type"] == "German" else "point (American)"),
            ("Samples", s["n_samples"]),
            ("Metadata columns", ", ".join(metadata)),
            ("Measurement variables", f"{s['n_variables']} (from column {len(metadata) + 1})"),
            ("Main label", s["main_label"]),
            ("Additional labels", ", ".join(map(str, s["extra_labels"])) or "none"),
            ("Negative values", "set to 0"),
        ]),
        ("1. Threshold (noise filter)", [
            ("Each sample normalised to sum 1", "yes (always, also at 0 %)"),
            ("Values below this % of each variable's maximum set to 0",
             f"{s['threshold_percent']} %"),
        ]),
        ("2. Pretreatment", [("Method", "SpImp (Species Importance)" if spimp else "none")]
         + ([("Variables with weight 0 (present in every sample)",
              f"{s['spimp_weight_zero']} of {s['n_variables']}")] if spimp else [])),
        ("3. Scaling", [
            ("Method", "StandardScaler (each variable: mean 0, standard deviation 1)"),
        ]),
        ("4. UMAP (umap-learn)", list(s["umap"].items())),
        ("5. HDBSCAN (scikit-learn), on the UMAP result", list(s["hdbscan"].items())),
        ("Results", cluster_summary(categories)),
        ("Software", package_versions()),
    ]
    return format_report(sections, created=created)


def format_report(sections, title="SeRCl analysis report", created=None):
    """
    Write the report as plain text.

    Args:
        sections (list[tuple]): (section title, [(name, value), ...]) pairs,
            in the order they should appear.
        title (str): First line of the report.
        created (datetime): Time stamp; the current time if None.

    Returns:
        str: The report, ready to save as a .txt file.
    """
    created = created or datetime.now()
    lines = [title, "=" * len(title), f"Created: {created:%Y-%m-%d %H:%M}", ""]
    for section_title, items in sections:
        lines += [section_title, "-" * len(section_title)]
        width = max((len(name) for name, _ in items), default=0)
        lines += [f"  {name.ljust(width)} : {value}" for name, value in items]
        lines.append("")
    return "\n".join(lines)
