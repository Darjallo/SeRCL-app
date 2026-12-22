#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calculations of the SeRCL pipeline: reading files, row normalisation and
threshold, SpImp, scaling, UMAP and HDBSCAN.

Created on Wed Sep 25 16:50:31 2024

@author: Daria Savvateeva
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, normalize
import umap
from sklearn.cluster import HDBSCAN

# This module only does calculations. It deliberately does not use
# Streamlit, so it can be tested and reused outside the app; caching and
# messages to the user live in main.py.


# Column separators recognised in .csv and .txt files. When two appear
# equally often in the header line, the one listed first wins.
CANDIDATE_SEPARATORS = ["\t", ";", ","]


def detect_separator(file):
    """
    Guess the column separator of a text table from its header line.

    Counts tabs, semicolons and commas in the first line and returns the
    most frequent one. This also works for German files such as
    "Sample;Group;9,000;8,856": every column needs a separator, but only
    some headers contain a decimal comma, so semicolons always win.
    (pandas' own automatic detection gets this case wrong.)

    Args:
        file: An open file, e.g. a Streamlit upload. It is rewound to the
            start afterwards so it can be read in full.

    Returns:
        str: "\\t", ";" or ",".
    """
    file.seek(0)
    first_line = file.readline()
    file.seek(0)
    if isinstance(first_line, bytes):
        first_line = first_line.decode("utf-8", errors="replace")
    counts = {sep: first_line.count(sep) for sep in CANDIDATE_SEPARATORS}
    return max(CANDIDATE_SEPARATORS, key=lambda sep: counts[sep])


def read_text_table(file):
    """
    Read a .csv or .txt table, detecting the column separator and encoding.

    The text is read as UTF-8 first (also Excel's "CSV UTF-8"). If that
    fails, it is read as Windows-1252, the encoding German Excel uses for
    its default "CSV (Trennzeichen-getrennt)" files, so ä, ö, ü and ß
    are read correctly in both cases.

    Args:
        file: An open file, e.g. a Streamlit upload.

    Returns:
        pd.DataFrame: The table as it is in the file.
    """
    separator = detect_separator(file)
    try:
        return pd.read_csv(file, sep=separator, encoding="utf-8")
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, sep=separator, encoding="cp1252")


def drop_empty_rows_and_columns(df):
    """
    Remove rows and columns that contain nothing.

    Excel files often contain rows or columns that look empty but are read
    as data (e.g. an empty column between the metadata and the
    measurements, or lines ending in a separator in a CSV file). A row or
    column counts as empty when every cell is blank or only spaces. Rows
    and columns with at least one value are kept.

    Args:
        df (pd.DataFrame): The table as read from the file.

    Returns:
        pd.DataFrame: The table without empty rows and columns, with rows
        numbered 0, 1, 2, ... again.
    """
    blank = df.isna() | df.map(lambda x: isinstance(x, str) and x.strip() == "")
    return df.loc[~blank.all(axis=1), ~blank.all(axis=0)].reset_index(drop=True)


def file2df(uploaded_file):
    """
    Read an uploaded .csv, .txt or .xlsx file into a table.

    Completely empty rows and columns are removed (see
    drop_empty_rows_and_columns).

    Args:
        uploaded_file: The uploaded file (has a .name and can be read like
            an open file), or None.

    Returns:
        pd.DataFrame or None: The table; None if no file was given.

    Raises:
        ValueError: If the file is not .csv, .txt or .xlsx.
        Exception: pandas' own error if the file cannot be read (e.g. a
            damaged Excel file). The app shows its message to the user.
    """
    if uploaded_file is None:
        return None
    name = uploaded_file.name.lower()
    if name.endswith((".csv", ".txt")):
        df = read_text_table(uploaded_file)
    elif name.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file)
    else:
        raise ValueError(f"Unsupported file type: {uploaded_file.name}. "
                         "Use a .csv, .txt or .xlsx file.")
    return drop_empty_rows_and_columns(df)


# How many column names or samples a message lists before "and N more"
MAX_LISTED = 5


def is_number(value, decimal_comma=False):
    """
    Check that one cell of a measurement column holds a usable number.

    Args:
        value: The cell, as read from the file (a number or text).
        decimal_comma (bool): True for German-style numbers: text such as
            "1,5" then counts as the number 1.5.

    Returns:
        bool: True for a finite number, or text that is one. False for
        other text, True/False values, infinity and empty cells.
    """
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, str):
        text = value.replace(",", ".") if decimal_comma else value
        try:
            value = float(text)
        except ValueError:
            return False
    if not isinstance(value, (int, float, np.number)):
        return False
    return bool(np.isfinite(value))


def listed(items):
    """Join items for a message, e.g. "a, b, c and 4 more"."""
    items = [str(item) for item in items]
    text = ", ".join(items[:MAX_LISTED])
    if len(items) > MAX_LISTED:
        text += f" and {len(items) - MAX_LISTED} more"
    return text


def measurement_problems(df, decimal_comma=False, sample_names=None):
    """
    Find cells in the measurement columns that are not usable numbers.

    Every measurement must be a number (note 11). Text, such as sample names
    or group letters, usually means that the measurements were said to
    start in the wrong column. Empty cells are missing values, which UMAP
    cannot use. Completely empty rows and columns were already removed when
    the file was read.

    Args:
        df (pd.DataFrame): The measurement columns, as read from the file.
        decimal_comma (bool): True for German-style numbers ("1,5").
        sample_names (pd.Series): Optional name of each sample (same order
            as the rows of df), used to say where empty cells are.

    Returns:
        list[str]: One message per kind of problem; empty if every cell is
        a number.
    """
    problems = []
    empty = df.isna()

    text_columns = []
    for column in df.columns:
        filled = df[column][~empty[column]]
        not_numbers = filled[~filled.map(lambda value: is_number(value, decimal_comma))]
        if len(not_numbers) > 0:
            text_columns.append(f"'{column}' (e.g. '{not_numbers.iloc[0]}')")
    if text_columns:
        hint = ("Check the column number where the measurements start, and the "
                "data type (German = decimal comma).")
        problems.append(f"{len(text_columns)} measurement column(s) contain values "
                        f"that are not numbers: {listed(text_columns)}. {hint}")

    if empty.any(axis=None):
        rows = np.flatnonzero(empty.any(axis=1))
        if sample_names is not None:
            names = [f"'{sample_names.iloc[row]}'" for row in rows]
        else:
            names = [f"row {row}" for row in rows]
        columns = [f"'{column}'" for column in df.columns[empty.any(axis=0)]]
        problems.append(
            f"{int(empty.to_numpy().sum())} measurement value(s) are empty, in "
            f"sample(s) {listed(names)} (column(s) {listed(columns)}). Fill them "
            "in, e.g. with 0 where there is no signal, or remove these samples.")
    return problems


def german_df_processing(df):
    """
    Convert numbers written with a decimal comma ("1,5") to numbers (1.5).

    Args:
        df (pd.DataFrame): Measurements as read from a German-style file.

    Returns:
        pd.DataFrame: The same table; text values are converted, values
        that are already numbers stay unchanged.
    """
    df_transformed = df.map(
        lambda x: float(x.replace(",", ".")) if isinstance(x, str) else x
    )
    return df_transformed


def set_negatives_to_zero(df):
    """
    Set negative measurement values to 0.

    Args:
        df (pd.DataFrame): Measurements.

    Returns:
        pd.DataFrame: The same table with every negative number replaced by
        0; other values (including text) are unchanged.
    """
    return df.map(lambda x: 0 if (isinstance(x, (int, float)) and x < 0) else x)


def normalise_rows_and_threshold(df, t):
    """
    Normalise each sample to a total of 1 and set small values to 0.

    The threshold compares each value with the largest value of the same
    variable in any sample; it is not a noise level of each sample
    (note 4). Earlier name: noise_filter.

    1. Normalise each row so it sums to 1 (L1 normalisation).
    2. In each column, set values below t % of that column's maximum to 0.
    3. Normalise each row again so it sums to 1.

    With t = 0 nothing is removed, but the rows are still normalised.

    Args:
        df (pd.DataFrame): Measurements, one row per sample.
        t (float): Threshold in percent of each column's maximum (0-100).

    Returns:
        pd.DataFrame: The filtered, row-normalised table.
    """
    # normalize row-wise so that the sum along each row is 1
    df_copy = df.copy()
    vals = normalize(df_copy.values, norm='l1', axis=1)
    df_n = pd.DataFrame(vals, columns=df_copy.columns)

    def process_col(col):
        """Set values below t % of the column maximum to 0."""
        col_max = col.max()
        threshold = col_max * t / 100
        return col.apply(lambda x: x if x >= threshold else 0)

    df_n = df_n.apply(process_col, axis=0)
    processed_vals = normalize(df_n.values, norm='l1', axis=1)
    return pd.DataFrame(processed_vals, columns=df_copy.columns)


def intensity_lost(before, after):
    """
    Share of each sample's signal intensity that a step set to 0, in percent.

    For each sample: the summed intensity (before the step) of the values
    that the step set to 0, divided by the sample's summed intensity before
    the step. Many small values therefore count little, and one large value
    counts much. Scaling a whole sample does not change its percentage, so
    raw and row-normalised data give the same result.

    Args:
        before (pd.DataFrame): The table going into the step (no negatives),
            one row per sample.
        after (pd.DataFrame): The table after it, same shape.

    Returns:
        np.ndarray: One percentage (0-100) per sample. Samples whose
        intensities sum to 0 have nothing to lose and are left out.
    """
    values = before.to_numpy(dtype=float)
    totals = values.sum(axis=1)
    lost = np.where(after.to_numpy(dtype=float) == 0, values, 0).sum(axis=1)
    has_signal = totals > 0
    return 100 * lost[has_signal] / totals[has_signal]


def spimp(df):
    """
    Apply SpImp (Species Importance) to the measurements.

    For sample i and variable j:

        SpImp_ij = (x_ij / SF_i) * log10((N + 1) / (nt_j + 1))

    where SF_i is the sum of row i, N the number of samples and nt_j the
    number of samples with a value > 0 in column j. Variables present in
    every sample get weight 0; rare variables get a high weight. Rows that
    sum to 0 are kept as they are.

    Args:
        df (pd.DataFrame): Measurements after row normalisation and
            threshold, one row per sample.

    Returns:
        pd.DataFrame: The SpImp values, same shape and columns as df.
    """
    # Calculate x_j (sum of all elements in each row)
    x_j = df.sum(axis=1)

    # Weight of each variable (column)
    coef = spimp_weights(df)

    # Create a mask for rows where x_j != 0
    mask_nonzero = x_j != 0

    # Initialize data with the same shape as df
    data = np.zeros_like(df, dtype=float)

    # For rows where x_j != 0, calculate the transformed values
    data[mask_nonzero] = (
        (df.loc[mask_nonzero].div(x_j[mask_nonzero], axis=0)).mul(coef, axis=1)
    ).values

    # For rows where x_j == 0, retain original values
    data[~mask_nonzero] = df.loc[~mask_nonzero].values

    out_df = pd.DataFrame(data, columns=df.columns)
    return out_df


def spimp_weights(df):
    """
    The SpImp weight of each variable: log10((N + 1) / (nt_j + 1)).

    N is the number of samples and nt_j the number of samples with a value
    > 0 in column j. A variable present (> 0) in every sample gets weight 0:
    SpImp sets it to 0 everywhere. If no value in the table is 0, every
    weight is 0 and the whole SpImp result is 0.

    Args:
        df (pd.DataFrame): Measurements, one row per sample.

    Returns:
        pd.Series: One weight per column (0 = removed by SpImp).
    """
    n_samples = len(df)
    n_present = (df > 0).sum(axis=0)
    return np.log10((1 + n_samples) / (1 + n_present))


# Scaling of each variable before UMAP, chosen by the user. "None" keeps the
# data, and so the SpImp weights, as they are; StandardScaler cancels the
# SpImp weights (a constant factor on a column cancels when the column is
# divided by its own standard deviation).
SCALERS = ("None", "Mean-centring", "Pareto", "Standard")


def normal(df, method):
    """
    Scale each variable (column) before UMAP.

    Standard deviations are population values (division by the number of
    samples), as in scikit-learn's StandardScaler. A column with standard
    deviation 0 stays 0 (Pareto, Standard).

    Args:
        df (pd.DataFrame): Data after the feature selection, one row per sample.
        method (str): One of SCALERS:
            "None": no change;
            "Mean-centring": subtract each column's mean;
            "Pareto": subtract the mean, divide by the square root of the
            standard deviation;
            "Standard" (or "StandardScaler"): mean 0 and standard deviation
            1 (scikit-learn's StandardScaler).

    Returns:
        pd.DataFrame: The scaled table, same columns as df.
    """
    values = df.to_numpy(dtype=float)
    if method in ("Standard", "StandardScaler"):
        values = StandardScaler().fit_transform(values)
    elif method == "Pareto":
        spread = values.std(axis=0)
        spread[spread == 0] = 1.0  # a constant column is 0 after centring
        values = (values - values.mean(axis=0)) / np.sqrt(spread)
    elif method == "Mean-centring":
        values = values - values.mean(axis=0)
    elif method != "None":
        raise ValueError(f"Unknown scaling: {method!r}; choose one of {SCALERS}")
    return pd.DataFrame(values, columns=df.columns)


def apply_umap(vals, neigh, min_dist, ncomp, m, seed=None):
    """
    Project the data to fewer dimensions with UMAP.

    Args:
        vals (pd.DataFrame or np.ndarray): Scaled data, one row per sample.
        neigh (int): Number of neighbours (n_neighbors).
        min_dist (float): Minimum distance between points in the embedding.
        ncomp (int): Number of dimensions of the embedding.
        m (str): Distance metric, e.g. "euclidean".
        seed (int or None): Random seed. The same seed, data and settings give
            the same embedding. None gives a different embedding on every run.
            (With a seed, UMAP uses one CPU core, so it is somewhat slower.)

    Returns:
        np.ndarray: The embedding, one row per sample, ncomp columns.
    """
    # compatibility_layout=True keeps UMAP's long-standing (0.5.x) layout
    # method. umap-learn 0.6 announces that a future version will switch to
    # a new method that gives different maps; fixing it here keeps the maps
    # the same when umap-learn is upgraded.
    reducer = umap.UMAP(n_neighbors=neigh, min_dist=min_dist,
                        n_components=ncomp, metric=m, random_state=seed,
                        compatibility_layout=True)
    embedding = reducer.fit_transform(vals)
    return embedding  # ndarray


def run_hdbscan(values, min_cluster_size=5, min_samples=5, epsilon=0.5,
                method="eom", allow_single_cluster=False):
    """
    Cluster the samples with HDBSCAN.

    Args:
        values (np.ndarray): Data to cluster, one row per sample (e.g. the
            UMAP embedding or the SpImp data).
        min_cluster_size (int): Smallest group of samples that counts as a cluster.
        min_samples (int): How conservative the clustering is; higher values
            mark more samples as noise.
        epsilon (float): Clusters closer than this distance are merged
            (cluster_selection_epsilon).
        method (str): How clusters are selected: "eom" (Excess of Mass) or "leaf".
        allow_single_cluster (bool): Allow the result to be one single cluster.

    Returns:
        tuple: (labels, probabilities), one value per sample. labels holds the
        cluster number (-1 = noise); probabilities how strongly each sample
        belongs to its cluster (0 to 1).
    """
    # HDBSCAN needs plain Python numbers; numpy number types caused errors
    # before, so every setting is converted explicitly.
    hdb = HDBSCAN(
        min_cluster_size=int(min_cluster_size),
        min_samples=int(min_samples),
        cluster_selection_epsilon=float(epsilon),
        cluster_selection_method=str(method),
        allow_single_cluster=bool(allow_single_cluster),
        # Never change the UMAP coordinates passed in (scikit-learn's default
        # becomes copy=True in version 1.10; set here so it does not depend
        # on the version)
        copy=True,
    ).fit(values)
    return hdb.labels_, hdb.probabilities_
