"""
Measures of the HDBSCAN clustering, for the box under the final plot and
the report.

This module only calculates (no Streamlit), so it can be tested and reused.
All measures come from scikit-learn.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             silhouette_samples)

from src.visual import cluster_name, sorted_clusters, sorted_unique

NOISE = -1  # HDBSCAN's label for samples that fit no cluster


def cluster_overview(categories, probabilities):
    """
    Size, share and average membership strength of each cluster.

    The membership strength is HDBSCAN's probability that a sample belongs
    to its cluster (0 to 1); noise samples have none.

    Args:
        categories (array-like): HDBSCAN cluster of each sample (-1 = noise).
        probabilities (array-like): HDBSCAN probability of each sample.

    Returns:
        pd.DataFrame: One row per cluster ("class 0", ..., "noise" last),
        with the columns "Samples", "Share (%)" and "Mean membership".
    """
    categories = np.asarray(categories)
    probabilities = np.asarray(probabilities, dtype=float)
    rows = {}
    for category in sorted_clusters(categories):
        members = categories == category
        rows[cluster_name(category)] = {
            "Samples": int(members.sum()),
            "Share (%)": round(100 * members.mean(), 1),
            "Mean membership": (np.nan if category == NOISE
                                else round(float(probabilities[members].mean()), 2)),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def silhouette(values, categories):
    """
    Silhouette score of the clustering, without the noise samples.

    For each sample: (b - a) / max(a, b), with a the mean distance to the
    other samples of its cluster and b the mean distance to the samples of
    the nearest other cluster. From -1 to 1; higher means better separated.
    It favours round clusters. Distances are euclidean, as in HDBSCAN.

    Args:
        values (array-like): The data HDBSCAN clustered (UMAP coordinates),
            one row per sample.
        categories (array-like): HDBSCAN cluster of each sample (-1 = noise).

    Returns:
        tuple: (overall, per_cluster, reason). overall is the mean over all
        clustered samples and per_cluster {cluster name: mean}; both are
        None if the score cannot be computed, and reason then says why.
    """
    values = np.asarray(values, dtype=float)
    categories = np.asarray(categories)
    clustered = categories != NOISE
    n_clusters = len(set(categories[clustered].tolist()))
    if n_clusters < 2:
        return None, None, "it needs at least 2 clusters"
    if clustered.sum() <= n_clusters:
        return None, None, "it needs more clustered samples than clusters"
    scores = silhouette_samples(values[clustered], categories[clustered])
    per_cluster = {cluster_name(c): float(scores[categories[clustered] == c].mean())
                   for c in sorted_clusters(categories[clustered])}
    return float(scores.mean()), per_cluster, ""


def label_agreement(categories, groups):
    """
    How well the clusters match known groups (e.g. the main label).

    Adjusted Rand index (ARI) and adjusted mutual information (AMI): 1 means
    clusters and groups match exactly, 0 means no better than chance. Noise
    counts as one more cluster.

    Args:
        categories (array-like): HDBSCAN cluster of each sample (-1 = noise).
        groups (list): The known group of each sample.

    Returns:
        tuple: (ari, ami, table). table counts the samples of each cluster
        (rows, "class 0", ..., "noise") in each group (columns).
    """
    categories = np.asarray(categories)
    group_order = [str(group) for group in sorted_unique(groups)]  # 2 before 10
    groups = [str(group) for group in groups]
    ari = float(adjusted_rand_score(groups, categories))
    ami = float(adjusted_mutual_info_score(groups, categories))
    names = pd.Categorical([cluster_name(c) for c in categories],
                           categories=[cluster_name(c) for c in sorted_clusters(categories)],
                           ordered=True)
    table = pd.crosstab(names, pd.Series(groups, name="Group"))
    table = table.reindex(columns=group_order, fill_value=0)
    table.index.name = "Cluster"
    return ari, ami, table
