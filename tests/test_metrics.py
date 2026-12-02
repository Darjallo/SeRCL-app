"""Tests for the clustering measures (src.metrics)."""

import numpy as np
from sklearn.metrics import silhouette_score

import src.metrics as cm

# Two tight clusters far apart, and one noise sample far from both
VALUES = np.array([[0, 0], [0, 1], [1, 0],
                   [10, 10], [10, 11], [11, 10],
                   [5, 30]], dtype=float)
CATEGORIES = np.array([0, 0, 0, 1, 1, 1, -1])
PROBABILITIES = np.array([1.0, 0.9, 0.8, 1.0, 1.0, 0.7, 0.0])
GROUPS = ["A", "A", "A", "B", "B", "B", "B"]


def test_overview_counts_sizes_shares_and_membership():
    """One row per cluster, noise last; noise has no membership strength."""
    overview = cm.cluster_overview(CATEGORIES, PROBABILITIES)

    assert list(overview.index) == ["class 0", "class 1", "noise"]
    assert list(overview["Samples"]) == [3, 3, 1]
    assert list(overview["Share (%)"]) == [42.9, 42.9, 14.3]
    assert overview.loc["class 0", "Mean membership"] == 0.9
    assert np.isnan(overview.loc["noise", "Mean membership"])


def test_silhouette_leaves_out_noise():
    """The score equals scikit-learn's on the clustered samples only; well separated = near 1."""
    overall, per_cluster, reason = cm.silhouette(VALUES, CATEGORIES)

    assert overall == silhouette_score(VALUES[:6], CATEGORIES[:6])
    assert overall > 0.85 and reason == ""
    assert list(per_cluster) == ["class 0", "class 1"]


def test_silhouette_needs_two_clusters():
    """One cluster (or only noise) gives no score, with a reason."""
    for categories in (np.zeros(7, dtype=int), np.full(7, -1)):
        overall, per_cluster, reason = cm.silhouette(VALUES, categories)
        assert overall is None and per_cluster is None
        assert "2 clusters" in reason


def test_agreement_is_1_when_clusters_match_the_groups():
    """Clusters (noise as its own cluster) that match the groups exactly give ARI = AMI = 1."""
    ari, ami, _ = cm.label_agreement(CATEGORIES, ["A", "A", "A", "B", "B", "B", "N"])

    assert np.isclose(ari, 1) and np.isclose(ami, 1)


def test_agreement_table_counts_samples_per_cluster_and_group():
    """Rows: clusters in legend order; columns: groups; noise counted too."""
    ari, ami, table = cm.label_agreement(CATEGORIES, GROUPS)

    assert list(table.index) == ["class 0", "class 1", "noise"]
    assert list(table.columns) == ["A", "B"]
    assert table.loc["class 0", "A"] == 3 and table.loc["noise", "B"] == 1
    assert 0 < ari < 1 and 0 < ami < 1


def test_numeric_groups_are_in_number_order():
    """Groups 2 and 10 are listed as 2, 10 (not '10', '2' as text would be)."""
    _, _, table = cm.label_agreement(CATEGORIES, [10, 2, 2, 10, 10, 2, 2])

    assert list(table.columns) == ["2", "10"]
