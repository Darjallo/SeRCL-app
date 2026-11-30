"""HDBSCAN with a cluster selection epsilon, and the numpy version it needs."""

from pathlib import Path

import numpy as np

import src.customtools as ct

# A UMAP map (30 samples, 2 dimensions) from the app's test table
CASE = Path(__file__).parent / "data" / "hdbscan_epsilon_case.csv"


def test_hdbscan_with_epsilon_does_not_crash():
    """
    On this map, scikit-learn 1.9.1's HDBSCAN with cluster_selection_epsilon
    0.5 (the app's default) crashed with "only 0-dimensional arrays can be
    converted to Python scalars" when numpy was 2.4 or newer: numpy 2.4
    turned an old warning into an error, and scikit-learn's epsilon step
    still relies on it. requirements.txt therefore pins numpy 2.3.5. This
    test fails if a package upgrade brings the crash back.
    """
    embedding = np.loadtxt(CASE, delimiter=",")

    labels, probabilities = ct.run_hdbscan(
        embedding, min_cluster_size=2, min_samples=1, epsilon=0.5,
        method="eom", allow_single_cluster=False)

    assert len(labels) == len(probabilities) == len(embedding)
