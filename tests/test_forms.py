"""Tests for the rules behind the input forms (src.forms)."""

import numpy as np
import pytest

import src.customtools as ct
import src.forms as f


@pytest.mark.parametrize("n_samples, expected", [
    (4, (2, 3, 2)),         # small data sets: slider 2..3, default 2
    (8, (2, 3, 2)),
    (15, (2, 3, 2)),        # before: default 1, which UMAP refuses
    (16, (2, 4, 2)),        # from 16 samples on: same as before
    (40, (2, 10, 5)),
    (2000, (2, 500, 250)),
])
def test_neighbour_slider_range(n_samples, expected):
    """(minimum, maximum, default) of the UMAP neighbours slider."""
    assert f.neighbour_slider_range(n_samples) == expected


@pytest.mark.parametrize("n_samples", range(1, 101))
def test_neighbour_slider_is_always_valid(n_samples):
    """Minimum >= 2, minimum < maximum (Streamlit needs this), default in range."""
    minimum, maximum, default = f.neighbour_slider_range(n_samples)

    assert minimum >= 2
    assert minimum < maximum
    assert minimum <= default <= maximum


@pytest.mark.parametrize("n_samples, expected", [(4, 2), (5, 3), (6, 4), (100, 98)])
def test_max_components(n_samples, expected):
    """At most 2 components fewer than samples."""
    assert f.max_components(n_samples) == expected


@pytest.mark.parametrize("n_samples", [4, 5, 6])
def test_max_components_matches_umap(n_samples):
    """
    UMAP runs with the maximum number of components and fails with one more.

    The failure shows when all samples are linked in one neighbour graph
    (here: every sample is a neighbour of every other one); then UMAP's
    starting layout needs 2 more samples than components.
    """
    values = np.random.default_rng(0).random((n_samples, 6))
    most = f.max_components(n_samples)

    for neighbours in (2, n_samples - 1):
        embedding = ct.apply_umap(values, neighbours, 0.5, most, "euclidean", seed=1)
        assert embedding.shape == (n_samples, most)
    with pytest.raises(TypeError):
        ct.apply_umap(values, n_samples - 1, 0.5, most + 1, "euclidean", seed=1)


def test_at_least_four_samples():
    """The smallest data set UMAP can map in 2 dimensions."""
    assert f.MIN_SAMPLES == 4


def test_metric_list():
    """The metrics offered for UMAP (note 8), euclidean first (the default)."""
    assert list(f.UMAP_METRICS) == ["euclidean", "manhattan", "chebyshev",
                                    "canberra", "cosine", "correlation"]
    assert all(f"**{name}**" in f.metric_help() for name in f.UMAP_METRICS)


@pytest.mark.parametrize("metric", list(f.UMAP_METRICS))
def test_every_offered_metric_runs_on_spimp_data(metric):
    """Each metric gives a map for the example file after SpImp and scaling."""
    from tests import pipeline

    measurements = pipeline.load_measurements(pipeline.EXAMPLE_FILE)
    scaled = ct.normal(ct.spimp(ct.normalise_rows_and_threshold(measurements, 5)),
                       "StandardScaler")

    embedding = ct.apply_umap(scaled.to_numpy(), 10, 0.5, 2, metric, seed=42)

    assert embedding.shape == (len(measurements), 2)
    assert np.isfinite(embedding).all()
