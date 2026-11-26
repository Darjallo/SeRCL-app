"""Tests for the rules behind the input forms (src.forms)."""

import pytest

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
