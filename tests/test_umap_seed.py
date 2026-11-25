"""Tests for the UMAP random seed (src.customtools.apply_umap)."""

import numpy as np
import pandas as pd

import src.customtools as ct
from tests import pipeline


def test_same_seed_gives_same_umap_and_other_seed_does_not():
    """The seed makes UMAP reproducible; a different seed gives a different plot."""
    scaled = pd.read_csv(pipeline.REFERENCE_DIR / "scaled.csv")

    first = ct.apply_umap(scaled, **pipeline.UMAP_SETTINGS, seed=7)
    again = ct.apply_umap(scaled, **pipeline.UMAP_SETTINGS, seed=7)
    other = ct.apply_umap(scaled, **pipeline.UMAP_SETTINGS, seed=8)

    assert np.array_equal(first, again)
    assert not np.allclose(first, other)
