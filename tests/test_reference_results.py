"""
Safety net: the scientific results must not change during the clean-up.

These tests run the app's processing steps (loading, negatives -> 0, noise
filter, SpImp, StandardScaler, UMAP, HDBSCAN) on a small synthetic dataset
and compare each result with reference files saved from the code BEFORE the
clean-up started (tests/data/reference/).

If a test fails after a code change, that change altered the numbers. Find
out why before going further. Only regenerate the reference files (see
make_reference_data.py) when a change in results is intended and understood.

Note: the reference files were made with the package versions in the
UMAP_Dashboard conda environment. UMAP in particular can give slightly
different numbers with other versions or on another operating system.
"""

import numpy as np
import pandas as pd
import pytest

from tests import pipeline

# Allowed difference: one part in a million. Far smaller than anything that
# matters scientifically, but any real change in a calculation is much bigger.
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-9

STEPS = [
    "measurements",
    "filtered_0pct",
    f"filtered_{pipeline.THRESHOLD_PERCENT}pct",
    "spimp",
    "scaled",
    "umap",
    "hdbscan_on_umap",
]


@pytest.fixture(scope="module")
def results():
    """Run the whole pipeline once and share the results with all tests."""
    return pipeline.run_pipeline()


def load_reference(name):
    """
    Read one saved reference table.

    Args:
        name (str): Step name, e.g. "spimp".

    Returns:
        pd.DataFrame: The table saved by make_reference_data.py.
    """
    path = pipeline.REFERENCE_DIR / f"{name}.csv"
    # pandas 3 reads the numbers back exactly as they were written (its
    # old float_precision="round_trip" option is now the default)
    return pd.read_csv(path)


@pytest.mark.parametrize("step", STEPS)
def test_step_matches_reference(results, step):
    """Each processing step gives the same table as before the clean-up."""
    actual = results[step]
    expected = load_reference(step)

    assert list(actual.columns) == list(expected.columns)
    assert actual.shape == expected.shape

    if step.startswith("hdbscan"):
        # Cluster labels are whole numbers and must be identical.
        np.testing.assert_array_equal(actual["label"], expected["label"])
        np.testing.assert_allclose(actual["probability"], expected["probability"],
                                   rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)
    else:
        np.testing.assert_allclose(actual.to_numpy(dtype=float),
                                   expected.to_numpy(dtype=float),
                                   rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)


def test_german_file_gives_same_measurements():
    """A file with decimal commas ("German") loads to the same numbers."""
    normal = pipeline.load_measurements(pipeline.EXAMPLE_FILE)
    german = pipeline.load_measurements(pipeline.EXAMPLE_FILE_GERMAN, german=True)

    np.testing.assert_allclose(german.to_numpy(dtype=float),
                               normal.to_numpy(dtype=float),
                               rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)
