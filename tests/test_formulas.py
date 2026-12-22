"""
Hand-calculated examples: are the formulas right?

The reference tests (test_reference_results.py) prove that results do not
CHANGE. These tests prove that the calculations are CORRECT: each one uses
a tiny table whose result can be worked out with pen and paper. The
working is written next to each expected value.
"""

from math import log10

import numpy as np
import pandas as pd
import pytest

import src.customtools as ct
from tests import pipeline


def table(rows, columns=("v1", "v2", "v3")):
    """Make a small DataFrame; one inner list per sample."""
    return pd.DataFrame(rows, columns=list(columns[:len(rows[0])]), dtype=float)


# --- SpImp -----------------------------------------------------------------
#
#   SpImp_ij = (x_ij / SF_i) * log10((N + 1) / (nt_j + 1))
#
#   SF_i  = sum of row i
#   N     = number of samples
#   nt_j  = number of samples with a value > 0 in column j

def test_spimp_by_hand():
    """
    3 samples, 3 variables.

            v1  v2  v3   row sum SF
        s1   1   1   2   4
        s2   3   0   1   4
        s3   0   0   5   5

    N = 3; nt = (2, 1, 3)
    weights: v1 log10(4/3), v2 log10(4/2), v3 log10(4/4) = 0
    """
    data = table([[1, 1, 2],
                  [3, 0, 1],
                  [0, 0, 5]])
    w1, w2, w3 = log10(4 / 3), log10(4 / 2), 0.0

    expected = [[1 / 4 * w1, 1 / 4 * w2, 2 / 4 * w3],
                [3 / 4 * w1, 0 / 4 * w2, 1 / 4 * w3],
                [0 / 5 * w1, 0 / 5 * w2, 5 / 5 * w3]]

    np.testing.assert_allclose(ct.spimp(data).to_numpy(), expected, rtol=1e-12)


def test_spimp_variable_in_every_sample_gets_weight_zero():
    """v3 is > 0 in all 3 samples: log10((3+1)/(3+1)) = log10(1) = 0."""
    data = table([[1, 1, 2],
                  [3, 0, 1],
                  [0, 0, 5]])

    assert (ct.spimp(data)["v3"] == 0).all()


def test_spimp_weights_by_hand():
    """Same table as above: N = 3, nt = (2, 1, 3) -> log10(4/3), log10(4/2), log10(4/4)."""
    data = table([[1, 1, 2],
                  [3, 0, 1],
                  [0, 0, 5]])

    expected = [log10(4 / 3), log10(4 / 2), 0.0]

    np.testing.assert_allclose(ct.spimp_weights(data).to_numpy(), expected, rtol=1e-12)


def test_spimp_of_data_without_zeros_is_all_zero():
    """
    If every value is > 0 (common for real spectra without a threshold),
    every variable is present in every sample: nt_j = N for all j, every
    weight is log10(1) = 0, and the whole SpImp table is 0. The app warns
    about this case (show_spimp_weight_check in main.py).
    """
    data = table([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9]])

    assert (ct.spimp_weights(data) == 0).all()
    assert (ct.spimp(data).to_numpy() == 0).all()


def test_spimp_keeps_a_row_of_zeros():
    """
    A sample with only zeros cannot be divided by its row sum (0); it stays 0.

            v1  v2   SF
        s1   2   0   2
        s2   0   0   0

    N = 2; nt = (1, 0); weights log10(3/2), log10(3/1)
    s1: (2/2 * log10(1.5), 0/2 * log10(3)); s2 stays (0, 0)
    """
    data = table([[2, 0],
                  [0, 0]])

    expected = [[2 / 2 * log10(3 / 2), 0.0],
                [0.0, 0.0]]

    np.testing.assert_allclose(ct.spimp(data).to_numpy(), expected, rtol=1e-12)


def test_spimp_does_not_depend_on_sample_intensity():
    """
    Multiplying a whole sample by a constant (e.g. a more concentrated
    sample) gives the same SpImp values, because each row is divided by
    its own sum.
    """
    data = table([[1, 1, 2],
                  [3, 0, 1],
                  [0, 0, 5]])
    scaled = data.copy()
    scaled.iloc[1] *= 10

    np.testing.assert_allclose(ct.spimp(scaled).to_numpy(),
                               ct.spimp(data).to_numpy(), rtol=1e-12)


# --- Row normalisation and threshold ---------------------------------------
#
#   1. divide each row by its sum (rows sum to 1)
#   2. in each column, set values below t % of the column maximum to 0
#   3. divide each row by its sum again

TWO_SAMPLES = [[2, 6, 2],    # row sum 10 -> 0.2 0.6 0.2
         [1, 1, 8]]    # row sum 10 -> 0.1 0.1 0.8


def test_threshold_by_hand():
    """
    t = 60 %
      column maxima 0.2, 0.6, 0.8 -> thresholds 0.12, 0.36, 0.48
      s1: 0.2 keep, 0.6 keep, 0.2 < 0.48 -> 0   => 0.2 0.6 0  -> / 0.8 -> 0.25 0.75 0
      s2: 0.1 < 0.12 -> 0, 0.1 < 0.36 -> 0, 0.8 keep => 0 0 0.8 -> / 0.8 -> 0 0 1
    """
    expected = [[0.25, 0.75, 0.0],
                [0.0, 0.0, 1.0]]

    result = ct.normalise_rows_and_threshold(table(TWO_SAMPLES), 60)

    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-12)


def test_threshold_at_zero_percent_only_normalises_rows():
    """With t = 0 nothing is removed, but each row still sums to 1."""
    expected = [[0.2, 0.6, 0.2],
                [0.1, 0.1, 0.8]]

    result = ct.normalise_rows_and_threshold(table(TWO_SAMPLES), 0)

    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-12)


# --- Signal intensity lost -------------------------------------------------

def test_intensity_lost_by_hand():
    """
    Threshold 60 % (see test_threshold_by_hand):
      s1 loses 2 of 10 -> 20 %;  s2 loses 1 + 1 of 10 -> 20 %
    SpImp on [[1, 3, 0], [3, 0, 0]]: column 1 is above 0 in both samples, so
    it gets weight 0:  s1 loses 1 of 4 -> 25 %;  s2 loses 3 of 3 -> 100 %
    """
    before = table(TWO_SAMPLES)
    after = ct.normalise_rows_and_threshold(before, 60)
    np.testing.assert_allclose(ct.intensity_lost(before, after), [20, 20])
    after = ct.normalise_rows_and_threshold(before, 0)
    np.testing.assert_array_equal(ct.intensity_lost(before, after), [0, 0])

    data = table([[1, 3, 0], [3, 0, 0]])
    np.testing.assert_allclose(ct.intensity_lost(data, ct.spimp(data)), [25, 100])


def test_intensity_lost_leaves_out_samples_without_signal():
    """A sample of only zeros is left out (no division by 0)."""
    before = table([[0, 0, 0], [1, 1, 2]])
    after = table([[0, 0, 0], [0, 1, 2]])

    np.testing.assert_allclose(ct.intensity_lost(before, after), [25])
    assert len(ct.intensity_lost(before * 0, after)) == 0


@pytest.mark.parametrize("percent, expected", [
    (5, (0.273, 0.054, 0.577)), (10, (0.320, 0.057, 0.600)), (50, (1.423, 0.373, 16.318))])
def test_intensity_lost_on_the_example_file(percent, expected):
    """Mean, lowest and highest sample, calculated separately from the app's code."""
    before = pipeline.load_measurements(pipeline.EXAMPLE_FILE)
    lost = ct.intensity_lost(before, ct.normalise_rows_and_threshold(before, percent))

    np.testing.assert_allclose((lost.mean(), lost.min(), lost.max()), expected, atol=0.0006)


def test_intensity_in_weight_0_variables_on_the_example_file():
    """The same for SpImp after the 5 % threshold."""
    before = ct.normalise_rows_and_threshold(
        pipeline.load_measurements(pipeline.EXAMPLE_FILE), 5)
    lost = ct.intensity_lost(before, ct.spimp(before))

    np.testing.assert_allclose((lost.mean(), lost.min(), lost.max()),
                               (87.477, 79.043, 90.664), atol=0.0006)


# --- Negative values -------------------------------------------------------

def test_negative_values_become_zero():
    """Negative numbers become 0; positive numbers and zeros stay."""
    data = table([[-1.5, 2.0],
                  [3.0, -0.0001]], columns=("a", "b"))

    expected = [[0.0, 2.0],
                [3.0, 0.0]]

    np.testing.assert_array_equal(ct.set_negatives_to_zero(data).to_numpy(), expected)
