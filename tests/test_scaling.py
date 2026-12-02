"""
Tests for the scaling before UMAP (customtools.normal).

They use the 3 x 3 example of the note "Does StandardScaler cancel the
SpImp weights?": samples (2, 1, 1), (6, 2, 0) and (5, 0, 0). After row
normalisation: (0.5, 0.25, 0.25), (0.75, 0.25, 0), (1, 0, 0). SpImp
weights: V1 0 (present in every sample), V2 log10(4/3), V3 log10(2).
"""

import numpy as np
import pandas as pd
import pytest

import src.customtools as ct
import src.export as ex
import src.forms as f

RAW = pd.DataFrame([[2, 1, 1], [6, 2, 0], [5, 0, 0]],
                   columns=["V1", "V2", "V3"], dtype=float)
ROOT2 = np.sqrt(2)


def example():
    """The row-normalised example, its SpImp result and the SpImp weights."""
    norm = ct.normalise_rows_and_threshold(RAW, 0)
    return norm, ct.spimp(norm), np.asarray(ct.spimp_weights(norm))


def scaled(df, method):
    """ct.normal as a plain array."""
    return ct.normal(df, method).to_numpy()


def test_standard_cancels_the_spimp_weights():
    """
    StandardScaler gives V2 and V3 the same values with and without SpImp
    (worked out by hand in the note); V1, weight 0, becomes 0.
    """
    norm, spimp, _ = example()
    with_weights = scaled(spimp, "Standard")

    assert np.allclose(with_weights[:, 1:], scaled(norm, "Standard")[:, 1:])
    assert np.allclose(with_weights[:, 1:], [[1 / ROOT2, ROOT2],
                                            [1 / ROOT2, -1 / ROOT2],
                                            [-ROOT2, -1 / ROOT2]])
    assert np.allclose(with_weights[:, 0], 0)


def test_pareto_keeps_the_square_root_of_the_weights():
    """Pareto after SpImp = square root of the weight x Pareto without SpImp."""
    norm, spimp, weights = example()

    assert np.allclose(scaled(spimp, "Pareto")[:, 1:],
                       np.sqrt(weights[1:]) * scaled(norm, "Pareto")[:, 1:])


def test_mean_centring_keeps_the_weights_in_full():
    """Mean-centring after SpImp = weight x mean-centring without SpImp."""
    norm, spimp, weights = example()

    assert np.allclose(scaled(spimp, "Mean-centring")[:, 1:],
                       weights[1:] * scaled(norm, "Mean-centring")[:, 1:])


def test_mean_centring_and_pareto_by_hand():
    """
    V2 after row normalisation is (1/4, 1/4, 0): mean 1/6, so centred
    (1/12, 1/12, -1/6); standard deviation 1/sqrt(72); Pareto divides the
    centred values by the square root of that.
    """
    norm, _, _ = example()
    centred = np.array([1 / 12, 1 / 12, -1 / 6])

    assert np.allclose(scaled(norm, "Mean-centring")[:, 1], centred)
    assert np.allclose(scaled(norm, "Pareto")[:, 1], centred / np.sqrt(1 / np.sqrt(72)))


def test_none_changes_nothing():
    """'None' passes the data on as they are, so the SpImp weights stay."""
    _, spimp, _ = example()

    assert np.array_equal(scaled(spimp, "None"), spimp.to_numpy())


@pytest.mark.parametrize("method", ["Mean-centring", "Pareto", "Standard"])
def test_constant_columns_become_zero(method):
    """A column with the same value in every sample is 0 after scaling (no division by 0)."""
    data = pd.DataFrame({"constant": [3.0, 3.0, 3.0], "other": [1.0, 2.0, 4.0]})

    result = scaled(data, method)
    assert np.allclose(result[:, 0], 0) and np.all(np.isfinite(result))


def test_old_name_of_standard_still_works():
    """'StandardScaler' (used by the reference tests) is the same as 'Standard'."""
    norm, _, _ = example()

    assert np.array_equal(scaled(norm, "StandardScaler"), scaled(norm, "Standard"))


def test_unknown_scaling_is_refused():
    """A misspelt scaler gives a clear error instead of silently doing nothing."""
    norm, _, _ = example()

    with pytest.raises(ValueError, match="Unknown scaling"):
        ct.normal(norm, "Paretto")


def test_every_scaler_has_a_note_and_a_report_text():
    """The app's notes and the report know every scaler, in the same order."""
    assert list(f.SCALER_NOTES) == list(ct.SCALERS)
    assert list(ex.SCALING_DESCRIPTIONS) == list(ct.SCALERS)
    assert ct.SCALERS[0] == "None"   # the default choice
