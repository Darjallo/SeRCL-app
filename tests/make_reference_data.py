"""
Create the test data: synthetic example spectra and the reference results.

Run from the project folder:
    python -m tests.make_reference_data              # only creates missing files
    python -m tests.make_reference_data --overwrite  # replaces existing files

Only overwrite the reference results when you INTEND the scientific output
to change and understand why. Overwriting them just to make a failing test
pass would throw away the safety net.
"""

import argparse
import logging

import numpy as np
import pandas as pd

from tests import pipeline

# Streamlit warns that it is not running inside an app; that is expected here.
logging.getLogger("streamlit").setLevel(logging.ERROR)


def make_example_spectra(seed=2024):
    """
    Build a small synthetic NMR-like dataset with three groups of samples.

    Each spectrum is a sum of Gaussian peaks on a 60-bin ppm axis. All
    samples share five peaks; each group also has two "marker" peaks that
    the other groups lack (SpImp gives weight to signals that are NOT present
    in every sample, so markers are what separates the groups). Small random
    noise around the baseline produces some negative values (the app sets
    them to 0). The bins between 4.6 and 5.0 ppm are exactly 0 in every
    sample, like an excluded water region. Two extra samples ("X01", "X02")
    are labelled as group A but carry an extra unusual peak, like atypical
    samples in a real study.

    Args:
        seed (int): Random seed, so the same table is produced every time.

    Returns:
        pd.DataFrame: Columns "Sample", "Group", "Batch", then one column per ppm bin.
    """
    rng = np.random.default_rng(seed)
    ppm = np.round(np.linspace(9.0, 0.5, 60), 3)

    # Each entry: {peak centre in ppm: peak height}
    shared_peaks = {7.4: 20, 4.1: 60, 3.6: 80, 2.1: 30, 1.3: 70}
    marker_peaks = {
        "A": {8.2: 15, 2.7: 20},
        "B": {6.0: 15, 1.0: 25},
        "C": {5.5: 20, 3.0: 15},
    }
    atypical_peak = {6.5: 30}

    def spectrum(peaks):
        intensities = rng.normal(0.0, 0.2, size=ppm.size)  # baseline noise
        for centre, height in peaks.items():
            varied_height = height * rng.normal(1.0, 0.15)
            intensities += varied_height * np.exp(-((ppm - centre) ** 2) / 0.01)
        return intensities

    rows = []
    for group in ["A", "B", "C"]:
        for i in range(25):
            peaks = {**shared_peaks, **marker_peaks[group]}
            rows.append([f"{group}{i + 1:02d}", group, f"B{i % 2 + 1}", *spectrum(peaks)])
    for i in range(2):
        peaks = {**shared_peaks, **marker_peaks["A"], **atypical_peak}
        rows.append([f"X{i + 1:02d}", "A", "B1", *spectrum(peaks)])

    columns = ["Sample", "Group", "Batch"] + [f"{p:.3f}" for p in ppm]
    df = pd.DataFrame(rows, columns=columns)

    water_region = [f"{p:.3f}" for p in ppm if 4.6 <= p <= 5.0]
    df[water_region] = 0.0
    return df


def write_example_files(overwrite):
    """
    Save the example spectra as a normal and a German (decimal comma) file.

    Args:
        overwrite (bool): Replace the files if they already exist.
    """
    if pipeline.EXAMPLE_FILE.exists() and not overwrite:
        print(f"Kept existing {pipeline.EXAMPLE_FILE.name}")
        return

    df = make_example_spectra()
    pipeline.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(pipeline.EXAMPLE_FILE, sep="\t", index=False, float_format="%.6f")

    german = df.copy()
    value_columns = german.columns[pipeline.N_METADATA_COLUMNS:]
    german[value_columns] = german[value_columns].map(
        lambda x: f"{x:.6f}".replace(".", ",")
    )
    german.to_csv(pipeline.EXAMPLE_FILE_GERMAN, sep="\t", index=False)
    print(f"Wrote {pipeline.EXAMPLE_FILE.name} and {pipeline.EXAMPLE_FILE_GERMAN.name}")


def write_reference_results(overwrite):
    """
    Run the pipeline and save every intermediate result as a CSV file.

    Numbers are written with 17 significant digits, enough to store a
    computer's floating-point numbers exactly.

    Args:
        overwrite (bool): Replace the files if they already exist.
    """
    pipeline.REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in pipeline.run_pipeline().items():
        path = pipeline.REFERENCE_DIR / f"{name}.csv"
        if path.exists() and not overwrite:
            print(f"Kept existing reference/{path.name}")
            continue
        table.to_csv(path, index=False, float_format="%.17g")
        print(f"Wrote reference/{path.name}")


def main():
    """Parse the command line and create the missing (or all) test files."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing files instead of keeping them")
    args = parser.parse_args()
    write_example_files(args.overwrite)
    write_reference_results(args.overwrite)


if __name__ == "__main__":
    main()
