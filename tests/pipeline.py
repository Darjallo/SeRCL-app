"""
Run the app's processing steps outside Streamlit, for the tests.

In the app, each step runs when the user presses a Submit button. Here the
same functions run one after another, in the same order and with fixed
settings, so their results can be compared with saved reference files.

Used by two other files:
- make_reference_data.py saves the results once, as the reference.
- test_reference_results.py recomputes them and checks they still match.
"""

from pathlib import Path

import pandas as pd

import src.customtools as ct

# --- Where the files live ----------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
REFERENCE_DIR = DATA_DIR / "reference"
EXAMPLE_FILE = DATA_DIR / "example_spectra.txt"
EXAMPLE_FILE_GERMAN = DATA_DIR / "example_spectra_german.txt"

# --- Fixed settings (what a user would pick in the app's forms) -------------
N_METADATA_COLUMNS = 3  # "Sample", "Group", "Batch"; measurements start at column 4
NOISE_PERCENT = 5  # optional noise filter; the app's default is 0 (filter off)
UMAP_SETTINGS = {"neigh": 10, "min_dist": 0.5, "ncomp": 2, "m": "euclidean"}
UMAP_SEED = 42
HDBSCAN_SETTINGS = {
    "min_cluster_size": 5,
    "min_samples": 5,
    "epsilon": 0.5,
    "method": "eom",
    "allow_single_cluster": False,
}


def load_measurements(path, german=False):
    """
    Load a data file the way the app does and keep only the measurements.

    Args:
        path (Path): Tab-separated .txt file; metadata first, then measurements.
        german (bool): True if the file uses decimal commas.

    Returns:
        pd.DataFrame: Measurement columns only, with negative values set to 0.
    """
    with open(str(path), "rb") as file:
        df_raw = ct.file2df(file)
    values = df_raw.iloc[:, N_METADATA_COLUMNS:]
    if german:
        values = ct.german_df_processing(values)
    return ct.treshold(values)


def run_umap(scaled):
    """
    Run the app's UMAP function with seed UMAP_SEED.

    Args:
        scaled (pd.DataFrame): Data after StandardScaler.

    Returns:
        pd.DataFrame: Embedding with columns UMAP1, UMAP2, ...
    """
    embedding = ct.apply_umap(scaled, **UMAP_SETTINGS, seed=UMAP_SEED)
    columns = [f"UMAP{i + 1}" for i in range(embedding.shape[1])]
    return pd.DataFrame(embedding, columns=columns)


def run_hdbscan(values):
    """
    Run the app's HDBSCAN function with HDBSCAN_SETTINGS.

    Args:
        values (np.ndarray): Data to cluster, one row per sample.

    Returns:
        pd.DataFrame: Columns "label" (-1 = noise) and "probability".
    """
    labels, probabilities = ct.run_hdbscan(values, **HDBSCAN_SETTINGS)
    return pd.DataFrame({"label": labels, "probability": probabilities})


def run_pipeline():
    """
    Run every processing step on the example file.

    Returns:
        dict[str, pd.DataFrame]: One table per step. The names are also the
        reference file names (e.g. "spimp" -> reference/spimp.csv).
    """
    measurements = load_measurements(EXAMPLE_FILE)
    filtered_0pct = ct.feature_tr(measurements, 0)
    filtered = ct.feature_tr(measurements, NOISE_PERCENT)
    spimp = ct.splmp(filtered)
    scaled = ct.normal(spimp, "StandardScaler")
    embedding = run_umap(scaled)
    return {
        "measurements": measurements,
        "filtered_0pct": filtered_0pct,
        f"filtered_{NOISE_PERCENT}pct": filtered,
        "spimp": spimp,
        "scaled": scaled,
        "umap": embedding,
        # UMAP first, then HDBSCAN on the 2-D embedding
        "hdbscan_on_umap": run_hdbscan(embedding.values),
        # HDBSCAN first, directly on the SpImp data
        "hdbscan_on_spimp": run_hdbscan(spimp.astype(float).values),
    }
