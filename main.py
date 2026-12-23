#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SeRCL dashboard (Selection, Reduction, Clustering): the Streamlit app.

Start it with:  streamlit run main.py

The page runs top to bottom on every click. Each step (upload, noise
filter, SpImp, UMAP, HDBSCAN, final plot) appears once the step before it
is done; st.session_state remembers results between clicks.

Created on Wed Sep 25 16:01:27 2024

@author: Daria Savvateeva
"""

import base64
import random
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import is_color_like

import src.customtools as ct
import src.export as ex
import src.forms as f
import src.metrics as cm
import src.visual as v

# Must be the first Streamlit command on the page
st.set_page_config(page_title="SeRCL", layout="wide")

# The logo: in colour for the light theme, in white for the dark theme
# (SVG, so it stays sharp on every screen)
ASSETS_FOLDER = Path(__file__).resolve().parent / "assets"
LOGO_FILE = ASSETS_FOLDER / "SeRCL_logo.svg"
LOGO_DARK_FILE = ASSETS_FOLDER / "SeRCL_logo_dark.svg"
LOGO_WIDTH_PX = 360

# Title below the logo; the bold letters make up the name SeRCL
TITLE_HTML = ("Pipeline for Feature <b>Se</b>lection, Dimension <b>R</b>eduction "
              "and <b>Cl</b>ustering")

# The UMAP plot and the final plot are 16:9 rectangles as wide as the page;
# on a low or very wide screen they shrink to fit 85 % of the screen height
# and stay 16:9 (centred). Streamlit does not tell Python how big the
# screen is, so the browser sizes them with CSS: the plots sit in
# containers whose key starts with "wide-plot". (Square until Dec 2026.)
WIDE_PLOT_CSS = """
<style>
[class*="st-key-wide-plot"] {
    width: min(100%, calc(85vh * 16 / 9)) !important;
    margin-inline: auto;
}
[class*="st-key-wide-plot"] [data-testid="stPlotlyChart"] {
    width: 100% !important;
    height: auto !important;  /* Streamlit sets a fixed height of 450 px */
    aspect-ratio: 16 / 9;
}
/* The boxes around the chart also get 450 px (Streamlit 1.67); without
   this, the chart is cut off and scrolls inside them */
[class*="st-key-wide-plot"] [data-testid="stElementContainer"],
[class*="st-key-wide-plot"] [data-testid="stFullScreenFrame"] {
    height: auto !important;
    flex: 0 0 auto !important;
}
[class*="st-key-wide-plot"] [data-testid="stPlotlyChart"] > div,
[class*="st-key-wide-plot"] .js-plotly-plot {
    width: 100% !important;
    height: 100% !important;
}
</style>
"""
st.markdown(WIDE_PLOT_CSS, unsafe_allow_html=True)

# File names of the plot images, saved with the camera icon of a plot or
# the image buttons in the download section (without extension)
SPIMP_IMAGE_FILE = "SeRCL_SpImp_plot"
UMAP_IMAGE_FILE = "SeRCL_UMAP_plot"
FINAL_IMAGE_FILE = "SeRCL_final_plot"
# Added to the file name of a 3D image, so it does not replace the 2D one
IMAGE_3D_SUFFIX = "_3D"

# Keys of the containers around the UMAP and final plots. They start with
# "wide-plot" (see WIDE_PLOT_CSS); the image buttons use them to find the
# plots on the page and save a 3D plot from the angle shown.
UMAP_PLOT_KEY = "wide-plot-umap"
FINAL_PLOT_KEY = "wide-plot-final"

# Rows shown at once by a short table (more rows scroll)
SHORT_TABLE_ROWS = 6

# Width of the small boxes that say how much signal intensity a step set to 0
INTENSITY_BOX_WIDTH_PX = 460
# Their titles and help texts
THRESHOLD_BOX_LABEL = "Signal intensity lost by the threshold"
THRESHOLD_BOX_HELP = ("For each sample: the summed intensity of the values the threshold set "
                      "to 0, as % of the sample's total intensity. Large number: the mean "
                      "over all samples; below it, the lowest and highest sample. Losing "
                      "many small values gives a small %.")
SPIMP_BOX_LABEL = "Intensity in variables found in every sample (weight 0)"
SPIMP_BOX_HELP = ("SpImp gives weight 0 to variables above 0 in every sample, because they do "
                  "not tell samples apart. These are often the strongest signals, so a large "
                  "% is normal and does not mean that noise or errors were removed. For each "
                  "sample: their summed intensity as % of the sample's total before SpImp. "
                  "Large number: the mean over all samples; below it, the lowest and highest "
                  "sample.")

# Key of the slider that picks the sample shown in the SpImp plot
SPIMP_SAMPLE_KEY = "spimp_sample"

# Start of the keys of the custom colour text boxes (one per group)
CUSTOM_COLOUR_KEY = "custom_colour_"


# Initialize session state variables
DEFAULT_STATES = {
    "df_raw": pd.DataFrame(),  # original data from file
    "main_label": [],
    "labels": [],  # all column names that can be used as labels
    "measurement_start": 2,  # column number where the measurements start
    "show_measurements": False,  # table under the upload: measurements, not the whole file
    "df_vals_no_filter": pd.DataFrame(),  # measurements only
    "df_vals": pd.DataFrame(),  # after filtering

    "step_1_ok": False,
    "step_2_ok": False,
    "step_3_2_ok": False,  # umap 1 completed
    "step_3_fig_ok": False,  # figure is created
    "df_norm": pd.DataFrame(),  # normalised data (1 step)
    "pretreated_data": None,  # the filtered data the pretreatment was last run on

    "df_dimred": [],  # ndarray values

    "umap_neigh": 15,
    "umap_min_dist": f.DEFAULT_MIN_DIST,
    "umap_ncomp": 2,
    "umap_metric": 'euclidean',
    "umap_scaler": "None",  # scaling before UMAP, one of ct.SCALERS
    # UMAP uses random numbers. Each session (browser tab)
    # starts with its own random seed; the user can change
    # it in the UMAP form. It is shown on the final plot.
    "umap_seed": random.randint(0, 99_999),

    "step_4_fig_ok": False,  # ready for the last step

    "hdbscan_min_cluster_size": 5,
    "hdbscan_min_samples": 5,
    "hdbscan_cluster_selection_epsilon": 0.5,
    "hdbscan_cluster_selection_method": "eom",
    "hdbscan_allow_single_cluster": False,

    "class_categories": [],  # labels predicted by model
    "class_proba": [],  # prediction probabilities
    "clustered_data": None,  # the data HDBSCAN was last run on
    "cluster_label": '',
    "hover_label": '',
    "custom_group_colors": {},  # dictionary
    "colour_gradient": False,  # numerical label shown as a colour scale (3.6)

    # Remembered when each step is submitted, for the report (To-Do 3.9)
    "file_name": "",
    "data_type": "",  # "American" (decimal point) or "German" (decimal comma)
    "metadata_columns": [],  # all columns before the measurements
    "pretreatment_used": {},  # threshold, pretreatment and SpImp weights at Submit
}


for key, default_value in DEFAULT_STATES.items():
    if key not in st.session_state:
        st.session_state[key] = default_value

# Helper functions


@st.cache_data
def file_upload(uploaded_file):
    """
    Read the uploaded file into a table (cached).

    Args:
        uploaded_file: The Streamlit upload.

    Returns:
        pd.DataFrame, str or None: The table; the error message as text if
        the file cannot be read (shown to the user); None without a file.
    """

    if not uploaded_file:
        return None
    try:
        df = ct.file2df(uploaded_file)
        return df
    except Exception as e:
        return str(e)


def measurement_columns(df_raw, labels, metadata):
    """
    The columns of the uploaded table that hold measurements.

    Args:
        df_raw (pd.DataFrame): The uploaded table.
        labels (list): Label columns.
        metadata (list): Other metadata columns.

    Returns:
        list: All column names that are neither labels nor metadata.
    """
    return [c for c in list(df_raw.columns) if c not in labels and c not in metadata]


@st.cache_data
def file_vals_labels(df_raw, data_type, labels, metadata):
    """
    Keep only the measurement columns, as numbers, with negatives set to 0.

    Args:
        df_raw (pd.DataFrame): The uploaded table.
        data_type (str): "German" converts decimal commas to numbers.
        labels (list): Label columns (left out).
        metadata (list): Other metadata columns (left out).

    Returns:
        pd.DataFrame: The measurements.
    """
    cols_vals = measurement_columns(df_raw, labels, metadata)

    if data_type == 'German':
        df_vals = ct.german_df_processing(df_raw[cols_vals])
    else:
        df_vals = df_raw[cols_vals]

    return ct.set_negatives_to_zero(df_vals)  # convert negatives to 0


@st.cache_data
def filter_features(df, percent):
    """
    Normalise the rows and apply the optional threshold
    (ct.normalise_rows_and_threshold).

    Cached: it runs on every page update, so the result is reused as long
    as the data and the percentage stay the same.

    Args:
        df (pd.DataFrame): The measurements.
        percent (float): Threshold in percent of each column's maximum.

    Returns:
        pd.DataFrame: The filtered, row-normalised measurements.
    """
    return ct.normalise_rows_and_threshold(df, percent)


@st.cache_data
def first_processing(df_data, dataprep1):
    """
    Apply the chosen pretreatment (cached).

    Args:
        df_data (pd.DataFrame): Measurements after row normalisation and
            threshold.
        dataprep1 (str): "SpImp", or anything else for no pretreatment.

    Returns:
        pd.DataFrame: The pretreated data.
    """
    if dataprep1 == "SpImp":
        return ct.spimp(df_data)
    else:
        return df_data


@st.cache_data
def scale_umap(df, scaler):
    """
    Scale the data before UMAP (cached).

    Args:
        df (pd.DataFrame): The data after the feature selection.
        scaler (str): One of ct.SCALERS, e.g. "None" or "Pareto".

    Returns:
        pd.DataFrame: The scaled data.
    """
    return ct.normal(df, scaler)


@st.cache_data
def compute_umap(scaled, neigh, min_dist, ncomp, metric, seed):
    """
    Run UMAP on the scaled data.

    Cached: UMAP only runs again when the data or a UMAP setting changes.
    Changing labels or colours only redraws the plot.

    Args:
        scaled (pd.DataFrame): Scaled data, one row per sample.
        neigh, min_dist, ncomp, metric, seed: UMAP settings (see
            ct.apply_umap).

    Returns:
        np.ndarray: The embedding, one row per sample.
    """
    return ct.apply_umap(scaled, neigh, min_dist, ncomp, metric, seed)


def table_height(n_rows):
    """
    Height in pixels for st.dataframe to show n_rows rows at once.

    Streamlit draws each row (and the header) 35 px high, plus a 3 px border.
    """
    return (n_rows + 1) * 35 + 3


IMAGE_TYPES = {".svg": "image/svg+xml", ".png": "image/png"}


@st.cache_data
def image_data_uri(path):
    """
    An image file as text that HTML can show directly (a "data URI"), so
    the page needs no separate address for the image (cached).

    Args:
        path (Path): An .svg or .png file.

    Returns:
        str: E.g. "data:image/svg+xml;base64,..."
    """
    path = Path(path)
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{IMAGE_TYPES[path.suffix.lower()]};base64,{data}"


def header_html():
    """
    The page header: the SeRCL logo, centred, with the title below it.

    The browser shows the white logo when the computer is set to dark mode
    (Streamlit follows that setting by default) and the colour logo
    otherwise. Streamlit's own theme check (st.context.theme) can be wrong
    when the page first loads, so the choice is left to the browser.

    Returns:
        str: HTML for st.markdown.
    """
    return f"""
<div style="text-align: center;">
  <picture>
    <source srcset="{image_data_uri(LOGO_DARK_FILE)}" media="(prefers-color-scheme: dark)">
    <img src="{image_data_uri(LOGO_FILE)}" alt="SeRCL logo"
         style="width: min({LOGO_WIDTH_PX}px, 80%); height: auto;">
  </picture>
  <h1 style="font-weight: 400; padding-top: 1rem; text-wrap: balance;
             font-size: clamp(1.75rem, 4vw, 2.75rem);">{TITLE_HTML}</h1>
</div>
"""


def plot_coordinates(embedding, axes):
    """
    The UMAP coordinates and axis titles of the dimensions chosen for a plot.

    Args:
        embedding (np.ndarray): UMAP coordinates, one row per sample.
        axes (tuple): (x_index, y_index, z_index) from f.select_plot_axes;
            z_index is None for a 2D plot.

    Returns:
        dict: x, y (and z) coordinates and x_title, y_title (and z_title),
        as keyword arguments for v.dim_red_visual and v.clustering_visual.
    """
    coordinates = {}
    for axis, index in zip("xyz", axes):
        if index is not None:
            coordinates[axis] = embedding[:, index]
            coordinates[f"{axis}_title"] = f"UMAP {index + 1}"
    return coordinates


def plot_figures(draw, embedding, axes, **settings):
    """
    Draw a plot in 2D and, while its 3D view is on, also in 3D.

    The 2D figure uses the x and y axes chosen above the plot, also while
    the 3D view is shown, so a 2D image can always be saved.

    Args:
        draw (function): v.dim_red_visual or v.clustering_visual.
        embedding (np.ndarray): UMAP coordinates, one row per sample.
        axes (tuple): (x_index, y_index, z_index) from f.select_plot_axes.
        **settings: The other arguments of draw (groups, colours, ...).

    Returns:
        tuple: (figure_2d, figure_3d); figure_3d is None while the 3D view
        is off.
    """
    fig_2d = draw(**plot_coordinates(embedding, axes[:2]), **settings)
    fig_3d = None
    if axes[2] is not None:
        fig_3d = draw(**plot_coordinates(embedding, axes), **settings)
    return fig_2d, fig_3d


def show_plot(figures, container_key, image_file, **chart_settings):
    """
    Show the 3D figure while the 3D view is on, otherwise the 2D figure.

    Args:
        figures (tuple): (figure_2d, figure_3d), see plot_figures.
        container_key (str): Key of the container around the plot.
        image_file (str): File name for the camera icon, without extension;
            a 3D plot gets IMAGE_3D_SUFFIX added.
        **chart_settings: Further arguments of st.plotly_chart.
    """
    fig_2d, fig_3d = figures
    if fig_3d is not None:
        fig, image_file = fig_3d, image_file + IMAGE_3D_SUFFIX
    else:
        fig = fig_2d
    with st.container(key=container_key):
        st.plotly_chart(fig, width="stretch", config=ex.plot_config(image_file),
                        **chart_settings)


def plot_image_sections(umap_figures, final_figures):
    """
    Buttons that save the plot images, in two boxes side by side, centred:
    2D images on the left, 3D images on the right.

    The browser makes the images (no extra package on the server). SVG
    stays sharp at any size (papers, posters); PNG is a normal picture
    (slides, e-mails). A plot can be saved in 3D while its 3D view is on,
    from the angle it is shown at (the angle comes from the plot on the
    page); otherwise its 3D buttons are greyed out.

    Args:
        umap_figures, final_figures (tuple): (figure_2d, figure_3d) of each
            plot, see plot_figures; (None, None) if a plot is not drawn.
    """
    plots = [("UMAP plot", UMAP_IMAGE_FILE, umap_figures, UMAP_PLOT_KEY),
             ("Final plot", FINAL_IMAGE_FILE, final_figures, FINAL_PLOT_KEY)]
    plots = [plot for plot in plots if plot[2][0] is not None]
    images_2d = [(label, file_name, fig_2d, None)
                 for label, file_name, (fig_2d, _), _ in plots]
    images_3d = [(label, file_name + IMAGE_3D_SUFFIX, fig_3d, key)
                 for label, file_name, (_, fig_3d), key in plots]
    any_3d = any(fig is not None for _, _, fig, _ in images_3d)
    width, height = (round(side * ex.IMAGE_SCALE) for side in ex.IMAGE_SIZE_PX)
    size = f"{width} x {height} px"
    # The page with the buttons comes from the app itself (no user HTML),
    # and it must reach the app page to use its plotly.js: st.iframe fits
    height = ex.image_buttons_height(len(plots))

    _, col_2d, col_3d, _ = st.columns([1, 5, 5, 1])
    # height="stretch": both boxes as tall as the taller one. Each caption
    # has exactly two short lines ("  \n" is a line break), so the plot rows
    # of both boxes stay level at any window width.
    with col_2d, st.container(border=True, height="stretch"):
        st.markdown(f"**2D images** ({size})")
        st.caption("With the x and y axes chosen above each plot,  \n"
                   "as first shown (not zoomed).")
        st.iframe(ex.image_buttons_html(images_2d), height=height)
    with col_3d, st.container(border=True, height="stretch"):
        if any_3d:
            st.markdown(f"**3D images** ({size})")
            st.caption("From the angle shown now. In the .svg file,  \n"
                       "the plot area is a picture (a Plotly limit).")
        else:
            st.markdown(f":gray[**3D images** ({size})]")
            st.caption("Switch on 3D view above a plot  \n"
                       "to save it in 3D.")
        st.iframe(ex.image_buttons_html(images_3d), height=height)


def run_umap_and_plot(df_norm):
    """
    Scale the data, run UMAP with the current form settings and show the plot.

    The scaling always starts from df_norm, which is never changed, so a new
    scaler is never applied on top of the one used before.

    The embedding is stored in st.session_state["df_dimred"] for HDBSCAN and
    the final plot.

    Args:
        df_norm (pd.DataFrame): Data after the pretreatment step (e.g. SpImp).

    Returns:
        tuple: (figure_2d, figure_3d) of the UMAP plot, for the image
        download; figure_3d is None while the 3D view is off.
    """
    scaled = scale_umap(df_norm, st.session_state["umap_scaler"])
    embedding = compute_umap(scaled,
                             st.session_state["umap_neigh"],
                             st.session_state["umap_min_dist"],
                             st.session_state["umap_ncomp"],
                             st.session_state["umap_metric"],
                             st.session_state["umap_seed"])
    st.session_state["df_dimred"] = embedding
    axes = f.select_plot_axes("umap", embedding.shape[1])
    figures = plot_figures(v.dim_red_visual, embedding, axes,
                           groups=current_groups(),
                           custom_colours=st.session_state["custom_group_colors"],
                           colour_values=gradient_values(),
                           colour_title=current_label_column())
    # theme=None: show the figure's own colours (white), not the app theme
    show_plot(figures, UMAP_PLOT_KEY, UMAP_IMAGE_FILE, theme=None)
    return figures


def current_label_column():
    """
    The label column used to colour the plots.

    The column chosen under "Choose a label for your data", or the main
    label if none is chosen.

    Returns:
        The column name.
    """
    main_label = st.session_state["main_label"]
    if isinstance(main_label, list):
        main_label = main_label[0]
    return st.session_state["cluster_label"] or main_label


def current_groups():
    """
    The group of each sample, used to colour the plots.

    Returns:
        list: One group per sample (see current_label_column).
    """
    return st.session_state["df_raw"][current_label_column()].tolist()


def label_is_numerical():
    """
    True if the label column used for colours contains numbers.

    Only then can it be shown as a gradient (To-Do 3.6).

    Returns:
        bool
    """
    column = st.session_state["df_raw"][current_label_column()]
    return (pd.api.types.is_numeric_dtype(column)
            and not pd.api.types.is_bool_dtype(column))


def gradient_values():
    """
    The numbers to colour the points by, if "Colour as gradient" is on.

    Returns:
        list or None: One number per sample; None = one colour per group.
    """
    if st.session_state["colour_gradient"] and label_is_numerical():
        return st.session_state["df_raw"][current_label_column()].tolist()
    return None


def hover_texts():
    """
    The text shown when the mouse is over each sample in the final plot.

    Returns:
        list: Values of the chosen hover column, or "Point 0", "Point 1", ...
    """
    column = st.session_state["hover_label"]
    if column == '':
        return [f"Point {i}" for i in range(len(st.session_state["df_raw"]))]
    return st.session_state["df_raw"][column].tolist()


def umap_info():
    """The UMAP settings to print below the final plot, {name: value}."""
    return {
        "Scaling": st.session_state["umap_scaler"],
        "Num of neighbours": st.session_state["umap_neigh"],
        "Distance": st.session_state["umap_min_dist"],
        "Metric": st.session_state["umap_metric"],
        "Seed": st.session_state["umap_seed"],
    }


def hdbscan_info():
    """The HDBSCAN settings to print below the final plot, {name: value}."""
    return {
        "Min cluster size": st.session_state["hdbscan_min_cluster_size"],
        "Min samples (density)": st.session_state["hdbscan_min_samples"],
        "Epsilon": st.session_state["hdbscan_cluster_selection_epsilon"],
        "Method": st.session_state["hdbscan_cluster_selection_method"],
        "Single cluster": st.session_state["hdbscan_allow_single_cluster"],
    }


def analysis_report():
    """
    The .txt report of every step and setting (To-Do 3.9).

    Collects the values remembered when each step was submitted and passes
    them to ex.analysis_report, which writes the text.

    Returns:
        str: The report text.
    """
    ss = st.session_state
    used = ss["pretreatment_used"]
    main_label = ss["main_label"][0] if isinstance(ss["main_label"], list) else ss["main_label"]
    settings = {
        "file_name": ss["file_name"],
        "data_type": ss["data_type"],
        "n_samples": len(ss["df_raw"]),
        "metadata_columns": ss["metadata_columns"],
        "main_label": main_label,
        "extra_labels": [c for c in ss["labels"] if c != main_label],
        "threshold_percent": used.get("threshold_percent", "?"),
        "pretreatment": used.get("pretreatment", "?"),
        "spimp_weight_zero": used.get("spimp_weight_zero", "?"),
        "n_variables": used.get("n_variables", "?"),
        "scaling": ss["umap_scaler"],
        "umap": {
            "n_neighbors": ss["umap_neigh"],
            "min_dist": ss["umap_min_dist"],
            "n_components": ss["umap_ncomp"],
            "metric": ss["umap_metric"],
            "random_state (seed)": ss["umap_seed"],
        },
        "hdbscan": {
            "min_cluster_size": ss["hdbscan_min_cluster_size"],
            "min_samples": ss["hdbscan_min_samples"],
            "cluster_selection_epsilon": ss["hdbscan_cluster_selection_epsilon"],
            "cluster_selection_method": ss["hdbscan_cluster_selection_method"],
            "allow_single_cluster": ss["hdbscan_allow_single_cluster"],
        },
    }
    measures = current_cluster_metrics()
    label = current_label_column()
    settings["metrics"] = [
        ("Silhouette score (without noise)",
         "not available" if measures["silhouette"] is None
         else f"{measures['silhouette']:.3f}"),
        (f"Adjusted Rand index with '{label}'", f"{measures['ari']:.3f}"),
        (f"Adjusted mutual information with '{label}'", f"{measures['ami']:.3f}"),
    ]
    return ex.analysis_report(settings, ss["class_categories"])


@st.cache_data
def compute_cluster_metrics(values, categories, probabilities, groups):
    """
    All clustering measures for the box under the final plot (cached).

    Args:
        values (np.ndarray): The data HDBSCAN clustered (UMAP coordinates).
        categories (np.ndarray): HDBSCAN cluster of each sample (-1 = noise).
        probabilities (np.ndarray): HDBSCAN probability of each sample.
        groups (list): The known group of each sample (current label).

    Returns:
        dict: overview (table), silhouette, silhouette_per_cluster,
        silhouette_reason, ari, ami and groups_table; see src/metrics.py.
    """
    overall, per_cluster, reason = cm.silhouette(values, categories)
    ari, ami, groups_table = cm.label_agreement(categories, groups)
    return {
        "overview": cm.cluster_overview(categories, probabilities),
        "silhouette": overall,
        "silhouette_per_cluster": per_cluster,
        "silhouette_reason": reason,
        "ari": ari,
        "ami": ami,
        "groups_table": groups_table,
    }


def current_cluster_metrics():
    """The clustering measures for the clusters and label shown now."""
    return compute_cluster_metrics(
        np.asarray(st.session_state["clustered_data"]),
        np.asarray(st.session_state["class_categories"]),
        np.asarray(st.session_state["class_proba"]),
        current_groups())


def show_cluster_metrics():
    """
    The "Clustering Metrics" box under the final plot.

    Left: the clusters (size, share, HDBSCAN membership strength, silhouette
    per cluster) and the overall silhouette score. Right: how well the
    clusters match the groups of the label chosen for the colours.
    """
    measures = current_cluster_metrics()
    overview = measures["overview"].copy()
    if measures["silhouette_per_cluster"]:
        overview["Silhouette"] = pd.Series(measures["silhouette_per_cluster"]).round(2)
    n_dimensions = np.asarray(st.session_state["clustered_data"]).shape[1]
    label = current_label_column()

    with st.container(border=True):
        st.write("#### Clustering Metrics")
        col_clusters, col_groups = st.columns(2)
        with col_clusters:
            st.markdown("**Clusters**")
            st.dataframe(overview)
            if measures["silhouette"] is None:
                st.markdown(f"Silhouette score: not available ({measures['silhouette_reason']}).")
            else:
                st.markdown(f"Silhouette score: **{measures['silhouette']:.2f}**")
            st.caption(f"Silhouette: from −1 to 1; higher means the samples lie closer to "
                       f"their own cluster than to the next one. Computed on the "
                       f"{n_dimensions} UMAP dimensions HDBSCAN used, without noise. It "
                       "favours round clusters, so elongated clusters can score low. "
                       "Membership: HDBSCAN's probability (0 to 1) that a sample belongs "
                       "to its cluster.")
        with col_groups:
            st.markdown(f"**Agreement with '{label}'**")
            st.markdown(f"Adjusted Rand index: **{measures['ari']:.2f}** · "
                        f"Adjusted mutual information: **{measures['ami']:.2f}**")
            st.caption("1 = the clusters match the groups exactly; 0 = no better than "
                       "chance. Noise counts as one more cluster. The table counts the "
                       "samples of each cluster (rows) in each group (columns).")
            st.dataframe(measures["groups_table"])


def cluster_and_store(values):
    """
    Run HDBSCAN with the settings from the form and store the result.

    Stores the cluster labels, their probabilities and the clustered data
    (to check later whether the clusters still match the data shown).

    Args:
        values (np.ndarray): Data to cluster, one row per sample.
    """
    labels, probabilities = ct.run_hdbscan(
        values,
        min_cluster_size=st.session_state["hdbscan_min_cluster_size"],
        min_samples=st.session_state["hdbscan_min_samples"],
        epsilon=st.session_state["hdbscan_cluster_selection_epsilon"],
        method=st.session_state["hdbscan_cluster_selection_method"],
        allow_single_cluster=st.session_state["hdbscan_allow_single_cluster"],
    )
    st.session_state["class_categories"] = labels
    st.session_state["class_proba"] = probabilities
    st.session_state["clustered_data"] = values


def clusters_match_data():
    """
    Check that the stored HDBSCAN result belongs to the data shown now.

    HDBSCAN runs on the UMAP embedding. If the embedding has changed since,
    e.g. after new UMAP settings, a new seed or new data, the stored cluster
    labels describe old data.

    Returns:
        bool: True if HDBSCAN was run on exactly the current embedding.
    """
    clustered = st.session_state["clustered_data"]
    if clustered is None:
        return False
    current = np.asarray(st.session_state["df_dimred"])
    return np.array_equal(clustered, current, equal_nan=True)


def reset_custom_colours():
    """
    Forget all colours typed in by the user (note 13).

    Runs when "Reset all colours" is pressed, before the page is drawn
    again, so it can also empty the colour text box (otherwise the colour
    still in it would be stored again at once).
    """
    st.session_state["custom_group_colors"] = {}
    for key in list(st.session_state.keys()):
        if str(key).startswith(CUSTOM_COLOUR_KEY):
            st.session_state[key] = ""


def forget_previous_file():
    """
    Forget the choices that belong to the file uploaded before.

    The label columns of the old file may not exist in the new one (this
    crashed the plots with a KeyError). The later steps are hidden until the
    columns of the new file are submitted, so a plot never combines the old
    file's results with the new file's labels.
    """
    for key in ("main_label", "labels", "cluster_label", "hover_label"):
        st.session_state[key] = DEFAULT_STATES[key]
    st.session_state["step_1_ok"] = False
    st.session_state["show_measurements"] = False  # show the new file


def pretreatment_matches_data():
    """
    Check that the stored pretreatment result belongs to the data shown now.

    The pretreatment (e.g. SpImp) runs on the filtered data when its Submit
    is pressed. If the filtered data change afterwards (new threshold, new
    file or other columns), the stored result describes old data (note 5).

    Returns:
        bool: True if the pretreatment was run on exactly the current
        filtered data.
    """
    pretreated = st.session_state["pretreated_data"]
    return pretreated is not None and pretreated.equals(st.session_state["df_vals"])


def percent_text(percent):
    """
    A percentage as text with one decimal, e.g. "12.3".

    Rounding never hides a small rest: "< 0.1" and "> 99.9" are shown
    instead of 0.0 and 100.0 unless it is exactly none or all.
    """
    if 0 < percent < 0.1:
        return "< 0.1"
    if 99.9 < percent < 100:
        return "> 99.9"
    return f"{percent:.1f}"


def show_intensity_box(label, before, after, suffix="", help_text=None):
    """
    A small box with the share of the signal intensity that a step set to 0.

    Shows the mean over the samples and, below it, the lowest and highest
    sample, so a single badly affected sample does not go unnoticed.

    Args:
        label (str): Title of the box.
        before, after (pd.DataFrame): The data before and after the step.
        suffix (str): Text after the percentage, e.g. " lost".
        help_text (str): Text of the help icon.
    """
    percents = ct.intensity_lost(before, after)
    with st.container(border=True, width=INTENSITY_BOX_WIDTH_PX):
        if len(percents) == 0:  # every sample is all 0
            st.metric(label, "–", help=help_text)
            st.caption("No sample has any signal")
            return
        st.metric(label, f"{percent_text(percents.mean())} %{suffix}", help=help_text)
        st.caption(f"samples: {percent_text(percents.min())} to "
                   f"{percent_text(percents.max())} %")


def show_spimp_weight_check(df_data):
    """
    Tell the user how many variables SpImp removes (weight 0).

    A variable that is above 0 in every sample gets weight 0. If that is
    true for every variable (no zeros anywhere, common for real spectra
    without a threshold), the whole SpImp table is 0 and UMAP has nothing
    to work with, so this is shown as an error.

    Args:
        df_data (pd.DataFrame): The data SpImp is applied to.
    """
    weights = ct.spimp_weights(df_data)
    n_removed, n_total = int((weights == 0).sum()), len(weights)
    if n_removed == n_total:
        st.error(f"SpImp gives all {n_total} variables weight 0: every variable is "
                 "above 0 in every sample, so the whole table after SpImp is 0. "
                 "UMAP and HDBSCAN on this table show no real structure. SpImp "
                 "needs zeros where a signal is absent, e.g. by setting the "
                 "threshold above 0 %. Otherwise choose 'None'.")
    elif n_removed > 0:
        st.info(f"{n_removed} of {n_total} variables are above 0 in every sample. "
                "SpImp gives them weight 0, so they do not contribute to UMAP.")

# _____________________________________________________________________________


# Logo and title, centred at the top of the page (the BfR logo is left out
# for now)
st.markdown(header_html(), unsafe_allow_html=True)

# ______________________________________________________________________________
# 📌 Step 1: Data upload (file, decimal point or comma), then the column
# settings, then one table below all of them. Each part uses the page width.
st.divider()
data_type, uploaded_file, submit_button_1 = f.data_upload_form()

if submit_button_1 and uploaded_file:
    result = file_upload(uploaded_file)
    if isinstance(result, pd.DataFrame):
        st.session_state['df_raw'] = result
        st.session_state['file_name'] = uploaded_file.name
        st.session_state['data_type'] = data_type
        forget_previous_file()
        if len(result.columns) == 1:
            st.error("The file was read as a single column. Check that the "
                     "columns are separated by tabs, semicolons or commas, and "
                     "that at least one column with labels or metadata comes "
                     "before the measurements.")
    else:
        # A plain explanation first; the technical message helps experts
        st.error("The file could not be read. Check that it is an Excel table "
                 "(.xlsx) or a text table (.csv, .txt), that it is not damaged or "
                 "password-protected, and that the first row holds the column "
                 "names.")
        st.caption(f"Technical details: {result}")


if len(st.session_state['df_raw']) > 0:
    main_label, labels, metadata, submit_button_1_2 = f.data_metadata_labels(st.session_state['df_raw'])

    if submit_button_1_2:
        # Check the choices and the measurements first, so a mistake gets a
        # clear message here instead of an error in a later step (note 11)
        df_raw = st.session_state['df_raw']
        problems = ct.measurement_problems(
            df_raw[measurement_columns(df_raw, labels, metadata)],
            decimal_comma=(data_type == "German"),
            sample_names=df_raw.iloc[:, 0])
        if main_label[0] is None:
            problems.insert(0, "Choose the main label: the column whose values "
                               "colour the points in the plots.")
        if len(df_raw) < f.MIN_SAMPLES:
            problems.append(f"The table has {len(df_raw)} sample(s) (rows); UMAP "
                            f"needs at least {f.MIN_SAMPLES}.")

        if problems:
            st.session_state["step_1_ok"] = False  # hide the later steps
            st.session_state["show_measurements"] = False
            for problem in problems:
                st.error(problem)
        else:
            st.session_state['main_label'] = main_label
            st.session_state['labels'] = labels
            st.session_state['metadata_columns'] = list(st.session_state['full_metadata'])

            df_vals = file_vals_labels(df_raw, data_type, labels, metadata)
            st.session_state['df_vals_no_filter'] = df_vals
            st.session_state["step_1_ok"] = True
            st.session_state["show_measurements"] = True

    # One table that updates: the whole file until the column
    # settings are submitted, then the measurements taken from the file
    if st.session_state["show_measurements"]:
        st.subheader(':blue[Uploaded Dataset]')
        st.caption("Negative values set to 0")
        st.dataframe(st.session_state['df_vals_no_filter'], key='measurements_table')
        st.warning('Attention! Negative values are converted to 0!', icon="⚠️")
    else:
        n_rows, n_columns = st.session_state['df_raw'].shape
        st.success(f"✅ File successfully uploaded: {n_rows} rows, {n_columns} columns. "
                   "Scroll in the table to see all of them.")
        st.dataframe(st.session_state['df_raw'],
                     height=table_height(min(n_rows, SHORT_TABLE_ROWS)))


if st.session_state["step_1_ok"]:
    st.divider()
    st.subheader('Row Normalisation and Threshold')
    # Say what this step really does (note 4): the row normalisation always
    # happens, and the threshold compares each value with the variable's maximum
    st.caption("Each sample data was normalized to a total sum of 1. Optionally you "
               "may set to 0 all values that are below the selected % of the maximum "
               "value of that variable.")
    percent, filter_submit = f.threshold_form()

    st.session_state['df_vals'] = filter_features(st.session_state['df_vals_no_filter'], percent)

    show_intensity_box(THRESHOLD_BOX_LABEL, st.session_state['df_vals_no_filter'],
                       st.session_state['df_vals'], suffix=" lost",
                       help_text=THRESHOLD_BOX_HELP)

    st.subheader(':blue[Updated Dataset after Normalisation and Threshold]')
    st.dataframe(st.session_state['df_vals'], key='row_values')

# ______________________________________________________________________________
# 📌 Step 2: First data processing step (SpImp)

# True once the pretreatment result belongs to the filtered data shown now.
# UMAP, HDBSCAN and the final plot are only shown then (note 5).
pretreatment_is_current = False

if st.session_state["step_1_ok"]:
    st.divider()
    dataprep1, submit_button_2 = f.data_norm_form()

    if submit_button_2:
        st.session_state["df_norm"] = first_processing(st.session_state['df_vals'], dataprep1)
        st.session_state["pretreated_data"] = st.session_state['df_vals'].copy()
        st.session_state["step_2_ok"] = True
        weights = ct.spimp_weights(st.session_state['df_vals'])
        st.session_state["pretreatment_used"] = {
            "threshold_percent": percent,
            "pretreatment": dataprep1,
            "spimp_weight_zero": int((weights == 0).sum()),
            "n_variables": len(weights),
        }

    pretreatment_is_current = st.session_state["step_2_ok"] and pretreatment_matches_data()
    # The action applied at the last Submit; the choice above may have been
    # changed since without pressing Submit
    applied_action = st.session_state["pretreatment_used"].get("pretreatment")

    if st.session_state["step_2_ok"] and not pretreatment_is_current:
        st.info("The filtered data have changed since the feature selection (new "
                "threshold, file or columns). Press Submit under Feature "
                "Selection to run it again; the later steps are hidden "
                "until then.")
    if pretreatment_is_current:
        # Guard against edge-cases where state drops temporarily on cloud instances
        if st.session_state["df_norm"] is None or (isinstance(st.session_state["df_norm"], pd.DataFrame) and st.session_state["df_norm"].empty):
            # If it dropped, re-compute it safely out of the button context
            st.session_state["df_norm"] = first_processing(st.session_state['df_vals'], applied_action)

        if len(st.session_state["df_norm"]) > 0:
            if applied_action == "SpImp":
                show_intensity_box(SPIMP_BOX_LABEL, st.session_state['df_vals'],
                                   st.session_state["df_norm"], help_text=SPIMP_BOX_HELP)
                st.subheader(f':blue[Updated Dataset after {applied_action}]')
            else:
                st.subheader(':blue[Dataset without Feature Selection]')
            st.dataframe(st.session_state["df_norm"], height=table_height(SHORT_TABLE_ROWS))

            if applied_action == "SpImp":
                show_spimp_weight_check(st.session_state['df_vals'])
            else:
                st.warning("⚠ Are you sure you want no processing at this step?")

    # One sample before and after SpImp: two panels side by side, so the plot
    # uses the full page width (a wide rectangle). The sample slider sits
    # below the plot and redraws it at once (no Submit needed); the plot is
    # drawn into a space reserved above the slider.
    if (pretreatment_is_current and applied_action == "SpImp"
            and len(st.session_state["df_norm"]) > 0):
        spimp_plot_area = st.container()
        last_sample = len(st.session_state['df_vals']) - 1
        if st.session_state.get(SPIMP_SAMPLE_KEY, 0) > last_sample:
            st.session_state[SPIMP_SAMPLE_KEY] = last_sample  # e.g. a smaller file
        sample_idx = st.slider("Select a sample to display", min_value=0,
                               max_value=last_sample, key=SPIMP_SAMPLE_KEY)
        with spimp_plot_area:
            fig_spimp = v.spimp_plot(st.session_state['df_vals'], st.session_state["df_norm"],
                                     sample_idx)
            st.plotly_chart(fig_spimp, width="stretch", theme=None,
                            config=ex.plot_config(SPIMP_IMAGE_FILE, size=None))


# The UMAP plot (2D, 3D) once it is drawn, for the image download
umap_figures = (None, None)
if pretreatment_is_current:
    # 📌 Step 3: scaling (a choice), then UMAP (dimension reduction)
    st.divider()
    # A new scaler takes effect at once: the page runs again and UMAP, once
    # it has been submitted, is recalculated below from the unscaled data
    st.session_state["umap_scaler"] = f.scaling_box(st.session_state["umap_scaler"])
    # The form stores its settings in st.session_state itself
    submit_button_3_2 = f.umap_params_form()

    if submit_button_3_2:
        st.session_state["step_3_2_ok"] = True

    if st.session_state["step_3_2_ok"]:
        if not np.any(st.session_state["df_norm"].to_numpy(dtype=float)):
            st.error("The data after pretreatment are all 0, so this UMAP map "
                     "shows no real structure. See the message at the "
                     "pretreatment step above.")
        umap_figures = run_umap_and_plot(st.session_state["df_norm"])
        st.session_state["step_3_fig_ok"] = True


# Step 4 and the final plot use two rows of two columns:
#   HDBSCAN parameters       | label and hover choices
#   3D view and axis choices | custom colours
col_labels = None  # right of the HDBSCAN parameters
if pretreatment_is_current and st.session_state["step_3_fig_ok"]:
    # 📌 Step 4: HDBSCAN (clustering) on the UMAP result
    st.divider()
    col_hdbscan, col_labels = st.columns(2)
    with col_hdbscan:
        submit_button_4 = f.hdbscan_params_form()
    if submit_button_4 and st.session_state["df_dimred"] is not None:
        cluster_and_store(st.session_state["df_dimred"])
        st.session_state["step_4_fig_ok"] = True


# Only show the final plot if the clusters belong to the data shown now
# (and the pretreatment to the filtered data, see above)
clusters_are_current = (pretreatment_is_current and st.session_state["step_4_fig_ok"]
                        and clusters_match_data())
if pretreatment_is_current and st.session_state["step_4_fig_ok"] and not clusters_are_current:
    st.info("The clustering no longer matches the data (the data, the scaling "
            "or the UMAP settings have changed). Press Submit under HDBSCAN Parameters to "
            "cluster again.")

if clusters_are_current:
    if col_labels is None:
        _, col_labels = st.columns(2)
    with col_labels:
        label, label_button = f.select_label()
        st.session_state["cluster_label"] = label
        # A numerical label can be shown as a colour scale (To-Do 3.6)
        if label_is_numerical():
            st.toggle("Colour as gradient", key="colour_gradient",
                      help=f"'{current_label_column()}' contains numbers: colour the "
                           "points along a colour scale (with a colour bar) instead of "
                           "one colour per value.")
        hover, hover_button = f.select_hover()
        st.session_state["hover_label"] = hover

    col_axes, col_colours = st.columns(2)
    with col_axes:
        st.write("UMAP dimensions shown in the plot below:")
        final_axes = f.select_plot_axes("final", st.session_state["df_dimred"].shape[1])
    with col_colours:
        # Optional: the user can give any group its own colour
        with st.expander(label="Customise colours of the data", expanded=False):
            st.write("define colours here")
            if gradient_values() is not None:
                st.info("Custom colours are not used while 'Colour as gradient' is on.")
            unique_groups = v.sorted_unique(current_groups())
            col_drop1, col_drop2 = st.columns([1, 2])
            with col_drop1:
                selected_group_name = st.selectbox("Search for a label:", options=unique_groups)
            with col_drop2:
                custom_color = st.text_input(f"Custom Color for :rainbow[{selected_group_name}]",
                                             key=f"{CUSTOM_COLOUR_KEY}{selected_group_name}",
                                             help="A hex code such as #1F77B4, or a colour name such as red")
            # Only store colours the plot can draw; anything else would crash it
            custom_color = custom_color.strip()
            if custom_color:
                if is_color_like(custom_color):
                    st.session_state["custom_group_colors"][selected_group_name] = custom_color
                else:
                    st.error(f"'{custom_color}' is not a colour. Use a hex code "
                             "such as #1F77B4 or a colour name such as red.")
            # Which colours are set, and a way back to the default colours (note 13)
            if st.session_state["custom_group_colors"]:
                st.caption("Custom colours: " + ", ".join(
                    f"{group} = {colour}"
                    for group, colour in st.session_state["custom_group_colors"].items()))
            st.button("Reset all colours", on_click=reset_custom_colours,
                      disabled=not st.session_state["custom_group_colors"],
                      help="Forget the custom colours and use the default colours again.")

    # Final plot: UMAP coordinates, colour = group, shape = HDBSCAN cluster
    final_figures = plot_figures(
        v.clustering_visual, st.session_state["df_dimred"], final_axes,
        groups=current_groups(),
        categories=st.session_state["class_categories"],
        hover_texts=hover_texts(),
        custom_colours=st.session_state["custom_group_colors"],
        umap_info=umap_info(),
        hdbscan_info=hdbscan_info(),
        colour_values=gradient_values(),
        colour_title=current_label_column(),
    )
    show_plot(final_figures, FINAL_PLOT_KEY, FINAL_IMAGE_FILE)
    if final_axes[2] is not None:
        st.caption(f"Note: 3D plots can draw only {len(v.MARKERS_3D)} marker shapes "
                   f"(a Plotly limit), so with more than {len(v.MARKERS_3D)} clusters "
                   "some clusters share a shape. Switch off 3D view to see up to "
                   f"{len(v.PLOTLY_MARKERS)} different shapes.")

    show_cluster_metrics()

    # Results table (metadata, HDBSCAN cluster, UMAP coordinates), the
    # report of all settings and the plot images, to download (To-Do 3.7-3.9)
    with st.expander(label="Do you wish to display the data after processing and download it?", expanded=False):
        st.subheader("Processed Data and Classification")
        final_table = ex.results_table(
            st.session_state["df_raw"][st.session_state["metadata_columns"]],
            st.session_state["class_categories"],
            st.session_state["class_proba"],
            st.session_state["df_dimred"],
        )
        st.dataframe(final_table)
        st.write("HDBSCAN cluster: the same number as in the plot legend; -1 = noise.")
        col_xlsx, col_csv, col_report = st.columns(3)
        col_xlsx.download_button(
            "Results table (.xlsx)", data=ex.to_excel_bytes(final_table),
            file_name="SeRCL_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        col_csv.download_button(
            "Results table (.csv)", data=ex.to_csv_bytes(final_table),
            file_name="SeRCL_results.csv", mime="text/csv")
        col_report.download_button(
            "Report of all settings (.txt)", data=analysis_report().encode("utf-8"),
            file_name="SeRCL_report.txt", mime="text/plain")

        plot_image_sections(umap_figures, final_figures)
