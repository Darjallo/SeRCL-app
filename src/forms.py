# -*- coding: utf-8 -*-
"""
Streamlit forms of the SeRCL app: one function per step the user fills in.

Created on Thu Mar 20 17:15:54 2025

@author: Daria Savvateeva
"""

import streamlit as st


# 1  data upload form
def data_upload_form():
    """
    Show the file upload form.

    Returns:
        tuple: (data_type, uploaded_file, submit_button). data_type is
        "American" or "German" (decimal comma); uploaded_file is the
        Streamlit upload or None; submit_button is True when pressed.
    """
    with st.form("data_upload_form"):
        st.write("### Data Upload and Metadata Configuration")
        # Plain text, one line per hint, each starting with its icon. "  \n"
        # is a line break in Markdown (written out, so editors that remove
        # spaces at line ends cannot lose it).
        st.markdown("✅ Accepted file formats: xlsx, csv, txt  \n"
                    "📋 The data must be arranged as a table where the first few "
                    "columns are metadata.  \n"
                    "💡 If the decimal part is separated with a comma, select "
                    "German data type.")
        # Data type selection
        data_type = st.radio("Please select data type of your file:",
                             ["American", "German"],
                             index=0)
        # File uploader
        uploaded_file = st.file_uploader("Choose a file",
                                         type=["csv", "txt", "xlsx"])
        # Submit button
        submit_button = st.form_submit_button("Submit")
    # Return the collected values
    return data_type, uploaded_file, submit_button


# 1.2 metadata and labels
START_COLUMN_KEY = "start_column_input"  # key of the start column widget


def data_metadata_labels(df):
    """
    Let the user say where the measurements start and which columns are labels.

    Also stores all metadata column names in st.session_state["full_metadata"]
    (used for the hover label choice).

    Args:
        df (pd.DataFrame): The uploaded table.

    Returns:
        tuple: (main_label, labels, metadata_unused, submit_button).
        main_label is a one-item list with the main label column; labels
        lists the main and additional label columns; metadata_unused lists
        the other metadata columns.
    """
    cols = list(df.columns)
    st.warning('The table has to contain at least one column with labels or metadata.')
    # Keep the chosen start column when another file is loaded (note 11).
    # A file with another number of columns changes max_value, and Streamlit
    # then makes a new widget that starts at 2 again. So the last choice is
    # also kept in "measurement_start" and given back to the widget, limited
    # to the columns of the new file.
    if START_COLUMN_KEY in st.session_state:
        st.session_state["measurement_start"] = st.session_state[START_COLUMN_KEY]
    st.session_state[START_COLUMN_KEY] = min(max(st.session_state["measurement_start"], 2),
                                             len(cols))
    # The three choices side by side, so they use the page width; lined up
    # at the bottom, as a long label can take two lines
    col_start, col_main, col_more = st.columns(3, vertical_alignment="bottom")
    n = col_start.number_input('The measurements start from column number ', min_value=2,
                               max_value=len(cols), step=1, key=START_COLUMN_KEY) - 1
    metadata = cols[:n]
    st.session_state['full_metadata'] = metadata
    # Let the user select label columns
    label_main = col_main.selectbox(
        "Select the column that shall be used as the main label",
        metadata,
        index=None,
        placeholder="",
    )

    # Let the user select label columns
    labels = col_more.multiselect(
        "Select column(s) that shall be used as additional labels, groups or unique identifiers",
        metadata,
        []
    )

    # Dynamically show metadata as "the rest" of the columns
    metadata_unused = [c for c in metadata if c not in labels and c not in [label_main]]

    st.write(f"Columns with labels and/or metadata: {', '.join(metadata)}")
    st.write("Metadata columns that are not relevant for visual analysis: "
             f"{', '.join(metadata_unused)}")

    # Optional: use a form just for final confirmation
    with st.form("confirm_form"):
        submit_button = st.form_submit_button("Submit")

    return [label_main], list(set(labels+[label_main])), metadata_unused, submit_button


# 1.3 threshold for small values
THRESHOLD_LABEL = "Set to 0 the values below this % of the variable's maximum"


def threshold_form():
    """
    Show the optional threshold (see customtools.normalise_rows_and_threshold).

    It is not a noise level (note 4): it compares each value with the
    largest value of the same variable in any sample.

    Returns:
        tuple: (percent, submit_button). percent is 0-100; 0 = no value is
        set to 0.
    """
    with st.form("threshold"):
        percent = st.slider(
            THRESHOLD_LABEL, min_value=0, max_value=100, value=0,
            help="Each sample is first scaled to a total of 1 (row normalisation; "
                 "this also happens at 0 %). Then, in each variable, values below "
                 "this percentage of that variable's largest value in any sample "
                 "are set to 0, and each sample is scaled to 1 again.")
        submit_button = st.form_submit_button("Submit")
    return percent, submit_button


# 2 feature selection (SpImp)
# The SpImp formula (LaTeX), shown when SpImp is chosen; see README section 5
SPIMP_FORMULA = (r"\text{SpImp}_{ij} = \left( \frac{x_{ij}}{\text{SF}_i} \right) "
                 r"\times \log_{10}\left(\frac{N + 1}{nt_j + 1}\right)")
SPIMP_SYMBOLS = (r"$x_{ij}$: value of sample $i$ at variable $j$; "
                 r"$\text{SF}_i$: sum of all values of sample $i$; "
                 r"$N$: number of samples; "
                 r"$nt_j$: number of samples with a value above 0 at variable $j$.")


def data_norm_form():
    """
    Let the user choose the feature selection (SpImp or none).

    The choice sits outside the Submit form, so the SpImp formula appears
    beside it as soon as SpImp is chosen; the data are only processed when
    Submit is pressed.

    Returns:
        tuple: (dataprep1, submit_button). dataprep1 is "None", "SpImp" or
        None (nothing chosen yet); submit_button is True when pressed.
    """
    with st.container(border=True):
        st.write("### Feature Selection")
        col_action, col_formula = st.columns(2)
        dataprep1 = col_action.selectbox("Select an action",
                                         ["None", "SpImp"],
                                         index=None,  # no option is selected initially
                                         )
        if dataprep1 == "SpImp":
            with col_formula:
                st.latex(SPIMP_FORMULA)
                st.caption(SPIMP_SYMBOLS)
        with st.form("data_normalise_form", border=False):
            submit_button = st.form_submit_button("Submit")
    return dataprep1, submit_button


# Smallest number of neighbours and components UMAP accepts in this app
MIN_NEIGHBOURS = 2
MIN_COMPONENTS = 2
# A map needs clearly more samples than components: the app asks for at
# least 2 more (umap-learn 0.5 crashed below that; 0.6 runs, but such a
# map says nothing), so it needs at least 4 samples.
MIN_SAMPLES = MIN_COMPONENTS + 2


def max_components(n_samples):
    """
    Largest number of UMAP components (dimensions) for n_samples samples.

    The app asks for at least 2 more samples than components, e.g. 5
    samples allow at most 3 (see MIN_SAMPLES).

    Args:
        n_samples (int): Number of samples.

    Returns:
        int: The maximum, but never below MIN_COMPONENTS.
    """
    return max(n_samples - 2, MIN_COMPONENTS)


# Distance measures offered for UMAP, with a note on when to use each one
# (note 8). Not offered any more:
# - binary metrics (hamming, jaccard, dice, ...): they only see zero /
#   non-zero, but after StandardScaler almost no value is 0;
# - braycurtis: meant for non-negative data, scaled data are not;
# - wminkowski: needs weights the app does not set;
# - minkowski: without a power p it gives the same map as euclidean;
# - mahalanobis: failed on a colleague's data set;
# - seuclidean, haversine: crash on this data (seuclidean divides by each
#   variable's variance, which is 0 for a constant variable, e.g. after
#   SpImp; haversine only works for latitude/longitude).
UMAP_METRICS = {
    "euclidean": "straight-line distance; the usual choice (default).",
    "manhattan": "sum of the absolute differences; less driven by a few "
                 "large differences.",
    "chebyshev": "the largest difference in any one variable; driven by a "
                 "single variable.",
    "canberra": "each difference relative to the size of the values; "
                "small values count as much as large ones.",
    "cosine": "angle between two samples: compares the shape of the "
              "profiles, not their overall size.",
    "correlation": "1 - Pearson correlation: compares the shape of the "
                   "profiles, ignoring offset and scale.",
}


def metric_help():
    """Help text of the metric choice: one line per metric (Markdown list)."""
    lines = [f"- **{name}**: {note}" for name, note in UMAP_METRICS.items()]
    return ("How the distance between two samples is measured (after "
            "scaling):\n\n" + "\n".join(lines))


def neighbour_slider_range(n_samples):
    """
    Minimum, maximum and default of the UMAP "number of neighbors" slider.

    UMAP refuses fewer than 2 neighbours. The maximum is a quarter of the
    samples, but at least 3 so the slider also works for small data sets;
    the default is half the maximum, but at least 2. For 16 or more samples
    this is the same range and default as in earlier versions of the app.

    Args:
        n_samples (int): Number of samples.

    Returns:
        tuple: (minimum, maximum, default).
    """
    maximum = max(int(n_samples / 4), MIN_NEIGHBOURS + 1)
    default = max(int(maximum / 2), MIN_NEIGHBOURS)
    return MIN_NEIGHBOURS, maximum, default


# 3 scaling before UMAP
SCALER_KEY = "scaler_choice"  # key of the scaling choice widget
SCALING_TEXT = ("If your dataset contains variables with different units, it is "
                "recommended to apply a scaling step, in order for UMAP to work as "
                "intended. Performing a scaling step might affect the weighting "
                "applied by SpImp.")
# One note per scaler of customtools.SCALERS (same names, same order)
SCALER_NOTES = {
    "None": "The data go to UMAP as they are; the SpImp weights are kept.",
    "Mean-centring": "Subtracts each variable's mean. Keeps the SpImp weights. Only "
                     "the cosine and correlation distances change; euclidean, "
                     "manhattan and chebyshev distances stay the same.",
    "Pareto": "Subtracts each variable's mean and divides by the square root of "
              "its standard deviation. Keeps the SpImp weights partly (as their "
              "square root); common for NMR data.",
    "Standard": "Gives each variable mean 0 and standard deviation 1 "
                "(autoscaling), so all variables weigh the same: the SpImp weights "
                "are cancelled.",
}


def scaling_box(applied=None, in_use=None):
    """
    The scaling step before UMAP, in a box above the UMAP parameters.

    Until UMAP has run on the current data, the user chooses a scaler;
    afterwards the box only says which scaler was applied. The choice comes
    back when the data change (new file, threshold or feature selection).
    The choice is applied when Submit under UMAP Parameters is pressed.

    Args:
        applied (str or None): The scaler UMAP ran with on the current data;
            None shows the choice instead.
        in_use (str or None): While the choice is shown: the scaler the map
            below still uses (from earlier data), if any.

    Returns:
        str: The scaler applied, or the one chosen.
    """
    with st.container(border=True):
        st.write("#### Scaling")
        if applied is not None:
            st.markdown(f"Scaling applied: **{applied}**")
            st.caption(f"{SCALER_NOTES[applied]} To choose another scaling, change "
                       "the data (file, threshold or feature selection).")
            return applied
        st.write(SCALING_TEXT)
        names = list(SCALER_NOTES)
        # Start from the scaler used last, if the choice is shown again
        if SCALER_KEY not in st.session_state and in_use in names:
            st.session_state[SCALER_KEY] = in_use
        choice = st.selectbox("Scaling before UMAP", names, key=SCALER_KEY)
        st.caption(SCALER_NOTES[choice])
        if in_use is not None:
            st.caption(f"The map below still uses: {in_use}. Press Submit under "
                       "UMAP Parameters to apply the choice.")
        return choice


# 4 UMAP parameters
# Default distance (min_dist): umap-learn's own default. It was 0.5,
# which tends to blur clusters (note 7).
DEFAULT_MIN_DIST = 0.1


def umap_params_form():
    """
    Show the UMAP settings and store them in st.session_state.

    Stores umap_neigh, umap_min_dist, umap_ncomp, umap_metric and umap_seed.
    See neighbour_slider_range for the neighbours slider and max_components
    for the largest number of components (at least 2).

    Returns:
        bool: True when Submit was pressed.
    """
    min_neigh, max_neigh, default_neigh = neighbour_slider_range(len(st.session_state['df_vals']))
    with st.form("umap_params"):
        st.write("#### UMAP Parameters")
        # Two lines, so the form uses the page width: the two sliders, then
        # components, metric, seed and Submit (lined up at the bottom)
        col_neigh, col_dist = st.columns(2)
        col_ncomp, col_metric, col_seed, col_submit = st.columns(4, vertical_alignment="bottom")
        neigh = col_neigh.slider("Select the number of neighbors",
                          min_value=min_neigh, max_value=max_neigh, value=default_neigh, help="Balances of the local structure versus global structure of the data. \
                        Low values: Focus on the local structure present in the data.\
                        High values: Focus on the larger neighborhoods losing the fine structure.")
        # should be dependent on the data size (up to 1/4)

        min_dist = col_dist.slider("Select the distance",
                             min_value=0.0, max_value=1.0, value=DEFAULT_MIN_DIST, help="Controls how closely the points will be represented on the dimensional reduced plot.\
                                 Low values: show more clustered points.\
                                High values: tend to prevent clusters from forming, preserving the broad topological structure.")
        # controls how tightly UMAP is allowed to pack points together

        ncomp = col_ncomp.number_input("Number of components (dimensions)",
                                min_value=MIN_COMPONENTS,
                                max_value=max_components(len(st.session_state['df_vals'])),
                                value=2,
                                help="At least 2, and at most the number of samples minus 2. "
                                     "Above the plots you choose "
                                     "which two components are shown.")
        # dimensionality of the reduced dimension space

        # How distance is computed; see UMAP_METRICS for the list and why
        # other metrics are not offered
        metric = col_metric.selectbox('Metric', list(UMAP_METRICS), help=metric_help())

        seed = col_seed.number_input("Random seed", min_value=0, max_value=2**32 - 1,
                               value=st.session_state["umap_seed"], step=1,
                               help="UMAP starts from random positions. The same seed, data and "
                                    "parameters always give the same plot, so note the seed to "
                                    "reproduce a figure. A new random seed is chosen each time "
                                    "the dashboard is opened; type another one if needed.")

        st.session_state["umap_neigh"] = int(neigh)
        st.session_state["umap_min_dist"] = float(min_dist)
        st.session_state["umap_ncomp"] = int(ncomp)
        st.session_state["umap_metric"] = str(metric)
        st.session_state["umap_seed"] = int(seed)
        submit_button = col_submit.form_submit_button("Submit")
    return submit_button


# 5 HDBSCAN parameters (run on the UMAP result)
def hdbscan_params_form():
    """
    Show the HDBSCAN settings and store them in st.session_state.

    Stores hdbscan_min_cluster_size, hdbscan_min_samples,
    hdbscan_cluster_selection_epsilon, hdbscan_cluster_selection_method and
    hdbscan_allow_single_cluster.

    Returns:
        bool: True when Submit was pressed.
    """
    with st.form("hdbscan_params"):
        st.write("#### HDBSCAN Parameters")
        min_cluster_size = st.slider("Select the minimum cluster size",
                                     min_value=2, max_value=20,
                                     help="Sets the smallest group of samples for it to be considered a cluster.")
        # Not a minimum cluster size (note 6): scikit-learn's min_samples is
        # the k of the k-th nearest neighbour used to estimate density.
        min_samples = st.slider("Select min. samples (neighbours needed for a dense region)",
                                min_value=1, max_value=20,
                                help="How many close neighbours a sample needs to lie in a "
                                     "dense region; HDBSCAN builds clusters from dense regions "
                                     "(scikit-learn: min_samples). It is not a minimum cluster "
                                     "size. Low values: more samples end up in clusters. High "
                                     "values: more conservative, more samples are marked as "
                                     "noise.")
        cluster_selection_epsilon = st.slider("Select cluster selection epsilon",
                                              min_value=0.0, max_value=1.0, value=0.5,
                                              help="This parameter affects the cluster merging, being the minimum distance for two clusters to be \
                                         separate from each other. This parameter is very useful when using a low Minimum Cluster Size, \
                                             but too many small clusters are formed, high values here would merge these clusters into \
                                                 bigger ones. ")
        cluster_sel_method = st.selectbox('Method to select clusters (Excess of Mass or leaf)', ['eom', 'leaf'],
                                          help="Excess of Mass tend to produce 1 or 2 big clusters and many smaller ones, \
                                              Leaf will tend to produce more smaller clusters like the leaves in a tree.")
        allow_single_cluster = st.selectbox('Allow single cluster', [False, True],
                                            help="Allows for the identification of one large cluster present in the data, \
                                                useful in cases where a good structure is not present in the data or when there \
                                                are too many small clusters.")

        st.session_state["hdbscan_min_cluster_size"] = int(min_cluster_size)
        st.session_state["hdbscan_min_samples"] = int(min_samples)
        st.session_state["hdbscan_cluster_selection_epsilon"] = float(cluster_selection_epsilon)
        st.session_state["hdbscan_cluster_selection_method"] = str(cluster_sel_method)
        st.session_state["hdbscan_allow_single_cluster"] = allow_single_cluster
        submit_button = st.form_submit_button("Submit")
    return submit_button


def select_label():
    """
    Let the user choose which label column colours the plots.

    Returns:
        tuple: (label, submit_button). label is a column name, or "" for
        the main label.
    """
    with st.form("clustering label"):
        label = st.selectbox('Choose a label for your data:', [''] + st.session_state["labels"])
        submit_button = st.form_submit_button("Submit")
    return label, submit_button


# Plot axes: the switch between a 2D and a 3D plot
THREE_D_LABEL = "3D view"


def select_plot_axes(name, n_components):
    """
    Let the user choose 2D or 3D, and which UMAP dimension is on each axis.

    HDBSCAN clusters on all UMAP dimensions, but a plot shows two (or
    three), so looking at other combinations can show how clusters are
    separated (To-Do 3.3, note 3). The "3D view" switch needs at least
    3 dimensions; with 2 it is switched off and greyed out.

    Args:
        name (str): Which plot this is for, e.g. "umap" or "final"; keeps
            the choices of different plots apart.
        n_components (int): Number of UMAP dimensions.

    Returns:
        tuple: (x_index, y_index, z_index), 0-based column numbers of the
        embedding; z_index is None for a 2D plot.
    """
    three_d_key = f"{name}_3d"
    can_show_3d = n_components >= 3
    if not can_show_3d:
        st.session_state[three_d_key] = False
    three_d = st.toggle(
        THREE_D_LABEL, key=three_d_key, disabled=not can_show_3d,
        help="Show three UMAP dimensions in a plot you can turn with the mouse."
             if can_show_3d else
             "Needs at least 3 components (set under UMAP Parameters).")

    options = list(range(n_components))
    axes = ["x", "y", "z"] if three_d else ["x", "y"]
    columns = st.columns(len(axes))
    # The number of dimensions is part of the key, so the choice starts
    # again at dimensions 1, 2 (and 3) whenever that number changes.
    indices = [column.selectbox(f"{axis} axis", options, index=default,
                                format_func=lambda i: f"UMAP {i + 1}",
                                key=f"{name}_{axis}_axis_{n_components}")
               for default, (axis, column) in enumerate(zip(axes, columns))]
    if not three_d:
        indices.append(None)
    return tuple(indices)


def select_hover():
    """
    Let the user choose which metadata column is shown on mouse-over.

    Returns:
        tuple: (column, submit_button).
    """
    with st.form("label on hovering"):
        h = st.selectbox('Choose a label on hovering:', st.session_state['full_metadata'])
        submit_button = st.form_submit_button("Submit")
    return h, submit_button
