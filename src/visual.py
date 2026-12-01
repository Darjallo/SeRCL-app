# -*- coding: utf-8 -*-
"""
Created on Mon Mar 31 19:41:14 2025

@author: Daria Savvateeva

Plotly figures for the app. This module only draws: it gets all data as
arguments and does not use Streamlit, so the figures can be tested and
reused outside the app.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
import plotly.graph_objects as go
from plotly.colors import qualitative
from plotly.subplots import make_subplots

# Colours for the groups, given out in this order: matplotlib's 10 "tab10"
# colours (as before), then Plotly's 24 "Dark24" colours, which all stay
# readable on a white background. With more groups than that, colours are
# spread evenly along the "turbo" colour scale instead, so none repeats.
GROUP_PALETTE = [to_hex(plt.cm.tab10(i)) for i in range(10)] + [c.lower() for c in qualitative.Dark24]

# Colour scale for numerical labels shown as a gradient ("Colour as gradient")
GRADIENT_SCALE = "Viridis"

# Marker shapes for the HDBSCAN clusters, given out in this order: 20
# clearly different filled shapes (the first 9 as before; "hexagon2" was
# dropped, it looked almost like "hexagon"), then the same 20 as outlines
# ("-open"). So up to 40 clusters never share a shape (note 12).
FILLED_MARKERS = [
    "circle", "square", "diamond", "triangle-up", "triangle-down",
    "triangle-left", "triangle-right", "pentagon", "hexagon", "star",
    "cross", "x", "hexagram", "star-triangle-up", "star-square",
    "hourglass", "bowtie", "diamond-wide", "star-diamond", "triangle-ne",
]
PLOTLY_MARKERS = FILLED_MARKERS + [f"{symbol}-open" for symbol in FILLED_MARKERS]

# 3D plots can draw only these 8 marker shapes (a plotly.js limit), so with
# more than 8 clusters the shapes repeat. The first 3 are the same as in 2D.
MARKERS_3D = ["circle", "square", "diamond", "cross", "x",
              "circle-open", "square-open", "diamond-open"]

# Marker size in 3D plots (the 2D plots use 20): 3D markers look bigger
MARKER_SIZE_3D = 10

# The UMAP and final plots are 16:9 rectangles. Their legends, axis titles
# and (final plot) settings text have fixed sizes in pixels, so the drawing
# area inside has a width / height ratio that depends on the plot's size
# (measured Dec 2026, width / height of the drawing area):
#   UMAP plot:  1.82 (1920 px window), 1.84 (1400 px), 1.91 (1000 px),
#               1.82 (saved image, drawn at 1600 x 900)
#   final plot: 1.99 (1920 px window), 2.17 (1400 px), 2.68 (1000 px),
#               2.01 (saved image)
# The first view on screen uses these ratios for usual desktop windows, so
# one unit is about equally long on both axes (within about 4 % from 1400
# to 1920 px). Saved images get exactly equal scales: the image buttons
# measure the drawing area at the image size and set the axes from the
# data extent stored in layout.meta (src/export.py).
UMAP_DRAWING_RATIO = 1.84
FINAL_DRAWING_RATIO = 2.08

# SpImp plot: titles of the two panels and their font size (pixels)
SPIMP_PANEL_TITLES = ("Before SpImp", "After SpImp")
SPIMP_PANEL_TITLE_SIZE = 16

# Legend font size by number of entries: (up to this many entries, size).
# Long legends get a smaller font so they still fit next to the plot, also
# in saved images; longer ones get LEGEND_FONT_MIN (note 12).
LEGEND_FONT_STEPS = [(12, 24), (20, 18), (30, 14), (40, 12)]
LEGEND_FONT_MIN = 10


def sorted_unique(values):
    """
    Return each distinct value once, in a fixed order.

    Numbers come first (ascending), then text (alphabetical). A fixed order
    gives each group the same colour on every run. Before, the order came
    from Python's set(), which can change after every app restart, so
    colours and legend order could change too.

    Args:
        values (iterable): E.g. the group of each sample.

    Returns:
        list: The distinct values.
    """
    def sort_key(value):
        """Numbers sort before text; numbers by value, text alphabetically."""
        is_number = isinstance(value, (int, float, np.number)) and not isinstance(value, bool)
        return (0, value, "") if is_number else (1, 0, str(value))

    return sorted(set(values), key=sort_key)


def sorted_clusters(categories):
    """
    Return the HDBSCAN cluster labels in legend order: 0, 1, 2, ..., then noise (-1).

    Args:
        categories (iterable): The cluster label of each sample.

    Returns:
        list: The distinct cluster labels.
    """
    return sorted(set(categories), key=lambda category: (category == -1, category))


def cluster_name(category):
    """
    Name of an HDBSCAN cluster in the legend.

    Uses the same number as the "category" column of the results table, so
    plot and table always match.

    Args:
        category (int): HDBSCAN cluster label; -1 means noise.

    Returns:
        str: E.g. "class 0" or "noise".
    """
    return "noise" if category == -1 else f"class {category}"


def group_colours(unique_groups, custom_colours=None):
    """
    Choose a colour for each group; no two groups share a colour.

    Up to 34 groups get the colours of GROUP_PALETTE in the order of
    unique_groups (up to 10 groups: the same colours as before). With more
    groups, the colours are spread evenly along the "turbo" colour scale.
    Colours typed in by the user replace them.

    Args:
        unique_groups (list): The groups, in a fixed order (see sorted_unique).
        custom_colours (dict): Optional {group: colour} chosen by the user.

    Returns:
        dict: {group: colour as "#rrggbb"}.
    """
    custom_colours = custom_colours or {}
    n_groups = len(unique_groups)
    if n_groups <= len(GROUP_PALETTE):
        palette = GROUP_PALETTE[:n_groups]
    else:
        palette = [to_hex(plt.cm.turbo(i / (n_groups - 1))) for i in range(n_groups)]
    return {group: to_hex(custom_colours.get(group) or palette[i])
            for i, group in enumerate(unique_groups)}


def cluster_markers(clusters, three_d=False):
    """
    Choose a marker shape for each HDBSCAN cluster.

    Up to 40 clusters each get their own shape (see PLOTLY_MARKERS), in 3D
    up to 8 (see MARKERS_3D); with more clusters, the shapes are used again
    from the start.

    Args:
        clusters (list): The cluster labels, in a fixed order (see sorted_clusters).
        three_d (bool): True for a 3D plot.

    Returns:
        dict: {cluster label: Plotly marker symbol}.
    """
    shapes = MARKERS_3D if three_d else PLOTLY_MARKERS
    return {category: shapes[i % len(shapes)] for i, category in enumerate(clusters)}


def legend_font_size(n_entries):
    """
    Font size for a legend with n_entries entries (note 12).

    Up to 12 entries keep the large font (24 px). Longer legends get a
    smaller font, so they still fit next to the plot, also in saved images
    (drawn at 1600 x 900: 45 entries fit). In the app, a legend that is
    still too long can be scrolled.

    Args:
        n_entries (int): Number of entries in the legend.

    Returns:
        int: Font size in pixels.
    """
    for most_entries, size in LEGEND_FONT_STEPS:
        if n_entries <= most_entries:
            return size
    return LEGEND_FONT_MIN


def parameter_lines(title, settings):
    """
    Text lines for a block of settings below a plot.

    Args:
        title (str): Shown in bold on the first line.
        settings (dict): {name: value}; one "name = value" line each.

    Returns:
        list[str]: The lines.
    """
    return [f"<b>{title}</b>"] + [f"{name} = {value}" for name, value in settings.items()]


def axis_ranges(x, y, ratio):
    """
    Axis ranges around the points, with 5 % margin, for a drawing area
    `ratio` times as wide as it is tall.

    The x range is `ratio` times as long as the y range, so in the first
    view one unit is equally long on both axes and distances look right
    (zoom stays free afterwards).

    Args:
        x, y (array-like): Point coordinates.
        ratio (float): Width / height of the drawing area, e.g.
            UMAP_DRAWING_RATIO.

    Returns:
        tuple: (x_range, y_range), each [min, max].
    """
    x_min, x_max, y_min, y_max = data_extent(x, y)
    x_mid, y_mid = (x_min + x_max) / 2, (y_min + y_max) / 2
    half_y = max((y_max - y_min) / 2, (x_max - x_min) / 2 / ratio) * 1.05
    half_x = half_y * ratio
    return [x_mid - half_x, x_mid + half_x], [y_mid - half_y, y_mid + half_y]


def data_extent(x, y):
    """
    Smallest and largest coordinate on each axis.

    Stored in a 2D figure's layout.meta["extent"], so the image buttons can
    set exactly equal scales for the size of a saved image (the same
    formula as axis_ranges, written in JavaScript in src/export.py).

    Args:
        x, y (array-like): Point coordinates.

    Returns:
        list: [x_min, x_max, y_min, y_max] as plain numbers.
    """
    return [float(min(x)), float(max(x)), float(min(y)), float(max(y))]


def is_3d(fig):
    """True if the figure is a 3D plot (see dim_red_visual, clustering_visual)."""
    return any(trace.type == "scatter3d" for trace in fig.data)


def equal_ranges(*coordinates):
    """
    Axis ranges of equal length around the points, with 5 % margin.

    The axis with the largest spread sets the length, so in the first view
    a distance looks the same along every axis (like axis_ranges, for any
    number of axes).

    Args:
        *coordinates (array-like): The point coordinates on each axis.

    Returns:
        list: One [min, max] range per axis.
    """
    middles = [(min(values) + max(values)) / 2 for values in coordinates]
    half = max((max(values) - min(values)) / 2 for values in coordinates) * 1.05
    return [[middle - half, middle + half] for middle in middles]


def scene_layout(x, y, z, titles):
    """
    Layout of a 3D plot ("scene"): three equally long axes with titles.

    Like the 2D plots, the axes show no numbers (UMAP coordinates have no
    unit). Light grey grid lines help to see the depth.

    Args:
        x, y, z (array-like): The point coordinates.
        titles (tuple): Titles of the x, y and z axes, e.g. "UMAP 1".

    Returns:
        dict: Plotly "scene" settings.
    """
    scene = dict(aspectmode="cube")
    for name, axis_range, title in zip(("xaxis", "yaxis", "zaxis"),
                                       equal_ranges(x, y, z), titles):
        scene[name] = dict(range=axis_range, showticklabels=False, zeroline=False,
                           showbackground=False, showspikes=False,
                           gridcolor="lightgrey", color="black",
                           title=dict(text=title, font=dict(size=18, color="black")))
    return scene


def legend_marker_size(n_entries):
    """
    Size of the legend symbols: 20 px, but never larger than the legend
    font, so long legends with a small font stay balanced (note 12).
    """
    return min(20, legend_font_size(n_entries))


def add_legend_entry(fig, name, symbol, color, legend="legend", size=20, three_d=False):
    """
    Add an entry to a legend of the figure, without drawing a data point.

    Plotly's legends space their entries by a fixed number of pixels, so
    entries never overlap, whatever the shape of the data.

    Args:
        fig (go.Figure): The figure to add the entry to.
        name (str): Text shown in the legend.
        symbol (str): Plotly marker symbol, e.g. "circle".
        color (str): Marker colour.
        legend (str): Which legend: "legend" (the first) or "legend2".
        size (int): Size of the symbol in pixels.
        three_d (bool): True for a 3D plot. The entry is then a 3D trace
            too; a 2D one would add empty 2D axes on top of the 3D plot.
    """
    entry = dict(
        mode='markers',
        marker=dict(color=color, symbol=symbol, size=size),
        name=name,
        legend=legend,
        showlegend=True,
        hoverinfo='skip',
    )
    # [None]: no point in the plot itself
    if three_d:
        fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], **entry))
    else:
        fig.add_trace(go.Scatter(x=[None], y=[None], **entry))


def add_group_legend(fig, unique_groups, colours, legend="legend", three_d=False):
    """
    List the known sample groups with their colours in a legend.

    Args:
        fig (go.Figure): The figure to add the entries to.
        unique_groups (list): The group names, in legend order.
        colours (dict): The colour of each group (see group_colours).
        legend (str): Which legend: "legend" (the first) or "legend2".
        three_d (bool): True for a 3D plot.
    """
    size = legend_marker_size(len(unique_groups))
    for group in unique_groups:
        add_legend_entry(fig, str(group), 'circle', colours[group], legend, size, three_d)


def gradient_colour_axis(colour_values, colour_title, font_colour=None):
    """
    Layout settings for colouring points along a colour scale.

    Args:
        colour_values (list): The number of each sample.
        colour_title (str): Title of the colour bar (the label's name).
        font_colour (str): Colour of the colour bar text; None = theme default.

    Returns:
        dict: Plotly "coloraxis" settings, with a colour bar right of the plot.
    """
    values = np.asarray(colour_values, dtype=float)
    font = dict(size=16, color=font_colour) if font_colour else dict(size=16)
    return dict(
        colorscale=GRADIENT_SCALE,
        cmin=np.nanmin(values), cmax=np.nanmax(values),
        colorbar=dict(title=dict(text=str(colour_title), font=font),
                      tickfont=font, x=1.02, xanchor='left'),
    )


def dim_red_visual(x, y, groups, custom_colours=None, colour_values=None,
                   colour_title="", x_title="UMAP 1", y_title="UMAP 2",
                   z=None, z_title="UMAP 3"):
    """
    Plot the UMAP result, each sample coloured by its group.

    Args:
        x, y (array-like): The two UMAP coordinates shown, for each sample.
        groups (list): The group (known label) of each sample.
        custom_colours (dict): Optional {group: colour} chosen by the user.
        colour_values (list): Optional number of each sample. If given, the
            points are coloured along a colour scale with a colour bar
            ("Colour as gradient") instead of one colour per group.
        colour_title (str): Title of the colour bar.
        x_title, y_title (str): Axis titles, e.g. "UMAP 1" (To-Do 3.3).
        z (array-like): Optional third UMAP coordinate; if given, the plot
            is 3D (note 3).
        z_title (str): Title of the third axis.

    Returns:
        go.Figure: The plot.
    """
    three_d = z is not None
    gradient = colour_values is not None
    unique_groups = sorted_unique(groups)
    colours = group_colours(unique_groups, custom_colours)

    fig = go.Figure()

    if gradient:
        marker_colour = dict(color=list(colour_values), coloraxis="coloraxis")
    else:
        marker_colour = dict(color=[colours[group] for group in groups])
    points = dict(
        mode='markers',
        marker=dict(
            **marker_colour,
            symbol='circle',
            size=MARKER_SIZE_3D if three_d else 20,
            opacity=0.6,
        ),
        showlegend=False,  # the legend lists the groups instead
    )
    if three_d:
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, **points))
    else:
        fig.add_trace(go.Scatter(x=x, y=y, **points))

    # No fixed size: the app shows the plot as a 16:9 rectangle as wide as
    # the page. White background and black text, like the final plot, so a
    # saved image looks the same in the light and the dark theme of the app.
    # Top margin 40 px: the plot has no title (Plotly reserves 100 px)
    fig.update_layout(autosize=True, margin=dict(t=40),
                      paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(color="black"))
    # Legend of the known groups, right of the plot (placed in pixels, so
    # entries never overlap).
    fig.update_layout(showlegend=True,
                      legend=dict(x=1.02, y=1, xanchor='left', yanchor='top',
                                  font=dict(size=legend_font_size(len(unique_groups)))))
    if three_d:
        fig.update_layout(scene=scene_layout(x, y, z, (x_title, y_title, z_title)))
    else:
        # Free zoom (To-Do 3.4): the axes are not locked to each other. The
        # first view has the same scale on both axes.
        x_range, y_range = axis_ranges(x, y, UMAP_DRAWING_RATIO)
        fig.update_layout(meta={"extent": data_extent(x, y)})
        fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False,
                         range=x_range, title_text=x_title)
        fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False,
                         range=y_range, title_text=y_title)

    if gradient:
        fig.update_layout(coloraxis=gradient_colour_axis(colour_values, colour_title, "black"))
    else:
        add_group_legend(fig, unique_groups, colours, three_d=three_d)
    return fig


def add_cluster_points_3d(fig, x, y, z, categories, hover_texts, point_colours,
                          markers, gradient=False):
    """
    Draw the samples of a 3D final plot: one trace per HDBSCAN cluster.

    The 2D plot draws one trace per sample; in 3D each trace is a separate
    WebGL object, so one per cluster keeps turning the plot smooth, also
    with thousands of samples.

    Args:
        fig (go.Figure): The figure to draw in.
        x, y, z (array-like): The UMAP coordinates of each sample.
        categories (array-like): The HDBSCAN cluster of each sample (-1 = noise).
        hover_texts (list): Text shown when the mouse is over each sample.
        point_colours (list): The colour of each sample: a colour, or its
            number on the colour scale ("Colour as gradient").
        markers (dict): {cluster label: marker symbol}, see cluster_markers.
        gradient (bool): True if point_colours are numbers on the colour scale.
    """
    x, y, z, categories = (np.asarray(values) for values in (x, y, z, categories))
    for category in markers:
        members = np.flatnonzero(categories == category)
        colour = dict(color=[point_colours[i] for i in members])
        if gradient:
            colour["coloraxis"] = "coloraxis"
        fig.add_trace(go.Scatter3d(
            x=x[members], y=y[members], z=z[members],
            mode='markers',
            marker=dict(
                **colour,
                symbol=markers[category],
                size=MARKER_SIZE_3D,
                opacity=0.6,
                # Noise gets a black border, as in 2D
                line=dict(color='black', width=2) if category == -1 else {},
            ),
            name=cluster_name(category),
            hovertext=[hover_texts[i] for i in members],
            hoverinfo='text',
            showlegend=False,  # the legends list classes and groups instead
        ))


def clustering_visual(x, y, groups, categories, hover_texts,
                      custom_colours=None, umap_info=None, hdbscan_info=None,
                      colour_values=None, colour_title="",
                      x_title="UMAP 1", y_title="UMAP 2",
                      z=None, z_title="UMAP 3"):
    """
    Plot the final result: UMAP coordinates, colour = group, shape = HDBSCAN cluster.

    Args:
        x, y (array-like): The two UMAP coordinates shown, for each sample.
        groups (list): The group (known label) of each sample.
        categories (array-like): The HDBSCAN cluster of each sample (-1 = noise).
        hover_texts (list): Text shown when the mouse is over each sample.
        custom_colours (dict): Optional {group: colour} chosen by the user.
        umap_info (dict): UMAP settings printed below the plot, {name: value}.
        hdbscan_info (dict): HDBSCAN settings printed below the plot, {name: value}.
        colour_values (list): Optional number of each sample. If given, the
            points are coloured along a colour scale with a colour bar
            ("Colour as gradient") instead of one colour per group.
        colour_title (str): Title of the colour bar.
        x_title, y_title (str): Axis titles, e.g. "UMAP 1" (To-Do 3.3).
        z (array-like): Optional third UMAP coordinate; if given, the plot
            is 3D (note 3), with at most 8 different marker shapes.
        z_title (str): Title of the third axis.

    Returns:
        go.Figure: The plot.
    """
    three_d = z is not None
    gradient = colour_values is not None
    unique_groups = sorted_unique(groups)
    colours = group_colours(unique_groups, custom_colours)
    clusters = sorted_clusters(categories)
    markers = cluster_markers(clusters, three_d)

    fig = go.Figure()
    if three_d:
        point_colours = list(colour_values) if gradient else [colours[group] for group in groups]
        add_cluster_points_3d(fig, x, y, z, categories, hover_texts, point_colours,
                              markers, gradient)
    else:
        if gradient:
            point_colours = [dict(color=[value], coloraxis="coloraxis") for value in colour_values]
        else:
            point_colours = [dict(color=colours[group]) for group in groups]
        noise_border = dict(color='Black', width=2)
        for x_i, y_i, text, point_colour, category in zip(x, y, hover_texts,
                                                          point_colours, categories):
            fig.add_trace(go.Scatter(
                x=[x_i],
                y=[y_i],
                mode='markers',
                marker=dict(
                    **point_colour,
                    symbol=markers[category],
                    size=20,
                    opacity=0.6,
                    line=noise_border if category == -1 else {},
                ),
                name=text,
                hovertext=text,
                hoverinfo='text',
                showlegend=False,  # the legends list classes and groups instead
            ))

    if three_d:
        fig.update_layout(scene=scene_layout(x, y, z, (x_title, y_title, z_title)))
    else:
        fig.update_layout(
            xaxis_title=dict(text=x_title, font=dict(size=18, color="black")),
            yaxis_title=dict(text=y_title, font=dict(size=18, color="black")))
        # Free zoom (To-Do 3.4): the axes are not locked to each other. The
        # first view has the same scale on both axes.
        x_range, y_range = axis_ranges(x, y, FINAL_DRAWING_RATIO)
        fig.update_layout(meta={"extent": data_extent(x, y)})
        fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, range=x_range)
        fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, range=y_range)

    # Legends and parameter text are placed in pixels around the plot area,
    # not in data coordinates, so they never overlap, whatever the shape of
    # the data.
    fig.update_layout(
        showlegend=True,
        # Left legend: HDBSCAN classes (marker shape); far enough left that a
        # long legend does not cover the y axis title
        legend=dict(x=-0.06, y=1, xanchor='right', yanchor='top',
                    font=dict(size=legend_font_size(len(clusters)), color="black")),
        # Right legend: known groups (marker colour)
        legend2=dict(x=1.02, y=1, xanchor='left', yanchor='top',
                     font=dict(size=legend_font_size(len(unique_groups)), color="black")),
        # Bottom: room for the axis title and parameter text below the plot;
        # top: 40 px, as the plot has no title (Plotly reserves 100 px)
        margin=dict(b=200, t=40),
        # No fixed size: the app shows the plot as a 16:9 rectangle as wide
        # as the page. Images are saved at a fixed 16:9 size (src/export.py).
        autosize=True,
        plot_bgcolor="white",  # Background color of the plot area
        paper_bgcolor="white",  # Background color of the paper
    )

    for category in clusters:
        add_legend_entry(fig, cluster_name(category), markers[category], "grey",
                         legend="legend", size=legend_marker_size(len(clusters)),
                         three_d=three_d)

    if gradient:
        fig.update_layout(coloraxis=gradient_colour_axis(colour_values, colour_title, "black"))
    else:
        add_group_legend(fig, unique_groups, colours, legend="legend2", three_d=three_d)

    # One text block per algorithm, below the plot: UMAP on the left half,
    # HDBSCAN on the right half. "<br>" starts a new line.
    # (The app always runs UMAP first, then HDBSCAN.)
    blocks = [(parameter_lines("UMAP parameters, step 1", umap_info or {}), 0),
              (parameter_lines("HDBSCAN parameters, step 2", hdbscan_info or {}), 0.5)]
    for lines, x_position in blocks:
        fig.add_annotation(
            xref='paper', yref='paper',  # fractions of the plot area, not data values
            x=x_position, y=0,
            xanchor='left', yanchor='top',
            yshift=-45,  # pixels below the plot area, under the x axis title
            text='<br>'.join(lines),
            showarrow=False,
            font=dict(size=16, color="black"),
            align='left',
            )

    return fig


def spimp_plot(df, df_norm, number):
    """
    Show one sample's spectrum before and after SpImp, side by side.

    Args:
        df (pd.DataFrame): Data before SpImp, one row per sample. In the
            app: after row normalisation and threshold, not the raw values.
        df_norm (pd.DataFrame): Data after SpImp, same shape.
        number (int): Row index of the sample to show (0 = first).

    Returns:
        go.Figure: The two-panel plot.
    """

    x = list(df.columns)
    y_before = df.iloc[number, :].tolist()
    y_after = df_norm.iloc[number, :].tolist()

    # Short panel titles; the table and the README say that "before" means
    # after row normalisation and threshold, not the raw data (note 4)
    fig = make_subplots(rows=1, cols=2, subplot_titles=SPIMP_PANEL_TITLES)
    for title in fig.layout.annotations:
        title.font.size = SPIMP_PANEL_TITLE_SIZE

    fig.add_trace(
        go.Scatter(x=x, y=y_before, mode='lines', name='Before SpImp'),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=x, y=y_after, mode='lines', line=dict(color='red'), name='After SpImp'),
        row=1, col=2
    )

    fig.update_xaxes(title_text=' ', row=1, col=1)
    fig.update_yaxes(title_text=' ', row=1, col=1)

    fig.update_xaxes(title_text=' ', row=1, col=2)
    fig.update_yaxes(title_text=' ', row=1, col=2)

    # A wide rectangle: two panels side by side. (In the app the plot is as
    # wide as the page; the width of 800 px applies when used elsewhere.)
    fig.update_layout(
        height=400, width=800,
        # Bold and a little bigger than the panel titles
        title=dict(text="<b>SpImp Data Processing</b>",
                   font=dict(size=SPIMP_PANEL_TITLE_SIZE + 4)),
        showlegend=False,
        margin=dict(t=50, b=30, l=30, r=30),
        # White background and black text, so a saved image looks the same
        # in the light and the dark theme of the app
        paper_bgcolor="white", plot_bgcolor="white", font=dict(color="black"),
    )
    return fig
