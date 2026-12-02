"""Tests for the figures (src.visual)."""

import numpy as np
import pytest

import src.visual as v

GROUPS = ["B", "A", "C", "A", "B", "C"]
CATEGORIES = np.array([1, 0, -1, 0, 1, 2])


def legend_names(fig, legend):
    """Names listed in one legend of a figure, in order."""
    return [trace.name for trace in fig.data
            if trace.showlegend and (trace.legend or "legend") == legend]


def final_plot(groups=GROUPS, categories=CATEGORIES, custom_colours=None):
    """Draw the final plot for a small made-up result."""
    return v.clustering_visual(
        x=np.arange(len(groups)), y=np.arange(len(groups)),
        groups=groups, categories=categories,
        hover_texts=[f"S{i}" for i in range(len(groups))],
        custom_colours=custom_colours,
        umap_info={"Num of neighbours": 5, "Seed": 42},
        hdbscan_info={"Min cluster size": 2},
    )


def test_group_colours_do_not_depend_on_input_order():
    """The same groups always get the same colours, whatever order the samples are in."""
    first = v.group_colours(v.sorted_unique(["B", "A", "C"]))
    second = v.group_colours(v.sorted_unique(["C", "C", "A", "B"]))

    assert first == second
    assert list(first) == ["A", "B", "C"]


def test_numbers_sort_as_numbers():
    """Numeric groups are ordered 2, 10 (not "10", "2" as text would be)."""
    assert v.sorted_unique([10, 2, 2]) == [2, 10]


def test_up_to_ten_groups_keep_the_original_colours():
    """With 10 or fewer groups, the colours are matplotlib's tab10, as before."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    colours = v.group_colours(list("ABCDEFGHIJ"))

    assert list(colours.values()) == [to_hex(plt.cm.tab10(i)) for i in range(10)]


def test_many_groups_never_share_a_colour():
    """34 groups (palette) and 60 groups (colour scale) all get different colours."""
    for n_groups in (11, 34, 35, 60):
        colours = v.group_colours([f"g{i}" for i in range(n_groups)])
        assert len(set(colours.values())) == n_groups, n_groups


def test_custom_colour_replaces_default():
    """A colour typed in by the user is used for that group only."""
    colours = v.group_colours(["A", "B"], custom_colours={"B": "red"})

    assert colours["B"] == "#ff0000"
    assert colours["A"] != "#ff0000"


def test_final_plot_legends_are_ordered_and_match_the_table():
    """
    Legends are in a fixed order, and cluster names use the same numbers
    as the "category" column of the results table (-1 = noise).
    """
    fig = final_plot()

    assert legend_names(fig, "legend") == ["class 0", "class 1", "class 2", "noise"]
    assert legend_names(fig, "legend2") == ["A", "B", "C"]


def test_final_plot_shows_the_settings_below_the_plot():
    """The UMAP and HDBSCAN settings, including the seed, are printed on the plot."""
    texts = " ".join(annotation.text for annotation in final_plot().layout.annotations)

    assert "Seed = 42" in texts
    assert "Min cluster size = 2" in texts


def test_gradient_replaces_group_colours_with_a_colour_bar():
    """
    "Colour as gradient": points are coloured by their number along one
    colour scale with a colour bar; there is no group legend.
    """
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    for fig in (final_plot_with_gradient(years),
                v.dim_red_visual(np.arange(6), np.arange(6), years,
                                 colour_values=years, colour_title="Year")):
        assert fig.layout.coloraxis.colorbar.title.text == "Year"
        assert (fig.layout.coloraxis.cmin, fig.layout.coloraxis.cmax) == (2019, 2024)
        group_legend = "legend2" if len(fig.layout.annotations) else "legend"
        assert legend_names(fig, group_legend) == []


def final_plot_with_gradient(values):
    """The final plot with 'Colour as gradient' on."""
    return v.clustering_visual(
        x=np.arange(len(values)), y=np.arange(len(values)),
        groups=values, categories=np.zeros(len(values), dtype=int),
        hover_texts=[str(value) for value in values],
        colour_values=values, colour_title="Year")


def test_axis_titles_name_the_dimensions_shown():
    """The axes say which UMAP dimensions are plotted (To-Do 3.3)."""
    fig = v.clustering_visual(
        x=np.arange(6), y=np.arange(6), groups=GROUPS, categories=CATEGORIES,
        hover_texts=[f"S{i}" for i in range(6)], x_title="UMAP 3", y_title="UMAP 1")

    assert fig.layout.xaxis.title.text == "UMAP 3"
    assert fig.layout.yaxis.title.text == "UMAP 1"


def test_umap_plot_lists_groups_in_fixed_order():
    """The UMAP plot's legend lists the groups in the same fixed order."""
    fig = v.dim_red_visual(np.arange(6), np.arange(6), GROUPS)

    assert legend_names(fig, "legend") == ["A", "B", "C"]


def test_umap_and_spimp_plots_have_a_white_background():
    """
    White background and black text, like the final plot, so images saved
    with the camera icon look the same in the app's light and dark theme.
    """
    import pandas as pd

    data = pd.DataFrame([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], columns=["a", "b", "c"])
    for fig in (v.dim_red_visual(np.arange(6), np.arange(6), GROUPS),
                v.spimp_plot(data, data / 2, 0)):
        assert (fig.layout.paper_bgcolor, fig.layout.plot_bgcolor) == ("white", "white")
        assert fig.layout.font.color == "black"


def test_spimp_plot_titles():
    """
    The panels say only "Before SpImp" and "After SpImp"; the plot title is
    bold and a little bigger than the panel titles.
    """
    import pandas as pd

    data = pd.DataFrame([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], columns=["a", "b", "c"])
    fig = v.spimp_plot(data, data / 2, 0)
    panels = fig.layout.annotations

    assert [panel.text for panel in panels] == ["Before SpImp", "After SpImp"]
    assert fig.layout.title.text == "<b>SpImp Data Processing</b>"
    assert all(fig.layout.title.font.size > panel.font.size for panel in panels)


def test_axis_ranges_give_equal_scales_for_the_drawing_area():
    """
    The x range is `ratio` times the y range, so one unit is equally long on
    both axes in a drawing area `ratio` times as wide as tall; all points
    fit with 5 % margin, and ratio 1 gives the old square ranges.
    """
    x, y = [0.0, 4.0], [0.0, 1.0]
    for ratio in (1.0, 2.0, 2.4):
        (x0, x1), (y0, y1) = v.axis_ranges(x, y, ratio)
        assert np.isclose((x1 - x0) / (y1 - y0), ratio)
        assert x0 < 0 and x1 > 4 and y0 < 0 and y1 > 1
    assert np.allclose(v.axis_ranges(x, y, 1.0), [[-0.1, 4.1], [-1.6, 2.6]])


def test_2d_plots_use_the_drawing_ratio_and_store_the_data_extent():
    """
    The first view of the 16:9 plots uses their drawing-area ratio, and the
    data extent is stored for the image buttons (exactly equal scales in
    saved images). 3D plots have no extent.
    """
    x, y = np.array([0.0, 4.0, 1.0, 2.0, 3.0, 2.0]), np.array([0.0, 1.0, 0.5, 0.2, 0.8, 0.4])
    for fig, ratio in ((v.dim_red_visual(x, y, GROUPS), v.UMAP_DRAWING_RATIO),
                       (v.clustering_visual(x=x, y=y, groups=GROUPS, categories=CATEGORIES,
                                            hover_texts=[f"S{i}" for i in range(6)]),
                        v.FINAL_DRAWING_RATIO)):
        x_range, y_range = fig.layout.xaxis.range, fig.layout.yaxis.range
        assert np.isclose((x_range[1] - x_range[0]) / (y_range[1] - y_range[0]), ratio)
        assert fig.layout.meta["extent"] == [0.0, 4.0, 0.0, 1.0]
    assert not final_plot_3d().layout.meta


def test_up_to_40_clusters_never_share_a_shape():
    """40 clusters get 40 different marker shapes (note 12); the 41st starts again."""
    markers = v.cluster_markers(list(range(41)))

    assert len(set(markers[c] for c in range(40))) == 40
    assert markers[40] == markers[0]


def test_first_marker_shapes_are_unchanged():
    """The first 9 clusters keep the shapes they had before."""
    assert v.PLOTLY_MARKERS[:9] == ["circle", "square", "diamond", "triangle-up",
                                    "triangle-down", "triangle-left", "triangle-right",
                                    "pentagon", "hexagon"]


@pytest.mark.parametrize("n_entries, size", [
    (1, 24), (12, 24), (13, 18), (20, 18), (21, 14), (30, 14), (31, 12), (40, 12),
    (41, 10), (200, 10)])
def test_legend_font_size(n_entries, size):
    """Long legends get a smaller font (note 12)."""
    assert v.legend_font_size(n_entries) == size


def test_long_legends_get_a_smaller_font():
    """30 groups: font 14 in the group legend; 3 clusters keep font 24."""
    groups = [f"g{i}" for i in range(30)]
    fig = v.clustering_visual(
        x=np.arange(30), y=np.arange(30), groups=groups,
        categories=np.arange(30) % 3, hover_texts=groups)

    assert fig.layout.legend2.font.size == 14
    assert fig.layout.legend.font.size == 24
    umap_fig = v.dim_red_visual(np.arange(45), np.arange(45), list(range(45)))
    assert umap_fig.layout.legend.font.size == 10


def test_legend_symbols_shrink_with_the_font():
    """Legend symbols: 20 px, but not larger than a smaller legend font."""
    assert [v.legend_marker_size(n) for n in (3, 15, 25, 35, 45)] == [20, 18, 14, 12, 10]


# 3D plots (note 3) ---------------------------------------------------------

Z = np.array([0.0, 1.0, 4.0, 9.0, 16.0, 25.0])


def final_plot_3d(groups=GROUPS, **settings):
    """Draw the final plot in 3D for the small made-up result."""
    return v.clustering_visual(
        x=np.arange(6), y=np.arange(6), z=Z, z_title="UMAP 4",
        groups=groups, categories=CATEGORIES,
        hover_texts=[f"S{i}" for i in range(6)], **settings)


def sample_points(fig):
    """The traces of a 3D final plot that hold samples (not legend entries)."""
    return [trace for trace in fig.data if trace.x[0] is not None]


def test_3d_plots_have_only_3d_traces_and_three_equal_named_axes():
    """
    A 3D plot holds only 3D traces (a 2D legend entry would put empty 2D
    axes over it). The three axes are named and equally long.
    """
    umap_fig = v.dim_red_visual(np.arange(6), np.arange(6), GROUPS, z=Z, z_title="UMAP 4")
    for fig in (umap_fig, final_plot_3d()):
        assert {trace.type for trace in fig.data} == {"scatter3d"}
        assert v.is_3d(fig)
        axes = (fig.layout.scene.xaxis, fig.layout.scene.yaxis, fig.layout.scene.zaxis)
        assert [axis.title.text for axis in axes] == ["UMAP 1", "UMAP 2", "UMAP 4"]
        assert len({round(axis.range[1] - axis.range[0], 9) for axis in axes}) == 1
        assert fig.layout.scene.aspectmode == "cube"
    assert not v.is_3d(final_plot())


def test_3d_final_plot_has_one_trace_per_cluster_with_every_sample():
    """
    One trace per cluster keeps turning the plot smooth. Together they hold
    every sample once, at its own coordinates and with its hover text; noise
    has a black border; the legends are the same as in 2D.
    """
    fig = final_plot_3d()
    points = sample_points(fig)

    assert [trace.name for trace in points] == ["class 0", "class 1", "class 2", "noise"]
    for trace in points:
        for x, z, text in zip(trace.x, trace.z, trace.hovertext):
            assert text == f"S{x}" and z == Z[x]
    all_texts = sorted(text for trace in points for text in trace.hovertext)
    assert all_texts == [f"S{i}" for i in range(6)]
    assert (points[-1].marker.line.color, points[-1].marker.line.width) == ("black", 2)
    assert legend_names(fig, "legend") == ["class 0", "class 1", "class 2", "noise"]
    assert legend_names(fig, "legend2") == ["A", "B", "C"]


def test_3d_final_plot_colours_belong_to_their_samples():
    """Group colours and gradient values stay with the right sample in 3D."""
    colours = v.group_colours(v.sorted_unique(GROUPS))
    for trace in sample_points(final_plot_3d()):
        assert list(trace.marker.color) == [colours[GROUPS[int(t[1:])]] for t in trace.hovertext]

    years = [2019, 2020, 2021, 2022, 2023, 2024]
    fig = final_plot_3d(groups=years, colour_values=years, colour_title="Year")
    for trace in sample_points(fig):
        assert list(trace.marker.color) == [years[int(t[1:])] for t in trace.hovertext]
        assert trace.marker.coloraxis == "coloraxis"
    assert legend_names(fig, "legend2") == []


def test_3d_plots_repeat_the_8_shapes():
    """
    3D plots can draw only 8 marker shapes (MARKERS_3D), so the 9th cluster
    gets the first shape again. The first 3 shapes are the same as in 2D.
    """
    markers = v.cluster_markers(list(range(9)), three_d=True)

    assert len({markers[c] for c in range(8)}) == 8
    assert markers[8] == markers[0]
    assert v.MARKERS_3D[:3] == v.PLOTLY_MARKERS[:3]


def test_3d_shapes_are_ones_plotly_can_draw():
    """Plotly accepts every shape in MARKERS_3D for 3D plots, but not the 2D-only ones."""
    import plotly.graph_objects as go

    for symbol in v.MARKERS_3D:
        go.Scatter3d(marker=dict(symbol=symbol))   # raises ValueError if not allowed
    with pytest.raises(ValueError):
        go.Scatter3d(marker=dict(symbol="triangle-up"))
