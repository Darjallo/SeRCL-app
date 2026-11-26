"""Tests for the figures (src.visual)."""

import numpy as np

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
