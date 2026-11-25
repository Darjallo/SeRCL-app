# -*- coding: utf-8 -*-
"""
Created on Mon Mar 31 19:41:14 2025

@author: Daria Savvateeva
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt 
from matplotlib.markers import MarkerStyle
from matplotlib.colors import to_hex
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def get_groups(label):
    if "main_label" in st.session_state:
        d=st.session_state['df_raw']
        c=st.session_state["main_label"]
        
        if isinstance(c, list):
            c = c[0]     

        if label == '': 
            s = d[c]
        else:
            s = d[label]

        groups = s.to_list()

        
    else:
        groups = []
        
    unique_groups = list(set(groups))  # Get unique group labels
    
    # GROUP is a known labes of the sample
    # len(groups) = length of all data
    return groups, unique_groups

def vis_params(label):
    """
    define all necessary params for figures
    """
    
    groups, unique_groups = get_groups(label)
        
    if "class_categories" in st.session_state:  
        categories = st.session_state["class_categories"]
        #categories = categories.to_list()
        #categories = ['noise' if cat == -1 else cat for cat in categories]
        #unique_categories = np.unique(categories)
        unique_categories = list(set(categories))
        #unique_categories = unique_categories.tolist()
        # Replace -1 with 'noise'
        #unique_categories = ['noise' if cat == -1 else cat for cat in unique_categories]
        #st.write(unique_categories)
    else:
        categories = []
        unique_categories = []
 
    # GROUP is a known labes of the sample
    # CATEGORY is a class defined by a classification algorithm
    
    group_colors = {group: plt.cm.tab10(i) for i, group 
                    in enumerate(unique_groups)}  # Assign colors
    
    custom_colors = st.session_state["custom_group_colors"]
    
    # CUSTOM COLOURS
    # Update only if key exists in both dictionaries
    for group in group_colors:
        if group in custom_colors and custom_colors[group] != "":
            group_colors[group] = custom_colors[group]
    
    # Map each group label to its color
    colors = [group_colors[group] for group in groups]
    plotly_colors = [to_hex(group_colors[group]) for group in groups]
    
    # Get all valid marker symbols (excluding some non-usable ones)
    plt_markers = [m for m in MarkerStyle.markers.keys()
                   if isinstance(m, str) and len(m) == 1 and
                   m not in {' ', '', '.', ','}]
    
    plotly_markers = [
        "circle", 
        "square", 
        "diamond",
        # "cross", 
        # "x", 
        "triangle-up", 
        "triangle-down", 
        "triangle-left",
        "triangle-right",
        "pentagon", 
        "hexagon", 
        "hexagon2", 
        # "star",
        # "hexagram",
        # "star-triangle-up", 
        # "star-square", 
        # "star-diamond", 
        # "hourglass", 
        # "bowtie", 
    ]
    
    
    # Assign a unique marker to each group
    category_markers = {
        category: plotly_markers[i % len(plotly_markers)]
        for i, category in enumerate(unique_categories)
    }
    markers = [category_markers[cat] for cat in categories]
    # check that the first category is noise
    return colors, plotly_colors, unique_groups, group_colors, markers, categories

def custom_colors_shape(label):
    """
    if user wants custom colors and not filled data points

    """
    pass

def square_fig(x, y):
    """
    Takes x and y values, defines the coordinates of a square frame around x and y
    """
    x_min, x_max = min(x), max(x)
    y_min, y_max = min(y), max(y)
    x_mid = (x_min + x_max)/2
    y_mid = (y_min + y_max)/2
    
    x_half = x_mid - x_min
    y_half = y_mid - y_min
    bigger = max(x_half, y_half)*1.05
    
    
    x_range=[x_mid-bigger, x_mid+bigger]
    y_range=[y_mid-bigger, y_mid+bigger]
    
    y_delta = 0.1*(y_max-y_min)
    x_delta = 0.1*(x_max-x_min)
    return x_range, y_range, x_delta, y_delta, x_max, y_max

def add_legend_entry(fig, name, symbol, color, legend="legend"):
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
    """
    fig.add_trace(go.Scatter(
        x=[None], y=[None],  # no point in the plot itself
        mode='markers',
        marker=dict(color=color, symbol=symbol, size=20),
        name=name,
        legend=legend,
        showlegend=True,
        hoverinfo='skip',
    ))


def add_group_legend(fig, unique_groups, group_colors, legend="legend"):
    """
    List the known sample groups with their colours in a legend.

    Args:
        fig (go.Figure): The figure to add the entries to.
        unique_groups (list): The group names.
        group_colors (dict): The colour of each group.
        legend (str): Which legend: "legend" (the first) or "legend2".
    """
    for group in unique_groups:
        add_legend_entry(fig, str(group), 'circle', to_hex(group_colors[group]), legend)


def dim_red_visual(x, y, legend_title, fig_title):
    """
    Plot data after dimention reduction,
    title is dimention reduction algorithm
    legends are known labels
    """
    colors, plotly_colors, unique_groups, group_colors, markers, _ = vis_params(st.session_state["cluster_label"])

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x,
        y=y,
        mode='markers',
        marker=dict(
            color=plotly_colors,
            symbol='circle',
            size=20,
            opacity=0.6,
        ),
        showlegend=False,  # the legend lists the groups instead
    ))

    x_range, y_range, _, _, _, _ = square_fig(x, y)

    fig.update_layout(width=700, height=600)
    # Legend of the known groups, right of the plot (placed in pixels, so
    # entries never overlap). No font colour is set: this plot has no
    # background of its own, so Streamlit's light or dark theme picks one.
    fig.update_layout(showlegend=True,
                      legend=dict(x=1.02, y=1, xanchor='left', yanchor='top',
                                  font=dict(size=24)))
    fig.update_xaxes(scaleanchor="y", showgrid=False, zeroline=False,
                     showticklabels=False, range=x_range, scaleratio=1)
    fig.update_yaxes(scaleanchor="x", showgrid=False, zeroline=False,
                     showticklabels=False, range=y_range, scaleratio=1)

    add_group_legend(fig, unique_groups, group_colors)
    return fig

    
def clustering_visual(x, y, fig_title, label):

    colors, plotly_colors, unique_groups, group_colors, markers, categories = vis_params(label)
    m_c = list(set(list(zip(markers, categories))))
    
    border_dict = dict(color='Black', width=2)
    borders = [border_dict if cat == -1 else {} for cat in categories]
    
    if st.session_state["hover_label"]=='':
        metas = [f"Point {i}" for i in range(len(x))]
    else:
        d=st.session_state['df_raw']
        c=st.session_state["hover_label"]
        metas = d[c]
    #data_colors = [colors.to_hex(c) for c in colors]
    fig = go.Figure()
    for x_i, y_i, meta, color, marker, b in zip(x, y, metas, plotly_colors, markers, borders):
        fig.add_trace(go.Scatter(
            x=[x_i],
            y=[y_i],
            mode='markers',
            marker=dict(
                color=color,
                symbol=marker,
                size=20,
                opacity=0.6,
                line=b,
            ),
            name=meta,
            hovertext=meta,
            hoverinfo='text',
            showlegend=False,  # the legends list classes and groups instead
        ))

    # plot noise separately
    
    
      
    #__________________________________________________________________________
    # Legends and parameter text are placed in pixels around the plot area,
    # not in data coordinates, so they never overlap, whatever the shape of
    # the data.
    fig.update_layout(
    xaxis_title="",
    yaxis_title="",
    showlegend=True,
    # Left legend: HDBSCAN classes (marker shape)
    legend=dict(x=-0.02, y=1, xanchor='right', yanchor='top',
                font=dict(size=24, color="black")),
    # Right legend: known groups (marker colour)
    legend2=dict(x=1.02, y=1, xanchor='left', yanchor='top',
                 font=dict(size=24, color="black")),
    margin=dict(b=170),  # room for the parameter text below the plot
    autosize=False,
    width=900,
    height=900,
    plot_bgcolor="white",  # Background color of the plot area
    paper_bgcolor="white",  # Background color of the paper
    )
    fig.update_xaxes(scaleanchor="y", showgrid=False, zeroline=False, showticklabels=False, scaleratio=1)  # Hide x-axis gridlines, zero line, and ticks
    fig.update_yaxes(scaleanchor="x", showgrid=False, zeroline=False, showticklabels=False, scaleratio=1)  # Hide y-axis gridlines, zero line, and ticks

    for i, (m, cat) in enumerate(m_c):
        text = 'noise' if cat == -1 else f'class {i + 1}'
        add_legend_entry(fig, text, m, "grey", legend="legend")

    add_group_legend(fig, unique_groups, group_colors, legend="legend2")

    # list parameters used
    if st.session_state["method"]=="UMAP":
        u_step, h_step=1, 2
    else:
        u_step, h_step=2, 1
    info_umap = [f'<b>UMAP parameters, step {u_step}</b>', f'Num of neighbours = {st.session_state["umap_neigh"]}',
                 f'Distance = {st.session_state["umap_min_dist"]}', f'Metric = {st.session_state["umap_metric"]}',
                 f'Seed = {st.session_state["umap_seed"]}']
    info_hdbscan=[f'<b>HDBSCAN parameters, step {h_step}</b>', f'Min cluster size = {st.session_state["hdbscan_min_cluster_size"]}',
                  f'Min N of samples in a cluster = {st.session_state["hdbscan_min_samples"]}',
                  f'Epsilon = {st.session_state["hdbscan_cluster_selection_epsilon"]}',
                  f'Method = {st.session_state["hdbscan_cluster_selection_method"]}',
                  f'Single cluster = {st.session_state["hdbscan_allow_single_cluster"]}']

    # One text block per algorithm, below the plot: UMAP on the left half,
    # HDBSCAN on the right half. "<br>" starts a new line.
    for lines, x_position in [(info_umap, 0), (info_hdbscan, 0.5)]:
        fig.add_annotation(
            xref='paper', yref='paper',  # fractions of the plot area, not data values
            x=x_position, y=0,
            xanchor='left', yanchor='top',
            yshift=-15,  # pixels below the plot area
            text='<br>'.join(lines),
            showarrow=False,
            font=dict(size=16, color="black"),
            align='left',
            )

    return fig
    

@st.cache_data    
def splmp_plot(df, df_norm, number):
    """
    plot sample before and after processing
    """
    
    #df = st.session_state['df_vals']
    x = list(df.columns)
    y_original = df.iloc[number, :].tolist()
    y_modified = df_norm.iloc[number, :].tolist()
    
    # Create 1x2 subplot layout
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Original", "Modified"))
    
    # Original plot
    fig.add_trace(
        go.Scatter(x=x, y=y_original, mode='lines', name='Original'),
        row=1, col=1
    )
    
    # Modified plot
    fig.add_trace(
        go.Scatter(x=x, y=y_modified, mode='lines', line=dict(color='red'), name='Modified'),
        row=1, col=2
    )


    fig.update_xaxes(title_text=' ', row=1, col=1)
    fig.update_yaxes(title_text=' ', row=1, col=1)
    
    fig.update_xaxes(title_text=' ', row=1, col=2)
    fig.update_yaxes(title_text=' ', row=1, col=2)

    fig.update_layout(
        height=400, width=800,
        title_text="SPIMP data processing",
        showlegend=False,
        margin=dict(t=50, b=30, l=30, r=30)
    )
    return fig
    


