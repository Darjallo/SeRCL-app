#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 25 16:50:31 2024

@author: Daria Savvateeva
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, normalize
import umap
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.cluster import HDBSCAN

from . import visual as v


def file_format_verification(uploaded_file):
    # st.error("Unsupported file format.")
    if uploaded_file:
        return True
    else:
        return False

# Column separators recognised in .csv and .txt files. When two appear
# equally often in the header line, the one listed first wins.
CANDIDATE_SEPARATORS = ["\t", ";", ","]


def detect_separator(file):
    """
    Guess the column separator of a text table from its header line.

    Counts tabs, semicolons and commas in the first line and returns the
    most frequent one. This also works for German files such as
    "Sample;Group;9,000;8,856": every column needs a separator, but only
    some headers contain a decimal comma, so semicolons always win.
    (pandas' own automatic detection gets this case wrong.)

    Args:
        file: An open file, e.g. a Streamlit upload. It is rewound to the
            start afterwards so it can be read in full.

    Returns:
        str: "\\t", ";" or ",".
    """
    file.seek(0)
    first_line = file.readline()
    file.seek(0)
    if isinstance(first_line, bytes):
        first_line = first_line.decode("utf-8", errors="replace")
    counts = {sep: first_line.count(sep) for sep in CANDIDATE_SEPARATORS}
    return max(CANDIDATE_SEPARATORS, key=lambda sep: counts[sep])


def file2df(uploaded_file):
    if uploaded_file is not None:
        try:
            # Display message based on file type
            if uploaded_file.name.endswith((".csv", ".txt")):
                try:
                    separator = detect_separator(uploaded_file)
                    df = pd.read_csv(uploaded_file, sep=separator)
                except Exception:
                    st.error("Invalid data format.")
                    df = pd.DataFrame()
            elif uploaded_file.name.endswith(".xlsx"):
                df = pd.read_excel(uploaded_file)
            else:
                pass
                
            return df
        except Exception as e:
            # Print the error type and message
            print(f"An error occurred: {type(e).__name__} - {e}")
            return pd.DataFrame()
    
def german_df_processing(df):
    df_transformed = df.map(
        lambda x: float(x.replace(",", ".")) if isinstance(x, str) else x
    )
    return df_transformed       
 
    
def process_splmp(df, col):
    """Handles the 'splmp' preprocessing step."""
    max_val = len(df)
    number = st.slider("Select a sample to display", min_value=1, max_value=max_val)

    if st.session_state['processed_splmp'] is None:
        df_data = treshold(df, col)
        df_norm = splmp(df_data)
        st.session_state['processed_treshold'] = df_data
        st.session_state['processed_splmp'] = df_norm
    else:
        df_data = st.session_state['processed_treshold']
        df_norm = st.session_state['processed_splmp']

    # Display the plot
    v.splmp_plot(df_norm, number)
    return df_norm, None

#  Plot `splmp` Results
# def splmp_plot(df_norm, number):
#     """Plots original vs modified data."""
#     fig, ax = plt.subplots(1, 2, figsize=(10, 5))
#     df = st.session_state['df_vals']
#     x = list(df.columns)
#     y_original = df.iloc[number, :].tolist()
#     y_modified = df_norm.iloc[number, :].tolist()

#     ax[0].plot(x, y_original)
#     ax[0].set_title('Original')
#     ax[0].set_xlabel('X-Axis Label')
#     ax[0].set_ylabel('Y-Axis Label')

#     ax[1].plot(x, y_modified, 'r')
#     ax[1].set_title('Modified')
#     ax[1].set_xlabel('X-Axis Label')
#     ax[1].set_ylabel('Y-Axis Label')

#     plt.tight_layout()
#     st.pyplot(fig)

#  Handle "Other?" Option
def display_other_plot():
    """Displays a sample plot for the 'Other?' preprocessing option."""
    fig, ax = plt.subplots()
    x = np.arange(0, 10, 0.1)
    y = np.cos(x)
    ax.plot(x, y, '*r')
    ax.set_title("Other")
    st.pyplot(fig)
    
def treshold(df):
    
    # threshold above 0
    df = df.map(lambda x: 0 if (isinstance(x, (int, float)) and x < 0) else x)

    return df
 
@st.cache_data
def feature_tr(df, t):
    """
    normalize row-wise, the sum along the row is 1
    apply treshold column-wise
    normalize the data again row-wise
   
    """
    # normalize row-wise so that the sum along each row is 1
    df_copy = df.copy()
    vals = normalize(df_copy.values, norm='l1', axis=1)
    df_n = pd.DataFrame(vals, columns=df_copy.columns)
    def process_col(col):
        col_max = col.max()
        threshold = col_max * t / 100
        return col.apply(lambda x: x if x >= threshold else 0)

    df_n = df_n.apply(process_col, axis=0)
    processed_vals = normalize(df_n.values, norm='l1', axis=1)
    return pd.DataFrame(processed_vals, columns=df_copy.columns)


def splmp(df):
    """
    input: data above treshold
    applies splm formula
    returns dataframe
    """
    
    # Precompute constants and data needed for vectorized operations
    tot_smpl_nmbr = len(df)
    #i_max = len(df.columns)  # Number of chemicals

    # Calculate x_j (sum of all elements in each row)
    x_j = df.sum(axis=1)

    # Calculate number of valid samples (elements > 0) for each column
    nmbr_valid_smpl = (df > 0).sum(axis=0)

    # Compute coefficient vector for all columns
    coef = np.log10((1 + tot_smpl_nmbr) / (1 + nmbr_valid_smpl))

    # Create a mask for rows where x_j != 0
    mask_nonzero = x_j != 0

    # Initialize data with the same shape as df
    data = np.zeros_like(df, dtype=float)

    # For rows where x_j != 0, calculate the transformed values
    data[mask_nonzero] = (
        (df.loc[mask_nonzero].div(x_j[mask_nonzero], axis=0)).mul(coef, axis=1)
    ).values

    # For rows where x_j == 0, retain original values
    data[~mask_nonzero] = df.loc[~mask_nonzero].values
    
    out_df = pd.DataFrame(data, columns=df.columns)
    return out_df   


def normal(df, method):
    """
    normalization of the data

    """
    if method=="StandardScaler":
        vals = StandardScaler().fit_transform(df.values)
        return pd.DataFrame(vals, columns=df.columns)
    else:
        return df


def apply_umap(vals, neigh, min_dist, ncomp, m, seed=None):
    """
    Project the data to fewer dimensions with UMAP.

    Args:
        vals (pd.DataFrame or np.ndarray): Scaled data, one row per sample.
        neigh (int): Number of neighbours (n_neighbors).
        min_dist (float): Minimum distance between points in the embedding.
        ncomp (int): Number of dimensions of the embedding.
        m (str): Distance metric, e.g. "euclidean".
        seed (int or None): Random seed. The same seed, data and settings give
            the same embedding. None gives a different embedding on every run.
            (With a seed, UMAP uses one CPU core, so it is somewhat slower.)

    Returns:
        np.ndarray: The embedding, one row per sample, ncomp columns.
    """
    reducer = umap.UMAP(n_neighbors=neigh, min_dist=min_dist,
                        n_components=ncomp, metric=m, random_state=seed)
    embedding = reducer.fit_transform(vals)
    return embedding # ndarray

def group_naming(groups):
    # input: list where each entry has letters and id number
    # output: list with only letters that are unique groups
    def remove_numbers(input_string):
        # Use a list comprehension to filter out numbers
        result = ''.join([char for char in input_string if not char.isdigit()])
        return result
    unique_groups = [remove_numbers(g) for g in groups]    
    return unique_groups

def clustering(vals, groups, l):
    
    # Force strict conversions to pure Python scalar primitives
    min_cluster_size_scalar = int(st.session_state.get("hdbscan_min_cluster_size", 5))
    min_samples_scalar = int(st.session_state.get("hdbscan_min_samples", 5))
    
    # If using cluster_selection_epsilon, ensure it is a plain float, NOT a numpy type
    epsilon_scalar = float(st.session_state.get("hdbscan_cluster_selection_epsilon", 0.5))
    
    # Pass these clean primitives to the instance builder
    hdb = HDBSCAN(
        min_cluster_size=min_cluster_size_scalar,
        min_samples=min_samples_scalar,
        cluster_selection_epsilon=epsilon_scalar,
        cluster_selection_method=str(st.session_state.get("hdbscan_cluster_selection_method", "eom")),
        allow_single_cluster=bool(st.session_state.get("hdbscan_allow_single_cluster", False))
    ).fit(vals)

    # hdb = HDBSCAN(cluster_selection_epsilon=st.session_state["hdbscan_cluster_selection_epsilon"], 
    #               min_cluster_size = st.session_state["hdbscan_min_cluster_size"],
    #               min_samples=st.session_state["hdbscan_min_samples"],
    #               cluster_selection_method=st.session_state["hdbscan_cluster_selection_method"],
    #               allow_single_cluster=st.session_state["hdbscan_allow_single_cluster"]
    #               ).fit(vals) 
    labels = hdb.labels_ 
    #st.write(labels)
    st.session_state["class_categories"] = labels
    probabilities = hdb.probabilities_
    st.session_state["class_proba"] = probabilities
    
    #v.clustering_visual(vals[:,0], vals[:,1], "HDBSCAN", l)
    
   # final_table = pd.DataFrame(st.session_state["df_dimred"])
    #st.write(type(labels))
    # #final_table['category'] = labels
    # #final_table['probability'] = probabilities
    # #st.session_state["df_clust"] = final_table
    
    pass
    
   
       



    
