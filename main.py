#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 25 16:01:27 2024

@author: Daria Savvateeva

"""

import streamlit as st
st.set_page_config(layout="wide")

#______________________________________________________________________________
# """
# Pipeline:
# 1) data entry
# 2) pretreatment (different types of centering & standardization - 
#                  including normalization, pareto scaling, medoid scaling, etc)
# 3) feature selection (SpImp, Missing Values Ratio (MVR), Threshold Setting, 
#                       Low Variance Filter, High Correlation Filter etc)
# 4) dimension reduction (all the matrix factoring methods - PCA, LDA, MDS, NMDS, 
#                         proximity matrix factoring, etc; then the embedding 
#                         methods - UMAP, TriMAP, tSNE etc)
# 5) clustering (K-means, K-medoids, various forms of hierachical clustering, 
#                BIRCH, DBScan, HDBScan etc)
# """
#______________________________________________________________________________


import random

import numpy as np
import pandas as pd
from matplotlib.colors import is_color_like
import src.customtools as ct
import src.forms as f
import src.visual as v

    
# Initialize session state variables
DEFAULT_STATES = {
                           "df_raw": pd.DataFrame(), # original data from file
                           "main_label": [], 
                           "labels": [], # all colums names that can be used as labels
                           "labeled_data": pd.DataFrame(), # data of the labels
                           "df_vals_no_filter": pd.DataFrame(), # measurements only
                           "df_vals": pd.DataFrame(), # after filtering
                           "data_type": '',
                           
                           "processed_treshold": None, 
                           "processed_splmp": None,
                           "step_1_ok": False,
                           "step_2_ok": False,
                           "step_3_2_ok": False, # umap 1 completed
                           "step_3_fig_ok": False, # figure is created
                           "df_norm": pd.DataFrame(),#normalised data (1 step)
                           "df_scaled": pd.DataFrame(),#scaled data (1 step)
                           
                           "df_dimred": [], # ndarray values
                           "df_clust": pd.DataFrame(), #??
                           
                           "umap_neigh": 15,
                           "umap_min_dist": 0.5,
                           "umap_ncomp": 2,
                           "umap_metric": 'euclidian',
                           # UMAP uses random numbers. Each session (browser tab)
                           # starts with its own random seed; the user can change
                           # it in the UMAP form. It is shown on the final plot.
                           "umap_seed": random.randint(0, 99_999),

                           "step_4_1_ok": False, # clustering alg selection
                           "step_4_2_ok": False, # params for clustering
                           "step_4_fig_ok": False, # ready for the last step
                           
                           "hdbscan_min_cluster_size": 5,
                           "hdbscan_min_samples": 5,
                           "hdbscan_cluster_selection_epsilon":0.5,
                           "hdbscan_cluster_selection_method": "eom",
                           "hdbscan_allow_single_cluster": False,
                           
                           "class_categories": [], # labels predicted by model
                           "class_proba": [], # prediction probabilities
                           "clustered_data": None, # the data HDBSCAN was last run on
                           "cluster_label": '',
                           "hover_label": '',
                           "custom_group_colors": {}, # dictionary
                           }
 
    
for key, default_value in DEFAULT_STATES.items():
    if key not in st.session_state:
        st.session_state[key] = default_value

# Helper functions
@st.cache_data
def file_upload(uploaded_file):
    """
    Uploads file, verifies format, processes it, and handles preprocessing.

    Args:
        uploaded_file (file): The uploaded file object.
        
    Returns:
        pd.DataFrame: Processed DataFrame or None; if the file cannot be
        read, the error message as text (shown to the user).
    """

    if not uploaded_file:
        return None
    if not ct.file_format_verification(uploaded_file):
        return "invalid_format"
    try:
        df = ct.file2df(uploaded_file)
        return df
    except Exception as e:
        return str(e)
    
    

@st.cache_data
def file_vals_labels(df_raw, data_type, labels, metadata):

    cols_vals = [c for c in list(df_raw.columns) if c not in labels and c not in metadata]

    if data_type=='German':
        df_vals = ct.german_df_processing(df_raw[cols_vals])
    else:
        df_vals = df_raw[cols_vals]

    return ct.set_negatives_to_zero(df_vals) # convert negatives to 0


@st.cache_data
def filter_features(df, percent):
    """
    Apply the optional noise filter (ct.noise_filter).

    Cached: it runs on every page update, so the result is reused as long
    as the data and the percentage stay the same.
    """
    return ct.noise_filter(df, percent)


@st.cache_data
def first_processing(df_data, dataprep1):
    """
    Feature Selection (spimp)
    """   
        
    if dataprep1 == "SpImp":
        return ct.spimp(df_data)
    else:
        return df_data


@st.cache_data
def scale_umap(df, scaler="StandardScaler"): # make kwargs
    """
    return dataframe
    """
    return ct.normal(df, scaler)


@st.cache_data
def compute_umap(scaled, neigh, min_dist, ncomp, metric, seed):
    """
    Run UMAP on the scaled data.

    Cached: UMAP only runs again when the data or a UMAP setting changes.
    Changing labels or colours only redraws the plot.

    Returns:
        np.ndarray: The embedding, one row per sample.
    """
    return ct.apply_umap(scaled, neigh, min_dist, ncomp, metric, seed)


def run_umap_and_plot(df_norm):
    """
    Scale the data, run UMAP with the current form settings and show the plot.

    The embedding is stored in st.session_state["df_dimred"] for HDBSCAN and
    the final plot.

    Args:
        df_norm (pd.DataFrame): Data after the pretreatment step (e.g. SpImp).
    """
    scaled = scale_umap(df_norm)
    embedding = compute_umap(scaled,
                             st.session_state["umap_neigh"],
                             st.session_state["umap_min_dist"],
                             st.session_state["umap_ncomp"],
                             st.session_state["umap_metric"],
                             st.session_state["umap_seed"])
    st.session_state["df_dimred"] = embedding
    fig = v.dim_red_visual(embedding[:, 0], embedding[:, 1], current_groups(),
                           st.session_state["custom_group_colors"])
    st.plotly_chart(fig)


def current_groups():
    """
    The group of each sample, used to colour the plots.

    Taken from the label column chosen under "Choose a label for your data",
    or from the main label if none is chosen.

    Returns:
        list: One group per sample.
    """
    main_label = st.session_state["main_label"]
    if isinstance(main_label, list):
        main_label = main_label[0]
    column = st.session_state["cluster_label"] or main_label
    return st.session_state["df_raw"][column].tolist()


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
        "Num of neighbours": st.session_state["umap_neigh"],
        "Distance": st.session_state["umap_min_dist"],
        "Metric": st.session_state["umap_metric"],
        "Seed": st.session_state["umap_seed"],
    }


def hdbscan_info():
    """The HDBSCAN settings to print below the final plot, {name: value}."""
    return {
        "Min cluster size": st.session_state["hdbscan_min_cluster_size"],
        "Min N of samples in a cluster": st.session_state["hdbscan_min_samples"],
        "Epsilon": st.session_state["hdbscan_cluster_selection_epsilon"],
        "Method": st.session_state["hdbscan_cluster_selection_method"],
        "Single cluster": st.session_state["hdbscan_allow_single_cluster"],
    }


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

# _____________________________________________________________________________

col_ttl_1, col_ttl_2 = st.columns(2)
with col_ttl_1:
    # Title of the app
    st.title("Graph theory based pipeline for data exploration")

    st.info("""
    ✅ Accepted file formats: xlsx, csv, txt  
    📋 The data must be arranged as a table where the first few columns are metadata.  
    💡 If the decimal part is separated with a comma, select German data type.
    """)
with col_ttl_2:
    #st.title("")
    st.image("BfR_Logo.png", width=400, )

#______________________________________________________________________________
# Create two columns for the layout
st.divider()
col_upl_1, col_upl_2 = st.columns(2)
with col_upl_1:
    # 📌 Step 1: Data upload
    
    # data type German or American
    # file formats csv, txt, xlsx
    
    data_type, uploaded_file, submit_button_1 = f.data_upload_form()
    st.session_state['data_type'] = data_type

if submit_button_1 and uploaded_file:
    result = file_upload(uploaded_file)
    if isinstance(result, pd.DataFrame):
        st.session_state['df_raw'] = result
        if len(result.columns) == 1:
            st.error('Check data format. The data must contain at least one column with labels or metadata.')
    elif result == "invalid_format":
        st.error("Invalid file format. Please upload a valid CSV or Excel file.")
    else:
        st.error(f"Error reading the file: {result}")
 
       
if len(st.session_state['df_raw'])>0:
    with col_upl_2:
        st.success("✅ File successfully uploaded. First 5 rows:")
        st.write(st.session_state['df_raw'].head())


    with col_upl_1:
        main_label, labels, metadata, submit_button_1_2 = f.data_metadata_labels(st.session_state['df_raw'])
        
    if submit_button_1_2:
        st.session_state['main_label'] = main_label
        st.session_state['labels'] = labels
        st.session_state['labeled_data'] =st.session_state['df_raw'][labels]

        df_vals = file_vals_labels(st.session_state['df_raw'], data_type, labels, metadata)
        st.session_state['df_vals_no_filter'] = df_vals
        st.session_state["step_1_ok"] = True
        
        with col_upl_2:
            st.subheader(':blue[Selected data for processing:]')
            st.dataframe(df_vals, key='row_values')
            st.warning('Attention! Negative values are converted to 0!', icon="⚠️")

    
    
if st.session_state["step_1_ok"]:
    st.divider()
    st.subheader('Optional step: use threshold for features')
    col_filter1, col_filter2=st.columns(2)
    
    with col_filter1:
        percent, filter_submit = f.noise_filter_form()
        # noise filter form 
        
    st.session_state['df_vals'] = filter_features(st.session_state['df_vals_no_filter'], percent)
    
    with col_filter2:
        st.subheader(':blue[Filtered data:]')
        st.dataframe(st.session_state['df_vals'], key='row_values')
        #display table
#______________________________________________________________________________
# 📌 Step 2: First data processing step (SpImp)

if st.session_state["step_1_ok"]:
    st.divider()
    col_norm_1, col_norm_2 = st.columns(2)

    with col_norm_1:
        dataprep1, sample_idx, submit_button_2 = f.data_norm_form(len(st.session_state['df_vals']))
        
    if submit_button_2:
        st.session_state["df_norm"] = first_processing(st.session_state['df_vals'], dataprep1) 
        st.session_state["step_2_ok"] = True
    
    with col_norm_2: 
        if st.session_state["step_2_ok"]:
            # Guard against edge-cases where state drops temporarily on cloud instances
            if st.session_state["df_norm"] is None or (isinstance(st.session_state["df_norm"], pd.DataFrame) and st.session_state["df_norm"].empty):
                # If it dropped, re-compute it safely out of the button context
                st.session_state["df_norm"] = first_processing(st.session_state['df_vals'], dataprep1)
            
     

            if len(st.session_state["df_norm"]) > 0:
                if dataprep1=="SpImp":
                    st.subheader(':blue[Data after SpImp processing:]')
                else:
                    st.subheader(':blue[Data after no processing:]')
                st.dataframe(st.session_state["df_norm"])
                
            
                # Visualization
                if dataprep1 == "SpImp":
                    fig_spimp = v.spimp_plot(st.session_state['df_vals'], st.session_state["df_norm"], sample_idx)   
                    st.plotly_chart(fig_spimp)
                else:
                    st.warning("⚠ Are you sure you want no processing at this step?")


if st.session_state["step_2_ok"]:
    # 📌 Step 3: UMAP (dimension reduction)
    st.divider()
    col_step1_1, col_step1_2 = st.columns(2)
    with col_step1_1:
        umap_neigh, umap_min_dist, ncomp, submit_button_3_2 = f.umap_params_form()

    if submit_button_3_2:
        st.session_state["umap_neigh"] = umap_neigh
        st.session_state["umap_min_dist"] = umap_min_dist
        st.session_state["umap_ncomp"] = ncomp
        st.session_state["step_3_2_ok"] = True

    if st.session_state["step_3_2_ok"]:
        st.warning("Data is normalised with StandardScaler before applying UMAP")
        run_umap_and_plot(st.session_state["df_norm"])
        st.session_state["step_3_fig_ok"] = True


if st.session_state["step_3_fig_ok"]:
    # 📌 Step 4: HDBSCAN (clustering) on the UMAP result
    st.divider()
    col_step2_1, col_step2_2 = st.columns(2)
    with col_step2_1:
        submit_button_4 = f.hdbscan_params_form()
    if submit_button_4 and st.session_state["df_dimred"] is not None:
        cluster_and_store(st.session_state["df_dimred"])
        st.session_state["step_4_fig_ok"] = True


# Only show the final plot if the clusters belong to the data shown now
clusters_are_current = st.session_state["step_4_fig_ok"] and clusters_match_data()
if st.session_state["step_4_fig_ok"] and not clusters_are_current:
    st.info("The clustering no longer matches the data (the data or the UMAP "
            "settings have changed). Press Submit under HDBSCAN parameters to "
            "cluster again.")

if clusters_are_current:
    col_step2_1, col_step2_2 = st.columns(2)
    with col_step2_2:
        l, l_button = f.select_label()
        st.session_state["cluster_label"] = l
        h, h_button = f.select_hover()
        st.session_state["hover_label"] = h
        # add color and countur selection
        # if user wants change colors:
        with st.expander(label="Customise colours of the data", expanded=False):
            st.write("define colours here")
            unique_groups = v.sorted_unique(current_groups())
            col_drop1, col_drop2 = st.columns([1,2])
            with col_drop1:
                selected_group_name = st.selectbox("Search for a label:", options=unique_groups)
            with col_drop2:
                custom_color = st.text_input(f"Custom Color for :rainbow[{selected_group_name}]", value="", #label_visibility='collapsed',
                                             help="A hex code such as #1F77B4, or a colour name such as red")
            # Only store colours the plot can draw; anything else would crash it
            custom_color = custom_color.strip()
            if custom_color:
                if is_color_like(custom_color):
                    st.session_state["custom_group_colors"][selected_group_name] = custom_color
                else:
                    st.error(f"'{custom_color}' is not a colour. Use a hex code "
                             "such as #1F77B4 or a colour name such as red.")
                
                
            # create dictionary with new colours, save to session state
            # add option to reset the dictionary with colors
            
            
        vals = st.session_state["df_dimred"]
        fig_hdbscan = v.clustering_visual(
            vals[:, 0], vals[:, 1],
            groups=current_groups(),
            categories=st.session_state["class_categories"],
            hover_texts=hover_texts(),
            custom_colours=st.session_state["custom_group_colors"],
            umap_info=umap_info(),
            hdbscan_info=hdbscan_info(),
        )
    st.plotly_chart(fig_hdbscan, use_container_width=True)
# in the very end clustering of hdbscan + umap
    

# download final table
    with st.expander(label="Do you wish to display the data after processing and download it?", expanded=False):
        st.subheader("Projected data and its classification:")
        st.write("Navigate to the right upper corner of the table to download it")
        final_table = pd.DataFrame(st.session_state["df_dimred"])
        final_table['category'] = st.session_state["class_categories"]
        final_table['probability'] = st.session_state["class_proba"]
        st.dataframe(final_table)
                
# download svg image

    if 'fig_hdbscan' in locals():
       
        new_file_name, width, height, scale, submit_button_fig = f.svg_save_form()
        if submit_button_fig:
            with st.spinner("Generating SVG..."):
                image = fig_hdbscan.to_image(format='svg', width=width, height=height, scale=scale)
        
            # Download the image with the new file name
            st.download_button(label='Download svg', data=image, file_name=f"{new_file_name}.svg", mime='image/svg+xml')       
    
        


        