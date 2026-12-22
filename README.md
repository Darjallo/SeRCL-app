# SeRCL

## A flexible and robust pipeline for NMR chemometric feature selection, dimension reduction and clustering

**Se**lection · **R**eduction · **Cl**ustering

SeRCL is an interactive web app for exploring high-dimensional spectral data,
such as binned ¹H-NMR spectra, **without writing any code**. You upload a
table, choose a few settings, and get an interactive map of your samples in
which similar samples lie close together and groups are found automatically.

- **Unsupervised:** no metadata or known classes are needed to find groups.
- **Few assumptions:** no normal distribution is assumed, and it is robust to outliers.
- **Complementary to PCA-based tools:** useful for non-targeted authentication
  and for finding atypical samples.

Developed at the German Federal Institute for Risk Assessment (BfR).

---

## Contents

1. [Use it online](#1-use-it-online)
2. [Install it on your own computer](#2-install-it-on-your-own-computer)
3. [Prepare your data file](#3-prepare-your-data-file)
4. [Use the app step by step](#4-use-the-app-step-by-step)
5. [Method](#5-method)
6. [Reproducibility](#6-reproducibility)
7. [Known limitations](#7-known-limitations)
8. [For developers](#8-for-developers)
9. [How to cite](#9-how-to-cite)
10. [Licence](#10-licence)

---

## 1. Use it online

The SeRCL pipeline is available as a web app at
**https://sercl-analytics.streamlit.app/**. Nothing needs to be installed.

Your data is processed on Streamlit's servers. For confidential data, install
the app on your own computer instead (next section).

---

## 2. Install it on your own computer

This takes about 15 minutes the first time. You need an internet connection
for the installation, but not for using the app afterwards.

### First time only

1. **Install Anaconda**, a free Python distribution, from
   <https://www.anaconda.com/download> (default settings are fine).
2. **Download SeRCL:** on the GitHub page of this project, click the green
   **Code** button, then **Download ZIP**, and unzip it, e.g. to
   `Documents\SeRCL`.
3. **Open "Anaconda Prompt"** (Windows: Start menu; macOS/Linux: open a Terminal).
4. **Go to the SeRCL folder.** Type `cd`, a space, and the folder path in
   quotes, then press Enter:

   ```
   cd "C:\Users\<your name>\Documents\SeRCL"
   ```

5. **Create a separate Python environment for SeRCL** (Python 3.14) and
   switch to it:

   ```
   conda create -n sercl -c conda-forge python=3.14 -y
   conda activate sercl
   ```

6. **Install the packages SeRCL needs** (this downloads several hundred MB):

   ```
   python -m pip install -r requirements.txt
   ```

### Every time you want to use it

1. Open **Anaconda Prompt**.
2. Run these three lines (with your own folder path):

   ```
   conda activate sercl
   cd "C:\Users\<your name>\Documents\SeRCL"
   streamlit run main.py
   ```

3. Your web browser opens the app at <http://localhost:8501>. If it does not,
   open that address yourself.
4. To stop the app, close the browser tab and press **Ctrl + C** in Anaconda Prompt.

---

## 3. Prepare your data file

Arrange your data as **one table with one row per sample**:

| Sample | Group  | Batch | 9.000 | 8.856 | 8.712 | … |
|--------|--------|-------|-------|-------|-------|---|
| A01    | Merlot | B1    | 0.12  | 0.00  | 1.53  | … |
| A02    | Merlot | B2    | 0.10  | 0.02  | 1.47  | … |

- **First the metadata columns** (sample ID, group, origin, …), at least one.
- **Then the measurement columns**, one per variable (e.g. NMR bin).
- **File types:** `.xlsx`, `.csv` or `.txt`. In `.csv` and `.txt` files the
  columns may be separated by tabs, semicolons or commas; SeRCL detects which.
  CSV files saved by Excel as *CSV (Trennzeichen-getrennt)* or *CSV UTF-8*
  both work, including ä, ö, ü and ß.
- **Completely empty rows and columns** (e.g. a blank column between the
  metadata and the measurements) are ignored.
- **Every measurement must be a number.** Empty cells, or text in a
  measurement column, give a message that names the samples or columns
  to fix (often the start column of the measurements is wrong). Fill empty
  cells in, e.g. with 0 where there is no signal.
- **Decimal commas** (e.g. `1,53`, as in German Excel exports): select
  **German** when uploading.
- **Negative values** are set to 0.

An example file with 77 synthetic spectra is included:
[`tests/data/example_spectra.txt`](tests/data/example_spectra.txt)
(measurements start in column 4).

---

## 4. Use the app step by step

Each step appears when the previous one is done. Press **Submit** to apply
the settings of a step.

1. **Data Upload and Metadata Configuration.** Choose *American* (decimal point) or
   *German* (decimal comma), choose your file, and press Submit. Your
   table is shown below the column settings (scroll in it to see all rows
   and columns); after the
   column settings are submitted, the same table shows the measurements.
2. **Columns.** Enter *The measurements start from column number*, pick the
   column with the **main label** (e.g. group), optionally more label
   columns, and press Submit. The start column is kept when you load the
   next file. If the main label is missing or a measurement is not a
   number, a message says what to fix before you can go on.
3. **Row Normalisation and Threshold.** Each sample is scaled to a
   total of 1 (always, also at 0 %). *Set to 0 the values below this % of the
   variable's maximum*: in each variable, values below this percentage of
   that variable's largest value in any sample are set to 0, and each sample
   is scaled to 1 again. This is not a noise level of each sample. Leave it
   at 0 % to keep all values. A small box shows how much **signal intensity**
   was lost: for each sample, the summed intensity of the values set to 0 as
   % of the sample's total; the box gives the mean over the samples and,
   below it, the lowest and highest sample. Losing many small values
   therefore gives a small %.
4. **Feature Selection.** Choose **SpImp** (recommended) or None; with SpImp
   its formula is shown next to the choice. Press Submit to apply it. A
   small box shows how much of the intensity lies in the variables present
   in every sample, which get weight 0 (mean, lowest and highest sample).
   These are often the strongest signals, so a large % is normal. The
   plot shows one sample before SpImp (after row normalisation and
   threshold, not the raw values) and after SpImp; the slider below the plot
   shows other samples.
5. **Scaling** (box above the UMAP settings). Choose how each variable is
   scaled before UMAP: *None* (default; the SpImp weights are kept),
   *Mean-centring*, *Pareto* or *Standard* (mean 0, standard deviation 1;
   this cancels the SpImp weights, see [Method](#5-method)). Scaling is
   recommended when the variables have different units. You can change it at
   any time: once a UMAP map is shown, it is recalculated at once, always
   from the unscaled data (never on top of the scaling used before). Then
   press Submit under HDBSCAN to cluster the new map.
6. **UMAP** (map of the samples). The settings have help texts (ⓘ):
   - *Number of neighbors*: small values show local detail, large values the
     overall structure (at least 2).
   - *Distance*: how tightly points may be packed together (default 0.1,
     umap-learn's own default).
   - *Number of components*: at least 2, at most the number of samples
     minus 2. Above the UMAP plot and the final
     plot you choose which dimension is shown on the x and on the y axis
     (UMAP 1, UMAP 2, ...); the axis titles say which one is shown. With 3
     or more components, the *3D view* switch shows three dimensions (a z
     axis choice appears); turn the plot with the mouse.
   - *Metric*: how distances between samples are measured: euclidean
     (default), manhattan, chebyshev, canberra, cosine or correlation; the
     help text (ⓘ) says when to use each.
   - *Random seed*: see [Reproducibility](#6-reproducibility).
7. **HDBSCAN** (finding groups). Set the minimum cluster size and the other
   settings, and press Submit. *Min. samples* is how many close neighbours
   a sample needs to lie in a dense region (scikit-learn's `min_samples`),
   not a minimum cluster size: higher values mark more samples as noise.
8. **Results.**
   - The final plot: **colour** = your label, **marker shape** = the cluster
     found by HDBSCAN (*noise* = samples that fit no cluster; they have a
     black border). The settings used, including the scaling and the seed,
     are printed below the plot.
   - *Clustering Metrics* (box under the final plot): each cluster's size,
     share and average HDBSCAN membership strength (0 to 1); the
     **silhouette score** (from −1 to 1, higher = better separated; computed
     on the UMAP dimensions HDBSCAN used, without noise; it favours round
     clusters), overall and per cluster; and how well the clusters match the
     groups of the label chosen for the colours: **adjusted Rand index** and
     **adjusted mutual information** (1 = exact match, 0 = chance; noise
     counts as one more cluster), with a table of samples per cluster and
     group. The .txt report lists these values too.
   - Both plots are 16:9 rectangles as wide as the page (on a low screen
     they shrink to fit its height). In the first view one unit is about
     equally long on both axes, so distances look right; you can then zoom
     freely (drag a box; double-click to go back).
   - Every group gets its own colour: up to 10 groups the usual 10
     colours, up to 34 a larger palette, and above 34 colours taken
     evenly from a colour scale. Up to 40 clusters each get their own
     marker shape (20 filled shapes, then the same as outlines). 3D plots
     can draw only 8 shapes (a Plotly limit), so in *3D view* clusters
     share shapes from the 9th cluster on; a note under the final plot
     says so.
   - Long legends get a smaller font (from 13 entries on). If a legend is
     still too long for the plot in the app, it can be scrolled; the saved
     images show up to 45 entries per legend.
   - *Colour as gradient*: offered when the label is a number column
     (e.g. year). The points are coloured along one colour scale with a
     colour bar, instead of one colour per value. Custom colours do not
     apply while it is on.
   - *Choose a label for your data* / *Choose a label on hovering*: change
     the colours, or the text shown when the mouse is over a point.
   - *Customise colours of the data*: give a group its own colour, as a hex
     code (`#1F77B4`) or a name (`red`). The colours you set are listed
     there; *Reset all colours* goes back to the default colours.
   - *Do you wish to display the data after processing and download it?*:
     the results table, one row per sample: all metadata columns, then
     `HDBSCAN cluster` (same number as in the plot legend; -1 = noise) and
     `HDBSCAN probability`, then the UMAP coordinates (`UMAP1`, `UMAP2`, …).
     Three buttons download it as **.xlsx** or **.csv**, and a **.txt
     report** of every step and setting (file, threshold, pretreatment,
     scaling, UMAP and HDBSCAN parameters including the seed, results and
     clustering metrics, package versions), e.g. for a lab notebook or the methods section of a paper.
     Below them, **plot images** of the UMAP plot and the final plot, as
     **.svg** (vector graphic: stays sharp at any size, for papers and
     posters) or **.png** (normal picture, for slides and e-mails), 16:9
     (2400 x 1350 px for .png) on a white background, with exactly equal
     scales on both axes, in two boxes:
     - *2D images*: with the x and y axes chosen above each plot, as first
       drawn (not zoomed); always available, also while 3D view is on.
     - *3D images*: for plots shown in *3D view*, from the angle you turned
       them to (file names end in `_3D`). Greyed out while no plot is shown
       in 3D. In the .svg of a 3D plot, the plot area itself is a picture
       (a Plotly limit); legends and text stay sharp.
   - *Camera icon* (top right of each plot): saves the plot as an .svg
     exactly as you see it, including your zoom. All plots have a white
     background, also in the app's dark theme, so the images look the
     same on paper.

If you change the scaling or the UMAP settings after clustering, the final plot is hidden
until you press Submit under HDBSCAN again, so plot and clusters always match.
In the same way, if the filtered data change after the pretreatment (a new
threshold, file or columns), the pretreatment result and all later steps
are hidden until you press Submit under the pretreatment again.

---

## 5. Method

```
data file → negatives set to 0 → row normalisation + threshold (optional) → SpImp → scaling (a choice; none by default) → UMAP → HDBSCAN
```

**Row normalisation and threshold.** Each sample is normalised to a total of
1. In each variable, values below *t* % of that variable's maximum (over all
samples) are set to 0, and each sample is normalised to 1 again. With *t* = 0
nothing is set to 0, but the samples are still normalised. The threshold is
relative to each variable's largest value, not a noise level of each sample.

**SpImp (Species Importance).** Each value is divided by the total of its
sample and weighted by how rare the variable is across samples:

$$\text{SpImp}_{ij} = \left( \frac{x_{ij}}{\text{SF}_i} \right) \times \log_{10}\left(\frac{N + 1}{nt_j + 1}\right)$$

where

- $x_{ij}$ = intensity of sample $i$ at variable $j$,
- $\text{SF}_i$ = sum of all values of sample $i$,
- $N$ = number of samples,
- $nt_j$ = number of samples with a value > 0 at variable $j$.

A variable present in every sample gets weight $\log_{10}(1) = 0$.

**Scaling (a choice).** Before UMAP, each variable can be scaled:

- *None* (default): the data go to UMAP as they are.
- *Mean-centring*: each variable minus its mean. This changes only the cosine
  and correlation distances; euclidean, manhattan and chebyshev distances
  stay the same.
- *Pareto*: each variable minus its mean, divided by the square root of its
  standard deviation.
- *Standard* (scikit-learn's StandardScaler): each variable gets mean 0 and
  standard deviation 1.

The SpImp weight $w_j$ is a constant factor on variable $j$. StandardScaler
divides each variable by its own standard deviation, which contains the same
factor, so the weights cancel: after StandardScaler only the variables with
weight 0 (removed) still differ from the data without SpImp. Pareto keeps
$\sqrt{w_j}$, mean-centring and no scaling keep $w_j$ in full. (Until
November 2026 the app always applied StandardScaler.)

**UMAP** (Uniform Manifold Approximation and Projection,
[umap-learn](https://umap-learn.readthedocs.io)) places the samples on a map
so that samples with similar spectra lie close together.

**HDBSCAN** (Hierarchical Density-Based Spatial Clustering of Applications
with Noise, [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html))
finds groups of closely packed samples on the UMAP map, without being told
how many groups to expect, and marks samples that fit no group as noise.

---

## 6. Reproducibility

- **Random seed.** UMAP starts from random positions. Each time the app is
  opened it picks a random seed (shown in the UMAP settings and below the
  final plot). The same data, settings and seed always give the same plot:
  write the seed down, or type a previous one to reproduce a figure.
- **Package versions.** `requirements.txt` fixes the exact version of every
  package. Different versions or operating systems can still give slightly
  different UMAP maps for the same seed. The report of all settings lists
  the versions used.
- **Upgrade of November 2026.** The app moved from Python 3.12 (umap-learn
  0.5.7) to Python 3.14 (umap-learn 0.6.0, scikit-learn 1.9, pandas 3).
  The pretreatment results are identical; UMAP maps for the same seed
  differ slightly. On the example file the HDBSCAN clusters are the same
  groups of samples, but their numbers changed (e.g. class 1 is now class
  0). To reproduce a figure made before, use the earlier version of the
  app with its own `requirements.txt` (git history).
- **Scaling and distance (November 2026).** The default scaling is now
  *None* (was always StandardScaler) and the default UMAP distance 0.1 (was
  0.5). To repeat an earlier analysis, choose *Standard* and distance 0.5.

---

## 7. Known limitations

- UMAP needs **at least 4 samples** (the app says so when a table has
  fewer), and at most *samples - 2* components.

More open points are listed in [`To-Do-List.txt`](To-Do-List.txt).

---

## 8. For developers

### Project structure

```text
├── main.py                 # The Streamlit app: page layout and the steps
├── assets/                 # SeRCL logo (SVG): colour (light theme) and white (dark theme)
├── src/
│   ├── customtools.py      # Calculations: file reading, normalisation and threshold, SpImp, UMAP, HDBSCAN
│   ├── export.py           # Results table, report of all settings, plot images
│   ├── forms.py            # The input forms of each step
│   └── visual.py           # The Plotly figures
├── tests/                  # Automated tests (see below)
├── requirements.txt        # Packages the app needs (exact versions)
├── requirements-dev.txt    # Plus tools for development (pytest)
├── CITATION.cff            # How to cite SeRCL
└── To-Do-List.txt          # Open points
```

`customtools.py`, `visual.py` and `export.py` do not use Streamlit, so their
functions can also be used in a script or notebook.

### Running the tests

```
python -m pip install -r requirements-dev.txt
python -m pytest
```

- `test_formulas.py` checks the formulas on small examples worked out by hand.
- `test_reference_results.py` checks that results have not changed: it runs
  every step on the example file and compares with saved reference results
  in `tests/data/reference/`. Only regenerate these
  (`python -m tests.make_reference_data --overwrite`) when a change in
  results is intended and understood.
- `test_app.py` runs the app page itself with Streamlit's test tool
  (AppTest), e.g. to check that old results are hidden after a new
  threshold.

### Deploying on Streamlit Community Cloud

On [share.streamlit.io](https://share.streamlit.io): *Create app* → choose
the GitHub repository, the branch and `main.py` → open **Advanced
settings** and select **Python 3.14** → *Deploy*. The app's address is
set under *App URL* (custom subdomain); SeRCL runs at
`sercl-analytics.streamlit.app`. Streamlit installs
`requirements.txt` itself and updates the app after every push to that
branch. The Python version can only be chosen when the app is created:
to change it later, note the app's address, delete the app and deploy it
again with the same address.

---

## 9. How to cite

A manuscript is in preparation:

> Nozella A.\*, Savvateeva D.\*, Riedl J., Vergara F., Davis A.J.
> *SeRCL, a flexible and robust pipeline for NMR chemometric feature
> selection, dimension reduction and clustering.* (in preparation)
>
> \* These two authors contributed equally.

Until it is published, please cite this software. On GitHub, the
**Cite this repository** button (from [`CITATION.cff`](CITATION.cff)) gives
ready-made APA and BibTeX entries.

---

## 10. Licence

MIT, see [`LICENSE`](LICENSE).
