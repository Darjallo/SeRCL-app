"""
Export of the results: the results table (as Excel or CSV), a text report
of every step and setting, and the plot images (SVG or PNG).

This module only builds tables, text and HTML. It does not use Streamlit,
so it can be tested and reused outside the app; main.py collects the
settings and offers the files for download.
"""

import html
import io
import json
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

# Packages whose versions are listed in the report
REPORTED_PACKAGES = ["streamlit", "numpy", "pandas", "scikit-learn",
                     "scipy", "umap-learn", "pynndescent", "numba", "plotly"]

# How each scaler (customtools.SCALERS) is described in the report
SCALING_DESCRIPTIONS = {
    "None": "none (the data go to UMAP as they are)",
    "Mean-centring": "mean-centring (each variable minus its mean)",
    "Pareto": "Pareto (each variable minus its mean, divided by the square root "
              "of its standard deviation)",
    "Standard": "StandardScaler (each variable: mean 0, standard deviation 1)",
}

# Plot images: width and height in pixels, and the formats offered
# Plot images are 16:9, like the plots in the app. They are drawn at
# IMAGE_SIZE_PX, so the text has about the same size relative to the plot
# as on the screen, and a PNG is saved IMAGE_SCALE times as large:
# 2400 x 1350 px. (An SVG is a vector graphic: sharp at any size.)
IMAGE_SIZE_PX = (1600, 900)
IMAGE_SCALE = 1.5
IMAGE_FORMATS = ("svg", "png")


def results_table(metadata, categories, probabilities, embedding):
    """
    Combine sample information, HDBSCAN result and UMAP coordinates.

    Column order: all metadata columns, then "HDBSCAN cluster" (the same
    number as in the plot legend; -1 = noise) and "HDBSCAN probability",
    then one column per UMAP dimension (UMAP1, UMAP2, ...).

    Args:
        metadata (pd.DataFrame): The metadata columns, one row per sample.
        categories (array-like): HDBSCAN cluster of each sample.
        probabilities (array-like): HDBSCAN probability of each sample.
        embedding (array-like): UMAP coordinates, one row per sample.

    Returns:
        pd.DataFrame: The results table, one row per sample.
    """
    embedding = np.asarray(embedding)
    table = metadata.reset_index(drop=True).copy()
    table["HDBSCAN cluster"] = np.asarray(categories)
    table["HDBSCAN probability"] = np.asarray(probabilities)
    for i in range(embedding.shape[1]):
        table[f"UMAP{i + 1}"] = embedding[:, i]
    return table


def to_excel_bytes(table, sheet_name="SeRCL results"):
    """
    Turn a table into an Excel (.xlsx) file in memory, ready to download.

    Excel files open correctly in every language version of Excel, unlike
    CSV files, whose separators depend on the computer's settings.

    Args:
        table (pd.DataFrame): The table to save.
        sheet_name (str): Name of the worksheet.

    Returns:
        bytes: The .xlsx file.
    """
    buffer = io.BytesIO()
    table.to_excel(buffer, index=False, sheet_name=sheet_name)
    return buffer.getvalue()


def to_csv_bytes(table):
    """
    Turn a table into a CSV file in memory, ready to download.

    The file is UTF-8 with a byte-order mark, so that Excel shows
    characters such as ä, ö, ü and ß correctly.

    Args:
        table (pd.DataFrame): The table to save.

    Returns:
        bytes: The .csv file (comma-separated, decimal point).
    """
    return table.to_csv(index=False).encode("utf-8-sig")


def cluster_summary(categories):
    """
    Count the clusters and noise points found by HDBSCAN.

    Args:
        categories (array-like): HDBSCAN cluster of each sample (-1 = noise).

    Returns:
        list[tuple]: (name, value) pairs for the report.
    """
    categories = np.asarray(categories)
    clusters = sorted(set(categories[categories != -1].tolist()))
    sizes = ", ".join(f"class {c}: {int((categories == c).sum())}" for c in clusters)
    return [
        ("Clusters", f"{len(clusters)}" + (f" ({sizes})" if sizes else "")),
        ("Noise points (-1)", int((categories == -1).sum())),
    ]


def package_versions():
    """
    The Python version and the versions of the main packages.

    Returns:
        list[tuple]: (name, version) pairs for the report.
    """
    versions = [("Python", sys.version.split()[0])]
    for package in REPORTED_PACKAGES:
        try:
            versions.append((package, version(package)))
        except PackageNotFoundError:
            versions.append((package, "not installed"))
    return versions


def analysis_report(settings, categories, created=None):
    """
    The .txt report of every step and setting of an analysis.

    UMAP and HDBSCAN settings use the umap-learn / scikit-learn parameter
    names, so the analysis can be repeated in code or described in a paper.

    Args:
        settings (dict): The values used, with the keys
            file_name, data_type ("American"/"German"), n_samples,
            metadata_columns, main_label, extra_labels, threshold_percent,
            pretreatment ("SpImp"/"None"), spimp_weight_zero, n_variables,
            scaling (one of customtools.SCALERS),
            umap (dict of UMAP parameters), hdbscan (dict of HDBSCAN parameters),
            and optionally metrics ([(name, value), ...], added to Results).
        categories (array-like): HDBSCAN cluster of each sample (-1 = noise).
        created (datetime): Time stamp; the current time if None.

    Returns:
        str: The report text.
    """
    s = settings
    spimp = s["pretreatment"] == "SpImp"
    metadata = [str(c) for c in s["metadata_columns"]]
    sections = [
        ("Data", [
            ("File", s["file_name"]),
            ("Decimal separator",
             "comma (German)" if s["data_type"] == "German" else "point (American)"),
            ("Samples", s["n_samples"]),
            ("Metadata columns", ", ".join(metadata)),
            ("Measurement variables", f"{s['n_variables']} (from column {len(metadata) + 1})"),
            ("Main label", s["main_label"]),
            ("Additional labels", ", ".join(map(str, s["extra_labels"])) or "none"),
            ("Negative values", "set to 0"),
        ]),
        ("1. Row normalisation and threshold", [
            ("Each sample normalised to sum 1", "yes (always, also at 0 %)"),
            ("Values below this % of each variable's maximum set to 0",
             f"{s['threshold_percent']} %"),
        ]),
        ("2. Pretreatment", [("Method", "SpImp (Species Importance)" if spimp else "none")]
         + ([("Variables with weight 0 (present in every sample)",
              f"{s['spimp_weight_zero']} of {s['n_variables']}")] if spimp else [])),
        ("3. Scaling", [("Method", SCALING_DESCRIPTIONS.get(s["scaling"], s["scaling"]))]),
        ("4. UMAP (umap-learn)", list(s["umap"].items())),
        ("5. HDBSCAN (scikit-learn), on the UMAP result", list(s["hdbscan"].items())),
        ("Results", cluster_summary(categories) + list(s.get("metrics", []))),
        ("Software", package_versions()),
    ]
    return format_report(sections, created=created)


def format_report(sections, title="SeRCL analysis report", created=None):
    """
    Write the report as plain text.

    Args:
        sections (list[tuple]): (section title, [(name, value), ...]) pairs,
            in the order they should appear.
        title (str): First line of the report.
        created (datetime): Time stamp; the current time if None.

    Returns:
        str: The report, ready to save as a .txt file.
    """
    created = created or datetime.now()
    lines = [title, "=" * len(title), f"Created: {created:%Y-%m-%d %H:%M}", ""]
    for section_title, items in sections:
        lines += [section_title, "-" * len(section_title)]
        width = max((len(name) for name, _ in items), default=0)
        lines += [f"  {name.ljust(width)} : {value}" for name, value in items]
        lines.append("")
    return "\n".join(lines)


def plot_config(file_name, size=IMAGE_SIZE_PX):
    """
    Plotly settings for a plot shown in the app.

    The plot resizes with the page, and the camera icon in its toolbar saves
    an SVG image with this file name. The browser makes the image, so no
    extra package is needed on the server.

    Args:
        file_name (str): File name of the image, without extension.
        size (tuple or None): (width, height) of the image in pixels. None
            saves the plot at its size on the screen.

    Returns:
        dict: The "config" setting for st.plotly_chart.
    """
    image = {"format": "svg", "filename": file_name}
    if size:
        image.update(width=size[0], height=size[1], scale=IMAGE_SCALE)
    return {"responsive": True, "toImageButtonOptions": image}


def image_buttons_height(n_plots):
    """Height in pixels needed by image_buttons_html for n_plots plots."""
    return 48 * n_plots + 24


def image_buttons_html(plots, size=IMAGE_SIZE_PX):
    """
    HTML with one row per plot: its name, then a button per image format
    (SVG and PNG).

    A click saves the image in the browser with plotly.js, which Streamlit
    has already loaded in the page, so the server needs no extra package
    (such as kaleido) and no internet connection. If plotly.js cannot be
    reached, a message points to the camera icon of the plot instead.

    A 2D plot is saved as first shown. A 3D plot is saved from the angle
    it is shown at in the app (found on the page by page_key), so a view
    the user turned to is kept.

    Args:
        plots (list[tuple]): (label, file_name, figure, page_key) for each
            plot, e.g. ("Final plot", "SeRCL_final_plot", fig,
            "wide-plot-final"). The label names the plot; the file name
            has no extension; figure None greys out the plot's buttons;
            page_key is the key of the st.container around the plot in the
            app (None: not needed).
        size (tuple): (width, height) of the images in pixels.

    Returns:
        str: A small HTML page for st.iframe.
    """
    rows = []
    for index, (label, _, figure, _) in enumerate(plots):
        name = html.escape(label)
        disabled = " disabled" if figure is None else ""
        buttons = "".join(
            f'<button type="button" data-plot="{index}" data-format="{image_format}"'
            f' aria-label="{name} (.{image_format})"{disabled}>.{image_format}</button>'
            for image_format in IMAGE_FORMATS)
        rows.append(f'<div class="row{disabled}"><span class="name">{name}</span>'
                    f'{buttons}</div>')

    figures = "[" + ",".join("null" if figure is None else figure.to_json()
                             for _, _, figure, _ in plots) + "]"
    file_names = json.dumps([file_name for _, file_name, _, _ in plots])
    page_keys = json.dumps([page_key for *_, page_key in plots])
    return (IMAGE_BUTTONS_TEMPLATE
            .replace("__BUTTONS__", "\n".join(rows))
            # "</" inside a <script> could end it early (e.g. a sample
            # called "</script>"); "<\/" means the same in JavaScript.
            .replace("__FIGURES__", figures.replace("</", "<\\/"))
            .replace("__FILE_NAMES__", file_names.replace("</", "<\\/"))
            .replace("__PAGE_KEYS__", page_keys.replace("</", "<\\/"))
            .replace("__WIDTH__", str(int(size[0])))
            .replace("__HEIGHT__", str(int(size[1])))
            .replace("__SCALE__", str(IMAGE_SCALE)))


IMAGE_BUTTONS_TEMPLATE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  body { margin: 0; font-family: "Source Sans Pro", "Source Sans 3", sans-serif; }
  .row { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem; }
  .name { min-width: 5.5rem; }
  .row.disabled { opacity: 0.4; }
  button {
    min-height: 2.5rem; padding: 0.25rem 0.75rem; font-size: 1rem;
    border: 1px solid rgba(128, 128, 128, 0.4); border-radius: 0.5rem;
    background: transparent; color: inherit; cursor: pointer;
  }
  button:disabled { cursor: not-allowed; }
  button:not(:disabled):hover { border-color: #ff4b4b !important; color: #ff4b4b !important; }
  #message { margin: 0; font-size: 0.875rem; }
</style>
</head>
<body>
__BUTTONS__
<p id="message" role="status"></p>
<script>
const FIGURES = __FIGURES__;
const FILE_NAMES = __FILE_NAMES__;
const PAGE_KEYS = __PAGE_KEYS__;
const WIDTH = __WIDTH__;
const HEIGHT = __HEIGHT__;
const SCALE = __SCALE__;
const message = document.getElementById("message");
const CAMERA_HINT = "Use the camera icon at the top right of the plot instead.";

// plotly.js, as loaded by Streamlit in the page around this frame
function pagePlotly() {
  try { return window.parent.Plotly; } catch (error) { return undefined; }
}

// The app's font (Source Sans) is loaded in the app page, not in this
// frame: copy its @font-face rules here, with full web addresses
function copyAppFonts() {
  try {
    const rules = [];
    for (const sheet of window.parent.document.styleSheets) {
      let list;
      try { list = sheet.cssRules; } catch (error) { continue; }
      const base = sheet.href || window.parent.location.href;
      for (const rule of list) {
        if (rule.type !== CSSRule.FONT_FACE_RULE) continue;
        rules.push(rule.cssText.replace(/url\\(["']?([^"')]+)["']?\\)/g,
          (match, address) => 'url("' + new URL(address, base).href + '")'));
      }
    }
    const style = document.createElement("style");
    style.textContent = rules.join("\\n");
    document.head.appendChild(style);
  } catch (error) { /* keep the fallback font */ }
}

// Look like the app's own download buttons (light or dark theme)
function matchAppStyle() {
  try {
    const page = window.parent.document;
    document.body.style.color = window.parent.getComputedStyle(page.body).color;
    const reference = page.querySelector('[data-testid="stDownloadButton"] button');
    if (!reference) return;
    const style = window.parent.getComputedStyle(reference);
    // The text sits in an inner element with its own (smaller) font
    const label = reference.querySelector("p") || reference;
    const labelStyle = window.parent.getComputedStyle(label);
    for (const button of document.querySelectorAll("button")) {
      for (const name of ["color", "backgroundColor", "borderColor",
                          "borderRadius", "minHeight", "padding"]) {
        button.style[name] = style[name];
      }
      for (const name of ["fontFamily", "fontSize", "lineHeight"]) {
        button.style[name] = labelStyle[name];
      }
    }
    for (const plotName of document.querySelectorAll(".name")) {
      for (const name of ["fontFamily", "fontSize", "lineHeight"]) {
        plotName.style[name] = labelStyle[name];
      }
    }
  } catch (error) { /* keep the default look */ }
}

// The viewing angle of a 3D plot as shown in the app now (the user may
// have turned it); undefined for a 2D plot or if the plot is not found
function shownCamera(index) {
  try {
    const key = PAGE_KEYS[index];
    if (!key) return undefined;
    const plot = window.parent.document.querySelector(
      ".st-key-" + key + " .js-plotly-plot");
    const scene = plot && plot._fullLayout && plot._fullLayout.scene;
    if (!scene) return undefined;
    return scene._scene ? scene._scene.getCamera() : scene.camera;
  } catch (error) { return undefined; }
}

// A 2D plot: set the axes so that one unit is equally long on both axes in
// the saved image. The legends and texts have fixed pixel sizes, so the
// drawing area's shape depends on the image size: draw the figure once,
// off screen, at that size and measure it. The axes then cover the data
// extent (layout.meta.extent) with 5 % margin, as visual.axis_ranges does.
async function setEqualScales(plotly, figure) {
  const extent = figure.layout && figure.layout.meta && figure.layout.meta.extent;
  if (!extent || figure.layout.scene) return;  // 3D plots keep their own axes
  const page = window.parent.document;  // where plotly.js can measure text
  const holder = page.createElement("div");
  holder.style.cssText = "position: absolute; left: -10000px; top: 0;";
  page.body.appendChild(holder);
  try {
    const layout = Object.assign({}, figure.layout,
                                 {width: WIDTH, height: HEIGHT, autosize: false});
    await plotly.newPlot(holder, figure.data, layout, {staticPlot: true});
    const area = holder._fullLayout._size;
    const ratio = area.w / area.h;
    const [xMin, xMax, yMin, yMax] = extent;
    const halfY = Math.max((yMax - yMin) / 2, (xMax - xMin) / 2 / ratio) * 1.05;
    const halfX = halfY * ratio;
    const xMid = (xMin + xMax) / 2;
    const yMid = (yMin + yMax) / 2;
    figure.layout.xaxis = Object.assign({}, figure.layout.xaxis,
                                        {range: [xMid - halfX, xMid + halfX]});
    figure.layout.yaxis = Object.assign({}, figure.layout.yaxis,
                                        {range: [yMid - halfY, yMid + halfY]});
  } finally {
    plotly.purge(holder);
    holder.remove();
  }
}

async function saveImage(button) {
  const plotly = pagePlotly();
  if (!plotly) {
    message.textContent = "The image cannot be made here. " + CAMERA_HINT;
    return;
  }
  const index = Number(button.dataset.plot);
  // A fresh copy each time: plotly.js adds its own entries to a figure
  const figure = JSON.parse(JSON.stringify(FIGURES[index]));
  const camera = shownCamera(index);
  if (camera && figure.layout && figure.layout.scene) {
    figure.layout.scene.camera = JSON.parse(JSON.stringify(camera));
  }
  message.textContent = "";
  try {
    await setEqualScales(plotly, figure);
    await plotly.downloadImage(figure, {
      format: button.dataset.format, width: WIDTH, height: HEIGHT, scale: SCALE,
      filename: FILE_NAMES[index],
    });
  } catch (error) {
    message.textContent = "The image could not be made. " + CAMERA_HINT;
  }
}

for (const button of document.querySelectorAll("button")) {
  button.addEventListener("click", () => saveImage(button));
}
copyAppFonts();
matchAppStyle();
</script>
</body>
</html>
"""
