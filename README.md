# K-Means clustering demo

This project demonstrates **K-Means clustering** using scikit-learn on **two-dimensional** data. It includes a reproducible sample dataset, small reusable helpers for fitting and evaluation, a command-line example, and a **Streamlit** web app for interactive exploration.

## What is K-Means?

K-Means partitions points into **k** groups by:

1. Placing **k** centroids (cluster centers).
2. Assigning each point to the nearest centroid.
3. Moving each centroid to the mean of its assigned points.
4. Repeating until assignments stabilize.

You choose **k** (number of clusters). The algorithm finds a local minimum of **inertia** (within-cluster sum of squared distances to centroids).

## Dataset

### Bundled file: `data/sample_clusters.csv`

| Column | Description |
|--------|-------------|
| `feature_1` | First coordinate (float). |
| `feature_2` | Second coordinate (float). |
| `true_cluster` | Integer label of the synthetic blob each point came from (0-based). Useful for visual comparison only—**K-Means cluster IDs are arbitrary** and may not match these numbers. |

The CSV is produced by `generate_sample_data.py`: it uses `sklearn.datasets.make_blobs` (four Gaussian blobs in 2D), applies a fixed random seed for reproducibility, then rotates the cloud slightly so axes are not perfectly aligned with the blobs.

### Other data sources in the app

- **Synthetic (make_blobs)** — generates data in memory with sliders (sample size, number of centers, spread, seed).
- **Upload CSV** — any CSV with **at least two numeric columns**; you choose which columns map to the X and Y axes.

## Project layout

| File | Purpose |
|------|---------|
| `requirements.txt` | Python dependencies (Streamlit, scikit-learn, pandas, NumPy, Plotly). |
| `data/sample_clusters.csv` | Saved sample data (regenerate with the script below). |
| `generate_sample_data.py` | Writes `data/sample_clusters.csv` with fixed parameters and seed. |
| `kmeans_utils.py` | `run_kmeans()` (fit, labels, inertia, silhouette), `elbow_curve()` (inertia vs k). |
| `kmeans_example.py` | Short CLI script: loads the CSV, fits k=4, prints metrics and elbow table. |
| `app.py` | Streamlit UI: data source, column mapping, k, plots, metrics. |

## Setup

```bash
cd KMeans
python -m venv venv
```

**Windows (PowerShell):** `.\venv\Scripts\activate`  
**macOS/Linux:** `source venv/bin/activate`

```bash
pip install -r requirements.txt
```

### Generate the sample CSV (if missing)

```bash
python generate_sample_data.py
```

## Run the command-line example

```bash
python kmeans_example.py
```

This prints **inertia**, **silhouette score** (for k ≥ 2), a note about `true_cluster`, and an **elbow** table (inertia for k = 1 … 10).

## Run the Streamlit application

```bash
streamlit run app.py
```

The app opens in your browser (default URL shown in the terminal).

### Using the UI

- **Sidebar → Data**
  - **Bundled sample CSV** — uses `data/sample_clusters.csv`.
  - **Synthetic** — new blob data each time you change sliders; includes `true_cluster` for comparison plots.
  - **Upload CSV** — bring your own file; select two numeric columns for the scatter plot.
- **Sidebar → Columns** — pick X and Y from numeric columns.
- **Sidebar → Model**
  - **Number of clusters (k)** — how many groups K-Means should find.
  - **K-Means random seed** — reproducible centroid initialization.
  - **Show true labels** — second scatter (only if `true_cluster` exists).
  - **Show cluster centers** — marks fitted centroids on the main plot.
  - **Show elbow chart** — inertia vs k up to a chosen maximum k.

### Main views

- **Cluster assignments** — points colored by **predicted** cluster; optional **centroids** (black crosses).
- **Ground truth** — when available, points colored by `true_cluster` (same spatial data, different coloring).
- **Metrics** — sample count, k, **inertia**, **silhouette** (higher is generally better separation for this metric; interpret with domain knowledge).
- **Elbow method** — plot of inertia vs k; the “elbow” is where adding clusters yields diminishing returns (informal rule of thumb, not a proof of optimal k).

## Metrics (short)

| Metric | Meaning |
|--------|---------|
| **Inertia** | Sum of squared distances from each point to its assigned centroid. Lower is tighter clusters; always decreases as k increases. |
| **Silhouette score** | How well-separated clusters are (roughly −1 to 1). Requires k ≥ 2 and at least two distinct labels in the result. |
| **Elbow** | Visual aid for picking k using inertia; no single automatic threshold. |

## Requirements

- Python 3.10+ recommended (uses type hints and modern syntax).
- See `requirements.txt` for package versions.

---

This README describes the current codebase and how to run it end to end. For a deeper treatment of K-Means theory and limitations (scaling, non-spherical clusters, choice of k), refer to scikit-learn’s [K-Means documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) and your preferred machine learning text.
