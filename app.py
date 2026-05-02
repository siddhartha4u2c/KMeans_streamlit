"""
Streamlit UI for K-Means clustering on the bundled sample dataset or your own CSV.

Run: streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import make_blobs

from kmeans_utils import elbow_curve, run_kmeans

SAMPLE_PATH = Path(__file__).resolve().parent / "data" / "sample_clusters.csv"

st.set_page_config(page_title="K-Means Demo", layout="wide")
st.title("K-Means clustering demo")
st.caption(
    "Fit scikit-learn KMeans on 2D data, explore cluster assignments, inertia, "
    "silhouette score, and the elbow curve."
)


@st.cache_data
def load_sample_csv() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)


def synthetic_data(n_samples: int, centers: int, cluster_std: float, seed: int) -> pd.DataFrame:
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=2,
        centers=centers,
        cluster_std=cluster_std,
        random_state=seed,
    )
    return pd.DataFrame(
        {
            "feature_1": X[:, 0],
            "feature_2": X[:, 1],
            "true_cluster": y,
        }
    )


with st.sidebar:
    st.header("Data")
    source = st.radio(
        "Source",
        ["Bundled sample CSV", "Synthetic (make_blobs)", "Upload CSV"],
        horizontal=False,
    )

    df: pd.DataFrame | None = None
    if source == "Bundled sample CSV":
        if not SAMPLE_PATH.is_file():
            st.error(
                f"Missing `{SAMPLE_PATH.name}`. Run `python generate_sample_data.py` first."
            )
            st.stop()
        df = load_sample_csv()
    elif source == "Synthetic (make_blobs)":
        n_samples = st.slider("Number of points", 50, 800, 300, 10)
        centers = st.slider("Number of blob centers (true groups)", 2, 8, 4)
        cluster_std = st.slider("Cluster spread (std)", 0.3, 3.0, 1.2, 0.1)
        seed = st.number_input("Random seed", 0, 9999, 42)
        df = synthetic_data(n_samples, centers, cluster_std, int(seed))
    else:
        up = st.file_uploader("CSV with two numeric columns", type=["csv"])
        if up is not None:
            df = pd.read_csv(up)
        else:
            st.info("Choose a CSV file below to load plots on the main page.")

    if df is None:
        pass
    else:
        st.subheader("Columns")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < 2:
            st.error("Need at least two numeric columns for 2D visualization.")
            st.stop()
        x_col = st.selectbox("X axis", numeric_cols, index=0)
        y_col = st.selectbox(
            "Y axis",
            [c for c in numeric_cols if c != x_col] or numeric_cols,
            index=0,
        )

        st.subheader("Model")
        k = st.slider("Number of clusters (k)", 2, min(15, max(2, len(df) // 5)), 4)
        random_state = st.number_input("K-Means random seed", 0, 9999, 42)
        show_true = st.checkbox(
            "Show true labels (if column exists)",
            value="true_cluster" in df.columns,
            disabled="true_cluster" not in df.columns,
        )
        show_centroids = st.checkbox("Show cluster centers", value=True)
        show_elbow = st.checkbox("Show elbow chart", value=True)
        k_max_elbow = st.slider("Elbow: max k", 3, 20, 10)


if df is None:
    st.warning(
        "No data loaded yet. In the **sidebar** (click **>** if it is hidden): either "
        "choose **Bundled sample CSV** or **Synthetic (make_blobs)**, or under "
        "**Upload CSV** select a `.csv` file with two numeric columns. "
        "Then scroll down on this page to see the charts."
    )
    st.stop()

# Prepare design matrix
plot_df = df.copy()
X = plot_df[[x_col, y_col]].to_numpy(dtype=float)

res = run_kmeans(X, n_clusters=k, random_state=int(random_state))
plot_df["cluster"] = res.labels.astype(str)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Samples", f"{len(plot_df)}")
c2.metric("k", k)
c3.metric("Inertia (within-cluster sum of squares)", f"{res.inertia:,.2f}")
if res.silhouette is not None:
    c4.metric("Silhouette score", f"{res.silhouette:.3f}")
else:
    c4.metric("Silhouette score", "—")

left, right = st.columns([1.1, 1.0])

with left:
    st.subheader("Cluster assignments")
    fig_scatter = px.scatter(
        plot_df,
        x=x_col,
        y=y_col,
        color="cluster",
        title="Points colored by K-Means label",
        opacity=0.85,
        height=520,
    )
    fig_scatter.update_traces(marker=dict(size=9, line=dict(width=0.4, color="white")))
    if show_centroids:
        centers = res.model.cluster_centers_
        fig_scatter.add_trace(
            go.Scatter(
                x=centers[:, 0],
                y=centers[:, 1],
                mode="markers",
                marker=dict(
                    symbol="x",
                    size=14,
                    line=dict(width=2, color="black"),
                    color="black",
                ),
                name="Centroids",
            )
        )
    st.plotly_chart(fig_scatter, use_container_width=True)

with right:
    if show_true and "true_cluster" in plot_df.columns:
        st.subheader("Ground truth (for synthetic / bundled data)")
        fig_true = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            color=plot_df["true_cluster"].astype(str),
            title="Points colored by true cluster id",
            opacity=0.85,
            height=520,
        )
        fig_true.update_traces(marker=dict(size=9, line=dict(width=0.4, color="white")))
        st.plotly_chart(fig_true, use_container_width=True)
    else:
        st.subheader("Ground truth")
        st.info(
            "Ground-truth labels appear when you use the bundled CSV or synthetic data "
            "(column `true_cluster`)."
        )

if show_elbow:
    st.subheader("Elbow method (inertia vs k)")
    k_elbow_max = min(k_max_elbow, max(2, len(df) // 3))
    ks, inertias = elbow_curve(
        X,
        k_min=1,
        k_max=max(k_elbow_max, 2),
        random_state=int(random_state),
    )
    fig_elbow = px.line(
        x=ks,
        y=inertias,
        markers=True,
        labels={"x": "k", "y": "Inertia"},
        title="Lower inertia is better, but with diminishing returns — look for the elbow",
        height=380,
    )
    st.plotly_chart(fig_elbow, use_container_width=True)

with st.expander("Preview data"):
    st.dataframe(plot_df.head(20), use_container_width=True)

st.markdown(
    "**How to run locally:** `pip install -r requirements.txt` then `streamlit run app.py`"
)
