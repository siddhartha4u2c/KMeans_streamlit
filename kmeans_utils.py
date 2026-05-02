"""K-Means helpers: fitting, metrics, and elbow curve computation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


@dataclass
class KMeansResult:
    labels: np.ndarray
    inertia: float
    silhouette: float | None
    model: KMeans


def get_xy(df: pd.DataFrame, col1: str = "feature_1", col2: str = "feature_2") -> np.ndarray:
    """Extract two numeric columns as an (n, 2) array."""
    return df[[col1, col2]].to_numpy(dtype=float)


def run_kmeans(
    X: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
    n_init: int = 10,
) -> KMeansResult:
    """Fit K-Means and return labels, inertia, and silhouette (if k >= 2)."""
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init,
    )
    labels = kmeans.fit_predict(X)
    sil: float | None = None
    if n_clusters >= 2 and len(np.unique(labels)) >= 2:
        sil = float(silhouette_score(X, labels))
    return KMeansResult(
        labels=labels,
        inertia=float(kmeans.inertia_),
        silhouette=sil,
        model=kmeans,
    )


def elbow_curve(
    X: np.ndarray,
    k_min: int = 1,
    k_max: int = 10,
    random_state: int = 42,
) -> tuple[list[int], list[float]]:
    """Return (k values, inertia values) for the elbow method."""
    ks = list(range(k_min, k_max + 1))
    inertias: list[float] = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        km.fit(X)
        inertias.append(float(km.inertia_))
    return ks, inertias
