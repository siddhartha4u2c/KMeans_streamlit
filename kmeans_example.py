"""
Minimal example: load the sample dataset, fit K-Means, print metrics.

Run: python kmeans_example.py
"""

from pathlib import Path

import pandas as pd

from kmeans_utils import elbow_curve, run_kmeans

DATA = Path(__file__).resolve().parent / "data" / "sample_clusters.csv"


def main() -> None:
    df = pd.read_csv(DATA)
    X = df[["feature_1", "feature_2"]].to_numpy(dtype=float)

    k = 4
    print(f"Dataset: {DATA} ({len(df)} rows)")
    print(f"Fitting KMeans with k={k}\n")

    result = run_kmeans(X, n_clusters=k, random_state=42)
    print(f"Inertia:           {result.inertia:,.4f}")
    print(f"Silhouette score:  {result.silhouette:.4f}" if result.silhouette is not None else "Silhouette: n/a")
    if "true_cluster" in df.columns:
        print("(CSV includes `true_cluster` for comparison in the Streamlit app; label ids may differ from K-Means.)")

    ks, inertias = elbow_curve(X, k_min=1, k_max=10, random_state=42)
    print("\nElbow (k -> inertia):")
    for ki, inertia in zip(ks, inertias):
        print(f"  k={ki:2d}  inertia={inertia:,.2f}")


if __name__ == "__main__":
    main()
