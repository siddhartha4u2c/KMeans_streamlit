"""
Generate a reproducible 2D sample dataset with known cluster structure for K-Means demos.
Run: python generate_sample_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

RANDOM_STATE = 42
N_SAMPLES = 300
N_FEATURES = 2
CENTERS = 4
CLUSTER_STD = 1.2


def main() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    X, y_true = make_blobs(
        n_samples=N_SAMPLES,
        n_features=N_FEATURES,
        centers=CENTERS,
        cluster_std=CLUSTER_STD,
        random_state=RANDOM_STATE,
    )
    # Mild rotation so axes are not perfectly aligned (optional visual interest)
    theta = np.radians(25.0)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    X = X @ rot.T

    df = pd.DataFrame(
        {
            "feature_1": X[:, 0],
            "feature_2": X[:, 1],
            "true_cluster": y_true,
        }
    )
    out = Path(__file__).resolve().parent / "data" / "sample_clusters.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
