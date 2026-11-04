from typing import List, Sequence, Tuple

import numpy as np

from preprocess import ZScoreNormalizer


def generate_synthetic_multiview_data(
    n_samples: int = 300,
    view_dims: Sequence[int] = (64, 96, 128),
    num_clusters: int = 5,
    cluster_std: float = 0.6,
    random_state: int = 42,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Generate a small synthetic multi-view clustering dataset for the demo."""
    rng = np.random.default_rng(random_state)
    latent_dim = min(16, max(4, min(view_dims) // 2))

    labels = np.repeat(
        np.arange(num_clusters),
        int(np.ceil(n_samples / num_clusters)),
    )[:n_samples]
    rng.shuffle(labels)

    shared_centers = rng.normal(0.0, 3.0, size=(num_clusters, latent_dim))
    datasets: List[np.ndarray] = []
    for dim in view_dims:
        projection = rng.normal(0.0, 1.0 / np.sqrt(latent_dim), size=(latent_dim, dim))
        noise = rng.normal(0.0, cluster_std, size=(n_samples, dim))
        features = shared_centers[labels] @ projection + noise
        features = ZScoreNormalizer().fit_transform(features.astype(np.float32))
        datasets.append(features.astype(np.float32))

    return datasets, labels.astype(np.int64)
