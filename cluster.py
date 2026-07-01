import numpy as np

from utils import pairwise_distance


def _kmeans_plus_plus_init(x: np.ndarray, k: int) -> np.ndarray:

    n_samples = x.shape[0]
    centers = np.empty((k, x.shape[1]), dtype=x.dtype)

   
    idx = np.random.randint(n_samples)
    centers[0] = x[idx]

   
    closest_dist_sq = pairwise_distance(x, centers[0:1]).reshape(-1)

    for c in range(1, k):
        
        total = closest_dist_sq.sum()
        if not np.isfinite(total) or total <= 0:
            probs = np.full(n_samples, 1.0 / n_samples)
        else:
            probs = closest_dist_sq / total
            probs = np.clip(probs, 0.0, None)
            probs_sum = probs.sum()
            probs = np.full(n_samples, 1.0 / n_samples) if probs_sum <= 0 else probs / probs_sum

        
        idx = np.random.choice(n_samples, p=probs)
        centers[c] = x[idx]

        
        dist_sq = pairwise_distance(x, centers[c : c + 1]).reshape(-1)
        closest_dist_sq = np.minimum(closest_dist_sq, dist_sq)

    return centers


def simple_kmeans(x: np.ndarray, k: int, max_iter: int = 100, tol: float = 1e-4):
  
    n, _ = x.shape
    centers = _kmeans_plus_plus_init(x, k)
    labels = np.zeros(n, dtype=int)

    for _ in range(max_iter):
      
        distances = pairwise_distance(x, centers)
        new_labels = distances.argmin(axis=1)

     
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break

        labels = new_labels

     
        new_centers = centers.copy()
        for cluster_id in range(k):
            mask = labels == cluster_id
            new_centers[cluster_id] = x[mask].mean(axis=0) if mask.any() else x[np.random.randint(n)]

       
        shift = np.linalg.norm(new_centers - centers)
        centers = new_centers
        if shift < tol:
            break

    return labels, centers
