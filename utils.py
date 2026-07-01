import numpy as np


def pairwise_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = np.sum(a**2, axis=1, keepdims=True)
    b_norm = np.sum(b**2, axis=1, keepdims=True)
    distances = a_norm + b_norm.T - 2 * np.dot(a, b.T)
    return np.maximum(distances, 0.0)
