import math
from itertools import permutations
from typing import Iterable, List, Sequence, Tuple

import numpy as np


def _contingency_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    matrix = np.zeros((clusters.size, classes.size), dtype=np.int64)
    for i, cluster in enumerate(clusters):
        mask_pred = y_pred == cluster
        for j, cls in enumerate(classes):
            matrix[i, j] = np.sum(mask_pred & (y_true == cls))
    return matrix, clusters, classes


def _hungarian(cost: np.ndarray) -> List[Tuple[int, int]]:
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        row_ind, col_ind = linear_sum_assignment(cost)
        return list(zip(row_ind.tolist(), col_ind.tolist()))
    except Exception:
        pass
    n = cost.shape[0]
    m = cost.shape[1]
    size = max(n, m)
    padded = np.zeros((size, size))
    padded[:n, :m] = cost
    best_score = math.inf
    best_assignment: List[Tuple[int, int]] = []
    indices = list(range(size))
    if size <= 8:
        for perm in permutations(indices):
            score = sum(padded[row, perm[row]] for row in range(size))
            if score < best_score:
                best_score = score
                best_assignment = [(row, perm[row]) for row in range(size)]
    else:
        assigned_cols: List[int] = []
        assignment: List[Tuple[int, int]] = []
        for row in range(size):
            col = int(np.argmin(padded[row]))
            while col in assigned_cols:
                padded[row, col] = math.inf
                col = int(np.argmin(padded[row]))
            assigned_cols.append(col)
            assignment.append((row, col))
        best_assignment = assignment
    return [(r, c) for r, c in best_assignment if r < n and c < m]


def clustering_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    y_true_np = np.asarray(list(y_true))
    y_pred_np = np.asarray(list(y_pred))
    contingency, clusters, classes = _contingency_matrix(y_true_np, y_pred_np)
    cost = -contingency
    matches = _hungarian(cost)
    total = sum(contingency[row, col] for row, col in matches)
    return total / y_true_np.size


def purity_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    y_true_np = np.asarray(list(y_true))
    y_pred_np = np.asarray(list(y_pred))
    contingency, _, _ = _contingency_matrix(y_true_np, y_pred_np)
    return np.sum(np.max(contingency, axis=1)) / y_true_np.size


def normalized_mutual_info(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    y_true_np = np.asarray(list(y_true))
    y_pred_np = np.asarray(list(y_pred))
    contingency, _, _ = _contingency_matrix(y_true_np, y_pred_np)
    contingency = contingency.astype(float)
    contingency_sum = contingency.sum()
    if contingency_sum == 0:
        return 0.0
    pi = contingency.sum(axis=1)
    pj = contingency.sum(axis=0)
    log_fn = lambda x: math.log(x) if x > 0 else 0.0
    mutual_info = 0.0
    for i in range(contingency.shape[0]):
        for j in range(contingency.shape[1]):
            nij = contingency[i, j]
            if nij == 0:
                continue
            mutual_info += nij / contingency_sum * (
                log_fn(nij * contingency_sum) - log_fn(pi[i] * pj[j])
            )
    hi = -sum((pi_i / contingency_sum) * log_fn(pi_i / contingency_sum) for pi_i in pi if pi_i > 0)
    hj = -sum((pj_j / contingency_sum) * log_fn(pj_j / contingency_sum) for pj_j in pj if pj_j > 0)
    normalizer = (hi + hj) / 2
    if normalizer == 0:
        return 0.0
    return mutual_info / normalizer


def adjusted_rand_index(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    y_true_np = np.asarray(list(y_true))
    y_pred_np = np.asarray(list(y_pred))
    contingency, _, _ = _contingency_matrix(y_true_np, y_pred_np)
    n_samples = y_true_np.size
    sum_comb_c = sum(np.sum(row) * (np.sum(row) - 1) for row in contingency) / 2
    sum_comb_k = sum(np.sum(col) * (np.sum(col) - 1) for col in contingency.T) / 2
    sum_comb = sum(cell * (cell - 1) for cell in contingency.flatten()) / 2
    expected_index = sum_comb_c * sum_comb_k / max(n_samples * (n_samples - 1) / 2, 1e-12)
    max_index = (sum_comb_c + sum_comb_k) / 2
    denominator = max_index - expected_index
    if denominator == 0:
        return 0.0
    return (sum_comb - expected_index) / denominator
