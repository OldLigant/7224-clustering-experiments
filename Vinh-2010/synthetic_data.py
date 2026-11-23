"""Synthetic data generators for reproducing Vinh, Epps & Bailey (2010) Section 4.

Includes:
1. Random partitional clusterings with exact K non-empty clusters (Section 4, Figs. 1-2).
2. Monti et al. (2003) synthetic benchmark datasets listed in Table 4 & Fig. 3:
   - Gaussian3  (3 classes,  N=60,  P=600)
   - Gaussian5  (5 classes,  N=500, P=2)
   - Simulated4 (4 classes,  N=40,  P=600)
   - Simulated6 (6 classes,  N=60,  P=600)
"""

from __future__ import annotations

from typing import Any
import numpy as np


def generate_random_clusterings(
    N: int,
    K: int,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n_samples random clusterings of N points with EXACTLY K non-empty clusters.

    Matches Section 4 (Example 2, p. 2845):
        'randomly assign each data point into one of the K clusters with equal
        probability and check to ensure that the final clustering contains
        exactly K clusters.'
    """
    if K < 1 or K > N:
        raise ValueError(f"K={K} must satisfy 1 <= K <= N={N}")

    out = np.empty((n_samples, N), dtype=np.int64)
    filled = 0
    while filled < n_samples:
        remaining = n_samples - filled
        batch_size = max(remaining, int(np.ceil(remaining * 1.3)) + 8)
        cand = rng.integers(0, K, size=(batch_size, N), dtype=np.int64)
        # Check whether each row contains all K labels 0..K-1
        has_all = np.all(
            np.any(cand[:, :, None] == np.arange(K)[None, None, :], axis=1),
            axis=1,
        )
        valid = cand[has_all]
        take = min(remaining, valid.shape[0])
        if take > 0:
            out[filled : filled + take] = valid[:take]
            filled += take
    return out


def _standardize_genes(X: np.ndarray) -> np.ndarray:
    """Standardize each feature/gene column to zero mean and unit variance."""
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, ddof=1, keepdims=True)
    std = np.where(std > 1e-12, std, 1.0)
    return (X - mean) / std


def make_gaussian3(seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Monti et al. (2003) Gaussian3: 3 classes, N=60 samples, P=600 genes.

    Each of the 3 clusters (20 samples each) has 200 uniquely up-regulated
    marker genes (600 genes total).
    """
    rng = np.random.default_rng(seed)
    n_per_class = 20
    K = 3
    N = n_per_class * K
    P = 600
    block_size = 200

    X = rng.normal(0.0, 1.0, size=(N, P))
    y = np.repeat(np.arange(K, dtype=np.int64), n_per_class)
    for k in range(K):
        row_slice = slice(k * n_per_class, (k + 1) * n_per_class)
        col_slice = slice(k * block_size, (k + 1) * block_size)
        X[row_slice, col_slice] += 1.5

    X = _standardize_genes(X)
    meta = {
        "name": "Gaussian3",
        "K_true": 3,
        "N": N,
        "P": P,
        "cluster_sizes": [20, 20, 20],
        "seed": seed,
    }
    return X, y, meta


def make_gaussian5(
    seed: int = 42,
    lam: float = 2.0,
    sigma: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Monti et al. (2003) Gaussian5: 5 classes, N=500 samples, P=2 features.

    Five bivariate Gaussians with covariance sigma^2 * I_2 (0.25 * I_2):
    4 outer centers on the corners of a square of side 2*lam (or +-lam)
    plus 1 central cluster at (0, 0). Here corners at (+-lam, +-lam) match
    Monti's clear-yet-overlapping 2D square + center geometry.
    """
    rng = np.random.default_rng(seed)
    n_per_class = 100
    centers = np.array(
        [
            [0.0, 0.0],
            [lam, lam],
            [lam, -lam],
            [-lam, lam],
            [-lam, -lam],
        ],
        dtype=np.float64,
    )
    K = len(centers)
    N = K * n_per_class
    X_parts = [rng.normal(loc=c, scale=sigma, size=(n_per_class, 2)) for c in centers]
    X = np.vstack(X_parts)
    y = np.repeat(np.arange(K, dtype=np.int64), n_per_class)

    meta = {
        "name": "Gaussian5",
        "K_true": 5,
        "N": N,
        "P": 2,
        "cluster_sizes": [n_per_class] * K,
        "lambda": lam,
        "sigma": sigma,
        "seed": seed,
    }
    return X, y, meta


def _generate_simulated6_raw(seed: int = 42) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Generate unstandardized Simulated6 matrix and labels.

    Monti et al. (2003): 60 samples across 6 classes of sizes [8, 12, 10, 15, 5, 10],
    600 genes = 6 blocks of 50 marker genes (decreasing sharpness) + 300 noise genes.
    """
    rng = np.random.default_rng(seed)
    sizes = [8, 12, 10, 15, 5, 10]
    K = 6
    N = sum(sizes)
    P = 600
    marker_per_class = 50
    # Decreasing differential expression sharpness across the 6 clusters:
    # clusters 0 & 1 are the two sharpest clusters removed to form Simulated4.
    signal_means = [8.0, 7.0, 6.0, 5.5, 5.2, 5.0]

    X = rng.normal(0.0, 1.0, size=(N, P))
    y = np.concatenate([np.full(s, k, dtype=np.int64) for k, s in enumerate(sizes)])

    row_start = 0
    for k, sz in enumerate(sizes):
        col_start = k * marker_per_class
        X[row_start : row_start + sz, col_start : col_start + marker_per_class] += signal_means[k]
        row_start += sz

    return X, y, sizes


def make_simulated6(seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Monti et al. (2003) Simulated6: 6 classes, N=60 samples, P=600 genes."""
    X_raw, y, sizes = _generate_simulated6_raw(seed=seed)
    X = _standardize_genes(X_raw)
    meta = {
        "name": "Simulated6",
        "K_true": 6,
        "N": int(X.shape[0]),
        "P": int(X.shape[1]),
        "cluster_sizes": sizes,
        "seed": seed,
    }
    return X, y, meta


def make_simulated4(seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Monti et al. (2003) Simulated4: 4 classes, N=40 samples, P=600 genes.

    Formed from Simulated6 by removing the two sharpest clusters (sizes 8 and 12),
    retaining sizes [10, 15, 5, 10] across all 600 genes.
    """
    X_raw, y_raw, sizes = _generate_simulated6_raw(seed=seed)
    keep_mask = y_raw >= 2
    X = _standardize_genes(X_raw[keep_mask])
    y = y_raw[keep_mask] - 2
    meta = {
        "name": "Simulated4",
        "K_true": 4,
        "N": int(X.shape[0]),
        "P": int(X.shape[1]),
        "cluster_sizes": sizes[2:],
        "seed": seed,
    }
    return X, y, meta


def get_synthetic_datasets(seed: int = 42) -> list[tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
    """Return the 4 synthetic datasets from Vinh et al. (2010) Table 4."""
    return [
        make_gaussian3(seed=seed),
        make_gaussian5(seed=seed),
        make_simulated4(seed=seed),
        make_simulated6(seed=seed),
    ]
