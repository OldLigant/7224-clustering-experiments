"""Information-theoretic and pair-counting clustering comparison measures.

Implements the measures studied in:
    Vinh, N. X., Epps, J., & Bailey, J. (2010). Information Theoretic Measures
    for Clusterings Comparison: Variants, Properties, Normalization and
    Correction for Chance. JMLR, 11(95), 2837-2854.

All entropies and mutual information use natural logarithms (nats), matching
Section 4.2 (e.g., max MI = ln(10) ≈ 2.3) and Figures 1-3 of the paper.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.special import gammaln

METRIC_NAMES = ("MI", "NMI_max", "AMI_max", "VI", "NID", "RI", "ARI")


class EMICache:
    """Exact Expected Mutual Information E{I(U, V)} under the permutation model.

    Uses Eq. (2) of Vinh et al. (2010) computed in log-space via scipy's
    gammaln to avoid factorial overflow for large N (e.g. N = 1000).
    Memoizes unique cell marginal pairs (a_i, b_j) in a symmetric lookup table.
    """

    def __init__(self, n_samples: int) -> None:
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        self.N = int(n_samples)
        # _lgamma[k] = ln(k!) = gammaln(k + 1)
        self._lgamma = gammaln(np.arange(self.N + 1, dtype=np.float64) + 1.0)
        self._table = np.full((self.N + 1, self.N + 1), np.nan, dtype=np.float64)

    def _cell_emi(self, ai: int, bj: int) -> float:
        """Expected contribution to I(U, V) from a single cell with marginals ai, bj."""
        if ai <= 0 or bj <= 0:
            return 0.0
        cached = self._table[ai, bj]
        if not math.isnan(cached):
            return float(cached)

        N = self.N
        start = max(1, ai + bj - N)
        end = min(ai, bj)
        if start > end:
            val = 0.0
        else:
            nij = np.arange(start, end + 1, dtype=np.int64)
            lg = self._lgamma
            log_const = lg[ai] + lg[bj] + lg[N - ai] + lg[N - bj] - lg[N]
            log_p = (
                log_const
                - lg[nij]
                - lg[ai - nij]
                - lg[bj - nij]
                - lg[N - ai - bj + nij]
            )
            nij_f = nij.astype(np.float64)
            term = (nij_f / N) * np.log((N * nij_f) / (float(ai) * float(bj))) * np.exp(log_p)
            val = float(np.sum(term))

        self._table[ai, bj] = val
        self._table[bj, ai] = val
        return val

    def emi_from_unique(
        self,
        a_vals: np.ndarray,
        a_cnts: np.ndarray,
        b_vals: np.ndarray,
        b_cnts: np.ndarray,
    ) -> float:
        """Compute E{I(U, V)} from pre-aggregated positive marginal counts."""
        if len(a_vals) == 0 or len(b_vals) == 0:
            return 0.0
        sub = self._table[a_vals[:, None], b_vals[None, :]]
        if np.isnan(sub).any():
            for ai in a_vals:
                ai_int = int(ai)
                for bj in b_vals:
                    bj_int = int(bj)
                    if math.isnan(self._table[ai_int, bj_int]):
                        self._cell_emi(ai_int, bj_int)
            sub = self._table[a_vals[:, None], b_vals[None, :]]
        return float(np.sum((a_cnts[:, None] * b_cnts[None, :]) * sub))

    def emi(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute exact E{I(U, V)} given marginal cluster-size vectors a and b."""
        a_pos = np.asarray(a, dtype=np.int64)
        b_pos = np.asarray(b, dtype=np.int64)
        a_pos = a_pos[a_pos > 0]
        b_pos = b_pos[b_pos > 0]
        if int(a_pos.sum()) != self.N or int(b_pos.sum()) != self.N:
            raise ValueError(
                f"Marginals must sum to N={self.N}, got {a_pos.sum()} and {b_pos.sum()}"
            )
        a_vals, a_cnts = np.unique(a_pos, return_counts=True)
        b_vals, b_cnts = np.unique(b_pos, return_counts=True)
        return self.emi_from_unique(a_vals, a_cnts, b_vals, b_cnts)


def _relabel_contiguous(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Map arbitrary labels to contiguous integers 0..K-1."""
    _, inv = np.unique(labels, return_inverse=True)
    n_clusters = int(inv.max()) + 1 if inv.size > 0 else 0
    return inv.astype(np.int64, copy=False), n_clusters


def _entropy_from_counts(counts: np.ndarray, N: int) -> float:
    pos = counts[counts > 0].astype(np.float64)
    p = pos / float(N)
    return float(-np.sum(p * np.log(p)))


def _metrics_from_cm_and_marginals(
    cm: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    H_u: float,
    H_v: float,
    A_pairs: float,
    B_pairs: float,
    N: int,
    emi: float,
) -> dict[str, float]:
    """Core metric computation given contingency matrix and precomputed marginals."""
    rows, cols = np.nonzero(cm)
    nij = cm[rows, cols].astype(np.float64)
    p_ij = nij / float(N)

    # Joint entropy and Mutual Information
    H_uv = float(-np.sum(p_ij * np.log(p_ij)))
    denom_ab = a[rows].astype(np.float64) * b[cols].astype(np.float64)
    mi = float(np.sum(p_ij * np.log((float(N) * nij) / denom_ab)))
    if mi < 0.0:
        mi = 0.0

    # NMI_max and NID = d_max = 1 - NMI_max
    max_H = max(H_u, H_v)
    if max_H == 0.0:
        nmi_max = 1.0
        nid = 0.0
    else:
        nmi_max = min(1.0, mi / max_H)
        nid = max(0.0, 1.0 - nmi_max)

    # Normalized VI: d_joint = 1 - I(U, V) / H(U, V) = VI(U, V) / H(U, V)
    if H_uv == 0.0:
        vi_norm = 0.0
    else:
        vi_norm = max(0.0, min(1.0, 1.0 - mi / H_uv))

    # AMI_max (Eq. 3 / Table 2)
    if max_H == 0.0:
        ami_max = 1.0
    else:
        denom_ami = max_H - emi
        if abs(denom_ami) < 1e-15:
            ami_max = 1.0 if abs(mi - emi) < 1e-15 else 0.0
        else:
            ami_max = (mi - emi) / denom_ami

    # Pair-counting: RI and ARI (Section 2, p. 2839)
    # Cast to float64 before multiplying to prevent integer overflow on Windows.
    M_pairs = float(N) * float(N - 1) / 2.0
    if M_pairs == 0.0:
        ri = 1.0
        ari = 1.0
    else:
        T_pairs = float(np.sum(nij * (nij - 1.0) / 2.0))
        N11 = T_pairs
        N01 = A_pairs - T_pairs
        N10 = B_pairs - T_pairs
        N00 = M_pairs - A_pairs - B_pairs + T_pairs

        ri = (N00 + N11) / M_pairs
        denom_ari = (N00 + N01) * (N01 + N11) + (N00 + N10) * (N10 + N11)
        if denom_ari == 0.0:
            ari = 1.0 if (N00 + N11) == M_pairs else 0.0
        else:
            ari = 2.0 * (N00 * N11 - N01 * N10) / denom_ari

    return {
        "MI": mi,
        "NMI_max": nmi_max,
        "AMI_max": ami_max,
        "VI": vi_norm,
        "NID": nid,
        "RI": ri,
        "ARI": ari,
    }


def compute_all_metrics(
    u: np.ndarray,
    v: np.ndarray,
    n_clusters_u: int | None = None,
    n_clusters_v: int | None = None,
    emi_cache: EMICache | None = None,
) -> dict[str, float]:
    """Compute MI, NMI_max, AMI_max, normalized VI (d_joint), NID (d_max), RI, and ARI."""
    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    if u_arr.shape != v_arr.shape or u_arr.ndim != 1:
        raise ValueError("u and v must be 1D arrays of identical length")
    N = int(u_arr.size)

    if n_clusters_u is None:
        u_idx, R = _relabel_contiguous(u_arr)
    else:
        u_idx = u_arr.astype(np.int64, copy=False)
        R = int(n_clusters_u)

    if n_clusters_v is None:
        v_idx, C = _relabel_contiguous(v_arr)
    else:
        v_idx = v_arr.astype(np.int64, copy=False)
        C = int(n_clusters_v)

    cm = np.bincount(u_idx * C + v_idx, minlength=R * C).reshape(R, C)
    a = cm.sum(axis=1)
    b = cm.sum(axis=0)

    H_u = _entropy_from_counts(a, N)
    H_v = _entropy_from_counts(b, N)
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    A_pairs = float(np.sum(af * (af - 1.0) / 2.0))
    B_pairs = float(np.sum(bf * (bf - 1.0) / 2.0))

    if emi_cache is None:
        emi_cache = EMICache(N)
    emi = emi_cache.emi(a, b)

    return _metrics_from_cm_and_marginals(
        cm=cm,
        a=a,
        b=b,
        H_u=H_u,
        H_v=H_v,
        A_pairs=A_pairs,
        B_pairs=B_pairs,
        N=N,
        emi=emi,
    )


def evaluate_against_reference(
    u_ref: np.ndarray,
    candidates: np.ndarray,
    n_clusters_ref: int | None = None,
    n_clusters_cand: int | None = None,
    emi_cache: EMICache | None = None,
    metric_keys: tuple[str, ...] = ("MI", "NMI_max", "AMI_max", "VI", "RI", "ARI"),
) -> dict[str, np.ndarray]:
    """Fast batch evaluation of many candidate clusterings against one reference U."""
    u_ref = np.asarray(u_ref)
    candidates = np.asarray(candidates)
    n_trials, N = candidates.shape
    if u_ref.size != N:
        raise ValueError("Reference and candidate clusterings must share the same N")

    if n_clusters_ref is None:
        u_idx, R = _relabel_contiguous(u_ref)
    else:
        u_idx = u_ref.astype(np.int64, copy=False)
        R = int(n_clusters_ref)

    if n_clusters_cand is None:
        C = int(candidates.max()) + 1
    else:
        C = int(n_clusters_cand)

    if emi_cache is None:
        emi_cache = EMICache(N)

    a = np.bincount(u_idx, minlength=R)
    H_u = _entropy_from_counts(a, N)
    af = a.astype(np.float64)
    A_pairs = float(np.sum(af * (af - 1.0) / 2.0))
    a_pos = a[a > 0]
    a_vals, a_cnts = np.unique(a_pos, return_counts=True)

    results = {k: np.empty(n_trials, dtype=np.float64) for k in metric_keys}
    need_ami = "AMI_max" in metric_keys

    u_offset = u_idx * C
    for t in range(n_trials):
        v_idx = candidates[t].astype(np.int64, copy=False)
        cm = np.bincount(u_offset + v_idx, minlength=R * C).reshape(R, C)
        b = cm.sum(axis=0)
        H_v = _entropy_from_counts(b, N)
        bf = b.astype(np.float64)
        B_pairs = float(np.sum(bf * (bf - 1.0) / 2.0))

        if need_ami:
            b_pos = b[b > 0]
            b_vals, b_cnts = np.unique(b_pos, return_counts=True)
            emi = emi_cache.emi_from_unique(a_vals, a_cnts, b_vals, b_cnts)
        else:
            emi = 0.0

        m = _metrics_from_cm_and_marginals(
            cm=cm,
            a=a,
            b=b,
            H_u=H_u,
            H_v=H_v,
            A_pairs=A_pairs,
            B_pairs=B_pairs,
            N=N,
            emi=emi,
        )
        for k in metric_keys:
            results[k][t] = m[k]

    return results


def pairwise_metrics(
    clusterings: np.ndarray,
    n_clusters: int | None = None,
    emi_cache: EMICache | None = None,
    metric_keys: tuple[str, ...] = ("MI", "NMI_max", "AMI_max", "VI", "RI", "ARI"),
) -> dict[str, np.ndarray]:
    """Compute selected metrics across all B*(B-1)/2 pairs of clusterings."""
    clusterings = np.asarray(clusterings)
    B, N = clusterings.shape
    if B < 2:
        raise ValueError("Need at least 2 clusterings for pairwise evaluation")

    if n_clusters is None:
        K = int(clusterings.max()) + 1
    else:
        K = int(n_clusters)

    if emi_cache is None:
        emi_cache = EMICache(N)

    # Precompute marginals, entropies, pair counts, and unique marginals per clustering
    c_idx = clusterings.astype(np.int64, copy=False)
    marginals = []
    entropies = np.empty(B, dtype=np.float64)
    pair_counts = np.empty(B, dtype=np.float64)
    uniq_vals = []
    uniq_cnts = []

    for i in range(B):
        cnt = np.bincount(c_idx[i], minlength=K)
        marginals.append(cnt)
        entropies[i] = _entropy_from_counts(cnt, N)
        cf = cnt.astype(np.float64)
        pair_counts[i] = float(np.sum(cf * (cf - 1.0) / 2.0))
        pos = cnt[cnt > 0]
        vals, cnts = np.unique(pos, return_counts=True)
        uniq_vals.append(vals)
        uniq_cnts.append(cnts)

    n_pairs = B * (B - 1) // 2
    results = {k: np.empty(n_pairs, dtype=np.float64) for k in metric_keys}
    need_ami = "AMI_max" in metric_keys

    idx = 0
    for i in range(B - 1):
        ui_offset = c_idx[i] * K
        a = marginals[i]
        H_u = float(entropies[i])
        A_pairs = float(pair_counts[i])
        av, ac = uniq_vals[i], uniq_cnts[i]

        for j in range(i + 1, B):
            cm = np.bincount(ui_offset + c_idx[j], minlength=K * K).reshape(K, K)
            emi = (
                emi_cache.emi_from_unique(av, ac, uniq_vals[j], uniq_cnts[j])
                if need_ami
                else 0.0
            )
            m = _metrics_from_cm_and_marginals(
                cm=cm,
                a=a,
                b=marginals[j],
                H_u=H_u,
                H_v=float(entropies[j]),
                A_pairs=A_pairs,
                B_pairs=float(pair_counts[j]),
                N=N,
                emi=emi,
            )
            for k in metric_keys:
                results[k][idx] = m[k]
            idx += 1

    return results


def consensus_index(
    clusterings: np.ndarray,
    K: int | None = None,
    emi_cache: EMICache | None = None,
    metric_keys: tuple[str, ...] = ("MI", "NMI_max", "AMI_max", "VI", "ARI", "RI"),
) -> dict[str, tuple[float, float]]:
    """Compute Consensus Index (mean, std) across all B*(B-1)/2 pairs (Section 4)."""
    pair_vals = pairwise_metrics(
        clusterings=clusterings,
        n_clusters=K,
        emi_cache=emi_cache,
        metric_keys=metric_keys,
    )
    return {
        k: (float(np.mean(vals)), float(np.std(vals, ddof=1)))
        for k, vals in pair_vals.items()
    }


def theorem7_bounds(a: np.ndarray, b: np.ndarray, N: int | None = None) -> tuple[float, float]:
    """Compute the tight and simple upper bounds of Theorem 7, Eq. (4).

    Returns:
        (tight_bound, simple_bound)
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    a_arr = a_arr[a_arr > 0]
    b_arr = b_arr[b_arr > 0]
    if N is None:
        N = int(round(a_arr.sum()))
    if N <= 1:
        return 0.0, 0.0

    R = len(a_arr)
    C = len(b_arr)

    ab = np.outer(a_arr, b_arr)
    weights = ab / (float(N) ** 2)
    inner = (
        float(N) * np.outer(a_arr - 1.0, b_arr - 1.0) / ((float(N) - 1.0) * ab)
        + float(N) / ab
    )
    tight_bound = float(np.sum(weights * np.log(inner)))
    simple_bound = float(np.log((float(N) + R * C - R - C) / (float(N) - 1.0)))
    return tight_bound, simple_bound


def verify_metrics() -> None:
    """Self-test against scikit-learn and Section 4.2 exact numerical results."""
    from sklearn.metrics.cluster import (
        adjusted_mutual_info_score,
        adjusted_rand_score,
        mutual_info_score,
        rand_score,
    )

    rng = np.random.default_rng(12345)
    for N, R, C in [(15, 3, 4), (60, 4, 6), (100, 10, 15), (250, 12, 8)]:
        u = rng.integers(0, R, size=N)
        v = rng.integers(0, C, size=N)
        res = compute_all_metrics(u, v)

        mi_sk = mutual_info_score(u, v)
        ami_sk = adjusted_mutual_info_score(u, v, average_method="max")
        ri_sk = rand_score(u, v)
        ari_sk = adjusted_rand_score(u, v)

        assert np.isclose(res["MI"], mi_sk, atol=1e-12), (res["MI"], mi_sk)
        assert np.isclose(res["AMI_max"], ami_sk, atol=1e-12), (res["AMI_max"], ami_sk)
        assert np.isclose(res["RI"], ri_sk, atol=1e-12), (res["RI"], ri_sk)
        assert np.isclose(res["ARI"], ari_sk, atol=1e-12), (res["ARI"], ari_sk)

    # Identical clusterings edge case (including single-cluster degenerate case)
    for u_edge in [np.zeros(20, dtype=int), np.repeat(np.arange(4), 5)]:
        res_id = compute_all_metrics(u_edge, u_edge)
        assert np.isclose(res_id["AMI_max"], 1.0, atol=1e-12)
        assert np.isclose(res_id["ARI"], 1.0, atol=1e-12)
        assert np.isclose(res_id["VI"], 0.0, atol=1e-12)
        assert np.isclose(res_id["NID"], 0.0, atol=1e-12)

    # Verify Section 4.2 numerical example (p. 2846-2847)
    a_100 = np.array([10] * 10, dtype=np.int64)
    b_100 = np.array([2, 4, 6, 8, 10, 10, 12, 14, 16, 18], dtype=np.int64)
    emi_100 = EMICache(100).emi(a_100, b_100)
    b1_100, b2_100 = theorem7_bounds(a_100, b_100, N=100)
    assert round(emi_100, 4) == 0.4618, f"Expected 0.4618, got {emi_100:.6f}"
    assert round(b1_100, 4) == 0.5584, f"Expected 0.5584, got {b1_100:.6f}"
    assert round(b2_100, 4) == 0.5978, f"Expected 0.5978, got {b2_100:.6f}"

    a_1000 = a_100 * 10
    b_1000 = b_100 * 10
    b1_1000, b2_1000 = theorem7_bounds(a_1000, b_1000, N=1000)
    assert round(b1_1000, 4) == 0.0764, f"Expected 0.0764, got {b1_1000:.6f}"
    assert round(b2_1000, 4) == 0.0780, f"Expected 0.0780, got {b2_1000:.6f}"

    print(
        "verify_metrics() PASSED: exact match with scikit-learn (atol=1e-12) "
        "and Section 4.2 (N=100: EMI=0.4618, bounds=0.5584/0.5978; "
        "N=1000: bounds=0.0764/0.0780)."
    )


if __name__ == "__main__":
    verify_metrics()
