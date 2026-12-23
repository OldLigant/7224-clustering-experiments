"""Metrics and exact contingency-table counters for Newman, Cantwell & Young (2020).

Implements:
    Newman, M. E. J., Cantwell, G. T., & Young, J. G. (2020).
    Improved mutual information measure for clustering (and community detection).
    Physical Review E, 101(4), 042304.

All information-theoretic quantities in this module use base-2 logarithms (bits),
matching Section IV of the paper (e.g., Zachary 0.788/0.670, 0.807/0.550; Wine 1.380/1.266).
Also includes cross-paper comparison metrics (NMI_sum, AMI_sum, ARI, VI_norm, SMI_2).
"""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from scipy.special import gammaln
from sklearn.metrics.cluster import adjusted_mutual_info_score, adjusted_rand_score

INV_LN2 = 1.0 / math.log(2.0)


def contingency_from_labels(r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Build compact R x S contingency table (dropping empty rows/columns)."""
    r_arr = np.asarray(r)
    s_arr = np.asarray(s)
    if r_arr.shape != s_arr.shape or r_arr.ndim != 1:
        raise ValueError("r and s must be 1D arrays of identical length")
    _, r_idx = np.unique(r_arr, return_inverse=True)
    _, s_idx = np.unique(s_arr, return_inverse=True)
    R = int(r_idx.max()) + 1
    S = int(s_idx.max()) + 1
    cm = np.bincount(r_idx * S + s_idx, minlength=R * S).reshape(R, S)
    cm = cm[cm.sum(axis=1) > 0][:, cm.sum(axis=0) > 0]
    return cm.astype(np.int64, copy=False)


def _positive_marginals(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    cm_arr = np.asarray(cm, dtype=np.int64)
    a = cm_arr.sum(axis=1)
    b = cm_arr.sum(axis=0)
    a = a[a > 0]
    b = b[b > 0]
    return a, b, int(cm_arr.sum())


def entropy_bits(counts: np.ndarray, n: int) -> float:
    c = np.asarray(counts, dtype=np.float64)
    c = c[c > 0.0]
    p = c / float(n)
    return float(-np.sum(p * np.log2(p)))


def mi_plugin_bits(cm: np.ndarray) -> float:
    """Standard plug-in Shannon mutual information I(r; s) in bits (Eq. 7)."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    n = int(cm_arr.sum())
    if n <= 0:
        return 0.0
    a = cm_arr.sum(axis=1).astype(np.float64)
    b = cm_arr.sum(axis=0).astype(np.float64)
    rows, cols = np.nonzero(cm_arr)
    nij = cm_arr[rows, cols].astype(np.float64)
    val = np.sum((nij / float(n)) * np.log2((float(n) * nij) / (a[rows] * b[cols])))
    return float(max(0.0, val))


def mi_exact_bits(cm: np.ndarray) -> float:
    """Exact finite-sample mutual information I_0(r; s) in bits (first term of Eq. 23).

    I_0 = (1/n) * log2( n! * prod c_{rs}! / (prod a_r! * prod b_s!) ).
    This matches the 'standard mutual information' values reported in Newman Section IV.
    """
    cm_arr = np.asarray(cm, dtype=np.int64)
    a, b, n = _positive_marginals(cm_arr)
    if n <= 0:
        return 0.0
    pos = cm_arr[cm_arr > 0]
    ln_val = (
        float(gammaln(n + 1.0))
        + float(np.sum(gammaln(pos + 1.0)))
        - float(np.sum(gammaln(a + 1.0)))
        - float(np.sum(gammaln(b + 1.0)))
    )
    return float(ln_val * INV_LN2 / float(n))


def exact_omega_2row(a: np.ndarray, b: np.ndarray) -> int:
    """Exact count Omega(a, b) of 2 x S (or R x 2) non-negative integer tables via DP."""
    a_pos = [int(x) for x in a if x > 0]
    b_pos = [int(x) for x in b if x > 0]
    if len(a_pos) <= 1 or len(b_pos) <= 1:
        return 1
    if len(b_pos) == 2 and len(a_pos) != 2:
        a_pos, b_pos = b_pos, a_pos
    if len(a_pos) != 2:
        raise ValueError("exact_omega_2row requires min(R, S) <= 2")
    target = min(a_pos[0], a_pos[1])
    dp = [0] * (target + 1)
    dp[0] = 1
    for bs in b_pos:
        # Sliding-window prefix sum in O(target)
        ndp = [0] * (target + 1)
        win = 0
        for s in range(target + 1):
            win += dp[s]
            if s - bs - 1 >= 0:
                win -= dp[s - bs - 1]
            ndp[s] = win
        dp = ndp
    return int(dp[target])


def exact_omega_small(a: np.ndarray, b: np.ndarray) -> int:
    """Exact count Omega(a, b) for small general R x S tables via memoized recursion."""
    a_pos = sorted([int(x) for x in a if x > 0])
    b_pos = sorted([int(x) for x in b if x > 0])
    if len(a_pos) <= 1 or len(b_pos) <= 1:
        return 1
    if len(a_pos) == 2:
        return exact_omega_2row(np.array(a_pos), np.array(b_pos))
    if len(b_pos) == 2:
        return exact_omega_2row(np.array(b_pos), np.array(a_pos))
    if sum(a_pos) != sum(b_pos):
        return 0
    # Ensure fewer rows than columns for smaller recursion depth
    if len(a_pos) > len(b_pos):
        a_pos, b_pos = b_pos, a_pos

    @lru_cache(maxsize=None)
    def _count_rows(row_idx: int, col_rem: tuple[int, ...]) -> int:
        if row_idx == len(a_pos) - 1:
            return 1 if sum(col_rem) == a_pos[row_idx] else 0
        target = a_pos[row_idx]
        S = len(col_rem)

        def _gen_row(c_idx: int, rem: int, cur: list[int]) -> int:
            if c_idx == S - 1:
                if 0 <= rem <= col_rem[c_idx]:
                    nxt = tuple(col_rem[j] - (rem if j == c_idx else cur[j]) for j in range(S))
                    # Canonicalize by sorting remaining positive cols for cache hits
                    nxt_sorted = tuple(sorted(x for x in nxt if x > 0))
                    return _count_rows(row_idx + 1, nxt_sorted)
                return 0
            # Suffix bound pruning
            suffix_cap = sum(col_rem[c_idx + 1 :])
            lo = max(0, rem - suffix_cap)
            hi = min(rem, col_rem[c_idx])
            total = 0
            for v in range(lo, hi + 1):
                cur.append(v)
                total += _gen_row(c_idx + 1, rem - v, cur)
                cur.pop()
            return total

        return _gen_row(0, target, [])

    return int(_count_rows(0, tuple(b_pos)))


def enumerate_tables_small(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    """Enumerate all R x S contingency tables with given marginals (for small n)."""
    a_pos = [int(x) for x in a if x > 0]
    b_pos = [int(x) for x in b if x > 0]
    R, S = len(a_pos), len(b_pos)
    tables: list[np.ndarray] = []

    def _fill(r_idx: int, col_rem: list[int], rows_so_far: list[list[int]]) -> None:
        if r_idx == R - 1:
            if sum(col_rem) == a_pos[r_idx]:
                rows_so_far.append(list(col_rem))
                tables.append(np.array(rows_so_far, dtype=np.int64))
                rows_so_far.pop()
            return
        target = a_pos[r_idx]

        def _gen(c_idx: int, rem: int, cur_row: list[int]) -> None:
            if c_idx == S - 1:
                if 0 <= rem <= col_rem[c_idx]:
                    cur_row.append(rem)
                    nxt_rem = [col_rem[j] - cur_row[j] for j in range(S)]
                    rows_so_far.append(list(cur_row))
                    _fill(r_idx + 1, nxt_rem, rows_so_far)
                    rows_so_far.pop()
                    cur_row.pop()
                return
            suf = sum(col_rem[c_idx + 1 :])
            lo = max(0, rem - suf)
            hi = min(rem, col_rem[c_idx])
            for v in range(lo, hi + 1):
                cur_row.append(v)
                _gen(c_idx + 1, rem - v, cur_row)
                cur_row.pop()

        _gen(0, target, [])

    _fill(0, list(b_pos), [])
    return tables


def log_omega_diaconis_efron(a: np.ndarray, b: np.ndarray) -> float:
    """Natural log ln(Omega(a, b)) via symmetrized Diaconis-Efron (Eq. 29-32).

    Note: mu uses sum(y_s^2) and nu uses sum(x_r^2) as printed in Eq. (32), giving
    exact symmetry under (a, b) <-> (b, a) and Omega ~ 422.75 vs exact 428 on Zachary 2x4.
    """
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    a_f = a_f[a_f > 0.0]
    b_f = b_f[b_f > 0.0]
    R = len(a_f)
    S = len(b_f)
    if R <= 1 or S <= 1:
        return 0.0
    n = float(np.sum(a_f))
    if n <= 0.0:
        return 0.0

    w = n / (n + 0.5 * R * S)
    x = (1.0 - w) / R + w * a_f / n
    y = (1.0 - w) / S + w * b_f / n

    sum_y2 = float(np.sum(y * y))
    sum_x2 = float(np.sum(x * x))
    mu = (R + 1.0) / (R * sum_y2) - 1.0 / R
    nu = (S + 1.0) / (S * sum_x2) - 1.0 / S

    val = (
        (R - 1) * (S - 1) * math.log(n + 0.5 * R * S)
        + 0.5 * (R + nu - 2.0) * float(np.sum(np.log(y)))
        + 0.5 * (S + mu - 2.0) * float(np.sum(np.log(x)))
        + 0.5 * (
            float(gammaln(mu * R))
            + float(gammaln(nu * S))
            - S * (float(gammaln(nu)) + float(gammaln(R)))
            - R * (float(gammaln(mu)) + float(gammaln(S)))
        )
    )
    return float(max(0.0, val))


def log_omega_bekessy(a: np.ndarray, b: np.ndarray) -> float:
    """Natural log ln(Omega(a, b)) in the sparse Békéssy et al. limit (Eq. 26)."""
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    a_f = a_f[a_f > 0.0]
    b_f = b_f[b_f > 0.0]
    if len(a_f) <= 1 or len(b_f) <= 1:
        return 0.0
    n = float(np.sum(a_f))
    if n <= 0.0:
        return 0.0

    log_mult = (
        float(gammaln(n + 1.0))
        - float(np.sum(gammaln(a_f + 1.0)))
        - float(np.sum(gammaln(b_f + 1.0)))
    )
    if np.all(a_f == 1.0) or np.all(b_f == 1.0):
        return float(log_mult)

    pair_a = float(np.sum(a_f * (a_f - 1.0) / 2.0))
    pair_b = float(np.sum(b_f * (b_f - 1.0) / 2.0))
    return float(max(0.0, log_mult + (2.0 / (n * n)) * pair_a * pair_b))


def log2_omega(a: np.ndarray, b: np.ndarray, method: str = "auto") -> float:
    """Compute log2(Omega(a, b)) using 'auto', 'exact', 'de', or 'bekessy'."""
    a_pos = np.asarray(a, dtype=np.int64)
    b_pos = np.asarray(b, dtype=np.int64)
    a_pos = a_pos[a_pos > 0]
    b_pos = b_pos[b_pos > 0]
    R, S = len(a_pos), len(b_pos)
    if R <= 1 or S <= 1:
        return 0.0
    n = int(a_pos.sum())
    if int(a_pos.max()) == 1:
        return float((gammaln(n + 1.0) - np.sum(gammaln(b_pos + 1.0))) * INV_LN2)
    if int(b_pos.max()) == 1:
        return float((gammaln(n + 1.0) - np.sum(gammaln(a_pos + 1.0))) * INV_LN2)

    if method == "de":
        return log_omega_diaconis_efron(a_pos, b_pos) * INV_LN2
    if method == "bekessy":
        return log_omega_bekessy(a_pos, b_pos) * INV_LN2
    if method == "exact":
        return math.log2(exact_omega_small(a_pos, b_pos))
    if method == "auto":
        if min(R, S) == 2:
            return math.log2(exact_omega_2row(a_pos, b_pos))
        return log_omega_diaconis_efron(a_pos, b_pos) * INV_LN2
    raise ValueError(f"Unknown log2_omega method: {method}")


def rmi_bits(cm: np.ndarray, method: str = "auto") -> float:
    """Newman Reduced Mutual Information M(r; s) in bits (Eq. 23)."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    a, b, n = _positive_marginals(cm_arr)
    if n <= 0:
        return 0.0
    i0 = mi_exact_bits(cm_arr)
    pen = log2_omega(a, b, method=method) / float(n)
    return float(i0 - pen)


def nrmi(cm: np.ndarray, method: str = "auto") -> float:
    """Symmetric Normalized Reduced Mutual Information M_norm (Eq. 25)."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    a, b, n = _positive_marginals(cm_arr)
    if n <= 0:
        return 1.0
    m_rs = rmi_bits(cm_arr, method=method)
    cm_aa = np.diag(a)
    cm_bb = np.diag(b)
    m_rr = rmi_bits(cm_aa, method=method)
    m_ss = rmi_bits(cm_bb, method=method)
    denom = 0.5 * (m_rr + m_ss)
    if abs(denom) < 1e-15:
        return 0.0
    return float(m_rs / denom)


def nmi_sum(cm: np.ndarray) -> float:
    """Danon et al. (2005) NMI = I(r; s) / (0.5 * (H(r) + H(s))) (Eq. 8)."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    a, b, n = _positive_marginals(cm_arr)
    if n <= 0:
        return 1.0
    hr = entropy_bits(a, n)
    hs = entropy_bits(b, n)
    denom = 0.5 * (hr + hs)
    if denom <= 0.0:
        return 1.0
    return float(mi_plugin_bits(cm_arr) / denom)


def vi_norm(cm: np.ndarray) -> float:
    """Normalized Variation of Information d_joint = 1 - I(r;s) / H(r,s)."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    n = int(cm_arr.sum())
    if n <= 0:
        return 0.0
    hrs = entropy_bits(cm_arr.ravel(), n)
    if hrs <= 0.0:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - mi_plugin_bits(cm_arr) / hrs)))


def exact_emi_i0_bits(a: np.ndarray, b: np.ndarray) -> float:
    """Exact expected finite-sample I_0(r; s) under the hypergeometric model (Eq. 36).

    E[I_0] = (1/n) * [ log2(n!) - sum log2(a_i!) - sum log2(b_j!) + sum_{i,j} E[log2(c_{ij}!)] ].
    """
    a_pos = np.asarray(a, dtype=np.int64)
    b_pos = np.asarray(b, dtype=np.int64)
    a_pos = a_pos[a_pos > 0]
    b_pos = b_pos[b_pos > 0]
    n = int(a_pos.sum())
    if n <= 0 or len(a_pos) <= 1 or len(b_pos) <= 1:
        return 0.0
    lg = gammaln(np.arange(n + 1, dtype=np.float64) + 1.0)
    log_fact_base = lg[n] - float(np.sum(lg[a_pos])) - float(np.sum(lg[b_pos]))

    e_sum = 0.0
    for ai in a_pos:
        ai_i = int(ai)
        for bj in b_pos:
            bj_i = int(bj)
            lo = max(2, ai_i + bj_i - n)
            hi = min(ai_i, bj_i)
            if lo > hi:
                continue
            ks = np.arange(lo, hi + 1, dtype=np.int64)
            c0 = lg[ai_i] + lg[n - ai_i] + lg[bj_i] + lg[n - bj_i] - lg[n]
            log_p = c0 - lg[ks] - lg[ai_i - ks] - lg[bj_i - ks] - lg[n - ai_i - bj_i + ks]
            e_sum += float(np.sum(np.exp(log_p) * lg[ks]))

    return float((log_fact_base + e_sum) * INV_LN2 / float(n))


def exact_hypergeom_table_entropy_bits(a: np.ndarray, b: np.ndarray) -> float:
    """Exact (1/n) * H(Q_T) by enumerating all tables T (verifying Eq. 34-36)."""
    a_pos = np.asarray(a, dtype=np.int64)
    b_pos = np.asarray(b, dtype=np.int64)
    a_pos = a_pos[a_pos > 0]
    b_pos = b_pos[b_pos > 0]
    n = int(a_pos.sum())
    lg = gammaln(np.arange(n + 1, dtype=np.float64) + 1.0)
    log_const = float(np.sum(lg[a_pos]) + np.sum(lg[b_pos]) - lg[n])
    tables = enumerate_tables_small(a_pos, b_pos)
    h_nat = 0.0
    for T in tables:
        log_q = log_const - float(np.sum(lg[T]))
        q = math.exp(log_q)
        if q > 0.0:
            h_nat -= q * log_q
    return float(h_nat * INV_LN2 / float(n))


def ami_sum(cm: np.ndarray) -> float:
    """Adjusted Mutual Information (arithmetic mean, Vinh et al. 2010) in O(RS * min(a,b))."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    a, b, n = _positive_marginals(cm_arr)
    if n <= 1:
        return 1.0
    hr = entropy_bits(a, n)
    hs = entropy_bits(b, n)
    max_h = 0.5 * (hr + hs)
    if max_h <= 0.0:
        return 1.0
    lg = gammaln(np.arange(n + 1, dtype=np.float64) + 1.0)
    emi = 0.0
    for ai in a:
        ai_i = int(ai)
        for bj in b:
            bj_i = int(bj)
            lo = max(1, ai_i + bj_i - n)
            hi = min(ai_i, bj_i)
            if lo > hi:
                continue
            ks = np.arange(lo, hi + 1, dtype=np.int64)
            c0 = lg[ai_i] + lg[n - ai_i] + lg[bj_i] + lg[n - bj_i] - lg[n]
            log_p = c0 - lg[ks] - lg[ai_i - ks] - lg[bj_i - ks] - lg[n - ai_i - bj_i + ks]
            kf = ks.astype(np.float64)
            emi += float(np.sum((kf / n) * np.log2((n * kf) / (float(ai_i) * float(bj_i))) * np.exp(log_p)))
    denom = max_h - emi
    mi = mi_plugin_bits(cm_arr)
    if abs(denom) < 1e-15:
        return 1.0 if abs(mi - emi) < 1e-15 else 0.0
    return float((mi - emi) / denom)


def ari(cm: np.ndarray) -> float:
    """Adjusted Rand Index (Hubert & Arabie 1985) using float64 to avoid int overflow."""
    cm_f = np.asarray(cm, dtype=np.float64)
    n = float(cm_f.sum())
    if n <= 1.0:
        return 1.0
    a = cm_f.sum(axis=1)
    b = cm_f.sum(axis=0)
    T = float(np.sum(cm_f * (cm_f - 1.0) / 2.0))
    Sa = float(np.sum(a * (a - 1.0) / 2.0))
    Sb = float(np.sum(b * (b - 1.0) / 2.0))
    M = n * (n - 1.0) / 2.0
    exp_T = (Sa * Sb) / M
    denom = 0.5 * (Sa + Sb) - exp_T
    if abs(denom) < 1e-15:
        return 1.0 if abs(T - exp_T) < 1e-15 else 0.0
    return float((T - exp_T) / denom)


def smi2_fast(cm: np.ndarray) -> float:
    """Exact O(k_A k_B) SMI_2 (= SRI) using Klede et al. (2023) Appendix C Eq. (20)."""
    cm_f = np.asarray(cm, dtype=np.float64)
    n = float(cm_f.sum())
    if n <= 3.0:
        return 0.0
    a = cm_f.sum(axis=1)
    b = cm_f.sum(axis=0)
    a = a[a > 0.0]
    b = b[b > 0.0]
    obs_T = float(np.sum(cm_f * (cm_f - 1.0) / 2.0))
    ga = float(np.sum(a * (a - 1.0)))
    gb = float(np.sum(b * (b - 1.0)))
    mean_T = (ga * gb) / (2.0 * n * (n - 1.0))

    ga2 = float(np.sum((a * (a - 1.0)) ** 2))
    gb2 = float(np.sum((b * (b - 1.0)) ** 2))
    t1 = 2.0 * ga * float(np.sum((n - b) * (n - 3.0 * (b - 1.0)) * (b - 1.0) * b))
    t2 = float(np.sum((a ** 2) * (a - 1.0))) * float(
        np.sum((4.0 * n - 5.0 * b + 3.0) * (b - 2.0) * (b - 1.0) * b)
    )
    t3 = float(np.sum((a ** 3) * (a - 1.0))) * float(
        np.sum((b - 3.0) * (b - 2.0) * (b - 1.0) * b)
    )
    t4 = (ga * ga - ga2) * float(np.sum(b * (b - 1.0) * (b - 2.0) * (b - 3.0)))
    t5 = (gb * gb - gb2) * float(np.sum(a * (a - 1.0) * (a - 2.0) * (a - 3.0)))
    t6 = (ga * ga - ga2) * (gb * gb - gb2)
    m2_T = (t1 + t2 + t3 + t4 + t5 + t6) / (4.0 * n * (n - 1.0) * (n - 2.0) * (n - 3.0))
    var_T = m2_T - mean_T * mean_T
    if var_T < 0.0 and var_T > -1e-10:
        var_T = 0.0
    if var_T <= 1e-15:
        return 0.0
    return float((obs_T - mean_T) / math.sqrt(var_T))


def compute_all_metrics(cm: np.ndarray, rmi_method: str = "auto") -> dict[str, float]:
    """Compute full suite of Newman (2020) and cross-paper comparison metrics."""
    a, b, n = _positive_marginals(cm)
    return {
        "n": float(n),
        "R": float(len(a)),
        "S": float(len(b)),
        "I_0": mi_exact_bits(cm),
        "MI_plugin": mi_plugin_bits(cm),
        "log2_Omega_over_n": log2_omega(a, b, method=rmi_method) / float(n) if n > 0 else 0.0,
        "RMI": rmi_bits(cm, method=rmi_method),
        "RMI_DE": rmi_bits(cm, method="de"),
        "NRMI": nrmi(cm, method=rmi_method),
        "NMI": nmi_sum(cm),
        "AMI": ami_sum(cm),
        "ARI": ari(cm),
        "VI_norm": vi_norm(cm),
        "SMI_2": smi2_fast(cm),
    }


def verify_metrics() -> None:
    """Self-test exact identities, Newman Fig. 2 values, Eq. (29)-(32), Eq. (34)-(36), sklearn."""
    # 1. Section III.D extremes: 1-group and n-singleton partitions give RMI == 0
    cm_one = np.array([[10, 7, 3]], dtype=np.int64)
    assert abs(rmi_bits(cm_one, method="auto")) < 1e-12, "1-group partition must give RMI=0"

    rng = np.random.default_rng(0)
    s_lab = np.array([0] * 8 + [1] * 7 + [2] * 5, dtype=np.int64)
    r_single = np.arange(len(s_lab), dtype=np.int64)
    cm_sing = contingency_from_labels(r_single, s_lab)
    assert abs(rmi_bits(cm_sing, method="auto")) < 1e-12, "n-singleton partition must give RMI=0"
    assert abs(mi_plugin_bits(cm_sing) - entropy_bits(np.bincount(s_lab), len(s_lab))) < 1e-12
    print("  [OK] Section III.D extremes: 1-group RMI=0, n-singleton RMI=0 (while MI=H(s))")

    # 2. Section IV Fig. 2 exact Zachary contingency tables
    cm_2g = np.array([[15, 1], [0, 18]], dtype=np.int64)
    om_2g = exact_omega_2row(cm_2g.sum(axis=1), cm_2g.sum(axis=0))
    i0_2g, rmi_2g = mi_exact_bits(cm_2g), rmi_bits(cm_2g, method="exact")
    assert om_2g == 16
    assert abs(i0_2g - 0.788) < 1e-3 and abs(rmi_2g - 0.670) < 1e-3

    cm_4g = np.array([[5, 11, 0, 0], [0, 1, 6, 11]], dtype=np.int64)
    om_4g = exact_omega_2row(cm_4g.sum(axis=1), cm_4g.sum(axis=0))
    i0_4g, rmi_4g = mi_exact_bits(cm_4g), rmi_bits(cm_4g, method="exact")
    assert om_4g == 428
    assert abs(i0_4g - 0.807) < 1e-3 and abs(rmi_4g - 0.550) < 1e-3
    print(
        f"  [OK] Zachary Fig. 2 exact tables: 2-grp (Omega={om_2g}, I0={i0_2g:.3f}, RMI={rmi_2g:.3f}), "
        f"4-grp (Omega={om_4g}, I0={i0_4g:.3f}, RMI={rmi_4g:.3f})"
    )

    # 3. Diaconis-Efron symmetry and accuracy vs exact Omega=428
    a_z, b_z = np.array([16, 18]), np.array([5, 12, 6, 11])
    lo_ab = log_omega_diaconis_efron(a_z, b_z)
    lo_ba = log_omega_diaconis_efron(b_z, a_z)
    assert abs(lo_ab - lo_ba) < 1e-12, "Diaconis-Efron Eq. (29)-(32) must be symmetric"
    est_om = math.exp(lo_ab)
    rel_err = abs(est_om - 428.0) / 428.0
    assert rel_err < 0.015, f"Diaconis-Efron rel error too large: {est_om} vs 428"
    print(f"  [OK] Diaconis-Efron symmetry (<1e-12) & accuracy: {est_om:.2f} vs exact 428 (err={rel_err*100:.2f}%)")

    # 4. Section V Eq. (34)-(36) identity: (1/n) H(Q_hypergeom) == E[I_0] < (1/n) log2(Omega)
    a_sm, b_sm = np.array([3, 3]), np.array([2, 2, 2])
    h_q = exact_hypergeom_table_entropy_bits(a_sm, b_sm)
    e_i0 = exact_emi_i0_bits(a_sm, b_sm)
    unif_pen = math.log2(exact_omega_small(a_sm, b_sm)) / 6.0
    assert abs(h_q - e_i0) < 1e-12, f"Eq. (36) mismatch: {h_q} vs {e_i0}"
    assert unif_pen > h_q, "Uniform penalty must exceed hypergeometric entropy"
    print(
        f"  [OK] Eq. (34)-(36) on (3,3)x(2,2,2): H(Q)/n = E[I_0] = {e_i0:.6f} bits "
        f"< log2(Omega)/n = {unif_pen:.6f} bits"
    )

    # 5. Cross-check AMI_sum and ARI against scikit-learn
    for _ in range(10):
        u = rng.integers(0, 4, size=60)
        v = rng.integers(0, 6, size=60)
        cm = contingency_from_labels(u, v)
        sk_ami = adjusted_mutual_info_score(u, v, average_method="arithmetic")
        sk_ari = adjusted_rand_score(u, v)
        assert abs(ami_sum(cm) - sk_ami) < 1e-12
        assert abs(ari(cm) - sk_ari) < 1e-12
    print("  [OK] AMI_sum and ARI match scikit-learn within 1e-12 (10 random tests)")


if __name__ == "__main__":
    verify_metrics()
