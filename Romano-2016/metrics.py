"""Generalized information-theoretic clustering comparison measures (Tsallis q-entropy).

Implements the baseline-adjusted (AMI_q) and standardized (SMI_q) measures from:
    Romano, S., Vinh, N. X., Bailey, J., & Verspoor, K. (2016).
    Adjusting for Chance Clustering Comparison Measures.
    JMLR, 17(134), 1-32.

Includes:
  - Tsallis q-entropy H_q, generalized MI_q, NMI_q (Eq. 8)
  - Exact expected value E[sum phi(n_ij)] (Lemma 1 / Theorem 1)
  - Exact variance Var(sum phi(n_ij)) via Numba-accelerated Eq. (13) (Lemma 3 / Theorem 5)
  - Exact O(k_A * k_B) closed-form variance for q = 2 (ARI / SRI = SMI_2)
  - Asymptotic large-N formulas (Theorem 3)
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.special import gammaln


def get_lgamma_table(max_n: int) -> np.ndarray:
    """Return array lg where lg[k] = ln(k!) = gammaln(k + 1)."""
    return gammaln(np.arange(max_n + 2, dtype=np.float64) + 1.0)


def phi_table(N: int, q: float) -> np.ndarray:
    """Numerically stable contingency transformation phi_q(0..N).

    phi_q(n) = (n^q - n) / (q - 1) for q != 1, and n * ln(n) for q == 1.
    Eliminates catastrophic cancellation in variance & expectation when q -> 1
    (e.g. q = 1.001) while yielding the exact AMI_q and SMI_q for all q > 0.
    """
    if q <= 0.0:
        raise ValueError(f"q must be > 0, got {q}")
    out = np.zeros(N + 1, dtype=np.float64)
    if N >= 1:
        k = np.arange(1, N + 1, dtype=np.float64)
        lnk = np.log(k)
        if abs(q - 1.0) < 1e-12:
            out[1:] = k * lnk
        else:
            out[1:] = k * np.expm1((q - 1.0) * lnk) / (q - 1.0)
    return out


def tsallis_entropy(counts: np.ndarray, N: int, q: float) -> float:
    """Tsallis q-entropy H_q (natural log limit at q=1)."""
    c = np.asarray(counts, dtype=np.float64)
    c = c[c > 0.0]
    p = c / float(N)
    if abs(q - 1.0) < 1e-12:
        return float(-np.sum(p * np.log(p)))
    return float((1.0 - np.sum(np.power(p, q))) / (q - 1.0))


def contingency_from_labels(
    u: np.ndarray,
    v: np.ndarray,
    r: int | None = None,
    c: int | None = None,
) -> np.ndarray:
    """Build r x c contingency matrix from integer label arrays."""
    u_arr = np.asarray(u, dtype=np.int64)
    v_arr = np.asarray(v, dtype=np.int64)
    if r is None:
        _, u_arr = np.unique(u_arr, return_inverse=True)
        r = int(u_arr.max()) + 1
    if c is None:
        _, v_arr = np.unique(v_arr, return_inverse=True)
        c = int(v_arr.max()) + 1
    return np.bincount(u_arr * c + v_arr, minlength=r * c).reshape(r, c)


def nmi_q(cm: np.ndarray, q: float) -> float:
    """Normalized generalized mutual information NMI_q (Eq. 8)."""
    cm = np.asarray(cm, dtype=np.int64)
    N = int(cm.sum())
    if N == 0:
        return 1.0
    a = cm.sum(axis=1)
    b = cm.sum(axis=0)
    Hu = tsallis_entropy(a, N, q)
    Hv = tsallis_entropy(b, N, q)
    Huv = tsallis_entropy(cm.ravel(), N, q)
    denom = 0.5 * (Hu + Hv)
    if denom <= 0.0:
        return 1.0
    return float((Hu + Hv - Huv) / denom)


@njit(cache=True)
def hyp_exp_phi(
    n_draw: int,
    n_succ: int,
    n_tot: int,
    lg: np.ndarray,
    phi: np.ndarray,
) -> float:
    """Exact E[phi(X)] for X ~ Hypergeometric(n_draw, n_succ, n_tot)."""
    if n_draw <= 0 or n_succ <= 0 or n_tot <= 0:
        return 0.0
    lo = max(0, n_draw + n_succ - n_tot)
    hi = min(n_draw, n_succ)
    if lo > hi:
        return 0.0
    c0 = lg[n_succ] + lg[n_tot - n_succ] + lg[n_draw] + lg[n_tot - n_draw] - lg[n_tot]
    acc = 0.0
    for k in range(lo, hi + 1):
        p = np.exp(
            c0
            - lg[k]
            - lg[n_succ - k]
            - lg[n_draw - k]
            - lg[n_tot - n_succ - n_draw + k]
        )
        acc += phi[k] * p
    return acc


@njit(cache=True)
def expected_sum_phi_numba(
    a: np.ndarray,
    b: np.ndarray,
    N: int,
    lg: np.ndarray,
    phi: np.ndarray,
) -> float:
    """Exact Lemma 1: sum_{i,j} E[phi(n_ij)]."""
    r = len(a)
    c = len(b)
    mean = 0.0
    for i in range(r):
        ai = int(a[i])
        if ai <= 0:
            continue
        for j in range(c):
            bj = int(b[j])
            if bj <= 0:
                continue
            mean += hyp_exp_phi(ai, bj, N, lg, phi)
    return mean


@njit(cache=True)
def mean_var_sum_phi_numba(
    a: np.ndarray,
    b: np.ndarray,
    N: int,
    lg: np.ndarray,
    phi: np.ndarray,
) -> tuple[float, float]:
    """Exact Lemma 3 Eq. (13): mean and variance of sum_{i,j} phi(n_ij)."""
    r = len(a)
    c = len(b)
    mean = expected_sum_phi_numba(a, b, N, lg, phi)

    max_b = 0
    for j in range(c):
        if b[j] > max_b:
            max_b = int(b[j])

    m2 = 0.0
    e_other_row = np.zeros(max_b + 1, dtype=np.float64)

    for i in range(r):
        ai = int(a[i])
        if ai <= 0:
            continue
        N_minus_ai = N - ai
        for b_rem in range(max_b + 1):
            acc = 0.0
            for ip in range(r):
                if ip != i:
                    acc += hyp_exp_phi(int(a[ip]), b_rem, N_minus_ai, lg, phi)
            e_other_row[b_rem] = acc

        for j in range(c):
            bj = int(b[j])
            if bj <= 0:
                continue
            lo = max(0, ai + bj - N)
            hi = min(ai, bj)
            c0 = lg[bj] + lg[N - bj] + lg[ai] + lg[N - ai] - lg[N]
            N_minus_bj = N - bj

            for nij in range(lo, hi + 1):
                pij = np.exp(
                    c0
                    - lg[nij]
                    - lg[bj - nij]
                    - lg[ai - nij]
                    - lg[N - bj - ai + nij]
                )
                if pij == 0.0:
                    continue
                inner = phi[nij] + e_other_row[bj - nij]
                ai_rem = ai - nij

                for jp in range(c):
                    if jp == j:
                        continue
                    bjp = int(b[jp])
                    if bjp <= 0:
                        continue
                    lo3 = max(0, ai_rem + bjp - N_minus_bj)
                    hi3 = min(ai_rem, bjp)
                    if lo3 > hi3:
                        continue
                    c3 = (
                        lg[bjp]
                        + lg[N_minus_bj - bjp]
                        + lg[ai_rem]
                        + lg[N_minus_bj - ai_rem]
                        - lg[N_minus_bj]
                    )
                    for nijp in range(lo3, hi3 + 1):
                        p3 = np.exp(
                            c3
                            - lg[nijp]
                            - lg[bjp - nijp]
                            - lg[ai_rem - nijp]
                            - lg[N_minus_bj - bjp - ai_rem + nijp]
                        )
                        inner += p3 * (phi[nijp] + e_other_row[bjp - nijp])

                m2 += phi[nij] * pij * inner

    var = m2 - mean * mean
    if var < 0.0 and var > -1e-12:
        var = 0.0
    return mean, var


@njit(cache=True)
def mean_var_two_phis_numba(
    a: np.ndarray,
    b: np.ndarray,
    N: int,
    lg: np.ndarray,
    phi1: np.ndarray,
    phi2: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compute exact (mean1, var1, mean2, var2) simultaneously sharing hypergeometric weights."""
    r = len(a)
    c = len(b)

    mean1 = 0.0
    mean2 = 0.0
    for i in range(r):
        ai = int(a[i])
        if ai <= 0:
            continue
        for j in range(c):
            bj = int(b[j])
            if bj <= 0:
                continue
            lo = max(0, ai + bj - N)
            hi = min(ai, bj)
            c0 = lg[bj] + lg[N - bj] + lg[ai] + lg[N - ai] - lg[N]
            for k in range(lo, hi + 1):
                p = np.exp(
                    c0 - lg[k] - lg[bj - k] - lg[ai - k] - lg[N - bj - ai + k]
                )
                mean1 += phi1[k] * p
                mean2 += phi2[k] * p

    max_b = 0
    for j in range(c):
        if b[j] > max_b:
            max_b = int(b[j])

    m2_1 = 0.0
    m2_2 = 0.0
    e_row1 = np.zeros(max_b + 1, dtype=np.float64)
    e_row2 = np.zeros(max_b + 1, dtype=np.float64)

    for i in range(r):
        ai = int(a[i])
        if ai <= 0:
            continue
        N_minus_ai = N - ai
        for b_rem in range(max_b + 1):
            acc1 = 0.0
            acc2 = 0.0
            for ip in range(r):
                if ip == i:
                    continue
                aip = int(a[ip])
                if aip <= 0 or b_rem <= 0:
                    continue
                lo = max(0, aip + b_rem - N_minus_ai)
                hi = min(aip, b_rem)
                if lo > hi:
                    continue
                c_r = (
                    lg[b_rem]
                    + lg[N_minus_ai - b_rem]
                    + lg[aip]
                    + lg[N_minus_ai - aip]
                    - lg[N_minus_ai]
                )
                for k in range(lo, hi + 1):
                    p = np.exp(
                        c_r
                        - lg[k]
                        - lg[b_rem - k]
                        - lg[aip - k]
                        - lg[N_minus_ai - b_rem - aip + k]
                    )
                    acc1 += phi1[k] * p
                    acc2 += phi2[k] * p
            e_row1[b_rem] = acc1
            e_row2[b_rem] = acc2

        for j in range(c):
            bj = int(b[j])
            if bj <= 0:
                continue
            lo = max(0, ai + bj - N)
            hi = min(ai, bj)
            c0 = lg[bj] + lg[N - bj] + lg[ai] + lg[N - ai] - lg[N]
            N_minus_bj = N - bj

            for nij in range(lo, hi + 1):
                pij = np.exp(
                    c0
                    - lg[nij]
                    - lg[bj - nij]
                    - lg[ai - nij]
                    - lg[N - bj - ai + nij]
                )
                if pij == 0.0:
                    continue
                inner1 = phi1[nij] + e_row1[bj - nij]
                inner2 = phi2[nij] + e_row2[bj - nij]
                ai_rem = ai - nij

                for jp in range(c):
                    if jp == j:
                        continue
                    bjp = int(b[jp])
                    if bjp <= 0:
                        continue
                    lo3 = max(0, ai_rem + bjp - N_minus_bj)
                    hi3 = min(ai_rem, bjp)
                    if lo3 > hi3:
                        continue
                    c3 = (
                        lg[bjp]
                        + lg[N_minus_bj - bjp]
                        + lg[ai_rem]
                        + lg[N_minus_bj - ai_rem]
                        - lg[N_minus_bj]
                    )
                    for nijp in range(lo3, hi3 + 1):
                        p3 = np.exp(
                            c3
                            - lg[nijp]
                            - lg[bjp - nijp]
                            - lg[ai_rem - nijp]
                            - lg[N_minus_bj - bjp - ai_rem + nijp]
                        )
                        inner1 += p3 * (phi1[nijp] + e_row1[bjp - nijp])
                        inner2 += p3 * (phi2[nijp] + e_row2[bjp - nijp])

                m2_1 += phi1[nij] * pij * inner1
                m2_2 += phi2[nij] * pij * inner2

    var1 = max(0.0, m2_1 - mean1 * mean1)
    var2 = max(0.0, m2_2 - mean2 * mean2)
    return mean1, var1, mean2, var2


def mean_var_comb2_fast(a: np.ndarray, b: np.ndarray, N: int) -> tuple[float, float]:
    """Exact O(k_A + k_B) mean and variance of T = sum_{i,j} C(n_ij, 2) (Klede Eq. 20).

    Since sum_{i,j} phi_2(n_ij) = sum_{i,j} (n_ij^2 - n_ij) = 2 * T, we have:
      E[sum phi_2(n_ij)] = 2 * E[T]
      Var(sum phi_2(n_ij)) = 4 * Var(T)
    """
    Nf = float(N)
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    af = af[af > 0.0]
    bf = bf[bf > 0.0]

    ga = float(np.sum(af * (af - 1.0)))
    gb = float(np.sum(bf * (bf - 1.0)))

    if N <= 1:
        return 0.0, 0.0

    mean_T = (ga * gb) / (2.0 * Nf * (Nf - 1.0))

    if N <= 3:
        # Exact fallback via Lemma 3 for N=2, 3
        lg = get_lgamma_table(N)
        phi_c2 = np.zeros(N + 1, dtype=np.float64)
        for k in range(2, N + 1):
            phi_c2[k] = 0.5 * k * (k - 1.0)
        return mean_var_sum_phi_numba(
            af.astype(np.int64), bf.astype(np.int64), N, lg, phi_c2
        )

    ga2 = float(np.sum((af * (af - 1.0)) ** 2))
    gb2 = float(np.sum((bf * (bf - 1.0)) ** 2))

    t1 = 2.0 * ga * float(np.sum((Nf - bf) * (Nf - 3.0 * (bf - 1.0)) * (bf - 1.0) * bf))
    t2 = float(np.sum((af ** 2) * (af - 1.0))) * float(
        np.sum((4.0 * Nf - 5.0 * bf + 3.0) * (bf - 2.0) * (bf - 1.0) * bf)
    )
    t3 = float(np.sum((af ** 3) * (af - 1.0))) * float(
        np.sum((bf - 3.0) * (bf - 2.0) * (bf - 1.0) * bf)
    )
    t4 = (ga * ga - ga2) * float(np.sum(bf * (bf - 1.0) * (bf - 2.0) * (bf - 3.0)))
    t5 = (gb * gb - gb2) * float(np.sum(af * (af - 1.0) * (af - 2.0) * (af - 3.0)))
    t6 = (ga * ga - ga2) * (gb * gb - gb2)

    m2_T = (t1 + t2 + t3 + t4 + t5 + t6) / (
        4.0 * Nf * (Nf - 1.0) * (Nf - 2.0) * (Nf - 3.0)
    )
    var_T = m2_T - mean_T * mean_T
    if var_T < 0.0 and var_T > -1e-11:
        var_T = 0.0
    return mean_T, max(0.0, var_T)


def ami_q(cm: np.ndarray, q: float, lg: np.ndarray | None = None) -> float:
    """Baseline-adjusted generalized mutual information AMI_q (Eq. 3 / Eq. 12)."""
    cm = np.asarray(cm, dtype=np.int64)
    N = int(cm.sum())
    if N == 0:
        return 1.0
    a = cm.sum(axis=1)
    b = cm.sum(axis=0)
    a = a[a > 0]
    b = b[b > 0]

    if abs(q - 2.0) < 1e-12:
        # Exact O(k_A * k_B) ARI formula
        obs_T = float(np.sum(cm * (cm - 1.0) / 2.0))
        sum_a2 = float(np.sum(a * (a - 1.0) / 2.0))
        sum_b2 = float(np.sum(b * (b - 1.0) / 2.0))
        max_T = 0.5 * (sum_a2 + sum_b2)
        exp_T = (sum_a2 * sum_b2) / (N * (N - 1.0) / 2.0) if N > 1 else 0.0
        denom = max_T - exp_T
        if abs(denom) < 1e-15:
            return 1.0 if abs(obs_T - exp_T) < 1e-15 else 0.0
        return float((obs_T - exp_T) / denom)

    if lg is None:
        lg = get_lgamma_table(N)
    phi = phi_table(N, q)
    obs = float(np.sum(phi[cm[cm > 0]]))
    exp = expected_sum_phi_numba(a.astype(np.int64), b.astype(np.int64), N, lg, phi)
    max_val = 0.5 * (float(np.sum(phi[a])) + float(np.sum(phi[b])))
    denom = max_val - exp
    if abs(denom) < 1e-15:
        return 1.0 if abs(obs - exp) < 1e-15 else 0.0
    return float((obs - exp) / denom)


def smi_q(cm: np.ndarray, q: float, lg: np.ndarray | None = None) -> float:
    """Standardized generalized mutual information SMI_q (Eq. 14 / Eq. 15)."""
    cm = np.asarray(cm, dtype=np.int64)
    N = int(cm.sum())
    if N == 0:
        return 0.0
    a = cm.sum(axis=1)
    b = cm.sum(axis=0)
    a = a[a > 0]
    b = b[b > 0]

    if abs(q - 2.0) < 1e-12:
        obs_T = float(np.sum(cm * (cm - 1.0) / 2.0))
        mean_T, var_T = mean_var_comb2_fast(a, b, N)
        if var_T <= 1e-15:
            return 0.0
        return float((obs_T - mean_T) / np.sqrt(var_T))

    if lg is None:
        lg = get_lgamma_table(N)
    phi = phi_table(N, q)
    obs = float(np.sum(phi[cm[cm > 0]]))
    mean, var = mean_var_sum_phi_numba(a.astype(np.int64), b.astype(np.int64), N, lg, phi)
    if var <= 1e-15:
        return 0.0
    return float((obs - mean) / np.sqrt(var))


def expected_hq_joint(
    a: np.ndarray,
    b: np.ndarray,
    N: int,
    q: float,
    lg: np.ndarray | None = None,
) -> float:
    """Exact E[H_q(U, V)] under the permutation model (Theorem 1(i))."""
    if lg is None:
        lg = get_lgamma_table(N)
    if abs(q - 1.0) < 1e-12:
        phi = phi_table(N, 1.0)
        exp_nlnn = expected_sum_phi_numba(
            np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64), N, lg, phi
        )
        return float(np.log(N) - exp_nlnn / float(N))

    k = np.arange(N + 1, dtype=np.float64)
    pow_table = np.zeros(N + 1, dtype=np.float64)
    pow_table[1:] = np.power(k[1:], q)
    exp_nq = expected_sum_phi_numba(
        np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64), N, lg, pow_table
    )
    return float((1.0 - exp_nq / (float(N) ** q)) / (q - 1.0))


def asymptotic_hq_joint(a: np.ndarray, b: np.ndarray, N: int, q: float) -> float:
    """Large-N limit of E[H_q(U, V)] from Theorem 3(i)."""
    Hu = tsallis_entropy(a, N, q)
    Hv = tsallis_entropy(b, N, q)
    return float(Hu + Hv - (q - 1.0) * Hu * Hv)


def generate_random_clusterings(
    N: int,
    K: int,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n_samples random clusterings of N objects into EXACTLY K non-empty sets."""
    if K < 1 or K > N:
        raise ValueError(f"K={K} must satisfy 1 <= K <= N={N}")
    out = np.empty((n_samples, N), dtype=np.int64)
    filled = 0
    while filled < n_samples:
        rem = n_samples - filled
        batch = max(rem, int(np.ceil(rem * 1.4)) + 8)
        cand = rng.integers(0, K, size=(batch, N), dtype=np.int64)
        has_all = np.all(
            np.any(cand[:, :, None] == np.arange(K)[None, None, :], axis=1),
            axis=1,
        )
        valid = cand[has_all]
        take = min(rem, valid.shape[0])
        if take > 0:
            out[filled : filled + take] = valid[:take]
            filled += take
    return out


def verify_metrics() -> None:
    """Verify exact equivalence with sklearn and Monte Carlo permutations."""
    from sklearn.metrics.cluster import adjusted_mutual_info_score, adjusted_rand_score

    rng = np.random.default_rng(2016)
    for N, r, c in [(15, 3, 4), (40, 5, 6), (100, 10, 4)]:
        u = rng.integers(0, r, size=N)
        v = rng.integers(0, c, size=N)
        cm = contingency_from_labels(u, v)

        ari_ours = ami_q(cm, 2.0)
        ari_sk = adjusted_rand_score(u, v)
        assert np.isclose(ari_ours, ari_sk, atol=1e-12), (ari_ours, ari_sk)

        ami_ours = ami_q(cm, 1.0)
        ami_sk = adjusted_mutual_info_score(u, v, average_method="arithmetic")
        assert np.isclose(ami_ours, ami_sk, atol=1e-12), (ami_ours, ami_sk)

    # Verify Lemma 3 variance vs Klede closed form at q=2 AND vs Monte Carlo for q in {1.001, 2, 3}
    u = np.array([0] * 3 + [1] * 5 + [2] * 4 + [3] * 8, dtype=np.int64)
    v = np.array([0] * 4 + [1] * 6 + [2] * 10, dtype=np.int64)
    cm = contingency_from_labels(u, v)
    a = cm.sum(axis=1)
    b = cm.sum(axis=0)
    N = int(cm.sum())
    lg = get_lgamma_table(N)

    # Check q=2: Lemma 3 on phi_2 vs 4 * Var(T)
    phi2 = phi_table(N, 2.0)
    mean_phi2, var_phi2 = mean_var_sum_phi_numba(a, b, N, lg, phi2)
    mean_T, var_T = mean_var_comb2_fast(a, b, N)
    assert np.isclose(mean_phi2, 2.0 * mean_T, atol=1e-10), (mean_phi2, 2 * mean_T)
    assert np.isclose(var_phi2, 4.0 * var_T, atol=1e-10), (var_phi2, 4 * var_T)

    # Check paired two-phi Numba matches single-phi Numba
    phi1001 = phi_table(N, 1.001)
    phi3 = phi_table(N, 3.0)
    m1_s, v1_s = mean_var_sum_phi_numba(a, b, N, lg, phi1001)
    m3_s, v3_s = mean_var_sum_phi_numba(a, b, N, lg, phi3)
    m1_p, v1_p, m3_p, v3_p = mean_var_two_phis_numba(a, b, N, lg, phi1001, phi3)
    assert np.isclose(m1_s, m1_p, atol=1e-12) and np.isclose(v1_s, v1_p, atol=1e-12)
    assert np.isclose(m3_s, m3_p, atol=1e-12) and np.isclose(v3_s, v3_p, atol=1e-12)

    # Check against 50,000 Monte Carlo permutations
    n_mc = 50000
    s_1001 = np.empty(n_mc)
    s_2 = np.empty(n_mc)
    s_3 = np.empty(n_mc)
    for t in range(n_mc):
        vp = rng.permutation(v)
        c_t = np.bincount(u * 3 + vp, minlength=12)
        s_1001[t] = np.sum(phi1001[c_t])
        s_2[t] = np.sum(phi2[c_t])
        s_3[t] = np.sum(phi3[c_t])

    assert np.isclose(m1_s, s_1001.mean(), rtol=0.01)
    assert np.isclose(v1_s, s_1001.var(), rtol=0.03), (v1_s, s_1001.var())
    assert np.isclose(var_phi2, s_2.var(), rtol=0.03), (var_phi2, s_2.var())
    assert np.isclose(v3_s, s_3.var(), rtol=0.03), (v3_s, s_3.var())

    print(
        "Romano-2016 verify_metrics() PASSED: exact match with sklearn (ARI & AMI_sum, atol=1e-12), "
        "Lemma 3 == closed-form q=2 (atol=1e-10), and Monte Carlo consistency for q in {1.001, 2, 3}."
    )


if __name__ == "__main__":
    verify_metrics()
