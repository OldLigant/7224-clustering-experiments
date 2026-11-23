"""Metrics, exact Appendix A verification, O(k_A k_B) SMI_2, and fast PMI_q samplers.

Implements the clustering comparison measures and approximations from:
    Klede, K., Altstidl, T. R., Zanca, D., & Eskofier, B. (2023).
    p-value Adjustment for Monotonous, Unbiased, and Fast Clustering Comparison.
    NeurIPS 2023.

Includes:
  - Tsallis q-entropy H_q, MI_q, RI, AMI_1 (AMI_sum), AMI_2 (ARI)
  - Exact O(k_A * k_B) closed-form SMI_2 = SRI (Appendix C Eq. 20) & normal CDF Phi(SMI_2)
  - Direct O(N^3 k_A max(k_A, k_B)) SMI_1 (Romano Eq. 13) for scaling comparisons
  - Exact permutation enumeration PMI_q for small N (<= 7)
  - Parallel Numba permutation MC sampler for PMI_1 & PMI_2 (with O(N) sparse reset)
  - Scipy Patefield contingency-table MC sampler for PMI_q (Proposition 5.2)
  - Exact uniform partition sampler over Bell partitions (Knuth / Stam)
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from numba import njit, prange
import scipy.stats as stats
from scipy.special import gammaln


def get_lgamma_table(max_n: int) -> np.ndarray:
    """Return array lg where lg[k] = ln(k!) = gammaln(k + 1)."""
    return gammaln(np.arange(max_n + 2, dtype=np.float64) + 1.0)


def phi_table(N: int, q: float) -> np.ndarray:
    """Numerically stable phi_q(0..N): n*ln(n) for q=1, (n^q - n)/(q - 1) otherwise."""
    out = np.zeros(N + 1, dtype=np.float64)
    if N >= 1:
        k = np.arange(1, N + 1, dtype=np.float64)
        lnk = np.log(k)
        if abs(q - 1.0) < 1e-12:
            out[1:] = k * lnk
        else:
            out[1:] = k * np.expm1((q - 1.0) * lnk) / (q - 1.0)
    return out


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


def tsallis_entropy(counts: np.ndarray, N: int, q: float) -> float:
    """Tsallis q-entropy (Eq. 1)."""
    c = np.asarray(counts, dtype=np.float64)
    c = c[c > 0.0]
    p = c / float(N)
    if abs(q - 1.0) < 1e-12:
        return float(-np.sum(p * np.log(p)))
    return float((1.0 - np.sum(np.power(p, q))) / (q - 1.0))


def mi_q(cm: np.ndarray, q: float) -> float:
    """Generalized mutual information MI_q(A, B) (Eq. 2)."""
    cm = np.asarray(cm, dtype=np.int64)
    N = int(cm.sum())
    if N == 0:
        return 0.0
    a = cm.sum(axis=1)
    b = cm.sum(axis=0)
    return tsallis_entropy(a, N, q) + tsallis_entropy(b, N, q) - tsallis_entropy(cm.ravel(), N, q)


def nmi_q(cm: np.ndarray, q: float) -> float:
    """Normalized generalized mutual information NMI_q (using 0.5*(H_q(A)+H_q(B)))."""
    cm = np.asarray(cm, dtype=np.int64)
    N = int(cm.sum())
    if N == 0:
        return 1.0
    a = cm.sum(axis=1)
    b = cm.sum(axis=0)
    Ha = tsallis_entropy(a, N, q)
    Hv = tsallis_entropy(b, N, q)
    Hab = tsallis_entropy(cm.ravel(), N, q)
    denom = 0.5 * (Ha + Hv)
    if denom <= 0.0:
        return 1.0
    return float((Ha + Hv - Hab) / denom)


def rand_index(cm: np.ndarray) -> float:
    """Rand Index RI(A, B)."""
    cm = np.asarray(cm, dtype=np.float64)
    N = float(cm.sum())
    if N <= 1.0:
        return 1.0
    a = cm.sum(axis=1)
    b = cm.sum(axis=0)
    T = float(np.sum(cm * (cm - 1.0) / 2.0))
    Sa = float(np.sum(a * (a - 1.0) / 2.0))
    Sb = float(np.sum(b * (b - 1.0) / 2.0))
    M = N * (N - 1.0) / 2.0
    return float((M - Sa - Sb + 2.0 * T) / M)


def ari_from_cm(cm: np.ndarray) -> float:
    """Adjusted Rand Index (AMI_2 = ARI) in O(k_A * k_B)."""
    cm = np.asarray(cm, dtype=np.float64)
    N = float(cm.sum())
    if N <= 1.0:
        return 1.0
    a = cm.sum(axis=1)
    b = cm.sum(axis=0)
    T = float(np.sum(cm * (cm - 1.0) / 2.0))
    Sa = float(np.sum(a * (a - 1.0) / 2.0))
    Sb = float(np.sum(b * (b - 1.0) / 2.0))
    M = N * (N - 1.0) / 2.0
    exp_T = (Sa * Sb) / M
    denom = 0.5 * (Sa + Sb) - exp_T
    if abs(denom) < 1e-15:
        return 1.0 if abs(T - exp_T) < 1e-15 else 0.0
    return float((T - exp_T) / denom)


@njit(cache=True)
def _hyp_exp_phi(
    n_draw: int,
    n_succ: int,
    n_tot: int,
    lg: np.ndarray,
    phi: np.ndarray,
) -> float:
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
            c0 - lg[k] - lg[n_succ - k] - lg[n_draw - k] - lg[n_tot - n_succ - n_draw + k]
        )
        acc += phi[k] * p
    return acc


@njit(cache=True)
def _expected_sum_phi(
    a: np.ndarray,
    b: np.ndarray,
    N: int,
    lg: np.ndarray,
    phi: np.ndarray,
) -> float:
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
            mean += _hyp_exp_phi(ai, bj, N, lg, phi)
    return mean


@njit(cache=True)
def _mean_var_sum_phi_fast(
    a: np.ndarray,
    b: np.ndarray,
    N: int,
    lg: np.ndarray,
    phi: np.ndarray,
) -> tuple[float, float]:
    """Exact Lemma 3 (Romano 2016) with row precomputation."""
    r = len(a)
    c = len(b)
    mean = _expected_sum_phi(a, b, N, lg, phi)
    max_b = 0
    for j in range(c):
        if b[j] > max_b:
            max_b = int(b[j])
    m2 = 0.0
    e_other = np.zeros(max_b + 1, dtype=np.float64)
    for i in range(r):
        ai = int(a[i])
        if ai <= 0:
            continue
        N_ai = N - ai
        for b_rem in range(max_b + 1):
            acc = 0.0
            for ip in range(r):
                if ip != i:
                    acc += _hyp_exp_phi(int(a[ip]), b_rem, N_ai, lg, phi)
            e_other[b_rem] = acc
        for j in range(c):
            bj = int(b[j])
            if bj <= 0:
                continue
            lo = max(0, ai + bj - N)
            hi = min(ai, bj)
            c0 = lg[bj] + lg[N - bj] + lg[ai] + lg[N - ai] - lg[N]
            N_bj = N - bj
            for nij in range(lo, hi + 1):
                pij = np.exp(
                    c0 - lg[nij] - lg[bj - nij] - lg[ai - nij] - lg[N - bj - ai + nij]
                )
                if pij == 0.0:
                    continue
                inner = phi[nij] + e_other[bj - nij]
                ai_rem = ai - nij
                for jp in range(c):
                    if jp == j:
                        continue
                    bjp = int(b[jp])
                    if bjp <= 0:
                        continue
                    lo3 = max(0, ai_rem + bjp - N_bj)
                    hi3 = min(ai_rem, bjp)
                    if lo3 > hi3:
                        continue
                    c3 = lg[bjp] + lg[N_bj - bjp] + lg[ai_rem] + lg[N_bj - ai_rem] - lg[N_bj]
                    for nijp in range(lo3, hi3 + 1):
                        p3 = np.exp(
                            c3
                            - lg[nijp]
                            - lg[bjp - nijp]
                            - lg[ai_rem - nijp]
                            - lg[N_bj - bjp - ai_rem + nijp]
                        )
                        inner += p3 * (phi[nijp] + e_other[bjp - nijp])
                m2 += phi[nij] * pij * inner
    var = m2 - mean * mean
    if var < 0.0 and var > -1e-12:
        var = 0.0
    return mean, max(0.0, var)


@njit(cache=True)
def _mean_var_sum_phi_direct_on3(
    a: np.ndarray,
    b: np.ndarray,
    N: int,
    lg: np.ndarray,
    phi: np.ndarray,
) -> tuple[float, float]:
    """Literal un-cached Romano Eq. (13) 4-nested summation (O(N^3 k_A max(k_A, k_B))).

    Used in exp3_runtime_scaling.py to demonstrate the baseline O(N^3) runtime scaling
    reported in Romano et al. (2016) / Klede et al. (2023) Fig. 3(a).
    """
    r = len(a)
    c = len(b)
    mean = _expected_sum_phi(a, b, N, lg, phi)
    m2 = 0.0
    for i in range(r):
        ai = int(a[i])
        if ai <= 0:
            continue
        N_ai = N - ai
        for j in range(c):
            bj = int(b[j])
            if bj <= 0:
                continue
            lo = max(0, ai + bj - N)
            hi = min(ai, bj)
            c0 = lg[bj] + lg[N - bj] + lg[ai] + lg[N - ai] - lg[N]
            N_bj = N - bj
            for nij in range(lo, hi + 1):
                pij = np.exp(
                    c0 - lg[nij] - lg[bj - nij] - lg[ai - nij] - lg[N - bj - ai + nij]
                )
                if pij == 0.0:
                    continue
                inner = phi[nij]
                for ip in range(r):
                    if ip == i:
                        continue
                    inner += _hyp_exp_phi(int(a[ip]), bj - nij, N_ai, lg, phi)
                ai_rem = ai - nij
                for jp in range(c):
                    if jp == j:
                        continue
                    bjp = int(b[jp])
                    if bjp <= 0:
                        continue
                    lo3 = max(0, ai_rem + bjp - N_bj)
                    hi3 = min(ai_rem, bjp)
                    if lo3 > hi3:
                        continue
                    c3 = lg[bjp] + lg[N_bj - bjp] + lg[ai_rem] + lg[N_bj - ai_rem] - lg[N_bj]
                    for nijp in range(lo3, hi3 + 1):
                        p3 = np.exp(
                            c3
                            - lg[nijp]
                            - lg[bjp - nijp]
                            - lg[ai_rem - nijp]
                            - lg[N_bj - bjp - ai_rem + nijp]
                        )
                        if p3 == 0.0:
                            continue
                        sub = phi[nijp]
                        bjp_rem = bjp - nijp
                        for ip in range(r):
                            if ip == i:
                                continue
                            sub += _hyp_exp_phi(int(a[ip]), bjp_rem, N_ai, lg, phi)
                        inner += p3 * sub
                m2 += phi[nij] * pij * inner
    return mean, max(0.0, m2 - mean * mean)


def ami1_from_cm(cm: np.ndarray, lg: np.ndarray | None = None) -> float:
    """Adjusted Shannon Mutual Information (AMI_1 = AMI_sum)."""
    cm = np.asarray(cm, dtype=np.int64)
    N = int(cm.sum())
    if N <= 1:
        return 1.0
    a = cm.sum(axis=1)
    b = cm.sum(axis=0)
    a = a[a > 0]
    b = b[b > 0]
    if lg is None:
        lg = get_lgamma_table(N)
    phi1 = phi_table(N, 1.0)
    obs = float(np.sum(phi1[cm[cm > 0]]))
    exp = _expected_sum_phi(a, b, N, lg, phi1)
    max_val = 0.5 * (float(np.sum(phi1[a])) + float(np.sum(phi1[b])))
    denom = max_val - exp
    if abs(denom) < 1e-15:
        return 1.0 if abs(obs - exp) < 1e-15 else 0.0
    return float((obs - exp) / denom)


def smi1_from_cm(
    cm: np.ndarray,
    lg: np.ndarray | None = None,
    direct_on3: bool = False,
) -> float:
    """Standardized Shannon Mutual Information SMI_1."""
    cm = np.asarray(cm, dtype=np.int64)
    N = int(cm.sum())
    if N <= 1:
        return 0.0
    a = cm.sum(axis=1)
    b = cm.sum(axis=0)
    a = a[a > 0]
    b = b[b > 0]
    if lg is None:
        lg = get_lgamma_table(N)
    phi1 = phi_table(N, 1.0)
    obs = float(np.sum(phi1[cm[cm > 0]]))
    if direct_on3:
        mean, var = _mean_var_sum_phi_direct_on3(a, b, N, lg, phi1)
    else:
        mean, var = _mean_var_sum_phi_fast(a, b, N, lg, phi1)
    if var <= 1e-15:
        return 0.0
    return float((obs - mean) / np.sqrt(var))


def smi2_fast(cm: np.ndarray) -> float:
    """Exact O(k_A * k_B) SMI_2 (= SRI) using Klede Appendix C Eq. (20).

    Explicitly casts N and marginals to float64 to avoid int64 overflow at N = 10^5
    (where N^4 = 10^20 > 2^63 - 1).
    """
    cm_arr = np.asarray(cm, dtype=np.int64)
    N = int(cm_arr.sum())
    if N <= 1:
        return 0.0
    a = cm_arr.sum(axis=1)
    b = cm_arr.sum(axis=0)
    a = a[a > 0]
    b = b[b > 0]

    cm_f = cm_arr.astype(np.float64)
    obs_T = float(np.sum(cm_f * (cm_f - 1.0) / 2.0))

    Nf = float(N)
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    ga = float(np.sum(af * (af - 1.0)))
    gb = float(np.sum(bf * (bf - 1.0)))
    mean_T = (ga * gb) / (2.0 * Nf * (Nf - 1.0))

    if N <= 3:
        lg = get_lgamma_table(N)
        phi_c2 = np.zeros(N + 1, dtype=np.float64)
        for k in range(2, N + 1):
            phi_c2[k] = 0.5 * k * (k - 1.0)
        _, var_T = _mean_var_sum_phi_fast(a, b, N, lg, phi_c2)
    else:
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
        if var_T < 0.0 and var_T > -1e-10:
            var_T = 0.0

    if var_T <= 1e-15:
        return 0.0
    return float((obs_T - mean_T) / math.sqrt(var_T))


def phi_smi2(cm: np.ndarray) -> float:
    """Normal CDF approximation Phi(SMI_2) of PMI_2 (Section 5.1)."""
    z = smi2_fast(cm)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def exact_pmi_small_n(a_labels: np.ndarray, b_labels: np.ndarray, q: float) -> float:
    """Exact PMI_q by enumerating all N! permutations (for N <= 7)."""
    a_arr = np.asarray(a_labels, dtype=np.int64)
    b_arr = np.asarray(b_labels, dtype=np.int64)
    N = len(a_arr)
    if N > 7:
        raise ValueError(f"exact_pmi_small_n only supports N <= 7, got {N}")
    _, a_idx = np.unique(a_arr, return_inverse=True)
    _, b_idx = np.unique(b_arr, return_inverse=True)
    kA = int(a_idx.max()) + 1
    kB = int(b_idx.max()) + 1
    phi = phi_table(N, q)

    cm_obs = np.bincount(a_idx * kB + b_idx, minlength=kA * kB)
    obs = float(np.sum(phi[cm_obs]))

    wins = 0.0
    total = 0
    for perm in itertools.permutations(a_idx):
        p_arr = np.asarray(perm, dtype=np.int64)
        cm = np.bincount(p_arr * kB + b_idx, minlength=kA * kB)
        val = float(np.sum(phi[cm]))
        if obs > val + 1e-12:
            wins += 1.0
        elif abs(obs - val) <= 1e-12:
            wins += 0.5
        total += 1
    return wins / float(total)


def mc_pmi_patefield(
    cm: np.ndarray,
    q: float = 2.0,
    target_error: float = 0.01,
    max_samples: int = 250000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, int]:
    """Monte Carlo PMI_q via Patefield random contingency tables (Proposition 5.2).

    Returns (pmi_hat, est_error, n_samples_used).
    """
    cm_arr = np.asarray(cm, dtype=np.int64)
    a = cm_arr.sum(axis=1)
    b = cm_arr.sum(axis=0)
    a = a[a > 0]
    b = b[b > 0]
    N = int(cm_arr.sum())
    if N <= 1 or len(a) <= 1 or len(b) <= 1:
        return 0.5, 0.0, 1

    if rng is None:
        rng = np.random.default_rng()

    use_int_q2 = abs(q - 2.0) < 1e-12
    if use_int_q2:
        obs_int = int(np.sum(cm_arr * cm_arr))
    else:
        phi = phi_table(N, q)
        obs_f = float(np.sum(phi[cm_arr[cm_arr > 0]]))

    wins = 0.0
    m = 0
    # Ensure enough samples before checking early stop if target_error is tight
    min_samples = max(64, int(math.ceil(0.5 / target_error)))
    batch_size = min(200, max(32, int(0.05 / (target_error * target_error))))

    while m < max_samples:
        cur_batch = min(batch_size, max_samples - m)
        tabs = stats.random_table.rvs(a, b, size=cur_batch, method="patefield", random_state=rng)
        if use_int_q2:
            vals = np.sum(tabs * tabs, axis=(1, 2))
            wins += float(np.sum(obs_int > vals)) + 0.5 * float(np.sum(obs_int == vals))
        else:
            vals = np.sum(phi[tabs], axis=(1, 2))
            wins += float(np.sum(obs_f > vals + 1e-12)) + 0.5 * float(
                np.sum(np.abs(obs_f - vals) <= 1e-12)
            )
        m += cur_batch
        if m >= min_samples:
            # Smoothed variance bound avoids premature exit when wins == 0 or m
            p_smooth = (wins + 0.5) / (m + 1.0)
            est_err = math.sqrt(p_smooth * (1.0 - p_smooth) / float(m))
            if est_err <= target_error:
                p_hat = wins / float(m)
                real_err = math.sqrt(p_hat * (1.0 - p_hat) / float(m))
                return p_hat, real_err, m
        batch_size = min(2000, max(batch_size, m // 4))

    p_hat = wins / float(m)
    real_err = math.sqrt(p_hat * (1.0 - p_hat) / float(m))
    return p_hat, real_err, m


@njit(cache=True)
def _pmi12_single_perm_sparse(
    a_labels: np.ndarray,
    b_labels: np.ndarray,
    kA: int,
    kB: int,
    n_perm: int,
    nlnn: np.ndarray,
    seed: int,
) -> tuple[float, float]:
    """O(N) per-permutation sparse-reset estimator for PMI_1 and PMI_2 simultaneously."""
    np.random.seed(seed)
    N = len(a_labels)
    cm = np.zeros(kA * kB, dtype=np.int64)
    touched = np.empty(N, dtype=np.int64)
    n_touched = 0

    for i in range(N):
        idx = a_labels[i] * kB + b_labels[i]
        if cm[idx] == 0:
            touched[n_touched] = idx
            n_touched += 1
        cm[idx] += 1

    obs1 = 0.0
    obs2 = 0
    for t in range(n_touched):
        idx = touched[t]
        v = cm[idx]
        obs1 += nlnn[v]
        obs2 += v * v
        cm[idx] = 0

    perm = a_labels.copy()
    wins1 = 0.0
    wins2 = 0.0

    for _ in range(n_perm):
        for i in range(N - 1, 0, -1):
            j = np.random.randint(0, i + 1)
            tmp = perm[i]
            perm[i] = perm[j]
            perm[j] = tmp

        nt = 0
        for i in range(N):
            idx = perm[i] * kB + b_labels[i]
            if cm[idx] == 0:
                touched[nt] = idx
                nt += 1
            cm[idx] += 1

        s1 = 0.0
        s2 = 0
        for t in range(nt):
            idx = touched[t]
            v = cm[idx]
            s1 += nlnn[v]
            s2 += v * v
            cm[idx] = 0

        if obs1 > s1 + 1e-12:
            wins1 += 1.0
        elif abs(obs1 - s1) <= 1e-12:
            wins1 += 0.5

        if obs2 > s2:
            wins2 += 1.0
        elif obs2 == s2:
            wins2 += 0.5

    return wins1 / n_perm, wins2 / n_perm


@njit(parallel=True, cache=True)
def mc_pmi12_perm_batch(
    A_ref: np.ndarray,
    candidates: np.ndarray,
    kA: int,
    kB: int,
    n_perm: int,
    base_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel batch Monte Carlo PMI_1 and PMI_2 for M candidate clusterings vs A_ref."""
    M = candidates.shape[0]
    pmi1 = np.empty(M, dtype=np.float64)
    pmi2 = np.empty(M, dtype=np.float64)
    N = len(A_ref)
    nlnn = phi_table_numba_q1(N)
    for m in prange(M):
        p1, p2 = _pmi12_single_perm_sparse(
            A_ref, candidates[m], kA, kB, n_perm, nlnn, base_seed + m
        )
        pmi1[m] = p1
        pmi2[m] = p2
    return pmi1, pmi2


@njit(cache=True)
def phi_table_numba_q1(N: int) -> np.ndarray:
    out = np.zeros(N + 1, dtype=np.float64)
    for k in range(1, N + 1):
        out[k] = float(k) * math.log(float(k))
    return out


@njit(cache=True)
def _pmi2_adaptive_sparse(
    a_labels: np.ndarray,
    b_labels: np.ndarray,
    kA: int,
    kB: int,
    target_err: float,
    min_perms: int,
    max_perms: int,
    seed: int,
) -> float:
    """Adaptive sparse-reset permutation MC for PMI_2."""
    np.random.seed(seed)
    N = len(a_labels)
    cm = np.zeros(kA * kB, dtype=np.int64)
    touched = np.empty(N, dtype=np.int64)
    nt = 0
    for i in range(N):
        idx = a_labels[i] * kB + b_labels[i]
        if cm[idx] == 0:
            touched[nt] = idx
            nt += 1
        cm[idx] += 1
    obs2 = 0
    for t in range(nt):
        idx = touched[t]
        v = cm[idx]
        obs2 += v * v
        cm[idx] = 0

    perm = a_labels.copy()
    wins = 0.0
    m = 0
    check_step = 200
    while m < max_perms:
        end_m = min(max_perms, m + check_step)
        for _ in range(end_m - m):
            for i in range(N - 1, 0, -1):
                j = np.random.randint(0, i + 1)
                tmp = perm[i]
                perm[i] = perm[j]
                perm[j] = tmp
            nt = 0
            for i in range(N):
                idx = perm[i] * kB + b_labels[i]
                if cm[idx] == 0:
                    touched[nt] = idx
                    nt += 1
                cm[idx] += 1
            s2 = 0
            for t in range(nt):
                idx = touched[t]
                v = cm[idx]
                s2 += v * v
                cm[idx] = 0
            if obs2 > s2:
                wins += 1.0
            elif obs2 == s2:
                wins += 0.5
        m = end_m
        if m >= min_perms:
            p_smooth = (wins + 0.5) / (float(m) + 1.0)
            if math.sqrt(p_smooth * (1.0 - p_smooth) / float(m)) <= target_err:
                break
        check_step = min(2000, max(200, m // 2))
    return wins / float(m)


@njit(parallel=True, cache=True)
def mc_pmi2_adaptive_batch(
    A_list: np.ndarray,
    B_list: np.ndarray,
    kA_list: np.ndarray,
    kB_list: np.ndarray,
    target_err: float,
    min_perms: int,
    max_perms: int,
    base_seed: int,
) -> np.ndarray:
    """Parallel adaptive MC PMI_2 for a batch of arbitrary (A, B) pairs."""
    n_pairs = A_list.shape[0]
    out = np.empty(n_pairs, dtype=np.float64)
    for idx in prange(n_pairs):
        out[idx] = _pmi2_adaptive_sparse(
            A_list[idx],
            B_list[idx],
            int(kA_list[idx]),
            int(kB_list[idx]),
            target_err,
            min_perms,
            max_perms,
            base_seed + idx,
        )
    return out


def generate_random_clusterings_fixed_k(
    N: int,
    K: int,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n_samples partitions of N items with EXACTLY K non-empty clusters."""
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


def sample_uniform_partition_bell(
    N: int,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly sample partitions over the full Bell set (Stam / Knuth [16]).

    Probability of choosing M urns is proportional to M^N / M! (evaluated in log-space).
    Assigning N balls uniformly to M urns and relabeling non-empty urns yields an
    exact uniform random set partition of {0..N-1}.
    Returns (labels_matrix (n_samples, N), k_counts (n_samples,)).
    """
    max_M = max(N + 50, int(N * 1.5))
    ms = np.arange(1, max_M + 1, dtype=np.float64)
    log_w = float(N) * np.log(ms) - gammaln(ms + 1.0)
    log_w -= np.max(log_w)
    probs = np.exp(log_w)
    probs /= np.sum(probs)

    M_draws = rng.choice(np.arange(1, max_M + 1, dtype=np.int64), size=n_samples, p=probs)
    labels = np.empty((n_samples, N), dtype=np.int64)
    ks = np.empty(n_samples, dtype=np.int64)

    for s in range(n_samples):
        M = int(M_draws[s])
        raw = rng.integers(0, M, size=N, dtype=np.int64)
        _, inv = np.unique(raw, return_inverse=True)
        labels[s] = inv
        ks[s] = int(inv.max()) + 1
    return labels, ks


def _all_partitions_of_set(items: list[int]):
    """Yield all set partitions of `items`."""
    if len(items) == 1:
        yield [items]
        return
    first = items[0]
    for smaller in _all_partitions_of_set(items[1:]):
        for n, subset in enumerate(smaller):
            yield smaller[:n] + [[first] + subset] + smaller[n + 1 :]
        yield [[first]] + smaller


def _partition_to_labels(part: list[list[int]], N: int) -> np.ndarray:
    lbl = np.empty(N, dtype=np.int64)
    for k, grp in enumerate(part):
        for item in grp:
            lbl[item] = k
    return lbl


def verify_metrics() -> None:
    """Verify Eq. (20) vs exact Lemma 3, sklearn ARI/AMI, and Klede Appendix A Table 3."""
    from sklearn.metrics.cluster import adjusted_mutual_info_score, adjusted_rand_score

    rng = np.random.default_rng(2023)
    for N, r, c in [(12, 3, 4), (40, 5, 6), (100, 10, 4)]:
        u = rng.integers(0, r, size=N)
        v = rng.integers(0, c, size=N)
        cm = contingency_from_labels(u, v)
        assert np.isclose(ari_from_cm(cm), adjusted_rand_score(u, v), atol=1e-12)
        assert np.isclose(
            ami1_from_cm(cm),
            adjusted_mutual_info_score(u, v, average_method="arithmetic"),
            atol=1e-12,
        )

        # Verify smi2_fast == Lemma 3 at q=2
        a = cm.sum(axis=1)
        b = cm.sum(axis=0)
        lg = get_lgamma_table(N)
        phi2 = phi_table(N, 2.0)
        m2, v2 = _mean_var_sum_phi_fast(a[a > 0], b[b > 0], N, lg, phi2)
        obs2 = float(np.sum(phi2[cm[cm > 0]]))
        smi2_exact = (obs2 - m2) / math.sqrt(v2) if v2 > 1e-15 else 0.0
        assert np.isclose(smi2_fast(cm), smi2_exact, atol=1e-10), (smi2_fast(cm), smi2_exact)

    # Verify Klede Appendix A Table 3 exact N=4 Type II bias counterexample!
    # A = {{0, 3}, {1, 2}}, B = all 7 partitions of 4 items into 2 clusters,
    # B' = all 6 partitions of 4 items into 3 clusters.
    A = np.array([0, 1, 1, 0], dtype=np.int64)
    parts_4 = list(_all_partitions_of_set([0, 1, 2, 3]))
    B_list = [_partition_to_labels(p, 4) for p in parts_4 if len(p) == 2]
    Bp_list = [_partition_to_labels(p, 4) for p in parts_4 if len(p) == 3]
    assert len(B_list) == 7 and len(Bp_list) == 6

    lg4 = get_lgamma_table(4)

    def _type2_win_prob(fn):
        vals_B = [fn(A, b) for b in B_list]
        vals_Bp = [fn(A, bp) for bp in Bp_list]
        acc = 0.0
        for vb in vals_B:
            for vbp in vals_Bp:
                if vb > vbp + 1e-12:
                    acc += 1.0
                elif abs(vb - vbp) <= 1e-12:
                    acc += 0.5
        return acc / (len(vals_B) * len(vals_Bp))

    expected_table3 = {
        "NMI": (lambda a, b: nmi_q(contingency_from_labels(a, b), 1.0), 1.0 / 7.0),
        "RI": (lambda a, b: rand_index(contingency_from_labels(a, b)), 1.0 / 3.0),
        "AMI1": (lambda a, b: ami1_from_cm(contingency_from_labels(a, b), lg=lg4), 11.0 / 21.0),
        "AMI2": (lambda a, b: ari_from_cm(contingency_from_labels(a, b)), 11.0 / 21.0),
        "SMI1": (lambda a, b: smi1_from_cm(contingency_from_labels(a, b), lg=lg4), 25.0 / 42.0),
        "SMI2": (lambda a, b: smi2_fast(contingency_from_labels(a, b)), 25.0 / 42.0),
    }

    for name, (fn, target) in expected_table3.items():
        got = _type2_win_prob(fn)
        assert np.isclose(got, target, atol=1e-12), f"{name}: got {got}, expected {target}"

    # Verify Type I unbiasedness (mean == 0.5) AND finite-N discrete Type II behavior on N=4
    for q_val, q_name in [(1.0, "PMI1"), (2.0, "PMI2")]:
        pmi_B = [exact_pmi_small_n(A, b, q_val) for b in B_list]
        pmi_Bp = [exact_pmi_small_n(A, bp, q_val) for bp in Bp_list]
        assert np.isclose(np.mean(pmi_B), 0.5, atol=1e-12), (q_name, np.mean(pmi_B))
        assert np.isclose(np.mean(pmi_Bp), 0.5, atol=1e-12), (q_name, np.mean(pmi_Bp))
        win_prob = _type2_win_prob(lambda a, b, qv=q_val: exact_pmi_small_n(a, b, qv))
        # On N=4, skewed discrete atoms ({1/3,1/2,5/6} vs {1/3,5/6}) break Klede Eq.(16),
        # yielding exact 25/42 (whereas larger N -> Uniform[0,1] recovers ~0.5 empirically).
        assert np.isclose(win_prob, 25.0 / 42.0, atol=1e-12), (q_name, win_prob)

    print(
        "Klede-2023 verify_metrics() PASSED: exact sklearn parity, Eq.(20) == Lemma 3, "
        "ALL Appendix A Table 3 exact fractions (NMI=1/7, RI=1/3, AMI1=AMI2=11/21, "
        "SMI1=SMI2=25/42) verified to < 1e-12, and PMI1/PMI2 Type I == 0.5 (with "
        "N=4 discrete Type II nuance == 25/42 documented)."
    )


if __name__ == "__main__":
    verify_metrics()
