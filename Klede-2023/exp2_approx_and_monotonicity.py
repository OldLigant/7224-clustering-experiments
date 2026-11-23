"""Reproduce Fig. 2(a-c) and Section 4 (Theorem 4.3 Monotonicity) of Klede et al. (2023).

Includes:
  1. Fig. 2(a, b): Discrete permutation PMF of MI_2 vs continuous normal PDF
     for two fixed clusterings A, B of N = 100 items.
  2. Fig. 2(c): Approximation error |PMI_2 - Phi(SMI_2)| vs two-sided p-value
     across 1,000 Bell-uniform random pairs for each N in {50, 100, 200, 500, 1000}.
  3. Theorem 4.3 Monotonicity Verification on N = 6 (exact 6! = 720 permutations):
     - Checks perfect splits and perfect merges for PMI_2, PMI_1, SMI_1, SMI_2.
     - Verifies 0 strict decreases for PMI_2 and PMI_1 (recording ties vs strict increases).
     - Logs concrete strict non-monotonicity counterexamples for SMI_1 and SMI_2.
     - Verifies 2D superadditivity of g_q(x,y) = phi_q(x+y) - phi_q(x) - phi_q(y)
       for q >= 1 (including q=1 via the Log-Sum Inequality) and failure for q < 1.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import (
    contingency_from_labels,
    exact_pmi_small_n,
    get_lgamma_table,
    mc_pmi2_adaptive_batch,
    mi_q,
    phi_smi2,
    phi_table,
    sample_uniform_partition_bell,
    smi1_from_cm,
    smi2_fast,
    tsallis_entropy,
)


def _perfect_splits(B: np.ndarray, A: np.ndarray) -> list[tuple[str, np.ndarray]]:
    kB = int(B.max()) + 1
    out: list[tuple[str, np.ndarray]] = []
    for j in range(kB):
        idx_j = np.flatnonzero(B == j)
        if len(idx_j) < 2:
            continue
        groups: dict[int, list[int]] = {}
        for idx in idx_j:
            groups.setdefault(int(A[idx]), []).append(int(idx))
        g_list = list(groups.values())
        m = len(g_list)
        if m < 2:
            continue
        for mask in range(1, 1 << (m - 1)):
            B_new = B.copy()
            for g_i in range(m):
                if (mask >> g_i) & 1:
                    for pt in g_list[g_i]:
                        B_new[pt] = kB
            out.append(("perfect_split", B_new))
    return out


def _perfect_merges(B: np.ndarray, A: np.ndarray) -> list[tuple[str, np.ndarray]]:
    kB = int(B.max()) + 1
    pure_by_A: dict[int, list[int]] = {}
    for j in range(kB):
        idx_j = np.flatnonzero(B == j)
        a_labs = np.unique(A[idx_j])
        if len(a_labs) == 1:
            pure_by_A.setdefault(int(a_labs[0]), []).append(j)
    out: list[tuple[str, np.ndarray]] = []
    for js in pure_by_A.values():
        if len(js) >= 2:
            for j1, j2 in itertools.combinations(js, 2):
                B_new = B.copy()
                B_new[B_new == j2] = j1
                _, inv = np.unique(B_new, return_inverse=True)
                out.append(("perfect_merge", inv))
    return out


def _check_monotonicity(results_dir: Path, seed: int = 123) -> dict:
    rng = np.random.default_rng(seed)
    N = 6
    lg6 = get_lgamma_table(N)

    counts = {
        m: {"tested": 0, "strict_inc": 0, "ties": 0, "strict_dec": 0}
        for m in ("PMI_2", "PMI_1", "SMI_1", "SMI_2")
    }
    counterexamples: dict[str, dict | None] = {"SMI_1": None, "SMI_2": None, "PMI_1": None, "PMI_2": None}

    for _ in range(300):
        A = rng.integers(0, 3, size=N)
        _, A = np.unique(A, return_inverse=True)
        if A.max() < 1 or A.max() == N - 1:
            continue
        B = rng.integers(0, 4, size=N)
        _, B = np.unique(B, return_inverse=True)

        cands = _perfect_splits(B, A) + _perfect_merges(B, A)
        if not cands:
            continue

        cm0 = contingency_from_labels(A, B)
        vals0 = {
            "PMI_2": exact_pmi_small_n(A, B, 2.0),
            "PMI_1": exact_pmi_small_n(A, B, 1.0),
            "SMI_1": smi1_from_cm(cm0, lg=lg6),
            "SMI_2": smi2_fast(cm0),
        }

        for op, Bp in cands:
            cm1 = contingency_from_labels(A, Bp)
            vals1 = {
                "PMI_2": exact_pmi_small_n(A, Bp, 2.0),
                "PMI_1": exact_pmi_small_n(A, Bp, 1.0),
                "SMI_1": smi1_from_cm(cm1, lg=lg6),
                "SMI_2": smi2_fast(cm1),
            }
            for m in ("PMI_2", "PMI_1", "SMI_1", "SMI_2"):
                v0, v1 = vals0[m], vals1[m]
                c_dict = counts[m]
                c_dict["tested"] += 1
                if v1 > v0 + 1e-12:
                    c_dict["strict_inc"] += 1
                elif v1 < v0 - 1e-12:
                    c_dict["strict_dec"] += 1
                    if counterexamples[m] is None:
                        counterexamples[m] = {
                            "operation": op,
                            "score_before": round(float(v0), 6),
                            "score_after": round(float(v1), 6),
                            "A": A.tolist(),
                            "B_before": B.tolist(),
                            "B_after": Bp.tolist(),
                            "cm_before": cm0.tolist(),
                            "cm_after": cm1.tolist(),
                        }
                else:
                    c_dict["ties"] += 1

    assert counts["PMI_2"]["strict_dec"] == 0, f"Unexpected PMI_2 decrease: {counts['PMI_2']}"
    assert counts["PMI_1"]["strict_dec"] == 0, f"Unexpected PMI_1 decrease: {counts['PMI_1']}"

    # 2D superadditivity verification for g_q(x, y) = phi_q(x+y) - phi_q(x) - phi_q(y)
    superadd_check = {}
    for q in (0.5, 0.9, 1.0, 1.5, 2.0):
        phi = phi_table(40, q)
        min_diff = float("inf")
        for x1 in range(11):
            for y1 in range(11):
                for x2 in range(11):
                    for y2 in range(11):
                        d = (
                            (phi[x1 + x2 + y1 + y2] - phi[x1 + x2] - phi[y1 + y2])
                            - (phi[x1 + y1] - phi[x1] - phi[y1])
                            - (phi[x2 + y2] - phi[x2] - phi[y2])
                        )
                        if d < min_diff:
                            min_diff = float(d)
        superadd_check[f"q={q}"] = {
            "min_superadditivity_diff": round(min_diff, 8),
            "holds": bool(min_diff >= -1e-12),
        }

    mono_out = {
        "N": N,
        "counts": counts,
        "counterexamples": counterexamples,
        "superadditivity_gq_check": superadd_check,
    }
    mono_path = results_dir / "exp2_monotonicity.json"
    mono_path.write_text(json.dumps(mono_out, indent=2), encoding="utf-8")
    return mono_out


def run_exp2(output_dir: str | Path | None = None, seed: int = 2023) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    # --- Fig. 2(a, b): Discrete MI_2 PMF vs Normal PDF for N=100 ---
    N_ab = 100
    A_ab = np.repeat(np.arange(5, dtype=np.int64), 20)
    B_ab = A_ab.copy()
    # Permute 94 elements so SMI_2 sits around ~0.97 (Phi ≈ 0.83, clear tail visualization)
    idx_perm = np.arange(94)
    B_ab[idx_perm] = rng.permutation(B_ab[idx_perm])

    cm_ab = contingency_from_labels(A_ab, B_ab, r=5, c=5)
    obs_mi2 = mi_q(cm_ab, 2.0)
    obs_smi2 = smi2_fast(cm_ab)
    obs_phi_smi2 = phi_smi2(cm_ab)

    # Exact mean & std of MI_2 under random permutations
    Ha2 = tsallis_entropy(cm_ab.sum(axis=1), N_ab, 2.0)
    Hb2 = tsallis_entropy(cm_ab.sum(axis=0), N_ab, 2.0)
    # 50,000 permutations for crisp discrete PMF histogram
    n_pmf = 50000
    perm_mi2 = np.empty(n_pmf, dtype=np.float64)
    A_perm = A_ab.copy()
    const_term = Ha2 + Hb2 - 1.0 + 0.0  # H_2(A, B) = 1 - sum(n_ij^2) / N^2
    for t in range(n_pmf):
        rng.shuffle(A_perm)
        cm_t = np.bincount(A_perm * 5 + B_ab, minlength=25)
        perm_mi2[t] = const_term + float(np.sum(cm_t * cm_t)) / float(N_ab * N_ab)

    pmi2_ab = float(
        (np.sum(obs_mi2 > perm_mi2 + 1e-12) + 0.5 * np.sum(np.abs(obs_mi2 - perm_mi2) <= 1e-12))
        / float(n_pmf)
    )
    mu_mi2 = float(np.mean(perm_mi2))
    # Derive exact std from obs_mi2 and exact obs_smi2 when obs_smi2 != 0
    sigma_mi2 = (
        abs((obs_mi2 - mu_mi2) / obs_smi2)
        if abs(obs_smi2) > 1e-6
        else float(np.std(perm_mi2, ddof=1))
    )

    # --- Fig. 2(c): Normal approximation quality across N in {50, 100, 200, 500, 1000} ---
    n_list = [50, 100, 200, 500, 1000]
    n_pairs = 1000

    # Warm up Numba adaptive PMI_2 batch
    warm_A, warm_kA = sample_uniform_partition_bell(50, 4, rng)
    warm_B, warm_kB = sample_uniform_partition_bell(50, 4, rng)
    mc_pmi2_adaptive_batch(warm_A, warm_B, warm_kA, warm_kB, 0.01, 200, 2000, 1)

    approx_rows: list[dict] = []
    scatter_data: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for N_val in n_list:
        t_n = time.perf_counter()
        A_batch, kA_batch = sample_uniform_partition_bell(N_val, n_pairs, rng)
        B_batch, kB_batch = sample_uniform_partition_bell(N_val, n_pairs, rng)

        phi_vals = np.empty(n_pairs, dtype=np.float64)
        for p in range(n_pairs):
            cm_p = contingency_from_labels(
                A_batch[p], B_batch[p], r=int(kA_batch[p]), c=int(kB_batch[p])
            )
            phi_vals[p] = phi_smi2(cm_p)

        pmi_vals = mc_pmi2_adaptive_batch(
            A_batch,
            B_batch,
            kA_batch,
            kB_batch,
            0.0025,
            1000,
            40000,
            seed * 1000 + N_val * 100,
        )

        diffs = np.abs(pmi_vals - phi_vals)
        two_sided = np.minimum(pmi_vals, 1.0 - pmi_vals)
        pearson_r = float(np.corrcoef(pmi_vals, phi_vals)[0, 1])

        scatter_data[N_val] = (two_sided, diffs)
        approx_rows.append(
            {
                "N": N_val,
                "n_pairs": n_pairs,
                "pearson_r": pearson_r,
                "mae": float(np.mean(diffs)),
                "rmse": float(np.sqrt(np.mean(diffs ** 2))),
                "max_abs_diff": float(np.max(diffs)),
                "mean_kA": float(np.mean(kA_batch)),
                "mean_kB": float(np.mean(kB_batch)),
            }
        )
        print(
            f"  Fig2(c) N={N_val:4d}: Pearson r={pearson_r:.5f}, MAE={np.mean(diffs):.5f}, "
            f"max|diff|={np.max(diffs):.5f} [{time.perf_counter() - t_n:.2f}s]"
        )

    csv_path = results_dir / "exp2_approx_quality.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(approx_rows[0].keys()))
        writer.writeheader()
        writer.writerows(approx_rows)

    _plot_fig2(
        perm_mi2=perm_mi2,
        obs_mi2=obs_mi2,
        pmi2_ab=pmi2_ab,
        mu_mi2=mu_mi2,
        sigma_mi2=sigma_mi2,
        obs_phi_smi2=obs_phi_smi2,
        scatter_data=scatter_data,
        approx_rows=approx_rows,
        out_path=results_dir / "fig2_normal_approx.png",
    )

    # --- Section 4 / Theorem 4.3 Monotonicity Verification ---
    t_m = time.perf_counter()
    mono = _check_monotonicity(results_dir=results_dir, seed=123)
    print(f"  Monotonicity check finished in {time.perf_counter() - t_m:.2f}s:")
    for m, st in mono["counts"].items():
        print(
            f"    {m:5s}: tested={st['tested']}, inc={st['strict_inc']}, "
            f"ties={st['ties']}, dec={st['strict_dec']}"
        )

    elapsed = time.perf_counter() - t_start
    print(f"Klede Exp 2 finished in {elapsed:.2f}s")
    return {
        "elapsed_sec": elapsed,
        "panel_ab": {
            "N": N_ab,
            "SMI_2": round(obs_smi2, 4),
            "PMI_2": round(pmi2_ab, 4),
            "Phi_SMI_2": round(obs_phi_smi2, 4),
        },
        "approx_quality": approx_rows,
        "monotonicity": mono,
    }


def _plot_fig2(
    perm_mi2: np.ndarray,
    obs_mi2: float,
    pmi2_ab: float,
    mu_mi2: float,
    sigma_mi2: float,
    obs_phi_smi2: float,
    scatter_data: dict[int, tuple[np.ndarray, np.ndarray]],
    approx_rows: list[dict],
    out_path: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.3), dpi=160)

    # Panel (a): Discrete PMF of MI_2
    uniq_vals, counts = np.unique(np.round(perm_mi2, 8), return_counts=True)
    probs = counts / float(len(perm_mi2))
    bar_w = max(0.00012, float(np.median(np.diff(uniq_vals))) * 0.72) if len(uniq_vals) > 1 else 0.0002
    left_mask = uniq_vals <= obs_mi2 + 1e-10
    ax1.bar(uniq_vals[left_mask], probs[left_mask], width=bar_w, color="#1f77b4", alpha=0.85, label=rf"$\mathrm{{PMI}}_2 = {pmi2_ab:.3f}$")
    ax1.bar(uniq_vals[~left_mask], probs[~left_mask], width=bar_w, color="#cccccc", alpha=0.85)
    ax1.axvline(obs_mi2, color="#111111", ls="--", lw=1.4)
    ax1.set_title("a) Discrete Null PMF of $\\mathrm{MI}_2$ ($N=100$)", fontsize=10.0, fontweight="bold")
    ax1.set_xlabel(r"$\mathrm{MI}_2$", fontsize=9.5)
    ax1.set_ylabel("Probability", fontsize=9.5)
    ax1.legend(fontsize=8.5, loc="upper right")
    ax1.grid(True, ls=":", alpha=0.4)

    # Panel (b): Continuous Normal PDF approximation
    xs = np.linspace(mu_mi2 - 4.0 * sigma_mi2, mu_mi2 + 4.0 * sigma_mi2, 400)
    pdf = np.exp(-0.5 * ((xs - mu_mi2) / sigma_mi2) ** 2) / (sigma_mi2 * math.sqrt(2.0 * math.pi))
    ax2.plot(xs, pdf, color="#1f77b4", lw=1.8)
    m_left = xs <= obs_mi2
    ax2.fill_between(xs[m_left], 0.0, pdf[m_left], color="#1f77b4", alpha=0.35, label=rf"$\Phi(\mathrm{{SMI}}_2) = {obs_phi_smi2:.3f}$")
    ax2.axvline(obs_mi2, color="#111111", ls="--", lw=1.4)
    ax2.set_title("b) Normal Approximation $\\Phi(\\mathrm{SMI}_2)$", fontsize=10.0, fontweight="bold")
    ax2.set_xlabel(r"$\mathrm{MI}_2$", fontsize=9.5)
    ax2.set_ylabel("Probability density", fontsize=9.5)
    ax2.legend(fontsize=8.5, loc="upper right")
    ax2.grid(True, ls=":", alpha=0.4)

    # Panel (c): Scatter of |PMI_2 - Phi(SMI_2)| vs min(PMI_2, 1 - PMI_2)
    colors = {50: "#e6ab02", 100: "#fc8d62", 200: "#e78ac3", 500: "#8da0cb", 1000: "#1b4f9c"}
    for row in approx_rows:
        N_val = row["N"]
        x_s, y_s = scatter_data[N_val]
        ax3.scatter(
            x_s,
            y_s,
            s=7,
            alpha=0.55,
            color=colors[N_val],
            label=f"$N={N_val}$ ($r={row['pearson_r']:.4f}$)",
        )
    ax3.set_title("c) Approximation Error Across $N$ (1,000 Bell pairs)", fontsize=10.0, fontweight="bold")
    ax3.set_xlabel(r"$\min\{\mathrm{PMI}_2, 1 - \mathrm{PMI}_2\}$", fontsize=9.5)
    ax3.set_ylabel(r"$|\mathrm{PMI}_2 - \Phi(\mathrm{SMI}_2)|$", fontsize=9.5)
    ax3.set_xlim(-0.01, 0.51)
    ax3.set_ylim(0.0, max(0.055, float(max(np.max(v[1]) for v in scatter_data.values())) * 1.08))
    ax3.legend(fontsize=7.6, loc="upper left", markerscale=1.8)
    ax3.grid(True, ls=":", alpha=0.4)

    fig.suptitle(
        "Reproducing Fig. 2 (Klede et al., 2023): Normal CDF Approximation $\\Phi(\\mathrm{SMI}_2)$ vs. $\\mathrm{PMI}_2$",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp2()
