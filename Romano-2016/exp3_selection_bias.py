"""Reproduce Section 5.2 (Fig. 10) of Romano et al. (2016): Selection Bias Experiment.

Setup (p. 17-18):
  - Fixed reference partition V on N = 100 objects with c = 4 evenly sized sets ([25,25,25,25]).
  - Repeat 5,000 times: generate independent random partitions U_r for r = 2..10
    (each with exact r non-empty clusters).
  - Select the winning r under NMI_q, AMI_q, and exact SMI_q for q in {1.001, 2.0, 3.0}.
  - Expected unbiased selection probability is uniform 1/9 ≈ 0.1111 across r = 2..10.
"""

from __future__ import annotations

import csv
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import (
    contingency_from_labels,
    generate_random_clusterings,
    get_lgamma_table,
    mean_var_comb2_fast,
    mean_var_two_phis_numba,
    nmi_q,
    phi_table,
)


def _add_argmax_votes(counts: np.ndarray, scores: np.ndarray) -> None:
    """Distribute 1.0 vote fairly across tied maxima."""
    m = np.max(scores)
    winners = np.flatnonzero(np.abs(scores - m) <= 1e-12)
    counts[winners] += 1.0 / len(winners)


def run_exp3(
    output_dir: str | Path | None = None,
    n_sims: int = 5000,
    seed: int = 2016,
) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    N = 100
    c = 4
    V = np.repeat(np.arange(c, dtype=np.int64), N // c)
    b = np.full(c, N // c, dtype=np.int64)
    r_values = list(range(2, 11))  # 2..10 (9 candidates)
    n_r = len(r_values)
    q_values = (1.001, 2.0, 3.0)

    lg = get_lgamma_table(N)
    phi_1001 = phi_table(N, 1.001)
    phi_2 = phi_table(N, 2.0)
    phi_3 = phi_table(N, 3.0)
    sum_b_1001 = float(np.sum(phi_1001[b]))
    sum_b_3 = float(np.sum(phi_3[b]))
    sum_b_c2 = float(np.sum(b * (b - 1.0) / 2.0))

    # Pre-generate all n_sims random candidates per r
    pool = {r: generate_random_clusterings(N, r, n_sims, rng) for r in r_values}

    # Cache exact (mean, var) keyed by sorted marginal sizes of U (since b is constant!)
    mv_cache_13: dict[tuple[int, ...], tuple[float, float, float, float]] = {}
    mv_cache_2: dict[tuple[int, ...], tuple[float, float]] = {}

    # Warm up Numba JIT before loop
    _warm_a = np.array([50, 50], dtype=np.int64)
    mean_var_two_phis_numba(_warm_a, b, N, lg, phi_1001, phi_3)

    families = ("NMI", "AMI", "SMI")
    votes = {(fam, q): np.zeros(n_r, dtype=np.float64) for fam in families for q in q_values}

    for sim in range(n_sims):
        sc_nmi = {q: np.empty(n_r, dtype=np.float64) for q in q_values}
        sc_ami = {q: np.empty(n_r, dtype=np.float64) for q in q_values}
        sc_smi = {q: np.empty(n_r, dtype=np.float64) for q in q_values}

        for idx_r, r in enumerate(r_values):
            u = pool[r][sim]
            cm = contingency_from_labels(u, V, r=r, c=c)
            a = cm.sum(axis=1)
            a_key = tuple(int(x) for x in np.sort(a))

            # q = 1.001 and q = 3.0 via shared exact Lemma 3 cache
            mv13 = mv_cache_13.get(a_key)
            if mv13 is None:
                mv13 = mean_var_two_phis_numba(a, b, N, lg, phi_1001, phi_3)
                mv_cache_13[a_key] = mv13
            m1, v1, m3, v3 = mv13

            # q = 2.0 via closed-form O(k_A + k_B) variance
            mv2 = mv_cache_2.get(a_key)
            if mv2 is None:
                mv2 = mean_var_comb2_fast(a, b, N)
                mv_cache_2[a_key] = mv2
            m_c2, v_c2 = mv2

            nz = cm[cm > 0]
            # q = 1.001
            obs1 = float(np.sum(phi_1001[nz]))
            max1 = 0.5 * (float(np.sum(phi_1001[a])) + sum_b_1001)
            sc_nmi[1.001][idx_r] = nmi_q(cm, 1.001)
            sc_ami[1.001][idx_r] = (obs1 - m1) / (max1 - m1) if abs(max1 - m1) > 1e-15 else 0.0
            sc_smi[1.001][idx_r] = (obs1 - m1) / np.sqrt(v1) if v1 > 1e-15 else 0.0

            # q = 2.0
            obs_c2 = float(np.sum(nz * (nz - 1.0) / 2.0))
            max_c2 = 0.5 * (float(np.sum(a * (a - 1.0) / 2.0)) + sum_b_c2)
            sc_nmi[2.0][idx_r] = nmi_q(cm, 2.0)
            sc_ami[2.0][idx_r] = (obs_c2 - m_c2) / (max_c2 - m_c2) if abs(max_c2 - m_c2) > 1e-15 else 0.0
            sc_smi[2.0][idx_r] = (obs_c2 - m_c2) / np.sqrt(v_c2) if v_c2 > 1e-15 else 0.0

            # q = 3.0
            obs3 = float(np.sum(phi_3[nz]))
            max3 = 0.5 * (float(np.sum(phi_3[a])) + sum_b_3)
            sc_nmi[3.0][idx_r] = nmi_q(cm, 3.0)
            sc_ami[3.0][idx_r] = (obs3 - m3) / (max3 - m3) if abs(max3 - m3) > 1e-15 else 0.0
            sc_smi[3.0][idx_r] = (obs3 - m3) / np.sqrt(v3) if v3 > 1e-15 else 0.0

        for q in q_values:
            _add_argmax_votes(votes[("NMI", q)], sc_nmi[q])
            _add_argmax_votes(votes[("AMI", q)], sc_ami[q])
            _add_argmax_votes(votes[("SMI", q)], sc_smi[q])

    probs = {k: v / float(n_sims) for k, v in votes.items()}

    csv_rows: list[dict] = []
    for fam in families:
        for q in q_values:
            for idx_r, r in enumerate(r_values):
                csv_rows.append(
                    {
                        "family": fam,
                        "q": q,
                        "r": r,
                        "selection_prob": float(probs[(fam, q)][idx_r]),
                        "uniform_target": 1.0 / n_r,
                    }
                )

    csv_path = results_dir / "exp3_selection_bias.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    _plot_fig10(r_values, probs, results_dir / "fig10_selection_bias.png")

    elapsed = time.perf_counter() - t_start
    print(f"Romano Exp 3 finished in {elapsed:.2f}s (unique marginals cached: {len(mv_cache_13)}) -> {csv_path}")
    summary = {}
    for (fam, q), p_arr in probs.items():
        summary[f"{fam}_q{q}"] = {
            "probs": [round(float(x), 4) for x in p_arr],
            "max_abs_dev_from_uniform": round(float(np.max(np.abs(p_arr - 1.0 / n_r))), 4),
            "tv_distance": round(float(0.5 * np.sum(np.abs(p_arr - 1.0 / n_r))), 4),
        }
        print(f"  {fam:3s} (q={q:5g}): max|dev|={summary[f'{fam}_q{q}']['max_abs_dev_from_uniform']:.4f}, probs={np.round(p_arr, 3)}")

    return {"elapsed_sec": elapsed, "stats": summary}


def _plot_fig10(r_values: list[int], probs: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(12.2, 8.8), dpi=160, sharex=True)
    families = [("SMI", r"$\mathrm{SMI}_q$", "#1f77b4", "o", (0.0, 0.16)),
                ("AMI", r"$\mathrm{AMI}_q$", "#d62728", "x", (0.0, 0.25)),
                ("NMI", r"$\mathrm{NMI}_q$", "#2ca02c", "s", (0.0, 0.65))]
    q_values = (1.001, 2.0, 3.0)
    uniform = 1.0 / len(r_values)

    for row_idx, (fam, fam_lbl, col, mk, ylim) in enumerate(families):
        for col_idx, q in enumerate(q_values):
            ax = axes[row_idx, col_idx]
            p = probs[(fam, q)]
            ax.plot(r_values, p, color=col, marker=mk, lw=1.8, markersize=5.0)
            ax.axhline(uniform, color="#555555", ls="--", lw=1.0, alpha=0.85, label="Unbiased (1/9)" if row_idx == 0 and col_idx == 0 else None)
            ax.set_ylim(*ylim)
            ax.set_xticks(r_values)
            ax.grid(True, ls=":", alpha=0.45)

            if row_idx == 0:
                ax.set_title(f"Probability of selection ($q = {q:g}$)", fontsize=10.2, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(fam_lbl, fontsize=10.5, fontweight="bold")
            if row_idx == 2:
                ax.set_xlabel("Number of sets $r$ in $U$", fontsize=9.5)

    fig.suptitle(
        "Reproducing Fig. 10 (Romano et al., 2016): Selection Bias Across $N=100, c=4$ (5,000 simulations)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp3()
