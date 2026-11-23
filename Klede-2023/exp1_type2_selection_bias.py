"""Reproduce Section 3.2 (Fig. 1a-f) of Klede et al. (2023): Type II Selection Bias.

Setup (p. 3-4):
  - Fixed reference partition A of N = 500 elements into k_A = 10 even clusters ([50]*10).
  - Repeat 5,000 times: draw independent random clusterings B with
    k_B in {2, 6, 10, 14, 18, 22} (exact k_B non-empty clusters).
  - Select winning k_B under MI, AMI_1, PMI_1, RI, AMI_2 (ARI), PMI_2 (and also track Phi(SMI_2)).
  - Fair tie breaking: equal fractional credit across tied maxima.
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
    ami1_from_cm,
    ari_from_cm,
    contingency_from_labels,
    generate_random_clusterings_fixed_k,
    get_lgamma_table,
    mc_pmi12_perm_batch,
    mi_q,
    phi_smi2,
    rand_index,
    _expected_sum_phi,
    phi_table,
)


def _add_argmax_votes(counts: np.ndarray, scores: np.ndarray) -> None:
    m = np.max(scores)
    winners = np.flatnonzero(np.abs(scores - m) <= 1e-12)
    counts[winners] += 1.0 / len(winners)


def run_exp1(
    output_dir: str | Path | None = None,
    n_reps: int = 5000,
    n_perm: int = 1000,
    seed: int = 2023,
) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    N = 500
    kA = 10
    A_ref = np.repeat(np.arange(kA, dtype=np.int64), N // kA)
    a_marg = np.full(kA, N // kA, dtype=np.int64)
    kB_values = [2, 6, 10, 14, 18, 22]
    n_k = len(kB_values)

    lg = get_lgamma_table(N)
    phi1 = phi_table(N, 1.0)
    sum_phi1_a = float(np.sum(phi1[a_marg]))
    emi1_cache: dict[tuple[int, ...], float] = {}

    # Warm up Numba parallel PMI sampler
    _dummy = generate_random_clusterings_fixed_k(N, 2, 4, rng)
    mc_pmi12_perm_batch(A_ref, _dummy, kA, 2, 10, 1)

    metrics = ("MI", "AMI_1", "PMI_1", "RI", "AMI_2", "PMI_2", "Phi_SMI_2")
    scores = {m: np.empty((n_reps, n_k), dtype=np.float64) for m in metrics}

    for idx_k, kB in enumerate(kB_values):
        t_k = time.perf_counter()
        cands = generate_random_clusterings_fixed_k(N, kB, n_reps, rng)

        pmi1_arr, pmi2_arr = mc_pmi12_perm_batch(
            A_ref, cands, kA, kB, n_perm, seed * 100 + idx_k * 100000
        )
        scores["PMI_1"][:, idx_k] = pmi1_arr
        scores["PMI_2"][:, idx_k] = pmi2_arr

        for r in range(n_reps):
            cm = contingency_from_labels(A_ref, cands[r], r=kA, c=kB)
            b = cm.sum(axis=0)
            b_key = tuple(int(x) for x in np.sort(b))
            exp1 = emi1_cache.get(b_key)
            if exp1 is None:
                exp1 = _expected_sum_phi(a_marg, b, N, lg, phi1)
                emi1_cache[b_key] = exp1

            obs1 = float(np.sum(phi1[cm[cm > 0]]))
            max1 = 0.5 * (sum_phi1_a + float(np.sum(phi1[b])))
            scores["AMI_1"][r, idx_k] = (
                (obs1 - exp1) / (max1 - exp1) if abs(max1 - exp1) > 1e-15 else 0.0
            )
            scores["MI"][r, idx_k] = mi_q(cm, 1.0)
            scores["RI"][r, idx_k] = rand_index(cm)
            scores["AMI_2"][r, idx_k] = ari_from_cm(cm)
            scores["Phi_SMI_2"][r, idx_k] = phi_smi2(cm)

        print(f"  kB={kB:2d} done in {time.perf_counter() - t_k:.2f}s (emi1 cache: {len(emi1_cache)})")

    probs: dict[str, np.ndarray] = {}
    for m in metrics:
        votes = np.zeros(n_k, dtype=np.float64)
        mat = scores[m]
        for r in range(n_reps):
            _add_argmax_votes(votes, mat[r])
        probs[m] = votes / float(n_reps)

    csv_rows: list[dict] = []
    for m in metrics:
        for idx_k, kB in enumerate(kB_values):
            csv_rows.append(
                {
                    "metric": m,
                    "kB": kB,
                    "selection_prob": float(probs[m][idx_k]),
                    "uniform_target": 1.0 / n_k,
                }
            )

    csv_path = results_dir / "exp1_type2_selection_bias.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    _plot_fig1(kB_values, probs, results_dir / "fig1_type2_selection_bias.png")

    elapsed = time.perf_counter() - t_start
    print(f"Klede Exp 1 finished in {elapsed:.2f}s -> {csv_path}")
    summary = {}
    for m in metrics:
        p = probs[m]
        summary[m] = {
            "probs": [round(float(x), 4) for x in p],
            "max_abs_dev_from_uniform": round(float(np.max(np.abs(p - 1.0 / n_k))), 4),
            "tv_distance": round(float(0.5 * np.sum(np.abs(p - 1.0 / n_k))), 4),
        }
        print(f"  {m:9s}: max|dev|={summary[m]['max_abs_dev_from_uniform']:.4f}, probs={np.round(p, 3)}")

    return {"elapsed_sec": elapsed, "stats": summary}


def _plot_fig1(kB_values: list[int], probs: dict[str, np.ndarray], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.6), dpi=160, sharex=True)
    panels = [
        ("MI", "a) MI", "#1f77b4", (0.0, 1.05)),
        ("AMI_1", r"b) $\mathrm{AMI}_1$ (AMI)", "#d62728", (0.0, 0.25)),
        ("PMI_1", r"c) $\mathrm{PMI}_1$", "#2ca02c", (0.0, 0.25)),
        ("RI", "d) RI", "#1f77b4", (0.0, 1.05)),
        ("AMI_2", r"e) $\mathrm{AMI}_2$ (ARI)", "#d62728", (0.0, 0.25)),
        ("PMI_2", r"f) $\mathrm{PMI}_2$", "#2ca02c", (0.0, 0.25)),
    ]
    uniform = 1.0 / len(kB_values)
    x = np.arange(len(kB_values))

    for ax, (key, title, col, ylim) in zip(axes.ravel(), panels):
        ax.bar(x, probs[key], width=0.65, color=col, alpha=0.85, edgecolor="#222222", linewidth=0.7)
        ax.axhline(uniform, color="#333333", ls="--", lw=1.1, label="Unbiased (1/6)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in kB_values])
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", ls=":", alpha=0.45)

    axes[0, 0].set_ylabel("Selection probability", fontsize=9.5)
    axes[1, 0].set_ylabel("Selection probability", fontsize=9.5)
    for col_idx in range(3):
        axes[1, col_idx].set_xlabel("Selected number of clusters $k_B$", fontsize=9.5)

    fig.suptitle(
        "Reproducing Fig. 1 (Klede et al., 2023): Type II Selection Bias ($N=500, k_A=10$, 5,000 repetitions)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp1()
