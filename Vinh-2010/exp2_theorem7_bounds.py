"""Reproduce Section 4.2 of Vinh et al. (2010): Theorem 7 upper bounds & N/K scaling.

Reproduces:
1. Exact numerical comparison in Section 4.2 (p. 2846-2847):
   - N=100,  a=[10]*10,   b=[2,4,6,8,10,10,12,14,16,18]:
       E{I}=0.4618 < tight_bound=0.5584 < simple_bound=0.5978
   - N=1000, a=[100]*10,  b=[20,40,60,80,100,100,120,140,160,180]:
       tight_bound=0.0764 < simple_bound=0.0780
2. Sweep across N/K in [5, 10, 20, 50, 100, 200, 500] (R=C=10) for balanced
   and skewed cluster size distributions, comparing exact E{I}, both Theorem 7
   upper bounds, and empirical Monte Carlo MI under random permutations.

Outputs:
  - results/exp2_theorem7_bounds.csv
  - results/fig_theorem7_bounds.png
"""

from __future__ import annotations

import csv
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import EMICache, evaluate_against_reference, theorem7_bounds


def _labels_from_sizes(sizes: np.ndarray) -> np.ndarray:
    return np.concatenate([np.full(int(s), k, dtype=np.int64) for k, s in enumerate(sizes)])


def run_exp2(
    output_dir: str | Path | None = None,
    n_mc: int = 2000,
    seed: int = 2010,
) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    K = 10  # R = C = 10 as in Section 4.2
    nk_ratios = [5, 10, 20, 50, 100, 200, 500]
    base_skew = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9], dtype=np.int64)  # sum = 50

    rows: list[dict] = []
    for ratio in nk_ratios:
        N = K * ratio
        cache = EMICache(N)
        a_bal = np.full(K, N // K, dtype=np.int64)
        b_skew = base_skew * (N // 50)

        for regime, b in [("balanced", a_bal), ("skewed", b_skew)]:
            exact_emi = cache.emi(a_bal, b)
            tight_b, simple_b = theorem7_bounds(a_bal, b, N=N)

            # Empirical Monte Carlo check via random permutations of fixed marginals
            u_ref = _labels_from_sizes(a_bal)
            v_base = _labels_from_sizes(b)
            v_perms = np.empty((n_mc, N), dtype=np.int64)
            for t in range(n_mc):
                v_perms[t] = rng.permutation(v_base)

            mc = evaluate_against_reference(
                u_ref=u_ref,
                candidates=v_perms,
                n_clusters_ref=K,
                n_clusters_cand=K,
                emi_cache=cache,
                metric_keys=("MI", "NMI_max", "AMI_max"),
            )

            row = {
                "regime": regime,
                "R": K,
                "C": K,
                "N": N,
                "N_over_K": ratio,
                "max_MI_lnK": float(np.log(K)),
                "exact_EMI": float(exact_emi),
                "tight_bound": float(tight_b),
                "simple_bound": float(simple_b),
                "mc_MI_mean": float(np.mean(mc["MI"])),
                "mc_MI_std": float(np.std(mc["MI"], ddof=1)),
                "mc_NMI_max_mean": float(np.mean(mc["NMI_max"])),
                "mc_AMI_max_mean": float(np.mean(mc["AMI_max"])),
                "emi_fraction_of_lnK": float(exact_emi / np.log(K)),
            }
            rows.append(row)

    csv_path = results_dir / "exp2_theorem7_bounds.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    _plot_theorem7(rows, results_dir / "fig_theorem7_bounds.png")

    elapsed = time.perf_counter() - t_start
    print(f"Exp 2 finished in {elapsed:.2f}s -> {csv_path}")
    return {"rows": rows, "elapsed_sec": elapsed}


def _plot_theorem7(rows: list[dict], out_path: Path) -> None:
    skewed = [r for r in rows if r["regime"] == "skewed"]
    balanced = [r for r in rows if r["regime"] == "balanced"]

    ratios = np.array([r["N_over_K"] for r in skewed], dtype=np.float64)
    emi_skew = np.array([r["exact_EMI"] for r in skewed])
    tight_skew = np.array([r["tight_bound"] for r in skewed])
    simple_skew = np.array([r["simple_bound"] for r in skewed])
    mc_skew = np.array([r["mc_MI_mean"] for r in skewed])

    emi_bal = np.array([r["exact_EMI"] for r in balanced])
    tight_bal = np.array([r["tight_bound"] for r in balanced])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)

    # Left: MI & Bounds decay with N/K (log-log scale)
    ax1.loglog(ratios, simple_skew, "k--", marker="s", markersize=4.5, label="Theorem 7 simple bound")
    ax1.loglog(ratios, tight_skew, color="#d62728", marker="^", markersize=5, label="Theorem 7 tight bound (skewed)")
    ax1.loglog(ratios, emi_skew, color="#1f77b4", marker="o", markersize=5, label=r"Exact $\mathbf{E}\{I\}$ (skewed)")
    ax1.loglog(ratios, mc_skew, color="#2ca02c", linestyle=":", marker="x", markersize=6, label="Monte Carlo MI (skewed)")
    ax1.loglog(ratios, emi_bal, color="#9467bd", linestyle="-.", marker="d", markersize=4.5, label=r"Exact $\mathbf{E}\{I\}$ (balanced)")

    ax1.axvline(100, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.text(108, 0.42, "Rule of thumb:\n$N/K \\geq 100$", fontsize=8.8, color="#333333")

    # Annotate Section 4.2 exact numbers at N/K=10 and N/K=100
    r10 = next(r for r in skewed if r["N_over_K"] == 10)
    r100 = next(r for r in skewed if r["N_over_K"] == 100)
    ax1.annotate(
        f"$N=100$:\n$\\mathbf{{E}}\\{{I\\}}={r10['exact_EMI']:.4f}$\nbounds={r10['tight_bound']:.4f}/{r10['simple_bound']:.4f}",
        xy=(10, r10["exact_EMI"]),
        xytext=(5.2, 0.08),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#cccccc"},
    )
    ax1.annotate(
        f"$N=1000$:\n$\\mathbf{{E}}\\{{I\\}}={r100['exact_EMI']:.4f}$\nbounds={r100['tight_bound']:.4f}/{r100['simple_bound']:.4f}",
        xy=(100, r100["tight_bound"]),
        xytext=(130, 0.12),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#cccccc"},
    )

    ax1.set_title("(a) Expected MI & Theorem 7 Upper Bounds ($R=C=10$)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("$N / K$ (samples per cluster)", fontsize=9.5)
    ax1.set_ylabel("Mutual Information / Bound (nats)", fontsize=9.5)
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)
    ax1.legend(fontsize=8.2, loc="lower left")

    # Right: Relative inflation E{I} / ln(K) and baseline NMI_max vs AMI_max
    ax2.semilogx(
        ratios,
        [r["mc_NMI_max_mean"] for r in skewed],
        color="#d62728",
        marker="o",
        markersize=5,
        linewidth=1.7,
        label=r"Unadjusted $\mathrm{NMI}_{max}$ baseline (skewed)",
    )
    ax2.semilogx(
        ratios,
        [r["mc_NMI_max_mean"] for r in balanced],
        color="#ff7f0e",
        marker="s",
        markersize=4.5,
        linewidth=1.5,
        label=r"Unadjusted $\mathrm{NMI}_{max}$ baseline (balanced)",
    )
    ax2.semilogx(
        ratios,
        [r["emi_fraction_of_lnK"] for r in skewed],
        color="#1f77b4",
        linestyle="--",
        marker="^",
        markersize=4.5,
        label=r"$\mathbf{E}\{I\} / \ln K$ (skewed)",
    )
    ax2.semilogx(
        ratios,
        [r["mc_AMI_max_mean"] for r in skewed],
        color="#2ca02c",
        marker="v",
        markersize=5,
        linewidth=1.7,
        label=r"Adjusted $\mathrm{AMI}_{max}$ baseline (skewed)",
    )
    ax2.axvline(100, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
    ax2.axhline(0.0, color="#999999", linestyle=":", linewidth=0.8)
    ax2.set_title("(b) Baseline Bias Relative to Maximum Entropy", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("$N / K$ (samples per cluster)", fontsize=9.5)
    ax2.set_ylabel("Baseline / Fraction of $\\ln K$", fontsize=9.5)
    ax2.set_ylim(-0.02, 0.45)
    ax2.grid(True, which="both", linestyle=":", alpha=0.4)
    ax2.legend(fontsize=8.3, loc="upper right")

    fig.suptitle(
        "Reproducing Section 4.2 (Vinh et al., 2010): Large-Sample Decay & When Adjustment Is Needed",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res = run_exp2()
    for r in res["rows"]:
        if r["regime"] == "skewed" and r["N"] in (100, 1000):
            print(
                f"N={r['N']:4d} (skewed): E{{I}}={r['exact_EMI']:.4f}, "
                f"tight={r['tight_bound']:.4f}, simple={r['simple_bound']:.4f}, "
                f"MC_MI={r['mc_MI_mean']:.4f}, MC_NMI={r['mc_NMI_max_mean']:.4f}"
            )
