"""Theoretical & numerical comparison of Newman RMI vs. AMI/ARI (Section III.E & Section V).

Three panels:
  (a) Penalty term scaling: exact hypergeometric E[I_0] (AMI's table entropy H(Q)/n, Eq. 36)
      vs. Newman's Diaconis-Efron (1/n) log2(Omega_DE) and sparse Békéssy (1/n) log2(Omega_B)
      for balanced R = C = K at N = 100 and N = 500.
  (b) Uncorrelated random-partition baselines (N = 100, fixed K_true = 5, K = 2..25, 400 reps):
      shows I_0 climbing steeply, AMI & ARI flat at 0, and RMI going strictly negative (< 0).
  (c) Exact vs. analytic log2(Omega(a, b)) accuracy on dense 2 x S tables (N=40, S=2..12)
      and sparse R = S tables (N=16, R=2..8).

Outputs:
  - results/exp3_penalty_scaling.csv
  - results/exp3_random_baselines.csv
  - results/exp3_omega_accuracy.csv
  - results/fig4_rmi_vs_ami_theory.png
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import (
    INV_LN2,
    ami_sum,
    ari,
    contingency_from_labels,
    exact_emi_i0_bits,
    exact_omega_2row,
    exact_omega_small,
    log_omega_bekessy,
    log_omega_diaconis_efron,
    mi_exact_bits,
    nrmi,
    rmi_bits,
)


def _balanced_counts(n: int, k: int) -> np.ndarray:
    a = np.full(k, n // k, dtype=np.int64)
    a[: n % k] += 1
    return a


def _sample_exact_k(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a single random partition of n items with exactly k non-empty clusters."""
    while True:
        lab = rng.integers(0, k, size=n, dtype=np.int64)
        if len(np.unique(lab)) == k:
            return lab


def run_exp3(output_dir: str | Path | None = None, seed: int = 42) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # --- Panel (a): Penalty term scaling E[I_0] vs log2(Omega_DE)/n vs log2(Omega_B)/n ---
    pen_rows: list[dict] = []
    for N, ks in [(100, list(range(2, 21))), (500, [2, 4, 6, 8, 10, 14, 18, 22, 28, 34, 40])]:
        for K in ks:
            a = _balanced_counts(N, K)
            e_i0 = exact_emi_i0_bits(a, a)
            de_pen = log_omega_diaconis_efron(a, a) * INV_LN2 / float(N)
            bek_pen = log_omega_bekessy(a, a) * INV_LN2 / float(N)
            pen_rows.append(
                {
                    "N": N,
                    "K": K,
                    "E_I0_bits": e_i0,
                    "DE_penalty_bits": de_pen,
                    "Bekessy_penalty_bits": bek_pen,
                    "ratio_DE_over_EI0": de_pen / e_i0 if e_i0 > 0 else math.nan,
                }
            )

    pen_csv = results_dir / "exp3_penalty_scaling.csv"
    with pen_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pen_rows[0].keys()))
        w.writeheader()
        w.writerows(pen_rows)

    sample_n100_k10 = next(r for r in pen_rows if r["N"] == 100 and r["K"] == 10)
    print(
        f"  Panel (a) N=100, K=10: E[I_0]={sample_n100_k10['E_I0_bits']:.4f}, "
        f"DE_pen={sample_n100_k10['DE_penalty_bits']:.4f} "
        f"(ratio={sample_n100_k10['ratio_DE_over_EI0']:.2f}x)"
    )

    # --- Panel (b): Random baseline (N=100, fixed K_true=5, K=2..25, 400 reps) ---
    N_b, K_ref, n_reps = 100, 5, 400
    u_ref = np.repeat(np.arange(K_ref, dtype=np.int64), N_b // K_ref)
    base_rows: list[dict] = []
    for K in list(range(2, 26)):
        vals = {m: np.empty(n_reps, dtype=np.float64) for m in ("I_0", "RMI", "AMI", "ARI", "NRMI")}
        for t in range(n_reps):
            v = _sample_exact_k(N_b, K, rng)
            cm = contingency_from_labels(u_ref, v)
            vals["I_0"][t] = mi_exact_bits(cm)
            vals["RMI"][t] = rmi_bits(cm, method="de")
            vals["AMI"][t] = ami_sum(cm)
            vals["ARI"][t] = ari(cm)
            vals["NRMI"][t] = nrmi(cm, method="de")
        row = {"N": N_b, "K_ref": K_ref, "K": K}
        for m in ("I_0", "RMI", "AMI", "ARI", "NRMI"):
            row[f"{m}_mean"] = float(np.mean(vals[m]))
            row[f"{m}_std"] = float(np.std(vals[m], ddof=1))
        base_rows.append(row)

    base_csv = results_dir / "exp3_random_baselines.csv"
    with base_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(base_rows[0].keys()))
        w.writeheader()
        w.writerows(base_rows)

    last_b = base_rows[-1]
    print(
        f"  Panel (b) N=100, K_ref=5, K=25: I_0={last_b['I_0_mean']:.3f}, "
        f"RMI={last_b['RMI_mean']:.3f}, AMI={last_b['AMI_mean']:.4f}, ARI={last_b['ARI_mean']:.4f}"
    )

    # --- Panel (c): Exact vs Diaconis-Efron vs Békéssy log2(Omega) ---
    acc_rows: list[dict] = []
    # Dense/2-row regime: N=40, R=2, S=2..12
    for S in range(2, 13):
        a = _balanced_counts(40, 2)
        b = _balanced_counts(40, S)
        ex = math.log2(exact_omega_2row(a, b))
        de = log_omega_diaconis_efron(a, b) * INV_LN2
        bk = log_omega_bekessy(a, b) * INV_LN2
        acc_rows.append(
            {
                "regime": "2xS_N40",
                "N": 40,
                "R": 2,
                "S": S,
                "exact_log2_Omega": ex,
                "DE_log2_Omega": de,
                "Bekessy_log2_Omega": bk,
                "DE_abs_err_per_n": abs(de - ex) / 40.0,
                "Bekessy_abs_err_per_n": abs(bk - ex) / 40.0,
            }
        )
    # Square R=S tables for N=12 (fast exact enumeration up to R=6)
    for R in range(2, 6):
        a = _balanced_counts(12, R)
        ex = math.log2(exact_omega_small(a, a))
        de = log_omega_diaconis_efron(a, a) * INV_LN2
        bk = log_omega_bekessy(a, a) * INV_LN2
        acc_rows.append(
            {
                "regime": "RxR_N12",
                "N": 12,
                "R": R,
                "S": R,
                "exact_log2_Omega": ex,
                "DE_log2_Omega": de,
                "Bekessy_log2_Omega": bk,
                "DE_abs_err_per_n": abs(de - ex) / 12.0,
                "Bekessy_abs_err_per_n": abs(bk - ex) / 12.0,
            }
        )

    acc_csv = results_dir / "exp3_omega_accuracy.csv"
    with acc_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(acc_rows[0].keys()))
        w.writeheader()
        w.writerows(acc_rows)

    _plot_fig4(pen_rows, base_rows, acc_rows, results_dir / "fig4_rmi_vs_ami_theory.png")

    elapsed = time.perf_counter() - t0
    print(f"Exp 3 finished in {elapsed:.2f}s")
    return {
        "elapsed_sec": elapsed,
        "penalty_sample_N100_K10": {k: round(v, 4) for k, v in sample_n100_k10.items()},
        "baseline_N100_K25": {
            "I_0": round(last_b["I_0_mean"], 4),
            "RMI": round(last_b["RMI_mean"], 4),
            "AMI": round(last_b["AMI_mean"], 5),
            "ARI": round(last_b["ARI_mean"], 5),
            "NRMI": round(last_b["NRMI_mean"], 4),
        },
        "max_abs_err_per_n_2xS_N40": {
            "DE": round(max(r["DE_abs_err_per_n"] for r in acc_rows if r["regime"] == "2xS_N40"), 4),
            "Bekessy": round(max(r["Bekessy_abs_err_per_n"] for r in acc_rows if r["regime"] == "2xS_N40"), 4),
        },
    }


def _plot_fig4(
    pen_rows: list[dict],
    base_rows: list[dict],
    acc_rows: list[dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=160)

    # Panel (a): Penalty scaling
    ax = axes[0]
    p100 = [r for r in pen_rows if r["N"] == 100]
    p500 = [r for r in pen_rows if r["N"] == 500]
    ax.plot([r["K"] for r in p100], [r["DE_penalty_bits"] for r in p100], color="#ff7f0e", lw=2.0, marker="s", markersize=4.5, label="RMI DE (N=100)")
    ax.plot([r["K"] for r in p100], [r["E_I0_bits"] for r in p100], color="#d62728", lw=2.0, marker="o", markersize=4.5, label="AMI $E[I_0]$ (N=100)")
    ax.plot([r["K"] for r in p500], [r["DE_penalty_bits"] for r in p500], color="#ff7f0e", lw=1.7, linestyle="--", label="RMI DE (N=500)")
    ax.plot([r["K"] for r in p500], [r["E_I0_bits"] for r in p500], color="#d62728", lw=1.7, linestyle="--", label="AMI $E[I_0]$ (N=500)")
    ax.set_title("(a) Table Penalty: Uniform vs. Hypergeom.", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Number of clusters $K (=R=S)$", fontsize=9.4)
    ax.set_ylabel("Correction per object (bits)", fontsize=9.4)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.9, framealpha=0.92)

    # Panel (b): Random baseline
    ax = axes[1]
    ks = [r["K"] for r in base_rows]
    ax.plot(ks, [r["I_0_mean"] for r in base_rows], color="#1f77b4", lw=2.0, marker="o", markersize=4.0, label="$I_0$ (bits)")
    ax.plot(ks, [r["RMI_mean"] for r in base_rows], color="#ff7f0e", lw=2.0, marker="s", markersize=4.0, label="RMI (bits)")
    ax.plot(ks, [r["AMI_mean"] for r in base_rows], color="#d62728", lw=1.8, marker="*", markersize=5.2, label="AMI")
    ax.plot(ks, [r["ARI_mean"] for r in base_rows], color="#17becf", lw=1.8, marker="v", markersize=4.0, label="ARI")
    ax.axhline(0.0, color="#111111", linestyle="--", lw=1.0, alpha=0.75)
    ax.set_title("(b) Random Baseline (N=100, $K_{ref}=5$)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Candidate clusters $K$", fontsize=9.4)
    ax.set_ylabel("Mean score / bits", fontsize=9.4)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    # Panel (c): Exact vs analytic log2(Omega)/n on 2xS tables (N=40)
    ax = axes[2]
    d2 = [r for r in acc_rows if r["regime"] == "2xS_N40"]
    ss = [r["S"] for r in d2]
    ax.plot(ss, [r["exact_log2_Omega"] / 40.0 for r in d2], color="#111111", lw=2.2, marker="o", markersize=5.0, label="Exact $\\log_2\\Omega / n$")
    ax.plot(ss, [r["DE_log2_Omega"] / 40.0 for r in d2], color="#ff7f0e", lw=1.8, linestyle="--", marker="s", markersize=4.5, label="Diaconis-Efron (Eq. 29)")
    ax.plot(ss, [r["Bekessy_log2_Omega"] / 40.0 for r in d2], color="#9467bd", lw=1.8, linestyle=":", marker="^", markersize=4.5, label="Békéssy sparse (Eq. 26)")
    ax.set_title("(c) $\\Omega(a, b)$ Approximations ($2\\times S$, N=40)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Columns $S$", fontsize=9.4)
    ax.set_ylabel("$\\log_2\\Omega(a, b) / n$ (bits)", fontsize=9.4)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "Newman et al. (2020) Theory: RMI vs. AMI/ARI Corrections, Negative Baselines & $\\Omega(a,b)$ Accuracy",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.925])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp3()
