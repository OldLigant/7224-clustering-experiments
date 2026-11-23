"""Reproduce Section 5 (Fig. 3a-b) of Klede et al. (2023): Runtime Scaling.

Experiments:
  (a) Runtime vs N (k_A = k_B = 10):
      - SMI_1 (direct O(N^3 k_A max(k_A, k_B)) Romano Eq. 13) for N in [50, 100, 200, 350, 500]
      - SMI_2 (Klede Eq. 20 O(k_A k_B)) for N in [100, 300, 1000, 3000, 10000, 30000, 100000]
      - Monte Carlo PMI_2 (Patefield, target error a = 0.01) for N in [100..100000]
  (b) Runtime vs approximation error a (N = 1000, k_A = k_B = 10):
      - Monte Carlo PMI_2 for target error a in [1e-3, 2e-3, 5e-3, 1e-2, 2e-2] (O(a^-2))
      - Phi(SMI_2) empirical error vs runtime
"""

from __future__ import annotations

import csv
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats

from metrics import (
    get_lgamma_table,
    mc_pmi_patefield,
    phi_smi2,
    smi1_from_cm,
    smi2_fast,
)


def _sample_balanced_cm(N: int, k: int, rng: np.random.Generator) -> np.ndarray:
    a = np.full(k, N // k, dtype=np.int64)
    return stats.random_table.rvs(a, a, size=1, method="patefield", random_state=rng)[0]


def run_exp3(output_dir: str | Path | None = None, seed: int = 2023) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    k = 10
    lg_max = get_lgamma_table(500)

    # Warm up Numba & scipy Patefield BEFORE timing
    cm_warm = _sample_balanced_cm(100, k, rng)
    smi1_from_cm(cm_warm, lg=lg_max, direct_on3=True)
    smi2_fast(cm_warm)
    mc_pmi_patefield(cm_warm, q=2.0, target_error=0.05, rng=rng)

    # --- Panel (a): Runtime vs N ---
    rows_n: list[dict] = []

    for N_val in [50, 100, 200, 350, 500]:
        n_rep = 3 if N_val == 500 else 5
        cms = [_sample_balanced_cm(N_val, k, rng) for _ in range(n_rep)]
        times = []
        for cm in cms:
            t0 = time.perf_counter()
            smi1_from_cm(cm, lg=lg_max, direct_on3=True)
            times.append(time.perf_counter() - t0)
        rows_n.append(
            {
                "method": "SMI_1",
                "N": N_val,
                "kA": k,
                "kB": k,
                "n_repeats": len(times),
                "runtime_mean_sec": float(np.mean(times)),
                "runtime_std_sec": float(np.std(times, ddof=1)),
            }
        )

    n_grid_fast = [100, 300, 1000, 3000, 10000, 30000, 100000]
    for N_val in n_grid_fast:
        cms = [_sample_balanced_cm(N_val, k, rng) for _ in range(25)]
        times_s2 = []
        for cm in cms:
            t0 = time.perf_counter()
            smi2_fast(cm)
            times_s2.append(time.perf_counter() - t0)
        rows_n.append(
            {
                "method": "SMI_2",
                "N": N_val,
                "kA": k,
                "kB": k,
                "n_repeats": len(times_s2),
                "runtime_mean_sec": float(np.mean(times_s2)),
                "runtime_std_sec": float(np.std(times_s2, ddof=1)),
            }
        )

        times_pmi = []
        for cm in cms[:10]:
            t0 = time.perf_counter()
            mc_pmi_patefield(cm, q=2.0, target_error=0.01, rng=rng)
            times_pmi.append(time.perf_counter() - t0)
        rows_n.append(
            {
                "method": "PMI_2_MC",
                "N": N_val,
                "kA": k,
                "kB": k,
                "n_repeats": len(times_pmi),
                "runtime_mean_sec": float(np.mean(times_pmi)),
                "runtime_std_sec": float(np.std(times_pmi, ddof=1)),
            }
        )

    csv_n = results_dir / "exp3_runtime_vs_N.csv"
    with csv_n.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_n[0].keys()))
        writer.writeheader()
        writer.writerows(rows_n)

    # --- Panel (b): Runtime vs approximation error a (N = 1000, kA = kB = 10) ---
    N_b = 1000
    err_grid = [0.001, 0.002, 0.005, 0.01, 0.02]
    rows_err: list[dict] = []

    for target_a in err_grid:
        cms = [_sample_balanced_cm(N_b, k, rng) for _ in range(10)]
        times = []
        samples_used = []
        for cm in cms:
            t0 = time.perf_counter()
            _, _, m_used = mc_pmi_patefield(cm, q=2.0, target_error=target_a, rng=rng)
            times.append(time.perf_counter() - t0)
            samples_used.append(m_used)
        rows_err.append(
            {
                "method": "PMI_2_MC",
                "N": N_b,
                "error_mean": target_a,
                "error_std": 0.0,
                "runtime_mean_sec": float(np.mean(times)),
                "runtime_std_sec": float(np.std(times, ddof=1)),
                "mean_samples": float(np.mean(samples_used)),
            }
        )

    # Measure empirical approximation error & runtime of Phi(SMI_2) on 15 random tables at N=1000
    cms_phi = [_sample_balanced_cm(N_b, k, rng) for _ in range(15)]
    phi_errs = []
    phi_times = []
    for cm in cms_phi:
        t0 = time.perf_counter()
        p_approx = phi_smi2(cm)
        phi_times.append(time.perf_counter() - t0)
        p_ref, _, _ = mc_pmi_patefield(cm, q=2.0, target_error=0.002, rng=rng)
        phi_errs.append(abs(p_approx - p_ref))

    rows_err.append(
        {
            "method": "Phi_SMI_2",
            "N": N_b,
            "error_mean": float(np.mean(phi_errs)),
            "error_std": float(np.std(phi_errs, ddof=1)),
            "runtime_mean_sec": float(np.mean(phi_times)),
            "runtime_std_sec": float(np.std(phi_times, ddof=1)),
            "mean_samples": 0.0,
        }
    )

    csv_err = results_dir / "exp3_runtime_vs_error.csv"
    with csv_err.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_err[0].keys()))
        writer.writeheader()
        writer.writerows(rows_err)

    _plot_fig3(rows_n, rows_err, results_dir / "fig3_runtime_scaling.png")

    elapsed = time.perf_counter() - t_start
    print(f"Klede Exp 3 finished in {elapsed:.2f}s -> {csv_n}, {csv_err}")
    return {"elapsed_sec": elapsed, "vs_N": rows_n, "vs_error": rows_err}


def _plot_fig3(rows_n: list[dict], rows_err: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)

    # Panel (a)
    for method, lbl, col, mk in [
        ("SMI_1", r"$\mathrm{SMI}_1$ (Romano Eq. 13)", "#d62728", "+"),
        ("SMI_2", r"$\mathrm{SMI}_2$ (Klede Eq. 20)", "#1f77b4", "x"),
        ("PMI_2_MC", r"$\mathrm{PMI}_2$ (MC Patefield)", "#2ca02c", "*"),
    ]:
        sub = [r for r in rows_n if r["method"] == method]
        ns = np.array([r["N"] for r in sub], dtype=np.float64)
        mu = np.array([r["runtime_mean_sec"] for r in sub])
        sd = np.array([r["runtime_std_sec"] for r in sub])
        ax1.errorbar(ns, mu, yerr=sd, color=col, marker=mk, ls="none", ms=6.5, capsize=2.5, label=lbl)

    # Reference scaling lines
    n_s1 = np.array([50.0, 500.0])
    s1_mid = next(r["runtime_mean_sec"] for r in rows_n if r["method"] == "SMI_1" and r["N"] == 200)
    ax1.plot(n_s1, s1_mid * (n_s1 / 200.0) ** 3, color="#d62728", ls="--", lw=1.2, label=r"$\mathcal{O}(N^3)$")

    n_fast = np.array([100.0, 100000.0])
    s2_med = np.median([r["runtime_mean_sec"] for r in rows_n if r["method"] == "SMI_2"])
    ax1.plot(n_fast, np.full_like(n_fast, s2_med), color="#1f77b4", ls="--", lw=1.2, label=r"$\mathcal{O}(1)$ in $N$")

    pmi_1k = next(r["runtime_mean_sec"] for r in rows_n if r["method"] == "PMI_2_MC" and r["N"] == 1000)
    ax1.plot(n_fast, pmi_1k * (np.log(n_fast) / np.log(1000.0)), color="#2ca02c", ls="--", lw=1.2, label=r"$\mathcal{O}(\log N)$")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_title("(a) Runtime vs. $N$ ($k_A = k_B = 10$)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Number of datapoints $N$", fontsize=9.5)
    ax1.set_ylabel("Runtime [s]", fontsize=9.5)
    ax1.grid(True, which="both", ls=":", alpha=0.4)
    ax1.legend(fontsize=8.0, loc="upper right", ncol=1)

    # Panel (b)
    mc_sub = [r for r in rows_err if r["method"] == "PMI_2_MC"]
    errs = np.array([r["error_mean"] for r in mc_sub])
    tms = np.array([r["runtime_mean_sec"] for r in mc_sub])
    tms_sd = np.array([r["runtime_std_sec"] for r in mc_sub])
    ax2.errorbar(errs, tms, yerr=tms_sd, color="#2ca02c", marker="*", ls="none", ms=7, capsize=2.5, label=r"$\mathrm{PMI}_2$ (MC)")

    a_ref = np.array([1e-3, 2e-2])
    t_005 = next(r["runtime_mean_sec"] for r in mc_sub if abs(r["error_mean"] - 0.005) < 1e-6)
    ax2.plot(a_ref, t_005 * (0.005 / a_ref) ** 2, color="#2ca02c", ls="--", lw=1.2, label=r"$\mathcal{O}(a^{-2})$")

    phi_row = next(r for r in rows_err if r["method"] == "Phi_SMI_2")
    ax2.errorbar(
        [phi_row["error_mean"]],
        [phi_row["runtime_mean_sec"]],
        xerr=[phi_row["error_std"]],
        yerr=[phi_row["runtime_std_sec"]],
        color="#1f77b4",
        marker="x",
        ms=7,
        capsize=3,
        ls="none",
        label=r"$\Phi(\mathrm{SMI}_2)$",
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title("(b) Runtime vs. Approximation Error $a$ ($N = 1000$)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Approximation error $a$", fontsize=9.5)
    ax2.set_ylabel("Runtime [s]", fontsize=9.5)
    ax2.grid(True, which="both", ls=":", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.suptitle(
        "Reproducing Fig. 3 (Klede et al., 2023): Computational Scaling of $\\mathrm{SMI}_1$, $\\mathrm{SMI}_2$, and $\\mathrm{PMI}_2$",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp3()
