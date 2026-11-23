"""Reproduce Sections 2.2, 3.2, and 3.3 (Figs. 2-5) of Romano et al. (2016).

Experiments:
  1. Figs. 2 & 3: Baseline of NMI_q and AMI_q (q in {0.9, 1.2, 2.0}) + AMI, ARI
     for N=100, c=6, r in {2, 4, 6, 8, 10}, 1000 random pairs per r.
  2. Fig. 4: Baseline under varying cluster imbalance (largest set in binary U
     from 50% to 90%) against random V (N=100, c=6), 1000 sims per level.
  3. Fig. 5: Exact E[H_q(U,V)] vs Theorem 3 large-N limit for N in {50, 1000},
     c=6, r in {2, 4, 6, 8, 10}, q in {0.8, 1.1, 1.5} (200 random pairs each).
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
    ami_q,
    asymptotic_hq_joint,
    contingency_from_labels,
    expected_hq_joint,
    generate_random_clusterings,
    get_lgamma_table,
    nmi_q,
)


def run_exp1(output_dir: str | Path | None = None, seed: int = 2016) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()
    lg_1000 = get_lgamma_table(1000)

    # --- Part A: Figs. 2 & 3 (varying r = 2, 4, 6, 8, 10; N=100, c=6) ---
    N = 100
    c = 6
    r_values = [2, 4, 6, 8, 10]
    q_list = [0.9, 1.2, 2.0]
    n_sims = 1000

    rows_r: list[dict] = []
    for r in r_values:
        Us = generate_random_clusterings(N, r, n_sims, rng)
        Vs = generate_random_clusterings(N, c, n_sims, rng)

        buf = {f"NMI_{q}": np.empty(n_sims) for q in q_list}
        buf.update({f"AMI_{q}": np.empty(n_sims) for q in q_list})
        buf["AMI"] = np.empty(n_sims)
        buf["ARI"] = np.empty(n_sims)

        for t in range(n_sims):
            cm = contingency_from_labels(Us[t], Vs[t], r=r, c=c)
            for q in q_list:
                buf[f"NMI_{q}"][t] = nmi_q(cm, q)
                buf[f"AMI_{q}"][t] = ami_q(cm, q, lg=lg_1000)
            buf["AMI"][t] = ami_q(cm, 1.0, lg=lg_1000)
            buf["ARI"][t] = buf["AMI_2.0"][t]

        row = {"N": N, "c": c, "r": r, "n_sims": n_sims}
        for k, arr in buf.items():
            row[f"{k}_mean"] = float(np.mean(arr))
            row[f"{k}_std"] = float(np.std(arr, ddof=1))
        rows_r.append(row)

    _write_csv(results_dir / "exp1_baselines_r.csv", rows_r)
    _plot_figs2_3(rows_r, results_dir / "fig2_3_baselines_vs_r.png")

    # --- Part B: Fig. 4 (varying imbalance in binary U: 50%..90%; N=100, c=6) ---
    imbalances = [50, 60, 70, 80, 90]
    rows_imb: list[dict] = []
    for pct in imbalances:
        Vs = generate_random_clusterings(N, c, n_sims, rng)
        u_base = np.array([0] * pct + [1] * (N - pct), dtype=np.int64)

        buf = {f"NMI_{q}": np.empty(n_sims) for q in q_list}
        buf.update({f"AMI_{q}": np.empty(n_sims) for q in q_list})
        buf["AMI"] = np.empty(n_sims)
        buf["ARI"] = np.empty(n_sims)

        for t in range(n_sims):
            u = rng.permutation(u_base)
            cm = contingency_from_labels(u, Vs[t], r=2, c=c)
            for q in q_list:
                buf[f"NMI_{q}"][t] = nmi_q(cm, q)
                buf[f"AMI_{q}"][t] = ami_q(cm, q, lg=lg_1000)
            buf["AMI"][t] = ami_q(cm, 1.0, lg=lg_1000)
            buf["ARI"][t] = buf["AMI_2.0"][t]

        row = {"N": N, "c": c, "largest_pct": pct, "n_sims": n_sims}
        for k, arr in buf.items():
            row[f"{k}_mean"] = float(np.mean(arr))
            row[f"{k}_std"] = float(np.std(arr, ddof=1))
        rows_imb.append(row)

    _write_csv(results_dir / "exp1_baselines_imbalance.csv", rows_imb)
    _plot_fig4(rows_imb, results_dir / "fig4_baselines_vs_imbalance.png")

    # --- Part C: Fig. 5 (Theorem 3 asymptotic E[H_q(U,V)] for N=50 vs N=1000) ---
    n_asymp = 200
    q_asymp = [0.8, 1.1, 1.5]
    rows_asymp: list[dict] = []
    for N_sz in [50, 1000]:
        for r in r_values:
            Us = generate_random_clusterings(N_sz, r, n_asymp, rng)
            Vs = generate_random_clusterings(N_sz, c, n_asymp, rng)
            for q in q_asymp:
                exact_vals = np.empty(n_asymp)
                limit_vals = np.empty(n_asymp)
                for t in range(n_asymp):
                    a = np.bincount(Us[t], minlength=r)
                    b = np.bincount(Vs[t], minlength=c)
                    exact_vals[t] = expected_hq_joint(a, b, N_sz, q, lg=lg_1000)
                    limit_vals[t] = asymptotic_hq_joint(a, b, N_sz, q)
                ex_m = float(np.mean(exact_vals))
                lim_m = float(np.mean(limit_vals))
                rows_asymp.append(
                    {
                        "N": N_sz,
                        "c": c,
                        "r": r,
                        "q": q,
                        "exact_E_Hq_mean": ex_m,
                        "limit_Hq_mean": lim_m,
                        "abs_diff": abs(ex_m - lim_m),
                    }
                )

    _write_csv(results_dir / "exp1_asymptotics.csv", rows_asymp)
    _plot_fig5(rows_asymp, results_dir / "fig5_asymptotic_hq.png")

    elapsed = time.perf_counter() - t_start
    print(f"Romano Exp 1 finished in {elapsed:.2f}s")
    return {
        "elapsed_sec": elapsed,
        "baselines_r": rows_r,
        "baselines_imbalance": rows_imb,
        "asymptotics": rows_asymp,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_figs2_3(rows_r: list[dict], out_path: Path) -> None:
    rs = [r["r"] for r in rows_r]
    styles = [
        ("0.9", r"$q = 0.9$", "#1f77b4", "o", "-"),
        ("1.2", r"$q = 1.2$", "#d62728", "s", "-"),
        ("2.0", r"$q = 2$ (RI / ARI)", "#ff7f0e", "^", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=160)

    for q_str, lbl, col, mk, ls in styles:
        ax1.plot(rs, [r[f"NMI_{q_str}_mean"] for r in rows_r], color=col, marker=mk, ls=ls, lw=1.7, label=lbl)
    ax1.axhline(0.0, color="#666666", ls=":", lw=0.9)
    ax1.set_title("(a) Reproducing Fig. 2: Unadjusted $\\mathrm{NMI}_q$ ($N=100, c=6$)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Number of sets $r$ in $U$", fontsize=9.5)
    ax1.set_ylabel(r"$\mathrm{NMI}_q$", fontsize=9.5)
    ax1.set_xticks(rs)
    ax1.set_ylim(-0.35, 1.0)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(fontsize=8.8)

    for q_str, lbl, col, mk, ls in styles:
        ax2.plot(rs, [r[f"AMI_{q_str}_mean"] for r in rows_r], color=col, marker=mk, ls=ls, lw=1.7, label=lbl)
    ax2.plot(rs, [r["AMI_mean"] for r in rows_r], color="#2ca02c", ls="--", lw=1.6, marker="x", label="AMI ($q=1$)")
    ax2.axhline(0.0, color="#666666", ls=":", lw=0.9)
    ax2.set_title("(b) Reproducing Fig. 3: Baseline-Adjusted $\\mathrm{AMI}_q$ ($N=100, c=6$)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Number of sets $r$ in $U$", fontsize=9.5)
    ax2.set_ylabel(r"$\mathrm{AMI}_q$", fontsize=9.5)
    ax2.set_xticks(rs)
    ax2.set_ylim(-0.008, 0.008)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(fontsize=8.5, ncol=2)

    fig.suptitle(
        "Reproducing Figs. 2 & 3 (Romano et al., 2016): Baseline vs. Number of Clusters",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig4(rows_imb: list[dict], out_path: Path) -> None:
    pcts = [r["largest_pct"] for r in rows_imb]
    styles = [
        ("0.9", r"$q = 0.9$", "#1f77b4", "o"),
        ("1.2", r"$q = 1.2$", "#d62728", "s"),
        ("2.0", r"$q = 2$ (RI / ARI)", "#ff7f0e", "^"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=160)

    for q_str, lbl, col, mk in styles:
        ax1.plot(pcts, [r[f"NMI_{q_str}_mean"] for r in rows_imb], color=col, marker=mk, lw=1.7, label=lbl)
    ax1.axhline(0.0, color="#666666", ls=":", lw=0.9)
    ax1.set_title("(a) Unadjusted $\\mathrm{NMI}_q$ vs. Imbalance", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Relative size of the biggest set in $U$ [%]", fontsize=9.5)
    ax1.set_ylabel(r"$\mathrm{NMI}_q$", fontsize=9.5)
    ax1.set_xticks(pcts)
    ax1.set_ylim(-0.2, 0.8)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(fontsize=8.8)

    for q_str, lbl, col, mk in styles:
        ax2.plot(pcts, [r[f"AMI_{q_str}_mean"] for r in rows_imb], color=col, marker=mk, lw=1.7, label=lbl)
    ax2.plot(pcts, [r["AMI_mean"] for r in rows_imb], color="#2ca02c", ls="--", lw=1.6, marker="x", label="AMI ($q=1$)")
    ax2.axhline(0.0, color="#666666", ls=":", lw=0.9)
    ax2.set_title("(b) Adjusted $\\mathrm{AMI}_q$ vs. Imbalance", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Relative size of the biggest set in $U$ [%]", fontsize=9.5)
    ax2.set_ylabel(r"$\mathrm{AMI}_q$", fontsize=9.5)
    ax2.set_xticks(pcts)
    ax2.set_ylim(-0.005, 0.005)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(fontsize=8.5, ncol=2)

    fig.suptitle(
        "Reproducing Fig. 4 (Romano et al., 2016): Baseline vs. Cluster Imbalance ($N=100, c=6, r=2$)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig5(rows_asymp: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=160)
    q_styles = [
        (0.8, "#1f77b4", "o"),
        (1.1, "#d62728", "s"),
        (1.5, "#ff7f0e", "^"),
    ]
    for ax, (N_sz, title) in zip(axes, [(50, "(a) Smaller sample size: $N = 50$"), (1000, "(b) Larger sample size: $N = 1000$")]):
        sub = [r for r in rows_asymp if r["N"] == N_sz]
        for q, col, mk in q_styles:
            qs = [r for r in sub if r["q"] == q]
            rs = [r["r"] for r in qs]
            ax.plot(rs, [r["exact_E_Hq_mean"] for r in qs], color=col, marker=mk, ls="-", lw=1.7, label=f"Exact $\\mathbf{{E}}[H_{{{q}}}]$")
            ax.plot(rs, [r["limit_Hq_mean"] for r in qs], color=col, marker=mk, ls="--", lw=1.5, alpha=0.85, fillstyle="none", label=f"Limit ($q={q}$)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Number of sets $r$ in $U$", fontsize=9.5)
        ax.set_ylabel(r"$E[H_q(U, V)]$", fontsize=9.5)
        ax.set_xticks([2, 4, 6, 8, 10])
        ax.set_ylim(0.0, 8.2)
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(fontsize=7.8, ncol=2)

    fig.suptitle(
        "Reproducing Fig. 5 (Romano et al., 2016): Exact $E[H_q(U,V)]$ vs. Theorem 3 Asymptotic Limit",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp1()
