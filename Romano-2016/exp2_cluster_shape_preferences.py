"""Reproduce Section 4 (Figs. 6, 7, 8, 9) of Romano et al. (2016): Cluster Shape Preferences.

Shows how q in AMI_q governs preference between:
  - Fig. 6: Tsallis q-entropy H_q(p) sensitivity across binary imbalance p in [0, 1]
  - Fig. 7: Pure-cluster precision preference (small q / AMI) vs distributed errors (large q / ARI)
  - Fig. 8: Unbalanced ground truth with small clusters -> AMI_1 (q=1) prefers pure U1, ARI (q=2) flips to U2
  - Fig. 9: Balanced equal-sized ground truth -> ARI (q=2) prefers balanced U2, AMI_1 (q=1) still prefers skewed U1
"""

from __future__ import annotations

import csv
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import ami_q, get_lgamma_table


def _hq_binary(p: np.ndarray, q: float) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if abs(q - 1.0) < 1e-12:
        out = np.zeros_like(p)
        m = (p > 0.0) & (p < 1.0)
        out[m] = -(p[m] * np.log(p[m]) + (1.0 - p[m]) * np.log(1.0 - p[m]))
        return out
    return (1.0 - np.power(p, q) - np.power(1.0 - p, q)) / (q - 1.0)


def _find_crossover(qs: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> float | None:
    diff = y1 - y2
    for i in range(len(qs) - 1):
        if diff[i] == 0.0:
            return float(qs[i])
        if diff[i] * diff[i + 1] < 0.0:
            frac = abs(diff[i]) / (abs(diff[i]) + abs(diff[i + 1]))
            return float(qs[i] + frac * (qs[i + 1] - qs[i]))
    return None


def run_exp2(output_dir: str | Path | None = None) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Exact contingency tables from Figs. 7, 8, and 9
    scenarios = [
        {
            "key": "fig7_purity",
            "title": "(b) Fig. 7: Equal marginals $V=[50,50,50]$ (Purity bias)",
            "U1": np.array([[50, 0, 0], [0, 44, 6], [0, 6, 44]], dtype=np.int64),
            "U2": np.array([[48, 1, 1], [1, 46, 3], [1, 3, 46]], dtype=np.int64),
            "ylim": (0.55, 0.85),
        },
        {
            "key": "fig8_unbalanced",
            "title": "(c) Fig. 8: Unbalanced $V=[10,10,10,70]$ (Small clusters)",
            "U1": np.array([[8, 0, 0, 0], [0, 7, 0, 0], [0, 0, 7, 0], [2, 3, 3, 70]], dtype=np.int64),
            "U2": np.array([[7, 1, 1, 1], [1, 7, 1, 1], [1, 1, 7, 1], [1, 1, 1, 67]], dtype=np.int64),
            "ylim": (0.35, 0.85),
        },
        {
            "key": "fig9_balanced",
            "title": "(d) Fig. 9: Balanced $V=[25,25,25,25]$ (Equal large clusters)",
            "U1": np.array([[17, 0, 0, 0], [0, 17, 0, 0], [0, 0, 17, 0], [8, 8, 8, 25]], dtype=np.int64),
            "U2": np.array([[20, 2, 1, 1], [2, 20, 2, 1], [1, 1, 20, 1], [2, 2, 2, 22]], dtype=np.int64),
            "ylim": (0.20, 0.72),
        },
    ]

    qs = np.round(np.linspace(0.1, 3.0, 59), 4)  # step 0.05; hits q=1.0 and q=2.0 exactly
    lg = get_lgamma_table(200)

    csv_rows: list[dict] = []
    summary_scenarios: dict[str, dict] = {}

    for sc in scenarios:
        ami_u1 = np.array([ami_q(sc["U1"], float(q), lg=lg) for q in qs])
        ami_u2 = np.array([ami_q(sc["U2"], float(q), lg=lg) for q in qs])
        sc["qs"] = qs
        sc["ami_u1"] = ami_u1
        sc["ami_u2"] = ami_u2
        sc["crossover_q"] = _find_crossover(qs, ami_u1, ami_u2)

        idx_q1 = int(np.argmin(np.abs(qs - 1.0)))
        idx_q2 = int(np.argmin(np.abs(qs - 2.0)))
        summary_scenarios[sc["key"]] = {
            "crossover_q": round(sc["crossover_q"], 4) if sc["crossover_q"] is not None else None,
            "q1_AMI": {"U1": round(float(ami_u1[idx_q1]), 4), "U2": round(float(ami_u2[idx_q1]), 4)},
            "q2_ARI": {"U1": round(float(ami_u1[idx_q2]), 4), "U2": round(float(ami_u2[idx_q2]), 4)},
        }

        for q, v1, v2 in zip(qs, ami_u1, ami_u2):
            csv_rows.append(
                {
                    "scenario": sc["key"],
                    "q": float(q),
                    "AMIq_U1": float(v1),
                    "AMIq_U2": float(v2),
                    "diff_U1_minus_U2": float(v1 - v2),
                }
            )

    csv_path = results_dir / "exp2_preferences.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    _plot_figs6_9(scenarios, results_dir / "fig6_9_cluster_preferences.png")

    elapsed = time.perf_counter() - t_start
    print(f"Romano Exp 2 finished in {elapsed:.2f}s -> {csv_path}")
    return {"scenarios": summary_scenarios, "elapsed_sec": elapsed}


def _plot_figs6_9(scenarios: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=160)
    axes_flat = axes.ravel()

    # Panel (a): Fig. 6 Tsallis q-entropy H_q(p)
    ax0 = axes_flat[0]
    ps = np.linspace(0.0, 1.0, 201)
    for q, ls, col in [(0.5, ":", "#1f77b4"), (1.5, "--", "#d62728"), (2.5, "-", "#e6a000")]:
        ax0.plot(ps, _hq_binary(ps, q), linestyle=ls, color=col, linewidth=2.0, label=f"$q = {q}$")
    ax0.set_title("(a) Fig. 6: Tsallis $q$-entropy $H_q(p)$ for binary clustering", fontsize=10.2, fontweight="bold")
    ax0.set_xlabel("Relative size $p$ of one cluster", fontsize=9.5)
    ax0.set_ylabel(r"$H_q(p)$", fontsize=9.5)
    ax0.set_ylim(0.0, 1.0)
    ax0.grid(True, ls=":", alpha=0.45)
    ax0.legend(fontsize=9.0, loc="upper right")

    # Panels (b), (c), (d): Figs. 7, 8, 9
    for ax, sc in zip(axes_flat[1:], scenarios):
        qs = sc["qs"]
        ax.plot(qs, sc["ami_u1"], color="#1f77b4", ls="-.", lw=2.0, label=r"$\mathrm{AMI}_q(U_1, V)$")
        ax.plot(qs, sc["ami_u2"], color="#d62728", ls="-", lw=2.0, label=r"$\mathrm{AMI}_q(U_2, V)$")

        ax.axvline(1.0, color="#2ca02c", ls=":", lw=1.2, alpha=0.9)
        ax.axvline(2.0, color="#9467bd", ls=":", lw=1.2, alpha=0.9)
        y_lo, y_hi = sc["ylim"]
        ax.text(1.04, y_lo + 0.03 * (y_hi - y_lo), "AMI\n($q=1$)", fontsize=7.8, color="#2ca02c")
        ax.text(2.04, y_lo + 0.03 * (y_hi - y_lo), "ARI\n($q=2$)", fontsize=7.8, color="#9467bd")

        if sc["crossover_q"] is not None:
            cq = sc["crossover_q"]
            ax.axvline(cq, color="#444444", ls="--", lw=1.0, alpha=0.7)
            ax.text(
                0.97,
                0.95,
                f"Crossover $q^* \\approx {cq:.2f}$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.3,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.9},
            )

        ax.set_title(sc["title"], fontsize=10.2, fontweight="bold")
        ax.set_xlabel("$q$", fontsize=9.5)
        ax.set_ylabel(r"$\mathrm{AMI}_q$", fontsize=9.5)
        ax.set_xlim(0.0, 3.05)
        ax.set_ylim(y_lo, y_hi)
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(fontsize=8.8, loc="upper left")

    fig.suptitle(
        "Reproducing Figs. 6-9 (Romano et al., 2016): How $q$ Governs AMI vs. ARI Preferences",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res = run_exp2()
    for k, v in res["scenarios"].items():
        print(f"  {k}: {v}")
