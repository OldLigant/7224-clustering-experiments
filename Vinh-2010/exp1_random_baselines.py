"""Reproduce Section 4 (Example 1, Example 2, Fig. 1, Fig. 2) of Vinh et al. (2010).

Experiments:
  (a) Example 1, N=100,  K=2..20, K_true=10, 10,000 random clusterings vs fixed U_true.
  (b) Example 1, N=1000, K in [2,5,10,...,50], K_true=25, 10,000 random clusterings vs fixed U_true.
  (c) Example 2, N=100,  K=2..20, 200 random clusterings -> 19,900 pairs per K.
  (d) Example 2, N=1000, K in [2,5,10,...,50], 200 random clusterings -> 19,900 pairs per K.

Outputs:
  - results/exp1_random_baselines.csv
  - results/fig1_unadjusted_baselines.png
  - results/fig2_adjusted_baselines.png
"""

from __future__ import annotations

import csv
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import EMICache, evaluate_against_reference, pairwise_metrics
from synthetic_data import generate_random_clusterings

METRICS_ORDER = ("MI", "NMI_max", "AMI_max", "VI", "RI", "ARI")


def run_exp1(output_dir: str | Path | None = None, seed: int = 2010) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    k_list_100 = list(range(2, 21))
    k_list_1000 = [2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

    configs = [
        {
            "panel": "a",
            "mode": "reference",
            "N": 100,
            "K_true": 10,
            "K_values": k_list_100,
            "n_clusterings": 10000,
            "title": "(a) Distance to 'true' clustering (N=100, K_true=10)",
        },
        {
            "panel": "b",
            "mode": "reference",
            "N": 1000,
            "K_true": 25,
            "K_values": k_list_1000,
            "n_clusterings": 10000,
            "title": "(b) Distance to 'true' clustering (N=1000, K_true=25)",
        },
        {
            "panel": "c",
            "mode": "pairwise",
            "N": 100,
            "K_true": None,
            "K_values": k_list_100,
            "n_clusterings": 200,
            "title": "(c) Pairwise agreement in random set (N=100, 19,900 pairs)",
        },
        {
            "panel": "d",
            "mode": "pairwise",
            "N": 1000,
            "K_true": None,
            "K_values": k_list_1000,
            "n_clusterings": 200,
            "title": "(d) Pairwise agreement in random set (N=1000, 19,900 pairs)",
        },
    ]

    emi_caches = {100: EMICache(100), 1000: EMICache(1000)}
    panel_results: dict[str, list[dict]] = {}
    csv_rows: list[dict] = []

    for cfg in configs:
        panel = cfg["panel"]
        N = cfg["N"]
        K_true = cfg["K_true"]
        cache = emi_caches[N]
        t_panel = time.perf_counter()

        u_true = (
            generate_random_clusterings(N, K_true, 1, rng)[0]
            if cfg["mode"] == "reference"
            else None
        )

        rows_for_panel = []
        for K in cfg["K_values"]:
            clusterings = generate_random_clusterings(N, K, cfg["n_clusterings"], rng)
            if cfg["mode"] == "reference":
                vals_dict = evaluate_against_reference(
                    u_ref=u_true,
                    candidates=clusterings,
                    n_clusters_ref=K_true,
                    n_clusters_cand=K,
                    emi_cache=cache,
                    metric_keys=METRICS_ORDER,
                )
            else:
                vals_dict = pairwise_metrics(
                    clusterings=clusterings,
                    n_clusters=K,
                    emi_cache=cache,
                    metric_keys=METRICS_ORDER,
                )

            row = {
                "panel": panel,
                "mode": cfg["mode"],
                "N": N,
                "K_true": K_true if K_true is not None else "",
                "K": K,
                "n_evals": int(next(iter(vals_dict.values())).size),
            }
            for m in METRICS_ORDER:
                arr = vals_dict[m]
                row[f"{m}_mean"] = float(np.mean(arr))
                row[f"{m}_std"] = float(np.std(arr, ddof=1))
            rows_for_panel.append(row)
            csv_rows.append(row)

        panel_results[panel] = rows_for_panel
        print(
            f"  Panel ({panel}) [{cfg['mode']}, N={N}] done in "
            f"{time.perf_counter() - t_panel:.2f}s"
        )

    csv_path = results_dir / "exp1_random_baselines.csv"
    fieldnames = ["panel", "mode", "N", "K_true", "K", "n_evals"] + [
        f"{m}_{stat}" for m in METRICS_ORDER for stat in ("mean", "std")
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    _plot_fig1(configs, panel_results, results_dir / "fig1_unadjusted_baselines.png")
    _plot_fig2(configs, panel_results, results_dir / "fig2_adjusted_baselines.png")

    elapsed = time.perf_counter() - t_start
    print(f"Exp 1 finished in {elapsed:.2f}s -> {csv_path}")
    return {"configs": configs, "panels": panel_results, "elapsed_sec": elapsed}


def _plot_fig1(configs: list[dict], panel_results: dict, out_path: Path) -> None:
    styles = {
        "VI": {"label": "VI (normalized $d_{joint}$)", "color": "#8c564b", "marker": "s", "ls": "-"},
        "RI": {"label": "RI", "color": "#1f77b4", "marker": "<", "ls": "-"},
        "MI": {"label": "MI (nats)", "color": "#d62728", "marker": "+", "ls": "-"},
        "NMI_max": {"label": r"$\mathrm{NMI}_{max}$", "color": "#2ca02c", "marker": "o", "ls": "-"},
        "ARI": {"label": "ARI", "color": "#17becf", "marker": "^", "ls": "-"},
    }

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), dpi=160)
    axes_flat = axes.ravel()

    for ax, cfg in zip(axes_flat, configs):
        rows = panel_results[cfg["panel"]]
        ks = np.array([r["K"] for r in rows], dtype=np.float64)

        for m, st in styles.items():
            means = np.array([r[f"{m}_mean"] for r in rows])
            stds = np.array([r[f"{m}_std"] for r in rows])
            ax.errorbar(
                ks,
                means,
                yerr=stds,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                markersize=4.5,
                linewidth=1.6,
                elinewidth=0.9,
                capsize=2.0,
                alpha=0.92,
            )

        if cfg["K_true"] is not None:
            ax.axvline(cfg["K_true"], color="#444444", linestyle="--", linewidth=1.1, alpha=0.8)
            ax.text(
                cfg["K_true"] + (0.3 if cfg["N"] == 100 else 0.8),
                0.08,
                f"$K_{{true}}={cfg['K_true']}$",
                fontsize=9,
                color="#333333",
            )

        ax.axhline(0.0, color="#999999", linewidth=0.8, linestyle=":")
        ax.set_title(cfg["title"], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Number of clusters $K$", fontsize=9.5)
        ax.set_ylabel("Similarity / Distance value", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.45)

        if cfg["panel"] == "c":
            ax.set_ylim(-0.05, 1.48)
        elif cfg["panel"] == "d":
            ax.set_ylim(-0.05, 1.22)
        else:
            ax.set_ylim(-0.05, 1.02)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=True,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.96),
    )
    fig.suptitle(
        "Reproducing Fig. 1 (Vinh et al., 2010): Random Baselines of Unadjusted Measures vs. ARI",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2(configs: list[dict], panel_results: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), dpi=160)
    axes_flat = axes.ravel()

    for ax, cfg in zip(axes_flat, configs):
        rows = panel_results[cfg["panel"]]
        ks = np.array([r["K"] for r in rows], dtype=np.float64)
        jitter = 0.14 if cfg["N"] == 100 else 0.35

        ami_mean = np.array([r["AMI_max_mean"] for r in rows])
        ami_std = np.array([r["AMI_max_std"] for r in rows])
        ari_mean = np.array([r["ARI_mean"] for r in rows])
        ari_std = np.array([r["ARI_std"] for r in rows])

        ax.errorbar(
            ks - jitter,
            ami_mean,
            yerr=ami_std,
            label=r"$\mathrm{AMI}_{max}$",
            color="#2ca02c",
            marker="o",
            markersize=4.5,
            linewidth=1.6,
            elinewidth=0.9,
            capsize=2.0,
        )
        ax.errorbar(
            ks + jitter,
            ari_mean,
            yerr=ari_std,
            label="ARI",
            color="#1f77b4",
            marker="^",
            markersize=4.5,
            linewidth=1.6,
            elinewidth=0.9,
            capsize=2.0,
        )

        ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.8)
        if cfg["K_true"] is not None:
            ax.axvline(cfg["K_true"], color="#444444", linestyle=":", linewidth=1.1, alpha=0.8)
            y_pos = -0.025 if cfg["N"] == 100 else -0.0085
            ax.text(
                cfg["K_true"] + (0.3 if cfg["N"] == 100 else 0.8),
                y_pos,
                f"$K_{{true}}={cfg['K_true']}$",
                fontsize=9,
                color="#333333",
            )

        if cfg["N"] == 100:
            ax.set_ylim(-0.03, 0.03)
        else:
            ax.set_ylim(-0.01, 0.01)

        ax.set_title(cfg["title"], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Number of clusters $K$", fontsize=9.5)
        ax.set_ylabel("Adjusted similarity value", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=True,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.955),
    )
    fig.suptitle(
        "Reproducing Fig. 2 (Vinh et al., 2010): Constant Zero Baseline of $\\mathrm{AMI}_{max}$ and ARI",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp1()
