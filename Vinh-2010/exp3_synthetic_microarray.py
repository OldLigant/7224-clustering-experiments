"""Reproduce Section 4.3 & Fig. 3(a-d) of Vinh et al. (2010) on synthetic data.

Evaluates the Consensus Index (CI) across K = 2..20 on the four Monti et al. (2003)
synthetic datasets listed in Table 4:
  (a) Gaussian3  (K_true = 3, N = 60,  P = 600)
  (b) Gaussian5  (K_true = 5, N = 500, P = 2)
  (c) Simulated4 (K_true = 4, N = 40,  P = 600)
  (d) Simulated6 (K_true = 6, N = 60,  P = 600)

Perturbation protocol (Section 4.3, p. 2847):
  - Project original data onto a random subset of 80% of the genes/features.
  - Run K-means with random initialization on the projected dataset.
  - Repeat B = 100 times per K and compute CI over all 4,950 pairs.

Outputs:
  - results/exp3_synthetic_microarray_ci.csv
  - results/fig3_synthetic_microarray_ci.png
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

from metrics import EMICache, consensus_index
from synthetic_data import get_synthetic_datasets

CI_METRICS = ("MI", "NMI_max", "AMI_max", "VI", "ARI", "RI")


def _generate_ensemble_clusterings(
    X: np.ndarray,
    K: int,
    n_runs: int,
    feature_fraction: float,
    rng: np.random.Generator,
    n_init: int = 5,
) -> np.ndarray:
    """Random feature projection (80%) + random-init K-means across n_runs."""
    N, P = X.shape
    n_keep = max(1, int(round(feature_fraction * P)))
    labels = np.empty((n_runs, N), dtype=np.int64)

    for b in range(n_runs):
        if n_keep < P:
            cols = rng.choice(P, size=n_keep, replace=False)
            X_proj = X[:, cols]
        else:
            X_proj = X
        km_seed = int(rng.integers(0, 2**31 - 1))
        km = KMeans(n_clusters=K, init="random", n_init=n_init, random_state=km_seed)
        labels[b] = km.fit_predict(X_proj)
    return labels


def run_exp3(
    output_dir: str | Path | None = None,
    n_runs: int = 100,
    k_min: int = 2,
    k_max: int = 20,
    feature_fraction: float = 0.8,
    n_init: int = 5,
    seed: int = 42,
) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    datasets = get_synthetic_datasets(seed=seed)
    k_values = list(range(k_min, k_max + 1))

    all_rows: list[dict] = []
    dataset_summaries: dict[str, dict] = {}

    for X, y_true, meta in datasets:
        name = meta["name"]
        N = meta["N"]
        K_true = meta["K_true"]
        cache = EMICache(N)
        t_ds = time.perf_counter()

        ds_rows = []
        for K in k_values:
            clusterings = _generate_ensemble_clusterings(
                X=X,
                K=K,
                n_runs=n_runs,
                feature_fraction=feature_fraction,
                rng=rng,
                n_init=n_init,
            )
            ci = consensus_index(
                clusterings=clusterings,
                K=K,
                emi_cache=cache,
                metric_keys=CI_METRICS,
            )
            row = {
                "dataset": name,
                "N": N,
                "P": meta["P"],
                "K_true": K_true,
                "K": K,
            }
            for m in CI_METRICS:
                mean_val, std_val = ci[m]
                row[f"{m}_mean"] = mean_val
                row[f"{m}_std"] = std_val
            ds_rows.append(row)
            all_rows.append(row)

        peaks = {}
        for m in ("MI", "NMI_max", "AMI_max", "ARI", "RI"):
            best_row = max(ds_rows, key=lambda r: r[f"{m}_mean"])
            peaks[m] = {"K_star": int(best_row["K"]), "CI": float(best_row[f"{m}_mean"])}
        vi_best = min(ds_rows, key=lambda r: r["VI_mean"])
        peaks["VI"] = {"K_star": int(vi_best["K"]), "CI": float(vi_best["VI_mean"])}

        dataset_summaries[name] = {
            "meta": meta,
            "rows": ds_rows,
            "peaks": peaks,
        }
        print(
            f"  {name:10s} (N={N:3d}, P={meta['P']:3d}, K_true={K_true}) "
            f"peaks -> AMI_max: K*={peaks['AMI_max']['K_star']} ({peaks['AMI_max']['CI']:.3f}), "
            f"ARI: K*={peaks['ARI']['K_star']} ({peaks['ARI']['CI']:.3f}), "
            f"NMI_max: K*={peaks['NMI_max']['K_star']} ({peaks['NMI_max']['CI']:.3f}) "
            f"[{time.perf_counter() - t_ds:.2f}s]"
        )

    csv_path = results_dir / "exp3_synthetic_microarray_ci.csv"
    fieldnames = ["dataset", "N", "P", "K_true", "K"] + [
        f"{m}_{stat}" for m in CI_METRICS for stat in ("mean", "std")
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    _plot_fig3(dataset_summaries, results_dir / "fig3_synthetic_microarray_ci.png")

    elapsed = time.perf_counter() - t_start
    print(f"Exp 3 finished in {elapsed:.2f}s -> {csv_path}")
    return {"datasets": dataset_summaries, "elapsed_sec": elapsed}


def _plot_fig3(dataset_summaries: dict[str, dict], out_path: Path) -> None:
    panel_order = [
        ("Gaussian3", "(a) Gaussian3, N=60, P=600", True),
        ("Gaussian5", "(b) Gaussian5, N=500, P=2", False),
        ("Simulated4", "(c) Simulated4, N=40, P=600", False),
        ("Simulated6", "(d) Simulated6, N=60, P=600", False),
    ]
    styles = {
        "MI": {"label": "MI (nats)", "color": "#1f77b4", "marker": "o"},
        "NMI_max": {"label": r"$\mathrm{NMI}_{max}$", "color": "#2ca02c", "marker": "x"},
        "AMI_max": {"label": r"$\mathrm{AMI}_{max}$", "color": "#d62728", "marker": "*"},
        "VI": {"label": "VI (normalized $d_{joint}$)", "color": "#9467bd", "marker": "s"},
        "ARI": {"label": "ARI", "color": "#17becf", "marker": "v"},
        "RI": {"label": "RI", "color": "#333333", "marker": "<"},
    }

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), dpi=160)
    axes_flat = axes.ravel()

    for ax, (name, title, include_mi) in zip(axes_flat, panel_order):
        summary = dataset_summaries[name]
        rows = summary["rows"]
        K_true = summary["meta"]["K_true"]
        ks = np.array([r["K"] for r in rows], dtype=np.int64)

        metrics_to_plot = ("MI", "NMI_max", "AMI_max", "VI", "ARI", "RI") if include_mi else (
            "NMI_max", "AMI_max", "VI", "ARI", "RI"
        )
        for m in metrics_to_plot:
            st = styles[m]
            means = np.array([r[f"{m}_mean"] for r in rows])
            ax.plot(
                ks,
                means,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                markersize=5.2 if m == "AMI_max" else 4.2,
                linewidth=1.8 if m in ("AMI_max", "ARI") else 1.4,
                alpha=0.95,
            )

        ax.axvline(K_true, color="#444444", linestyle="--", linewidth=1.1, alpha=0.8)
        ami_pk = summary["peaks"]["AMI_max"]
        ari_pk = summary["peaks"]["ARI"]
        nmi_pk = summary["peaks"]["NMI_max"]
        k_label_x = K_true - 0.35 if name == "Gaussian5" else K_true + 0.35
        k_label_y = 0.68 if include_mi else 0.96
        k_label_ha = "right" if name == "Gaussian5" else "left"
        ax.text(
            k_label_x,
            k_label_y,
            f"$K_{{true}}={K_true}$",
            transform=ax.get_xaxis_transform(),
            ha=k_label_ha,
            va="top",
            fontsize=8.5,
            color="#333333",
        )
        summary_text = (
            f"$K_{{true}}={K_true}$ | $K^*_{{AMI}}={ami_pk['K_star']}$ ({ami_pk['CI']:.2f})\n"
            f"$K^*_{{ARI}}={ari_pk['K_star']}$ ({ari_pk['CI']:.2f}) | $K^*_{{NMI}}={nmi_pk['K_star']}$"
        )
        if include_mi:
            ax.text(
                0.13,
                0.96,
                summary_text,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8.0,
                color="#222222",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.9},
            )
        else:
            ax.text(
                0.97,
                0.03,
                summary_text,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.0,
                color="#222222",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.9},
            )

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Number of clusters $K$", fontsize=9.5)
        ax.set_ylabel("Consensus Index (CI)", fontsize=9.5)
        ax.set_xticks(range(2, 21, 2))
        ax.grid(True, linestyle=":", alpha=0.45)
        if include_mi:
            ax.set_ylim(0.0, max(2.5, max(r["MI_mean"] for r in rows) * 1.08))
        else:
            ax.set_ylim(0.0, 1.05)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=6,
        frameon=True,
        fontsize=9.2,
        bbox_to_anchor=(0.5, 0.96),
    )
    fig.suptitle(
        "Reproducing Fig. 3(a-d) (Vinh et al., 2010): Consensus Index on Synthetic Microarray Benchmarks",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp3()
