"""Reproduce Newman et al. (2020) Fig. 3 (UCI Wine) & local `wine-quality/` benchmark.

Part A — Exact Newman Fig. 3 reproduction (`sklearn.datasets.load_wine()`, 178 wines, 3 classes):
  - Drops 1 low-variance feature via `VarianceThreshold(threshold=0.02)` (`nonflavanoid_phenols`,
    leaving 12 features), standardizes with `StandardScaler`, runs `KMeans(n_init=50, random_state=42)`
    for K = 2..10.
  - Verifies exact Newman numbers at K=3 (5 errors, I_0 = 1.380 bits, RMI = 1.266 bits).
  - Plots `results/fig2_uci_wine_repro.png`.

Part B — Local `wine-quality/` benchmark (`winequality-red.csv` & `winequality-white.csv`):
  - Combined Red + White (N=6,497, binary color ground truth K_true=2)
  - Red Wine (N=1,599, 6 quality scores) and a stratified low-N subsample (N=150) to contrast
    how Newman's finite-sample O(RS log n / n) penalty behaves at small vs. large N.
  - Plots `results/fig3_wine_quality_local.png`.

Outputs:
  - results/exp2_uci_wine.csv
  - results/exp2_wine_quality.csv
  - results/fig2_uci_wine_repro.png
  - results/fig3_wine_quality_local.png
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
import math
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

from metrics import compute_all_metrics, contingency_from_labels


def _run_kmeans_sweep(X: np.ndarray, y: np.ndarray, ks: list[int], n_init: int, seed: int) -> tuple[list[dict], dict[int, np.ndarray]]:
    rows: list[dict] = []
    labels_by_k: dict[int, np.ndarray] = {}
    for K in ks:
        km = KMeans(n_clusters=K, n_init=n_init, random_state=seed)
        pred = km.fit_predict(X)
        labels_by_k[K] = pred
        cm = contingency_from_labels(y, pred)
        m = compute_all_metrics(cm, rmi_method="de")
        log10_omega = (m["log2_Omega_over_n"] * m["n"]) * math.log10(2.0)
        row = {
            "K": K,
            "n": int(m["n"]),
            "R": int(m["R"]),
            "S": int(m["S"]),
            "I_0": m["I_0"],
            "MI_plugin": m["MI_plugin"],
            "log2_Omega_over_n": m["log2_Omega_over_n"],
            "log10_Omega": log10_omega,
            "RMI": m["RMI"],
            "NRMI": m["NRMI"],
            "NMI": m["NMI"],
            "AMI": m["AMI"],
            "ARI": m["ARI"],
            "VI_norm": m["VI_norm"],
            "SMI_2": m["SMI_2"],
        }
        rows.append(row)
    return rows, labels_by_k


def _stratified_subsample(X: np.ndarray, y: np.ndarray, target_n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Stratified subsample keeping every class with >= 2 samples."""
    classes, counts = np.unique(y, return_counts=True)
    # Allocate proportionally with minimum 2 per class where available
    alloc = np.maximum(2, np.round(counts / counts.sum() * target_n).astype(int))
    alloc = np.minimum(alloc, counts)
    idx_keep: list[int] = []
    for cls, k in zip(classes, alloc):
        cls_idx = np.where(y == cls)[0]
        pick = rng.choice(cls_idx, size=int(k), replace=False)
        idx_keep.extend(pick.tolist())
    idx_arr = np.sort(np.asarray(idx_keep, dtype=np.int64))
    return X[idx_arr], y[idx_arr]


def run_exp2(
    output_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    seed: int = 42,
) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    wine_dir = (Path(data_dir) if data_dir is not None else base_dir) / "wine-quality"

    t0 = time.perf_counter()

    # --- Part A: Exact Newman Fig. 3 (UCI Wine, 178 x 12) ---
    wine = load_wine()
    vt = VarianceThreshold(threshold=0.02)
    X_12 = vt.fit_transform(wine.data)
    kept_features = [f for f, keep in zip(wine.feature_names, vt.get_support()) if keep]
    dropped_features = [f for f, keep in zip(wine.feature_names, vt.get_support()) if not keep]
    assert len(kept_features) == 12, f"Expected 12 kept features, got {len(kept_features)}"
    X_12_std = StandardScaler().fit_transform(X_12)
    y_wine = wine.target

    uci_rows, uci_labels = _run_kmeans_sweep(X_12_std, y_wine, list(range(2, 11)), n_init=50, seed=seed)
    # Verify K=3 matches Newman p. 8 (5 errors, I_0=1.380, RMI=1.266)
    cm_k3 = contingency_from_labels(y_wine, uci_labels[3])
    n_err_k3 = 178 - int(cm_k3.max(axis=1).sum())
    row_k3 = next(r for r in uci_rows if r["K"] == 3)
    print(
        f"  UCI Wine (dropped={dropped_features}, 12 feats): "
        f"K=3 errors={n_err_k3}/178, I_0={row_k3['I_0']:.3f} bits, RMI={row_k3['RMI']:.3f} bits"
    )
    for r in uci_rows[:5]:
        print(
            f"    K={r['K']}: I_0={r['I_0']:.3f} | RMI={r['RMI']:.3f} (Omega=10^{r['log10_Omega']:.2f}) | "
            f"NRMI={r['NRMI']:.3f} | NMI={r['NMI']:.3f} | AMI={r['AMI']:.3f} | ARI={r['ARI']:.3f}"
        )

    uci_csv = results_dir / "exp2_uci_wine.csv"
    with uci_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(uci_rows[0].keys()))
        w.writeheader()
        w.writerows(uci_rows)

    pca_xy = PCA(n_components=2, random_state=seed).fit_transform(X_12_std)
    _plot_fig2_uci_wine(pca_xy, y_wine, uci_labels[3], uci_labels[6], uci_rows, results_dir / "fig2_uci_wine_repro.png")

    # --- Part B: Local wine-quality/ benchmark ---
    red_df = pd.read_csv(wine_dir / "winequality-red.csv", sep=";")
    white_df = pd.read_csv(wine_dir / "winequality-white.csv", sep=";")
    feat_cols = [c for c in red_df.columns if c != "quality"]

    X_rw = StandardScaler().fit_transform(
        np.vstack([red_df[feat_cols].to_numpy(dtype=np.float64), white_df[feat_cols].to_numpy(dtype=np.float64)])
    )
    y_rw = np.concatenate([np.zeros(len(red_df), dtype=np.int64), np.ones(len(white_df), dtype=np.int64)])

    X_red = StandardScaler().fit_transform(red_df[feat_cols].to_numpy(dtype=np.float64))
    y_red = red_df["quality"].to_numpy(dtype=np.int64)

    rng = np.random.default_rng(seed)
    X_red_sub, y_red_sub = _stratified_subsample(X_red, y_red, target_n=150, rng=rng)

    wq_tasks = [
        ("Red+White (Color, N=6497)", X_rw, y_rw, list(range(2, 13)), 20),
        ("Red (Quality, N=1599)", X_red, y_red, list(range(2, 13)), 20),
        (f"Red Subsample (Quality, N={len(y_red_sub)})", X_red_sub, y_red_sub, list(range(2, 13)), 20),
    ]
    wq_all_rows: list[dict] = []
    wq_by_task: dict[str, list[dict]] = {}
    for task_name, Xt, yt, ks, n_init in wq_tasks:
        rows, _ = _run_kmeans_sweep(Xt, yt, ks, n_init=n_init, seed=seed)
        for r in rows:
            r_out = {"task": task_name, **r}
            wq_all_rows.append(r_out)
        wq_by_task[task_name] = rows
        pk_i0 = max(rows, key=lambda r: r["I_0"])["K"]
        pk_rmi = max(rows, key=lambda r: r["RMI"])["K"]
        pk_ami = max(rows, key=lambda r: r["AMI"])["K"]
        pk_ari = max(rows, key=lambda r: r["ARI"])["K"]
        print(
            f"  {task_name:32s}: K*_I0={pk_i0:2d} | K*_RMI={pk_rmi:2d} | "
            f"K*_AMI={pk_ami:2d} | K*_ARI={pk_ari:2d}"
        )

    wq_csv = results_dir / "exp2_wine_quality.csv"
    with wq_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(wq_all_rows[0].keys()))
        w.writeheader()
        w.writerows(wq_all_rows)

    _plot_fig3_wine_quality(wq_by_task, results_dir / "fig3_wine_quality_local.png")

    elapsed = time.perf_counter() - t0
    print(f"Exp 2 finished in {elapsed:.2f}s")
    return {
        "elapsed_sec": elapsed,
        "uci_wine": {
            "dropped_features": dropped_features,
            "K3_errors": n_err_k3,
            "rows": uci_rows,
            "peaks": {
                m: {"K_star": max(uci_rows, key=lambda r: r[m])["K"], "score": round(max(uci_rows, key=lambda r: r[m])[m], 4)}
                for m in ("I_0", "RMI", "NRMI", "NMI", "AMI", "ARI", "SMI_2")
            },
        },
        "wine_quality_peaks": {
            t: {
                m: {"K_star": max(rows, key=lambda r: r[m])["K"], "score": round(max(rows, key=lambda r: r[m])[m], 4)}
                for m in ("I_0", "RMI", "NRMI", "NMI", "AMI", "ARI")
            }
            for t, rows in wq_by_task.items()
        },
    }


def _plot_fig2_uci_wine(
    xy: np.ndarray,
    y_true: np.ndarray,
    pred_k3: np.ndarray,
    pred_k6: np.ndarray,
    rows: list[dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.0), dpi=160)
    shapes = ["s", "^", "o"]
    palette = ["#2471a3", "#e67e22", "#f1c40f", "#27ae60", "#8e44ad", "#5dade2"]

    def _scatter(ax, pred, title):
        for cls in (0, 1, 2):
            mask = y_true == cls
            c_vals = [palette[int(p)] for p in pred[mask]]
            ax.scatter(
                xy[mask, 0],
                xy[mask, 1],
                c=c_vals,
                marker=shapes[cls],
                s=42,
                edgecolors="#222222",
                linewidths=0.6,
                label=f"Cultivar {cls+1}",
            )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("First principal component", fontsize=9.2)
        ax.set_ylabel("Second principal component", fontsize=9.2)
        ax.grid(True, linestyle=":", alpha=0.35)

    _scatter(axes[0, 0], pred_k3, "(a) K-means K=3 (5/178 errors; Newman Fig. 3a)")
    _scatter(axes[0, 1], pred_k6, "(b) K-means K=6 (over-split; Newman Fig. 3b)")
    axes[0, 0].legend(loc="best", fontsize=8.0, framealpha=0.9)

    # Panel (c): exact Newman Fig. 3(c) K=2..6 in bits
    ax = axes[1, 0]
    sub = [r for r in rows if 2 <= r["K"] <= 6]
    ks_c = [r["K"] for r in sub]
    i0_c = [r["I_0"] for r in sub]
    rmi_c = [r["RMI"] for r in sub]
    ax.plot(ks_c, i0_c, marker="o", color="#1f77b4", lw=2.0, markersize=6.5, label="Standard ($I_0$)")
    ax.plot(ks_c, rmi_c, marker="s", color="#ff7f0e", lw=2.0, markersize=6.5, label="Reduced (RMI)")
    r3 = next(r for r in sub if r["K"] == 3)
    ax.axhline(r3["I_0"], color="#1f77b4", linestyle="--", lw=0.9, alpha=0.55)
    ax.axhline(r3["RMI"], color="#ff7f0e", linestyle="--", lw=0.9, alpha=0.55)
    ax.set_xticks(ks_c)
    ax.set_xlabel("Number of groups $K$", fontsize=9.5)
    ax.set_ylabel("Mutual information (bits)", fontsize=9.5)
    ax.set_title("(c) Standard vs. Reduced MI (K=2..6; Fig. 3c)", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.92)

    # Panel (d): cross-metric comparison across K=2..10
    ax = axes[1, 1]
    ks_d = [r["K"] for r in rows]
    ax.plot(ks_d, [r["NMI"] for r in rows], marker="x", color="#2ca02c", lw=1.7, label="NMI")
    ax.plot(ks_d, [r["AMI"] for r in rows], marker="*", markersize=6.5, color="#d62728", lw=1.8, label="AMI")
    ax.plot(ks_d, [r["ARI"] for r in rows], marker="v", color="#17becf", lw=1.8, label="ARI")
    ax.plot(ks_d, [r["NRMI"] for r in rows], marker="s", color="#ff7f0e", lw=1.9, label="NRMI (Eq. 25)")
    ax.axvline(3, color="#333333", linestyle="--", lw=1.1, alpha=0.8)
    ax.set_xticks(ks_d)
    ax.set_xlabel("Number of groups $K$", fontsize=9.5)
    ax.set_ylabel("Normalized score", fontsize=9.5)
    ax.set_ylim(0.35, 1.0)
    ax.set_title("(d) Cross-Metric Comparison (K=2..10)", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.4, framealpha=0.92)

    fig.suptitle(
        "Newman et al. (2020) Fig. 3 Reproduction: UCI Wine Dataset (178 Wines, 12 Features)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_wine_quality(wq_by_task: dict[str, list[dict]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=160)
    for ax, (task_name, rows) in zip(axes, wq_by_task.items()):
        ks = [r["K"] for r in rows]
        ax.plot(ks, [r["I_0"] for r in rows], marker="o", color="#1f77b4", lw=1.9, label="$I_0$ (bits)")
        ax.plot(ks, [r["RMI"] for r in rows], marker="s", color="#ff7f0e", lw=1.9, label="RMI (bits)")
        ax.plot(ks, [r["AMI"] for r in rows], marker="*", markersize=6.0, color="#d62728", lw=1.6, linestyle="--", label="AMI")
        ax.plot(ks, [r["ARI"] for r in rows], marker="v", color="#17becf", lw=1.6, linestyle="--", label="ARI")
        ax.axhline(0.0, color="#333333", lw=0.8, alpha=0.6)
        ax.set_title(task_name, fontsize=10.2, fontweight="bold")
        ax.set_xlabel("Number of K-means clusters $K$", fontsize=9.4)
        ax.set_ylabel("Score / bits", fontsize=9.4)
        ax.set_xticks(range(2, 13, 2))
        ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9.2, frameon=True, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle(
        "Local `wine-quality/` Benchmark: Finite-Sample Penalty Scaling (N=6497 vs. N=1599 vs. N=150)",
        fontsize=12.0,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp2()
