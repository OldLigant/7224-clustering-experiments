"""Reproduce Section 4.3 & Fig. 3(e) of Vinh et al. (2010) on real Leukemia microarray data.

Uses the Golub et al. (1999) ALL/AML dataset stored in `gene-expression/`:
  - `data_set_ALL_AML_train.csv`       (7,129 genes x 38 patients, IDs 1..38)
  - `data_set_ALL_AML_independent.csv` (7,129 genes x 34 patients, IDs 39..72)
  - `actual.csv`                       (patient, cancer: ALL=0, AML=1)

Parts:
  1. Section 4.3 Theorem 7 upper bounds on Leukemia N=38, K=2..10 (paper: 0.03 -> 1.16).
  2. Consensus Index (CI) across K=2..20 (B=100 random 80%-gene projections, K-means
     `init='random', n_init=5`, 4,950 pairs):
       - `Leukemia_38` (N=38, P=999, K_true=3: ALL-B, ALL-T, AML; primary log2 + gene z-score)
       - `Leukemia_72` (N=72, P=999, train + independent; primary log2 + gene z-score)
       - Sensitivity check on `Leukemia_38` (raw filtered top-999 without log2/z-score, B=50, K=2..10)
  3. External validation against binary `actual.csv` (ALL vs AML, K_binary=2) using the
     exact same B=100 ensemble clusterings from Part 2.

Outputs:
  - results/exp4_real_microarray_bounds.csv
  - results/exp4_real_microarray_ci.csv
  - results/exp4_real_microarray_external.csv
  - results/fig4_real_microarray_leukemia.png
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
import pandas as pd
from sklearn.cluster import KMeans

from metrics import EMICache, consensus_index, evaluate_against_reference, theorem7_bounds

CI_METRICS = ("MI", "NMI_max", "AMI_max", "VI", "ARI", "RI")


def _extract_patient_matrix(df: pd.DataFrame) -> tuple[list[int], np.ndarray]:
    """Return sorted integer patient IDs and raw expression matrix (genes x patients)."""
    p_cols = [c for c in df.columns[2:] if not str(c).startswith("call")]
    p_ids = [int(c) for c in p_cols]
    order = np.argsort(p_ids)
    sorted_ids = [p_ids[i] for i in order]
    sorted_cols = [p_cols[i] for i in order]
    mat = df[sorted_cols].to_numpy(dtype=np.float64)
    return sorted_ids, mat


def load_leukemia_datasets(data_dir: str | Path) -> dict[str, dict]:
    """Load and align Golub ALL/AML train (N=38) and combined (N=72) matrices."""
    d = Path(data_dir)
    train_df = pd.read_csv(d / "data_set_ALL_AML_train.csv")
    indep_df = pd.read_csv(d / "data_set_ALL_AML_independent.csv")
    actual_df = pd.read_csv(d / "actual.csv")

    if not (train_df["Gene Accession Number"] == indep_df["Gene Accession Number"]).all():
        raise ValueError("Gene Accession Number mismatch between train and independent CSVs")

    label_map = {
        int(row["patient"]): (0 if str(row["cancer"]).strip() == "ALL" else 1)
        for _, row in actual_df.iterrows()
    }

    ids_tr, X_tr = _extract_patient_matrix(train_df)
    ids_in, X_in = _extract_patient_matrix(indep_df)
    y_tr = np.array([label_map[p] for p in ids_tr], dtype=np.int64)
    y_in = np.array([label_map[p] for p in ids_in], dtype=np.int64)

    all_ids = ids_tr + ids_in
    all_order = np.argsort(all_ids)
    X_72 = np.hstack([X_tr, X_in])[:, all_order]
    y_72 = np.concatenate([y_tr, y_in])[all_order]
    ids_72 = [all_ids[i] for i in all_order]

    assert ids_tr == list(range(1, 39)), "Expected train patient IDs 1..38"
    assert ids_72 == list(range(1, 73)), "Expected combined patient IDs 1..72"
    assert int((y_tr == 0).sum()) == 27 and int((y_tr == 1).sum()) == 11
    assert int((y_72 == 0).sum()) == 47 and int((y_72 == 1).sum()) == 25

    return {
        "Leukemia_38": {"patient_ids": ids_tr, "X_raw": X_tr, "y_binary": y_tr},
        "Leukemia_72": {"patient_ids": ids_72, "X_raw": X_72, "y_binary": y_72},
    }


def preprocess_monti_leukemia(
    X_raw: np.ndarray,
    n_genes: int = 999,
    log_zscore: bool = True,
) -> tuple[np.ndarray, int]:
    """Apply Golub (1999) / Monti et al. (2003) filtering and top-999 gene selection.

    Steps:
      1. Threshold expression values to [100, 16000].
      2. Keep genes with max/min > 5 and max - min > 500 (3,051 genes on N=38).
      3. Select the top `n_genes` (999) most variable genes by std (ddof=1).
      4. If `log_zscore=True`, apply log2 and gene-wise z-score standardization.
    Returns (X_samples_by_genes, n_genes_after_filter).
    """
    X_th = np.clip(X_raw, 100.0, 16000.0)
    mx = X_th.max(axis=1)
    mn = X_th.min(axis=1)
    keep = (mx / mn > 5.0) & (mx - mn > 500.0)
    X_filt = X_th[keep]
    n_after_filter = int(X_filt.shape[0])

    stds = X_filt.std(axis=1, ddof=1)
    top_idx = np.argsort(stds)[-n_genes:]
    X_sel = X_filt[top_idx]

    if log_zscore:
        X_log = np.log2(X_sel)
        mu = X_log.mean(axis=1, keepdims=True)
        sd = X_log.std(axis=1, keepdims=True)
        sd = np.where(sd == 0.0, 1.0, sd)
        X_out = (X_log - mu) / sd
    else:
        X_out = X_sel

    return X_out.T.astype(np.float64, copy=False), n_after_filter


def _generate_ensemble_clusterings(
    X: np.ndarray,
    K: int,
    n_runs: int,
    feature_fraction: float,
    rng: np.random.Generator,
    n_init: int = 5,
) -> np.ndarray:
    """Random feature projection (80% of genes) + random-init K-means."""
    N, P = X.shape
    n_keep = max(1, int(round(feature_fraction * P)))
    labels = np.empty((n_runs, N), dtype=np.int64)
    for b in range(n_runs):
        cols = rng.choice(P, size=n_keep, replace=False)
        km_seed = int(rng.integers(0, 2**31 - 1))
        km = KMeans(n_clusters=K, init="random", n_init=n_init, random_state=km_seed)
        labels[b] = km.fit_predict(X[:, cols])
    return labels


def _peaks_from_rows(rows: list[dict]) -> dict[str, dict]:
    peaks: dict[str, dict] = {}
    for m in ("MI", "NMI_max", "AMI_max", "ARI", "RI"):
        best = max(rows, key=lambda r: r[f"{m}_mean"])
        peaks[m] = {"K_star": int(best["K"]), "score": float(best[f"{m}_mean"])}
    vi_best = min(rows, key=lambda r: r["VI_mean"])
    peaks["VI"] = {"K_star": int(vi_best["K"]), "score": float(vi_best["VI_mean"])}
    return peaks


def run_exp4(
    output_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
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
    gene_dir = Path(data_dir) if data_dir is not None else base_dir / "gene-expression"

    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)

    raw_datasets = load_leukemia_datasets(gene_dir)
    print(
        "Loaded Golub ALL/AML datasets: "
        f"Leukemia_38 ({raw_datasets['Leukemia_38']['X_raw'].shape}, "
        "27 ALL / 11 AML), "
        f"Leukemia_72 ({raw_datasets['Leukemia_72']['X_raw'].shape}, "
        "47 ALL / 25 AML)"
    )

    # --- Part 1: Section 4.3 Theorem 7 bounds on Leukemia N=38, K=2..10 ---
    cache_38 = EMICache(38)
    bound_rows: list[dict] = []
    for K in range(2, 11):
        a = np.full(K, 38 // K, dtype=np.int64)
        a[: 38 % K] += 1
        exact_emi = cache_38.emi(a, a)
        tight_b, simple_b = theorem7_bounds(a, a, 38)
        bound_rows.append(
            {
                "N": 38,
                "K": K,
                "exact_EMI": exact_emi,
                "tight_bound": tight_b,
                "simple_bound": simple_b,
                "max_MI_lnK": float(np.log(K)),
            }
        )
    print(
        f"  Theorem 7 bounds (N=38): K=2 simple={bound_rows[0]['simple_bound']:.4f} "
        f"(paper ~0.03), K=10 simple={bound_rows[-1]['simple_bound']:.4f} (paper ~1.16)"
    )

    bounds_csv = results_dir / "exp4_real_microarray_bounds.csv"
    with bounds_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bound_rows[0].keys()))
        w.writeheader()
        w.writerows(bound_rows)

    # --- Part 2 & 3: CI + External evaluation vs actual.csv ---
    ci_rows: list[dict] = []
    ext_rows: list[dict] = []
    ci_summaries: dict[str, dict] = {}
    ext_summaries: dict[str, dict] = {}
    filter_counts: dict[str, int] = {}

    k_values = list(range(k_min, k_max + 1))

    for ds_name in ("Leukemia_38", "Leukemia_72"):
        raw = raw_datasets[ds_name]
        X_proc, n_filt = preprocess_monti_leukemia(raw["X_raw"], n_genes=999, log_zscore=True)
        filter_counts[ds_name] = n_filt
        if ds_name == "Leukemia_38":
            assert n_filt == 3051, f"Expected 3,051 genes after Golub filter on N=38, got {n_filt}"
        N, P = X_proc.shape
        y_bin = raw["y_binary"]
        cache = cache_38 if N == 38 else EMICache(N)
        t_ds = time.perf_counter()

        ds_ci_rows: list[dict] = []
        ds_ext_rows: list[dict] = []

        for K in k_values:
            clusterings = _generate_ensemble_clusterings(
                X=X_proc,
                K=K,
                n_runs=n_runs,
                feature_fraction=feature_fraction,
                rng=rng,
                n_init=n_init,
            )
            ci = consensus_index(clusterings=clusterings, K=K, emi_cache=cache, metric_keys=CI_METRICS)
            ext = evaluate_against_reference(
                u_ref=y_bin,
                candidates=clusterings,
                n_clusters_ref=2,
                n_clusters_cand=K,
                emi_cache=cache,
                metric_keys=CI_METRICS,
            )

            r_ci = {"dataset": ds_name, "preprocessing": "log2_zscore", "N": N, "P": P, "K": K}
            r_ext = {"dataset": ds_name, "preprocessing": "log2_zscore", "N": N, "P": P, "K": K}
            for m in CI_METRICS:
                r_ci[f"{m}_mean"], r_ci[f"{m}_std"] = ci[m]
                r_ext[f"{m}_mean"] = float(np.mean(ext[m]))
                r_ext[f"{m}_std"] = float(np.std(ext[m], ddof=1)) if n_runs > 1 else 0.0
            ds_ci_rows.append(r_ci)
            ds_ext_rows.append(r_ext)
            ci_rows.append(r_ci)
            ext_rows.append(r_ext)

        ci_peaks = _peaks_from_rows(ds_ci_rows)
        ext_peaks = _peaks_from_rows(ds_ext_rows)
        ci_summaries[ds_name] = {"N": N, "P": P, "n_filtered": n_filt, "rows": ds_ci_rows, "peaks": ci_peaks}
        ext_summaries[ds_name] = {"N": N, "P": P, "rows": ds_ext_rows, "peaks": ext_peaks}

        print(
            f"  {ds_name} (N={N}, filt={n_filt}->999, log2+z) "
            f"CI peaks -> AMI_max: K*={ci_peaks['AMI_max']['K_star']} ({ci_peaks['AMI_max']['score']:.3f}), "
            f"ARI: K*={ci_peaks['ARI']['K_star']} ({ci_peaks['ARI']['score']:.3f}), "
            f"NMI_max: K*={ci_peaks['NMI_max']['K_star']} ({ci_peaks['NMI_max']['score']:.3f}), "
            f"RI: K*={ci_peaks['RI']['K_star']} ({ci_peaks['RI']['score']:.3f}), "
            f"VI_min: K*={ci_peaks['VI']['K_star']} ({ci_peaks['VI']['score']:.3f}) "
            f"[{time.perf_counter() - t_ds:.2f}s]"
        )
        print(
            f"    External vs actual.csv -> "
            f"AMI_max: K*={ext_peaks['AMI_max']['K_star']} ({ext_peaks['AMI_max']['score']:.3f}), "
            f"ARI: K*={ext_peaks['ARI']['K_star']} ({ext_peaks['ARI']['score']:.3f}), "
            f"NMI_max: K*={ext_peaks['NMI_max']['K_star']} ({ext_peaks['NMI_max']['score']:.3f})"
        )

    # --- Sensitivity check on Leukemia_38 (raw top-999 without log2/z-score, B=50, K=2..10) ---
    X_raw_38, _ = preprocess_monti_leukemia(
        raw_datasets["Leukemia_38"]["X_raw"], n_genes=999, log_zscore=False
    )
    sens_rows: list[dict] = []
    for K in range(2, 11):
        clust_s = _generate_ensemble_clusterings(
            X=X_raw_38, K=K, n_runs=50, feature_fraction=feature_fraction, rng=rng, n_init=n_init
        )
        ci_s = consensus_index(clust_s, K, cache_38, CI_METRICS)
        r_s = {"dataset": "Leukemia_38_raw_no_z", "preprocessing": "raw_top999_no_z", "N": 38, "P": 999, "K": K}
        for m in CI_METRICS:
            r_s[f"{m}_mean"], r_s[f"{m}_std"] = ci_s[m]
        sens_rows.append(r_s)
        ci_rows.append(r_s)
    sens_peaks = _peaks_from_rows(sens_rows)
    print(
        f"  Sensitivity Leukemia_38 (raw_top999_no_z, B=50, K=2..10) -> "
        f"AMI_max: K*={sens_peaks['AMI_max']['K_star']} ({sens_peaks['AMI_max']['score']:.3f}), "
        f"ARI: K*={sens_peaks['ARI']['K_star']} ({sens_peaks['ARI']['score']:.3f})"
    )

    ci_csv = results_dir / "exp4_real_microarray_ci.csv"
    ci_fields = ["dataset", "preprocessing", "N", "P", "K"] + [
        f"{m}_{s}" for m in CI_METRICS for s in ("mean", "std")
    ]
    with ci_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ci_fields)
        w.writeheader()
        w.writerows(ci_rows)

    ext_csv = results_dir / "exp4_real_microarray_external.csv"
    with ext_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ci_fields)
        w.writeheader()
        w.writerows(ext_rows)

    fig_path = results_dir / "fig4_real_microarray_leukemia.png"
    _plot_fig4(ci_summaries, ext_summaries, fig_path)

    elapsed = time.perf_counter() - t_start
    print(f"Exp 4 finished in {elapsed:.2f}s -> {fig_path}")
    return {
        "elapsed_sec": elapsed,
        "bounds": bound_rows,
        "ci_summaries": ci_summaries,
        "ext_summaries": ext_summaries,
        "sensitivity_raw_no_z": {"rows": sens_rows, "peaks": sens_peaks},
        "filter_counts": filter_counts,
    }


def _plot_fig4(
    ci_summaries: dict[str, dict],
    ext_summaries: dict[str, dict],
    out_path: Path,
) -> None:
    styles = {
        "NMI_max": {"label": r"$\mathrm{NMI}_{max}$", "color": "#2ca02c", "marker": "x"},
        "AMI_max": {"label": r"$\mathrm{AMI}_{max}$", "color": "#d62728", "marker": "*"},
        "VI": {"label": r"VI (normalized $d_{joint}$)", "color": "#9467bd", "marker": "s"},
        "ARI": {"label": "ARI", "color": "#17becf", "marker": "v"},
        "RI": {"label": "RI", "color": "#333333", "marker": "<"},
    }
    metrics_order = ("NMI_max", "AMI_max", "VI", "ARI", "RI")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), dpi=160)
    panels = [
        (axes[0, 0], ci_summaries["Leukemia_38"], "(a) Leukemia CI (N=38, P=999; Vinh Fig. 3e)", [3], ["$K_{true}=3$"], "Consensus Index (CI)", "upper right"),
        (axes[0, 1], ci_summaries["Leukemia_72"], "(b) Full Leukemia CI (N=72, P=999; Train + Indep.)", [2, 3], ["$K=2$", "$K=3$"], "Consensus Index (CI)", "upper right"),
        (axes[1, 0], ext_summaries["Leukemia_38"], "(c) External vs. actual.csv (N=38; ALL vs. AML)", [2], ["$K_{bin}=2$"], "Mean Similarity / Distance", "upper right"),
        (axes[1, 1], ext_summaries["Leukemia_72"], "(d) External vs. actual.csv (N=72; ALL vs. AML)", [2], ["$K_{bin}=2$"], "Mean Similarity / Distance", "upper right"),
    ]

    for ax, summary, title, vlines, vlabels, ylabel, box_pos in panels:
        rows = summary["rows"]
        ks = np.array([r["K"] for r in rows], dtype=np.int64)
        for m in metrics_order:
            st = styles[m]
            means = np.array([r[f"{m}_mean"] for r in rows])
            ax.plot(
                ks,
                means,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                markersize=5.4 if m == "AMI_max" else 4.2,
                linewidth=1.9 if m in ("AMI_max", "ARI") else 1.4,
                alpha=0.95,
            )

        for i_v, (vx, vl) in enumerate(zip(vlines, vlabels)):
            ax.axvline(vx, color="#444444", linestyle="--", linewidth=1.1, alpha=0.8)
            x_off = -0.25 if (len(vlines) > 1 and i_v == 0) else 0.25
            ha = "right" if (len(vlines) > 1 and i_v == 0) else "left"
            y_pos = 0.08 if len(vlines) > 1 and i_v == 0 else 0.08
            ax.text(
                vx + x_off,
                y_pos,
                vl,
                transform=ax.get_xaxis_transform(),
                ha=ha,
                va="bottom",
                fontsize=8.3,
                color="#333333",
            )

        pk = summary["peaks"]
        box_txt = (
            f"$K^*_{{AMI}}={pk['AMI_max']['K_star']}$ ({pk['AMI_max']['score']:.2f}) | "
            f"$K^*_{{ARI}}={pk['ARI']['K_star']}$ ({pk['ARI']['score']:.2f})\n"
            f"$K^*_{{NMI}}={pk['NMI_max']['K_star']}$ ({pk['NMI_max']['score']:.2f}) | "
            f"$K^*_{{RI}}={pk['RI']['K_star']}$ ({pk['RI']['score']:.2f}) | "
            f"$K^*_{{VI}}={pk['VI']['K_star']}$"
        )
        y_box = 0.04 if ylabel.startswith("Consensus") else 0.34
        ax.text(
            0.97,
            y_box,
            box_txt,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.9,
            color="#222222",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.92},
        )

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Number of clusters $K$", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks(range(2, 21, 2))
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=True,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.955),
    )
    fig.suptitle(
        "Vinh et al. (2010) Real Microarray Experiment: Golub ALL/AML Leukemia Consensus Index & Ground-Truth Validation",
        fontsize=12.4,
        fontweight="bold",
        y=0.988,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.915])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp4()
