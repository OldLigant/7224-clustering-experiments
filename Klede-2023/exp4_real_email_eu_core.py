"""Reproduce Section 6.2 & Fig. 4(c) of Klede et al. (2023) on `email-Eu-core`.

Evaluates clustering comparison measures (`RI`, `AMI_1`, `AMI_2` = ARI, and `PMI_2` ~ Phi(SMI_2))
for unsupervised community detection algorithm selection on connected 30-department subsets
of the European research institution email network (N=986, E=16,064, 42 departments in GCC).

Sub-experiment 4A (Section 6.2 & Appendix D Table 4):
  5 algorithm families, 22 parameter configurations across 100 random connected subsets:
    - Louvain:          gamma in [0.5, 1.0, 2.0, 4.0]               (4 configs)
    - Map Equation:     hierarchical in [False, True]               (2 configs)
    - Leiden:           gamma in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
                        x randomize in [False, True]                (14 configs)
    - Label Prop.:      asynchronous LPA                            (1 config)
    - Degree-Ord. LPA:  ascending-degree asynchronous LPA           (1 config)

Sub-experiment 4B (Wide Resolution Sweep):
  12 Leiden resolutions gamma in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 12.0, 15.0]
  on the exact same 100 subsets (spanning k ~ 4..180) to visualize the metric-vs-k bias curves.

Numerical precision note:
  On real graphs of size N ~ 700, observed SMI_2 values reach 100..300+, where float64
  Phi(SMI_2) = 0.5*(1 + erf(z/sqrt(2))) saturates identically to 1.0 (for z > 8.3).
  Because Phi is strictly increasing, argmax Phi(SMI_2) == argmax SMI_2, so we rank
  PMI_2 (via its normal approximation) directly by SMI_2 and explicitly record the
  saturation count.

Outputs:
  - results/exp4_email_algo_selection.csv
  - results/exp4_email_algo_summary.csv
  - results/exp4_email_resolution_sweep.csv
  - results/fig4_real_email_eu_core.png
"""

from __future__ import annotations

import csv
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from community_algos import (
    degree_ordered_lpa_csr,
    graph_to_csr,
    leiden_modularity_csr,
    load_email_eu_core,
    louvain_modularity_csr,
    lpa_csr,
    map_equation_csr,
)
from metrics import (
    ami1_from_cm,
    ari_from_cm,
    contingency_from_labels,
    get_lgamma_table,
    phi_smi2,
    rand_index,
    smi2_fast,
)

METRICS_SELECT = ("RI", "AMI_1", "AMI_2", "PMI_2")

ALGO_CONFIGS_22: list[dict] = (
    [{"family": "Louvain", "name": f"Louvain(g={g})", "gamma": g} for g in (0.5, 1.0, 2.0, 4.0)]
    + [
        {"family": "Map Eq.", "name": "MapEq(flat)", "hierarchical": False},
        {"family": "Map Eq.", "name": "MapEq(hier)", "hierarchical": True},
    ]
    + [
        {
            "family": "Leiden",
            "name": f"Leiden(g={g},rand={int(r)})",
            "gamma": g,
            "randomize": r,
        }
        for g in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
        for r in (False, True)
    ]
    + [
        {"family": "LPA", "name": "LPA"},
        {"family": "Deg-LPA", "name": "DegOrdLPA"},
    ]
)

SWEEP_GAMMAS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 12.0, 15.0)


def sample_connected_k_dept_subset(
    G_gcc: nx.Graph,
    dept_nodes: dict[int, list[int]],
    all_depts: list[int],
    labels: dict[int, int],
    k_true: int,
    rng: np.random.Generator,
) -> tuple[nx.Graph, np.ndarray]:
    """Sample a connected induced subgraph containing exactly k_true departments."""
    while True:
        chosen = rng.choice(all_depts, size=k_true, replace=False)
        sub_nodes = [u for d in chosen for u in dept_nodes[int(d)]]
        H = G_gcc.subgraph(sub_nodes)
        h_gcc = max(nx.connected_components(H), key=len)
        H_conn = H.subgraph(h_gcc).copy()
        y_true = np.array([labels[u] for u in H_conn.nodes()], dtype=np.int64)
        if len(set(y_true.tolist())) == k_true:
            return H_conn, y_true


def _run_config(
    cfg: dict,
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    seed: int,
) -> np.ndarray:
    fam = cfg["family"]
    if fam == "Louvain":
        return louvain_modularity_csr(indptr, indices, weights, cfg["gamma"], seed)
    if fam == "Leiden":
        return leiden_modularity_csr(indptr, indices, weights, cfg["gamma"], cfg["randomize"], seed)
    if fam == "Map Eq.":
        return map_equation_csr(indptr, indices, weights, cfg["hierarchical"], seed)
    if fam == "LPA":
        return lpa_csr(indptr, indices, seed)
    if fam == "Deg-LPA":
        return degree_ordered_lpa_csr(indptr, indices, seed)
    raise ValueError(f"Unknown family: {fam}")


def _eval_partition(
    y_true: np.ndarray,
    pred: np.ndarray,
    lg: np.ndarray,
) -> dict[str, float]:
    cm = contingency_from_labels(y_true, pred)
    ri = rand_index(cm)
    ami1 = ami1_from_cm(cm, lg=lg)
    ami2 = ari_from_cm(cm)
    smi2 = smi2_fast(cm)
    phi_val = phi_smi2(cm)
    return {
        "k": int(cm.shape[1]),
        "RI": ri,
        "AMI_1": ami1,
        "AMI_2": ami2,
        "SMI_2": smi2,
        "Phi_SMI_2_float64": phi_val,
    }


def _rank_key(metric: str) -> str:
    return "SMI_2" if metric == "PMI_2" else metric


def run_exp4(
    output_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    n_reps: int = 100,
    k_true: int = 30,
    seed: int = 42,
) -> dict:
    base_dir = Path(__file__).resolve().parent
    results_dir = Path(output_dir) if output_dir is not None else base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)

    assert len(ALGO_CONFIGS_22) == 22, f"Expected 22 configs, got {len(ALGO_CONFIGS_22)}"

    G_gcc, labels = load_email_eu_core(data_dir)
    dept_nodes: dict[int, list[int]] = {}
    for u in G_gcc.nodes():
        dept_nodes.setdefault(labels[u], []).append(u)
    all_depts = sorted(dept_nodes.keys())
    print(
        f"Loaded email-Eu-core GCC: N={G_gcc.number_of_nodes()}, "
        f"E={G_gcc.number_of_edges()}, departments={len(all_depts)}"
    )

    lg_global = get_lgamma_table(G_gcc.number_of_nodes())

    sel_rows_4a: list[dict] = []
    sweep_trial_rows: list[dict] = []
    sweep_sel_rows_4b: list[dict] = []

    n_phi_saturated = 0
    n_eval_4a = 0
    n_subset_nodes: list[int] = []

    # Track family counts for 4A
    families = ("Leiden", "Louvain", "Map Eq.", "LPA", "Deg-LPA")
    fam_counts_4a = {m: {fam: 0 for fam in families} for m in METRICS_SELECT}
    ks_selected_4a: dict[str, list[int]] = {m: [] for m in METRICS_SELECT}
    ks_selected_4b: dict[str, list[int]] = {m: [] for m in METRICS_SELECT}

    for rep in range(n_reps):
        H, y_true = sample_connected_k_dept_subset(
            G_gcc, dept_nodes, all_depts, labels, k_true, rng
        )
        nodes, indptr, indices, weights, _ = graph_to_csr(H)
        n_subset_nodes.append(len(nodes))

        # --- Sub-experiment 4A: 22 configs across 5 families ---
        cands_4a: list[dict] = []
        for cfg in ALGO_CONFIGS_22:
            algo_seed = int(rng.integers(1, 2**31 - 1))
            pred = _run_config(cfg, indptr, indices, weights, algo_seed)
            ev = _eval_partition(y_true, pred, lg_global)
            n_eval_4a += 1
            if ev["Phi_SMI_2_float64"] >= 1.0 - 1e-15:
                n_phi_saturated += 1
            ev["family"] = cfg["family"]
            ev["config_name"] = cfg["name"]
            cands_4a.append(ev)

        for m in METRICS_SELECT:
            rk = _rank_key(m)
            best = max(cands_4a, key=lambda d: d[rk])
            fam_counts_4a[m][best["family"]] += 1
            ks_selected_4a[m].append(int(best["k"]))
            sel_rows_4a.append(
                {
                    "trial": rep,
                    "N_sub": len(nodes),
                    "k_true": k_true,
                    "metric": m,
                    "selected_family": best["family"],
                    "selected_config": best["config_name"],
                    "k_selected": int(best["k"]),
                    "score_RI": best["RI"],
                    "score_AMI_1": best["AMI_1"],
                    "score_AMI_2": best["AMI_2"],
                    "score_SMI_2": best["SMI_2"],
                }
            )

        # --- Sub-experiment 4B: wide Leiden resolution sweep ---
        cands_4b: list[dict] = []
        for g in SWEEP_GAMMAS:
            algo_seed = int(rng.integers(1, 2**31 - 1))
            pred = leiden_modularity_csr(indptr, indices, weights, g, True, algo_seed)
            ev = _eval_partition(y_true, pred, lg_global)
            ev["gamma"] = g
            cands_4b.append(ev)
            sweep_trial_rows.append(
                {
                    "trial": rep,
                    "N_sub": len(nodes),
                    "gamma": g,
                    "k": int(ev["k"]),
                    "RI": ev["RI"],
                    "AMI_1": ev["AMI_1"],
                    "AMI_2": ev["AMI_2"],
                    "SMI_2": ev["SMI_2"],
                }
            )

        for m in METRICS_SELECT:
            rk = _rank_key(m)
            best = max(cands_4b, key=lambda d: d[rk])
            ks_selected_4b[m].append(int(best["k"]))
            sweep_sel_rows_4b.append(
                {
                    "trial": rep,
                    "metric": m,
                    "selected_gamma": best["gamma"],
                    "k_selected": int(best["k"]),
                }
            )

    # --- Summarize 4A ---
    summary_4a_rows: list[dict] = []
    summary_4a_dict: dict[str, dict] = {}
    for m in METRICS_SELECT:
        ks = np.asarray(ks_selected_4a[m], dtype=np.float64)
        mean_k = float(np.mean(ks))
        std_k = float(np.std(ks, ddof=1))
        mae_k = float(np.mean(np.abs(ks - k_true)))
        fam_rates = {fam: fam_counts_4a[m][fam] / float(n_reps) for fam in families}
        row = {
            "experiment": "4A_22configs",
            "metric": m,
            "E_k_selected": mean_k,
            "std_k_selected": std_k,
            "MAE_k_true": mae_k,
            "frac_over_45": float(np.mean(ks > 45)),
        }
        for fam in families:
            row[f"rate_{fam.replace(' ', '_').replace('.', '').replace('-', '_')}"] = fam_rates[fam]
        summary_4a_rows.append(row)
        summary_4a_dict[m] = {
            "E_k_selected": round(mean_k, 3),
            "std_k_selected": round(std_k, 3),
            "MAE_k_true": round(mae_k, 3),
            "family_rates": {fam: round(v, 3) for fam, v in fam_rates.items()},
        }
        print(
            f"  [4A] {m:5s}: E[k]={mean_k:5.2f} (MAE={mae_k:5.2f}) | "
            + ", ".join(f"{fam}={fam_rates[fam]:.2f}" for fam in families)
        )

    # --- Summarize 4B ---
    summary_4b_dict: dict[str, dict] = {}
    for m in METRICS_SELECT:
        ks = np.asarray(ks_selected_4b[m], dtype=np.float64)
        mean_k = float(np.mean(ks))
        std_k = float(np.std(ks, ddof=1))
        mae_k = float(np.mean(np.abs(ks - k_true)))
        sel_gammas = [r["selected_gamma"] for r in sweep_sel_rows_4b if r["metric"] == m]
        summary_4b_dict[m] = {
            "E_k_selected": round(mean_k, 3),
            "std_k_selected": round(std_k, 3),
            "MAE_k_true": round(mae_k, 3),
            "mean_gamma": round(float(np.mean(sel_gammas)), 3),
        }
        print(
            f"  [4B] {m:5s}: E[k]={mean_k:5.2f} (MAE={mae_k:5.2f}), "
            f"mean_gamma={np.mean(sel_gammas):.2f}"
        )

    # Mean metric profile per gamma (for CSV and panel d)
    sweep_profile_rows: list[dict] = []
    for g in SWEEP_GAMMAS:
        sub = [r for r in sweep_trial_rows if abs(r["gamma"] - g) < 1e-12]
        sweep_profile_rows.append(
            {
                "gamma": g,
                "k_mean": float(np.mean([r["k"] for r in sub])),
                "k_std": float(np.std([r["k"] for r in sub], ddof=1)),
                "RI_mean": float(np.mean([r["RI"] for r in sub])),
                "AMI_1_mean": float(np.mean([r["AMI_1"] for r in sub])),
                "AMI_2_mean": float(np.mean([r["AMI_2"] for r in sub])),
                "SMI_2_mean": float(np.mean([r["SMI_2"] for r in sub])),
                "sel_rate_RI": float(
                    np.mean([r["selected_gamma"] == g for r in sweep_sel_rows_4b if r["metric"] == "RI"])
                ),
                "sel_rate_AMI_1": float(
                    np.mean([r["selected_gamma"] == g for r in sweep_sel_rows_4b if r["metric"] == "AMI_1"])
                ),
                "sel_rate_AMI_2": float(
                    np.mean([r["selected_gamma"] == g for r in sweep_sel_rows_4b if r["metric"] == "AMI_2"])
                ),
                "sel_rate_PMI_2": float(
                    np.mean([r["selected_gamma"] == g for r in sweep_sel_rows_4b if r["metric"] == "PMI_2"])
                ),
            }
        )

    # Write CSVs
    sel_csv = results_dir / "exp4_email_algo_selection.csv"
    with sel_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sel_rows_4a[0].keys()))
        w.writeheader()
        w.writerows(sel_rows_4a)

    sum_csv = results_dir / "exp4_email_algo_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_4a_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_4a_rows)

    sweep_csv = results_dir / "exp4_email_resolution_sweep.csv"
    with sweep_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_profile_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_profile_rows)

    # Check non-trivial differences across metrics
    ri_ami2_diff_4a = sum(
        1 for a, b in zip(ks_selected_4a["RI"], ks_selected_4a["AMI_2"]) if a != b
    )
    ami2_pmi2_diff_4a = sum(
        1 for a, b in zip(ks_selected_4a["AMI_2"], ks_selected_4a["PMI_2"]) if a != b
    )
    ri_pmi2_diff_4b = sum(
        1 for a, b in zip(ks_selected_4b["RI"], ks_selected_4b["PMI_2"]) if a != b
    )
    ami2_pmi2_diff_4b = sum(
        1 for a, b in zip(ks_selected_4b["AMI_2"], ks_selected_4b["PMI_2"]) if a != b
    )

    print(
        f"  Pairwise disagreement (4A / 4B): RI!=AMI_2: {ri_ami2_diff_4a}/100 | "
        f"AMI_2!=PMI_2: {ami2_pmi2_diff_4a}/100 (4A), {ami2_pmi2_diff_4b}/100 (4B) | "
        f"RI!=PMI_2: {ri_pmi2_diff_4b}/100 (4B)"
    )
    print(
        f"  Float64 Phi(SMI_2) saturation == 1.0: {n_phi_saturated}/{n_eval_4a} evaluations "
        "(ranked by strictly monotone SMI_2)"
    )

    fig_path = results_dir / "fig4_real_email_eu_core.png"
    _plot_fig4(
        ks_selected_4a=ks_selected_4a,
        ks_selected_4b=ks_selected_4b,
        summary_4a=summary_4a_dict,
        summary_4b=summary_4b_dict,
        sweep_profile=sweep_profile_rows,
        families=families,
        k_true=k_true,
        out_path=fig_path,
    )

    elapsed = time.perf_counter() - t_start
    print(f"Exp 4 finished in {elapsed:.2f}s -> {fig_path}")
    return {
        "elapsed_sec": elapsed,
        "n_reps": n_reps,
        "k_true": k_true,
        "mean_N_sub": round(float(np.mean(n_subset_nodes)), 2),
        "phi_smi2_float64_saturated": f"{n_phi_saturated}/{n_eval_4a}",
        "exp4a_22configs": summary_4a_dict,
        "exp4b_resolution_sweep": summary_4b_dict,
        "disagreement_counts": {
            "4A_RI_vs_AMI_2": ri_ami2_diff_4a,
            "4A_AMI_2_vs_PMI_2": ami2_pmi2_diff_4a,
            "4B_RI_vs_PMI_2": ri_pmi2_diff_4b,
            "4B_AMI_2_vs_PMI_2": ami2_pmi2_diff_4b,
        },
        "sweep_peak_k_mean": {
            "RI": round(max(sweep_profile_rows, key=lambda r: r["RI_mean"])["k_mean"], 2),
            "AMI_1": round(max(sweep_profile_rows, key=lambda r: r["AMI_1_mean"])["k_mean"], 2),
            "AMI_2": round(max(sweep_profile_rows, key=lambda r: r["AMI_2_mean"])["k_mean"], 2),
            "PMI_2": round(max(sweep_profile_rows, key=lambda r: r["SMI_2_mean"])["k_mean"], 2),
        },
    }


def _plot_fig4(
    ks_selected_4a: dict[str, list[int]],
    ks_selected_4b: dict[str, list[int]],
    summary_4a: dict[str, dict],
    summary_4b: dict[str, dict],
    sweep_profile: list[dict],
    families: tuple[str, ...],
    k_true: int,
    out_path: Path,
) -> None:
    colors = {
        "RI": "#1f77b4",
        "AMI_1": "#9467bd",
        "AMI_2": "#ff7f0e",
        "PMI_2": "#2ca02c",
    }
    labels_tex = {
        "RI": "RI",
        "AMI_1": r"$\mathrm{AMI}_1$ (AMI)",
        "AMI_2": r"$\mathrm{AMI}_2$ (ARI)",
        "PMI_2": r"$\mathrm{PMI}_2 \approx \Phi(\mathrm{SMI}_2)$",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=160)

    # Panel (a): 4A histogram of k_selected
    ax = axes[0, 0]
    all_k_a = np.concatenate([np.asarray(ks_selected_4a[m]) for m in METRICS_SELECT])
    bin_min = max(0, int(all_k_a.min()) - 2)
    bin_max = int(all_k_a.max()) + 4
    bins_a = np.linspace(bin_min, bin_max, 11)
    width_a = (bins_a[1] - bins_a[0]) / (len(METRICS_SELECT) + 0.8)
    centers_a = 0.5 * (bins_a[:-1] + bins_a[1:])
    for i, m in enumerate(METRICS_SELECT):
        cnt, _ = np.histogram(ks_selected_4a[m], bins=bins_a)
        probs = cnt / float(len(ks_selected_4a[m]))
        offset = (i - 1.5) * width_a
        ax.bar(
            centers_a + offset,
            probs,
            width=width_a * 0.92,
            color=colors[m],
            alpha=0.88,
            label=labels_tex[m],
        )
        ax.axvline(summary_4a[m]["E_k_selected"], color=colors[m], linestyle=":", linewidth=1.6)
    ax.axvline(k_true, color="#111111", linestyle="--", linewidth=1.4, label=f"$k_{{true}}={k_true}$")
    ax.set_title("(a) 22-Config Selection: $P(k_{selected})$ (Sec. 6.2)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Selected cluster count $k_{selected}$", fontsize=9.5)
    ax.set_ylabel("Selection probability", fontsize=9.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    mean_txt_a = "\n".join(
        f"{m}: $\\mathbb{{E}}[k]={summary_4a[m]['E_k_selected']:.1f}$ (MAE={summary_4a[m]['MAE_k_true']:.1f})"
        for m in METRICS_SELECT
    )
    ax.text(
        0.97,
        0.96,
        mean_txt_a,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.92},
    )

    # Panel (b): Algorithm family selection rates (4A)
    ax = axes[0, 1]
    x_fam = np.arange(len(families))
    w_fam = 0.19
    for i, m in enumerate(METRICS_SELECT):
        rates = [summary_4a[m]["family_rates"][fam] for fam in families]
        ax.bar(
            x_fam + (i - 1.5) * w_fam,
            rates,
            width=w_fam * 0.92,
            color=colors[m],
            alpha=0.9,
            label=labels_tex[m],
        )
    ax.set_title("(b) Algorithm Family Selection Rates (22 Configs)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Community detection algorithm family", fontsize=9.5)
    ax.set_ylabel("Selection probability", fontsize=9.5)
    ax.set_xticks(x_fam)
    ax.set_xticklabels(families, fontsize=9.2)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Panel (c): 4B wide Leiden resolution sweep P(k_selected)
    ax = axes[1, 0]
    all_k_b = np.concatenate([np.asarray(ks_selected_4b[m]) for m in METRICS_SELECT])
    bins_b = np.linspace(max(0, int(all_k_b.min()) - 2), int(all_k_b.max()) + 4, 12)
    width_b = (bins_b[1] - bins_b[0]) / (len(METRICS_SELECT) + 0.8)
    centers_b = 0.5 * (bins_b[:-1] + bins_b[1:])
    for i, m in enumerate(METRICS_SELECT):
        cnt, _ = np.histogram(ks_selected_4b[m], bins=bins_b)
        probs = cnt / float(len(ks_selected_4b[m]))
        ax.bar(
            centers_b + (i - 1.5) * width_b,
            probs,
            width=width_b * 0.92,
            color=colors[m],
            alpha=0.88,
            label=labels_tex[m],
        )
        ax.axvline(summary_4b[m]["E_k_selected"], color=colors[m], linestyle=":", linewidth=1.6)
    ax.axvline(k_true, color="#111111", linestyle="--", linewidth=1.4, label=f"$k_{{true}}={k_true}$")
    ax.set_title(r"(c) Wide Leiden Sweep ($\gamma \in [0.5, 15]$): $P(k_{selected})$", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Selected cluster count $k_{selected}$", fontsize=9.5)
    ax.set_ylabel("Selection probability", fontsize=9.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    mean_txt_b = "\n".join(
        f"{m}: $\\mathbb{{E}}[k]={summary_4b[m]['E_k_selected']:.1f}$ (MAE={summary_4b[m]['MAE_k_true']:.1f})"
        for m in METRICS_SELECT
    )
    ax.text(
        0.97,
        0.96,
        mean_txt_b,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.92},
    )

    # Panel (d): Mean metric curves vs mean detected k across gamma
    ax = axes[1, 1]
    ks_prof = np.array([r["k_mean"] for r in sweep_profile])
    ax.plot(ks_prof, [r["RI_mean"] for r in sweep_profile], marker="<", color=colors["RI"], lw=1.8, label="RI")
    ax.plot(ks_prof, [r["AMI_1_mean"] for r in sweep_profile], marker="o", color=colors["AMI_1"], lw=1.8, label=r"$\mathrm{AMI}_1$")
    ax.plot(ks_prof, [r["AMI_2_mean"] for r in sweep_profile], marker="v", color=colors["AMI_2"], lw=1.8, label=r"$\mathrm{AMI}_2$ (ARI)")
    ax.axvline(k_true, color="#111111", linestyle="--", linewidth=1.3)
    ax.set_xlabel("Mean detected communities $\\bar{k}(\\gamma)$", fontsize=9.5)
    ax.set_ylabel("Mean score (RI, AMI$_1$, AMI$_2$)", fontsize=9.5)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.45)

    ax2 = ax.twinx()
    smi_vals = np.array([r["SMI_2_mean"] for r in sweep_profile])
    ax2.plot(
        ks_prof,
        smi_vals,
        marker="s",
        linestyle="-",
        color=colors["PMI_2"],
        lw=2.0,
        label=r"$\mathrm{SMI}_2$ (ranks $\mathrm{PMI}_2$)",
    )
    ax2.set_ylabel(r"Mean $\mathrm{SMI}_2$ ($z$-score)", fontsize=9.5, color=colors["PMI_2"])
    ax2.tick_params(axis="y", labelcolor=colors["PMI_2"])
    ax2.set_ylim(0.0, max(smi_vals) * 1.15)

    ax.set_title("(d) Mean Metric Profiles vs. Community Count $\\bar{k}$", fontsize=10.5, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.0, framealpha=0.92)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=True,
        fontsize=9.4,
        bbox_to_anchor=(0.5, 0.955),
    )
    fig.suptitle(
        "Klede et al. (2023) Real Social Network: email-Eu-core Community Detection Selection (100 Connected 30-Dept Subsets)",
        fontsize=12.2,
        fontweight="bold",
        y=0.988,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.915])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp4()
