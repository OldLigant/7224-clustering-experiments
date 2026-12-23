"""Master runner to reproduce all synthetic experiments of Vinh et al. (2010) Section 4."""

from __future__ import annotations

import os

# Avoid sklearn KMeans MKL thread warning & overhead on Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from pathlib import Path
import sys
import time

from metrics import verify_metrics
from exp1_random_baselines import run_exp1
from exp2_theorem7_bounds import run_exp2
from exp3_synthetic_microarray import run_exp3
from exp4_real_microarray import run_exp4


def _build_exp4_summary(res4: dict) -> dict:
    return {
        "elapsed_sec": round(res4["elapsed_sec"], 2),
        "filter_counts_to_999": res4["filter_counts"],
        "theorem7_bounds_N38": [
            {
                "K": r["K"],
                "exact_EMI": round(r["exact_EMI"], 4),
                "tight_bound": round(r["tight_bound"], 4),
                "simple_bound": round(r["simple_bound"], 4),
                "max_MI_lnK": round(r["max_MI_lnK"], 4),
            }
            for r in res4["bounds"]
            if r["K"] in (2, 3, 5, 10)
        ],
        "ci_peaks": {
            name: {
                "N": d["N"],
                "P": d["P"],
                "peaks": {
                    m: {"K_star": pk["K_star"], "CI": round(pk["score"], 4)}
                    for m, pk in d["peaks"].items()
                },
            }
            for name, d in res4["ci_summaries"].items()
        },
        "external_vs_actual_csv_peaks": {
            name: {
                m: {"K_star": pk["K_star"], "score": round(pk["score"], 4)}
                for m, pk in d["peaks"].items()
            }
            for name, d in res4["ext_summaries"].items()
        },
        "sensitivity_Leukemia_38_raw_no_z": {
            m: {"K_star": pk["K_star"], "CI": round(pk["score"], 4)}
            for m, pk in res4["sensitivity_raw_no_z"]["peaks"].items()
        },
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "summary.json"
    only_exp4 = "--only-exp4" in sys.argv[1:]

    if only_exp4:
        print("=== [Exp 4 only] Running Real Microarray Leukemia Experiment ===")
        res4 = run_exp4(output_dir=results_dir)
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        summary["exp4_real_microarray"] = _build_exp4_summary(res4)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Updated {summary_path} with exp4_real_microarray.")
        return

    t0 = time.perf_counter()
    print("=== [0/4] Verifying metrics & Section 4.2 exact arithmetic ===")
    verify_metrics()

    print("\n=== [1/4] Running Experiment 1: Random Baselines (Figs. 1 & 2) ===")
    res1 = run_exp1(output_dir=results_dir)

    print("\n=== [2/4] Running Experiment 2: Theorem 7 Upper Bounds (Section 4.2) ===")
    res2 = run_exp2(output_dir=results_dir)

    print("\n=== [3/4] Running Experiment 3: Synthetic Microarray CI (Fig. 3a-d) ===")
    res3 = run_exp3(output_dir=results_dir)

    print("\n=== [4/4] Running Experiment 4: Real Microarray Leukemia (Fig. 3e & N=72) ===")
    res4 = run_exp4(output_dir=results_dir)

    total_time = time.perf_counter() - t0

    # Assemble structured summary
    summary = {
        "total_elapsed_sec": round(total_time, 2),
        "exp1_random_baselines": {
            "elapsed_sec": round(res1["elapsed_sec"], 2),
            "key_points": {},
            "max_abs_adjusted_mean": {
                panel: {
                    "AMI_max": round(
                        max(abs(r["AMI_max_mean"]) for r in rows), 5
                    ),
                    "ARI": round(max(abs(r["ARI_mean"]) for r in rows), 5),
                }
                for panel, rows in res1["panels"].items()
            },
        },
        "exp2_theorem7_bounds": {
            "elapsed_sec": round(res2["elapsed_sec"], 2),
            "section_4_2_skewed": [
                {
                    "N": r["N"],
                    "N_over_K": r["N_over_K"],
                    "exact_EMI": round(r["exact_EMI"], 4),
                    "tight_bound": round(r["tight_bound"], 4),
                    "simple_bound": round(r["simple_bound"], 4),
                    "mc_MI_mean": round(r["mc_MI_mean"], 4),
                    "mc_NMI_max_mean": round(r["mc_NMI_max_mean"], 4),
                }
                for r in res2["rows"]
                if r["regime"] == "skewed" and r["N"] in (100, 1000)
            ],
        },
        "exp3_synthetic_microarray": {
            "elapsed_sec": round(res3["elapsed_sec"], 2),
            "datasets": {
                name: {
                    "N": d["meta"]["N"],
                    "P": d["meta"]["P"],
                    "K_true": d["meta"]["K_true"],
                    "peaks": {
                        m: {"K_star": pk["K_star"], "CI": round(pk["CI"], 4)}
                        for m, pk in d["peaks"].items()
                    },
                }
                for name, d in res3["datasets"].items()
            },
        },
        "exp4_real_microarray": _build_exp4_summary(res4),
    }

    for p_key in ("a", "c"):
        last_row = res1["panels"][p_key][-1]
        summary["exp1_random_baselines"]["key_points"][f"panel_{p_key}_N100_K20"] = {
            m: round(last_row[f"{m}_mean"], 4)
            for m in ("MI", "NMI_max", "AMI_max", "VI", "RI", "ARI")
        }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== ALL DONE in {total_time:.2f}s ===")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
