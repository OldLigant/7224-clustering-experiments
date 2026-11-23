"""Master runner to reproduce all synthetic experiments of Vinh et al. (2010) Section 4."""

from __future__ import annotations

import os

# Avoid sklearn KMeans MKL thread warning & overhead on Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from pathlib import Path
import time

from metrics import verify_metrics
from exp1_random_baselines import run_exp1
from exp2_theorem7_bounds import run_exp2
from exp3_synthetic_microarray import run_exp3


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("=== [0/3] Verifying metrics & Section 4.2 exact arithmetic ===")
    verify_metrics()

    print("\n=== [1/3] Running Experiment 1: Random Baselines (Figs. 1 & 2) ===")
    res1 = run_exp1(output_dir=results_dir)

    print("\n=== [2/3] Running Experiment 2: Theorem 7 Upper Bounds (Section 4.2) ===")
    res2 = run_exp2(output_dir=results_dir)

    print("\n=== [3/3] Running Experiment 3: Synthetic Microarray CI (Fig. 3a-d) ===")
    res3 = run_exp3(output_dir=results_dir)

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
    }

    for p_key in ("a", "c"):
        last_row = res1["panels"][p_key][-1]
        summary["exp1_random_baselines"]["key_points"][f"panel_{p_key}_N100_K20"] = {
            m: round(last_row[f"{m}_mean"], 4)
            for m in ("MI", "NMI_max", "AMI_max", "VI", "RI", "ARI")
        }

    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== ALL DONE in {total_time:.2f}s ===")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
