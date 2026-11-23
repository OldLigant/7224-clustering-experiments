"""Master runner to reproduce all synthetic experiments of Romano et al. (2016)."""

from __future__ import annotations

import json
from pathlib import Path
import time

from metrics import verify_metrics
from exp1_baselines_and_asymptotics import run_exp1
from exp2_cluster_shape_preferences import run_exp2
from exp3_selection_bias import run_exp3


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("=== [0/3] Verifying Tsallis q-entropy, Lemma 3 variance, and sklearn parity ===")
    verify_metrics()

    print("\n=== [1/3] Running Experiment 1: Baselines & Asymptotics (Figs. 2-5) ===")
    res1 = run_exp1(output_dir=results_dir)

    print("\n=== [2/3] Running Experiment 2: Cluster Shape Preferences (Figs. 6-9) ===")
    res2 = run_exp2(output_dir=results_dir)

    print("\n=== [3/3] Running Experiment 3: Selection Bias (Fig. 10) ===")
    res3 = run_exp3(output_dir=results_dir)

    total_time = time.perf_counter() - t0
    summary = {
        "total_elapsed_sec": round(total_time, 2),
        "exp1_baselines": {
            "elapsed_sec": round(res1["elapsed_sec"], 2),
            "max_abs_AMIq_vs_r": {
                k: round(max(abs(row[f"{k}_mean"]) for row in res1["baselines_r"]), 5)
                for k in ("AMI_0.9", "AMI_1.2", "AMI_2.0", "AMI")
            },
            "max_abs_AMIq_vs_imbalance": {
                k: round(max(abs(row[f"{k}_mean"]) for row in res1["baselines_imbalance"]), 5)
                for k in ("AMI_0.9", "AMI_1.2", "AMI_2.0", "AMI")
            },
            "asymptotics_max_abs_diff_N50": round(
                max(r["abs_diff"] for r in res1["asymptotics"] if r["N"] == 50), 4
            ),
            "asymptotics_max_abs_diff_N1000": round(
                max(r["abs_diff"] for r in res1["asymptotics"] if r["N"] == 1000), 4
            ),
        },
        "exp2_preferences": {
            "elapsed_sec": round(res2["elapsed_sec"], 2),
            "scenarios": res2["scenarios"],
        },
        "exp3_selection_bias": {
            "elapsed_sec": round(res3["elapsed_sec"], 2),
            "stats": res3["stats"],
        },
    }

    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Romano-2016 ALL DONE in {total_time:.2f}s -> {summary_path} ===")


if __name__ == "__main__":
    main()
