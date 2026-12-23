"""Master runner to reproduce all experiments of Newman, Cantwell & Young (2020)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from pathlib import Path
import time

from metrics import verify_metrics
from exp1_zachary_karate import run_exp1
from exp2_wine_clustering import run_exp2
from exp3_rmi_vs_ami_theory import run_exp3


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("=== [0/3] Verifying metrics, Eq. (23)/(29)/(34-36), Fig. 2 & sklearn ===")
    verify_metrics()

    print("\n=== [1/3] Running Experiment 1: Zachary Karate Club (Fig. 2) ===")
    res1 = run_exp1(output_dir=results_dir, data_dir=base_dir)

    print("\n=== [2/3] Running Experiment 2: UCI Wine (Fig. 3) & Local wine-quality/ ===")
    res2 = run_exp2(output_dir=results_dir, data_dir=base_dir)

    print("\n=== [3/3] Running Experiment 3: RMI vs. AMI/ARI Theory (Sec. III.E & V) ===")
    res3 = run_exp3(output_dir=results_dir)

    total_time = time.perf_counter() - t0
    summary = {
        "total_elapsed_sec": round(total_time, 2),
        "exp1_zachary_karate": res1,
        "exp2_wine_clustering": {
            "elapsed_sec": round(res2["elapsed_sec"], 2),
            "uci_wine_dropped_features": res2["uci_wine"]["dropped_features"],
            "uci_wine_K3_errors": res2["uci_wine"]["K3_errors"],
            "uci_wine_peaks": res2["uci_wine"]["peaks"],
            "wine_quality_peaks": res2["wine_quality_peaks"],
        },
        "exp3_rmi_vs_ami_theory": res3,
    }
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Newman-2020 ALL DONE in {total_time:.2f}s -> {summary_path} ===")


if __name__ == "__main__":
    main()
