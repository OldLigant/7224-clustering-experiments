"""Master runner to reproduce all synthetic experiments of Klede et al. (2023)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from metrics import verify_metrics
from community_algos import verify_algos
from exp1_type2_selection_bias import run_exp1
from exp2_approx_and_monotonicity import run_exp2
from exp3_runtime_scaling import run_exp3
from exp4_real_email_eu_core import run_exp4


def _build_exp4_summary(res4: dict) -> dict:
    return {
        "elapsed_sec": round(res4["elapsed_sec"], 2),
        "n_reps": res4["n_reps"],
        "k_true": res4["k_true"],
        "mean_N_sub": res4["mean_N_sub"],
        "phi_smi2_float64_saturated": res4["phi_smi2_float64_saturated"],
        "exp4a_22configs": res4["exp4a_22configs"],
        "exp4b_resolution_sweep": res4["exp4b_resolution_sweep"],
        "disagreement_counts": res4["disagreement_counts"],
        "sweep_peak_k_mean": res4["sweep_peak_k_mean"],
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "summary.json"
    only_exp4 = "--only-exp4" in sys.argv[1:]

    if only_exp4:
        print("=== [Exp 4 only] Verifying community algos & running email-Eu-core ===")
        verify_algos(data_dir=base_dir)
        res4 = run_exp4(output_dir=results_dir, data_dir=base_dir)
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        summary["exp4_real_email_eu_core"] = _build_exp4_summary(res4)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Updated {summary_path} with exp4_real_email_eu_core.")
        return

    t0 = time.perf_counter()
    print("=== [0/4] Verifying metrics, Eq. (20), Appendix A Table 3, and community algos ===")
    verify_metrics()
    verify_algos(data_dir=base_dir)

    print("\n=== [1/4] Running Experiment 1: Type II Selection Bias (Fig. 1a-f) ===")
    res1 = run_exp1(output_dir=results_dir)

    print("\n=== [2/4] Running Experiment 2: Normal Approx & Monotonicity (Fig. 2 & Thm. 4.3) ===")
    res2 = run_exp2(output_dir=results_dir)

    print("\n=== [3/4] Running Experiment 3: Runtime Scaling (Fig. 3a-b) ===")
    res3 = run_exp3(output_dir=results_dir)

    print("\n=== [4/4] Running Experiment 4: Real email-Eu-core Community Selection (Fig. 4c) ===")
    res4 = run_exp4(output_dir=results_dir, data_dir=base_dir)

    total_time = time.perf_counter() - t0
    summary = {
        "total_elapsed_sec": round(total_time, 2),
        "appendix_a_table3_verified": {
            "NMI": "1/7",
            "RI": "1/3",
            "AMI_1": "11/21",
            "AMI_2": "11/21",
            "SMI_1": "25/42",
            "SMI_2": "25/42",
            "PMI_1_and_PMI_2_type1_mean": "1/2",
            "PMI_1_and_PMI_2_N4_discrete_type2": "25/42 (skewed discrete atoms at N=4 break Eq. 16)",
        },
        "exp1_type2_selection_bias": {
            "elapsed_sec": round(res1["elapsed_sec"], 2),
            "stats": res1["stats"],
        },
        "exp2_approx_and_monotonicity": {
            "elapsed_sec": round(res2["elapsed_sec"], 2),
            "panel_ab": res2["panel_ab"],
            "approx_quality": [
                {
                    "N": r["N"],
                    "pearson_r": round(r["pearson_r"], 5),
                    "mae": round(r["mae"], 5),
                    "max_abs_diff": round(r["max_abs_diff"], 5),
                }
                for r in res2["approx_quality"]
            ],
            "monotonicity_counts": res2["monotonicity"]["counts"],
            "monotonicity_counterexamples_found": {
                k: (v is not None) for k, v in res2["monotonicity"]["counterexamples"].items()
            },
            "superadditivity_gq_check": res2["monotonicity"]["superadditivity_gq_check"],
        },
        "exp3_runtime_scaling": {
            "elapsed_sec": round(res3["elapsed_sec"], 2),
            "vs_N": [
                {
                    "method": r["method"],
                    "N": r["N"],
                    "runtime_ms": round(r["runtime_mean_sec"] * 1000.0, 4),
                }
                for r in res3["vs_N"]
            ],
            "vs_error": [
                {
                    "method": r["method"],
                    "error_mean": round(r["error_mean"], 5),
                    "runtime_ms": round(r["runtime_mean_sec"] * 1000.0, 4),
                }
                for r in res3["vs_error"]
            ],
        },
        "exp4_real_email_eu_core": _build_exp4_summary(res4),
    }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Klede-2023 ALL DONE in {total_time:.2f}s -> {summary_path} ===")


if __name__ == "__main__":
    main()
