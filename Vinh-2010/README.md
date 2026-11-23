# Reproduction of Vinh, Epps & Bailey (2010) — Synthetic Experiments (Section 4)

This directory reproduces the synthetic-data and random-baseline experiments from Section 4 of:

> **Vinh, N. X., Epps, J., & Bailey, J. (2010).** *Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance.* Journal of Machine Learning Research (JMLR), 11(95), 2837–2854.

## Directory Structure

```text
Vinh-2010/
├── metrics.py                    # Contingency-table metrics (MI, NMI_max, AMI_max, VI=d_joint, NID=d_max, RI, ARI),
│                                 # exact memoized EMICache (Eq. 2), Theorem 7 bounds (Eq. 4), and sklearn self-test
├── synthetic_data.py             # Random exact-K clustering sampler & Monti et al. (2003) synthetic datasets
├── exp1_random_baselines.py      # Reproduces Section 4 / 4.1 (Examples 1 & 2; Figs. 1 & 2)
├── exp2_theorem7_bounds.py       # Reproduces Section 4.2 numerical example & N/K scaling sweep (Theorem 7)
├── exp3_synthetic_microarray.py  # Reproduces Section 4.3 Consensus Index on synthetic benchmarks (Fig. 3a–d)
├── run_all.py                    # End-to-end verification & runner producing results/summary.json
├── README.md
└── results/
    ├── exp1_random_baselines.csv
    ├── exp2_theorem7_bounds.csv
    ├── exp3_synthetic_microarray_ci.csv
    ├── fig1_unadjusted_baselines.png
    ├── fig2_adjusted_baselines.png
    ├── fig_theorem7_bounds.png
    ├── fig3_synthetic_microarray_ci.png
    └── summary.json
```

## How to Run

Run the full suite (verification + all 3 experiments, ~3.5 minutes total):

```bash
python run_all.py
```

Or run individual modules:

```bash
python metrics.py                      # Exact verification against scikit-learn (atol=1e-12) & Section 4.2
python exp1_random_baselines.py        # Figs. 1 & 2
python exp2_theorem7_bounds.py         # Theorem 7 bounds & N/K scaling
python exp3_synthetic_microarray.py    # Fig. 3(a-d) synthetic microarray CI
```

## Implementation Notes & Alignment with Paper

- **Logarithm base**: Natural logarithms (`nats`) are used throughout, matching Section 4.2 ($\ln 10 \approx 2.3$) and Figs. 1–3.
- **Normalized `VI` in plots**: Following Figs. 1 and 3 of the paper, the plotted `VI` curve is the normalized variation of information $d_{\text{joint}} = 1 - I(\mathbf{U},\mathbf{V})/H(\mathbf{U},\mathbf{V}) = \text{VI}(\mathbf{U},\mathbf{V})/H(\mathbf{U},\mathbf{V}) \in [0, 1]$ (lower means more similar).
- **Exact `EMI`**: `EMICache` computes Eq. (2) in log-space using `scipy.special.gammaln` (preventing integer/factorial overflow at $N=1000$) and memoizes symmetric marginal pairs $(a_i, b_j)$. Verified to match `sklearn.metrics.cluster.adjusted_mutual_info_score(..., average_method="max")` within `1e-12`.
- **Synthetic microarray benchmarks (`exp3`)**:
  - `Gaussian3` ($N=60, P=600, K_{\text{true}}=3$), `Gaussian5` ($N=500, P=2, K_{\text{true}}=5$), `Simulated4` ($N=40, P=600, K_{\text{true}}=4$), and `Simulated6` ($N=60, P=600, K_{\text{true}}=6$ with Monti's exact cluster sizes `[8, 12, 10, 15, 5, 10]`, 50 marker genes per class, and 300 noise genes, gene-wise z-score standardized).
  - For each $K \in [2, 20]$, 100 perturbations project onto 80% of features (`max(1, round(0.8 * P))`) and run random-initialization K-means (`init="random", n_init=5`, avoiding single-seed empty/local-minimum traps in 6-cluster high-dimensional data). Consensus Index (CI) is averaged over all $\binom{100}{2} = 4,950$ pairs.

## Reproduced Results Summary

### 1. Random Baselines (Section 4 & 4.1, Figs. 1 & 2)

| Panel / Setting | Key Measurement | `MI` | `NMI_max` | `VI` ($d_{\text{joint}}$) | `RI` | `AMI_max` | `ARI` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **(a)** $N=100$, vs. fixed $K_{\text{true}}=10$ ($10^4$ trials) | Mean at $K=20$ | `0.8618` | `0.2970` | `0.7992` | `0.8599` | `-0.0003` | `-0.0002` |
| **(c)** $N=100$, pairwise ($200$ clusterings, $19{,}900$ pairs) | Mean at $K=20$ | `1.3603` | `0.4662` | `0.6938` | `0.9057` | `-0.0001` | `-0.0001` |
| **Max $\|\text{mean}\|$ across all $K$** | Panels (a)/(b)/(c)/(d) | — | — | — | — | $\le 0.00050$ | $\le 0.00029$ |

Unadjusted measures exhibit strong monotonic bias with increasing $K$ (especially when $N/K$ is small), whereas $\mathrm{AMI}_{\max}$ and $\mathrm{ARI}$ stay centered at zero even though random partitions do not fix marginal counts.

### 2. Theorem 7 Upper Bounds (Section 4.2, Eq. 4)

Skewed configuration ($R=C=10$, $a=[N/10]\times 10$, $b=\frac{N}{100}[2,4,6,8,10,10,12,14,16,18]$):

| $N$ | $N/K$ | Exact $\mathbf{E}\{I\}$ | Theorem 7 Tight Bound | Theorem 7 Simple Bound | Monte Carlo MI (2,000 runs) | Monte Carlo $\mathrm{NMI}_{\max}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `100` | `10` | `0.4618` | `0.5584` | `0.5978` | `0.4610` | `0.2002` |
| `1000` | `100` | `0.0422` | `0.0764` | `0.0780` | `0.0422` | `0.0183` |

Matches all five numerical values reported in Section 4.2 (`0.4618`, `0.5584`, `0.5978`, `0.0764`, `0.0780`) to 4 decimal places.

### 3. Consensus Index on Synthetic Datasets (Section 4.3, Fig. 3a–d)

| Dataset | $(N, P)$ | $K_{\text{true}}$ | $K^*_{\mathrm{AMI}_{\max}}$ (Peak CI) | $K^*_{\mathrm{ARI}}$ (Peak CI) | $K^*_{\mathrm{NMI}_{\max}}$ (Peak CI) | $K^*_{\mathrm{VI}}$ (Min VI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Gaussian3` | $(60, 600)$ | `3` | **`3`** (`1.0000`) | **`3`** (`1.0000`) | `3` (`1.0000`) | `3` (`0.0000`) |
| `Gaussian5` | $(500, 2)$ | `5` | **`5`** (`1.0000`) | **`5`** (`1.0000`) | `5` (`1.0000`) | `5` (`0.0000`) |
| `Simulated4` | $(40, 600)$ | `4` | **`4`** (`0.9335`) | **`4`** (`0.9236`) | `4` (`0.9402`) | `4` (`0.0862`) |
| `Simulated6` | $(60, 600)$ | `6` | **`6`** (`0.9084`) | **`6`** (`0.8736`) | `6` (`0.9213`) | `6` (`0.1177`) |

In low-$N/K$ datasets (`Simulated4`, `Simulated6`), unadjusted $\mathrm{NMI}_{\max}$ remains substantially inflated at large $K$ (e.g., `0.798` vs. `0.302` for $\mathrm{AMI}_{\max}$ at $K=20$ on `Simulated4`), whereas in large-$N/K$ `Gaussian5` ($N=500$), $\mathrm{NMI}_{\max}$ and $\mathrm{AMI}_{\max}$ closely overlap.
