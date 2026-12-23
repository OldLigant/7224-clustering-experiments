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
├── exp4_real_microarray.py       # Reproduces Section 4.3 real Golub ALL/AML Leukemia (Fig. 3e, N=72, external validation)
├── run_all.py                    # End-to-end verification & runner producing results/summary.json (`--only-exp4` supported)
├── gene-expression/              # Pre-existing Golub ALL/AML dataset (preserved untouched)
├── README.md
└── results/
    ├── exp1_random_baselines.csv
    ├── exp2_theorem7_bounds.csv
    ├── exp3_synthetic_microarray_ci.csv
    ├── exp4_real_microarray_bounds.csv
    ├── exp4_real_microarray_ci.csv
    ├── exp4_real_microarray_external.csv
    ├── fig1_unadjusted_baselines.png
    ├── fig2_adjusted_baselines.png
    ├── fig_theorem7_bounds.png
    ├── fig3_synthetic_microarray_ci.png
    ├── fig4_real_microarray_leukemia.png
    └── summary.json
```

## How to Run

Run the full suite (verification + all 4 experiments):

```bash
python run_all.py
```

Or run only the real microarray experiment and update `results/summary.json`:

```bash
python run_all.py --only-exp4
```

Or run individual modules:

```bash
python metrics.py                      # Exact verification against scikit-learn (atol=1e-12) & Section 4.2
python exp1_random_baselines.py        # Figs. 1 & 2
python exp2_theorem7_bounds.py         # Theorem 7 bounds & N/K scaling
python exp3_synthetic_microarray.py    # Fig. 3(a-d) synthetic microarray CI
python exp4_real_microarray.py         # Fig. 3(e) real Leukemia ALL/AML CI & external validation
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


### 4. Real Microarray Experiment: Golub ALL/AML Leukemia (`exp4`, Section 4.3 & Fig. 3e)

Using `gene-expression/` (`data_set_ALL_AML_train.csv`, `data_set_ALL_AML_independent.csv`, and `actual.csv`), applying Monti et al. (2003) / Golub et al. (1999) filtering (`clip [100, 16000]`, `max/min > 5`, `max - min > 500`, top 999 genes by std, `log2` + gene-wise z-score):
- `Leukemia_38`: `7,129 -> 3,051 -> 999` genes (`27 ALL / 11 AML`).
- `Leukemia_72`: `7,129 -> 3,571 -> 999` genes (`47 ALL / 25 AML`).

#### Theorem 7 Upper Bounds on Leukemia ($N=38$, balanced $R=C=K$)

| $K$ | Exact $\mathbf{E}\{I\}$ | Tight Bound | Simple Bound | $\ln K$ (Max MI) |
| :---: | :---: | :---: | :---: | :---: |
| `2` | `0.0137` | `0.0267` | **`0.0267`** (paper `~0.03`) | `0.6931` |
| `3` | `0.0571` | `0.1026` | `0.1027` | `1.0986` |
| `5` | `0.2662` | `0.3588` | `0.3594` | `1.6094` |
| `10` | `1.1041` | `1.1528` | **`1.1598`** (paper `~1.16`) | `2.3026` |

#### Consensus Index & External Validation (`B=100`, 80% random genes, K-means `init='random', n_init=5`, $K=2..20$)

| Task / Dataset | $K^*_{\mathrm{AMI}_{\max}}$ (Peak) | $K^*_{\mathrm{ARI}}$ (Peak) | $K^*_{\mathrm{NMI}_{\max}}$ (Peak) | $K^*_{\mathrm{RI}}$ (Peak) | $K^*_{\mathrm{VI}}$ (Min) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CI: `Leukemia_38`** (Fig. 3e, $K_{\text{true}}=3$) | **`3`** (`0.6159`) | **`3`** (`0.5771`) | `20` (`0.8418`) | `20` (`0.9502`) | `20` (`0.2639`) |
| **CI: `Leukemia_72`** (Train + Indep.) | **`3`** (`0.7958`) | **`3`** (`0.8066`) | `3` (`0.8014`) | `20` (`0.9196`) | `3` (`0.3041`) |
| **CI Sensitivity: `Leukemia_38`** (`raw_top999_no_z`, $B=50, K=2..10$) | **`3`** (`0.5929`) | **`3`** (`0.5994`) | `10` (`0.6539`) | `10` (`0.8405`) | `10` (`0.4927`) |
| **External vs. `actual.csv`: `Leukemia_38`** ($K_{\text{bin}}=2$) | **`2`** (`0.5033`) | **`2`** (`0.5262`) | `2` (`0.5138`) | `2` (`0.7639`) | `2` (`0.5958`) |
| **External vs. `actual.csv`: `Leukemia_72`** ($K_{\text{bin}}=2$) | `3` (`0.3885`) | `3` (`0.4073`) | `3` (`0.3968`) | `3` (`0.6965`) | `3` (`0.6703`) |

On the low-$N/K$ `Leukemia_38` cohort (matching Vinh Fig. 3e), chance inflation drives unadjusted `MI`, `NMI_max`, `RI`, and `VI` all the way to $K^* = 20$, while adjusted `AMI_max` and `ARI` cleanly recover the 3 biological subtypes (`ALL-B`, `ALL-T`, `AML`) — and this $K^*=3$ peak persists without log2/z-score scaling.
