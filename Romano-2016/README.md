# Reproduction of Romano, Vinh, Bailey & Verspoor (2016) — Synthetic Experiments

This directory reproduces the synthetic-data, baseline, cluster-shape preference, and selection-bias experiments from:

> **Romano, S., Vinh, N. X., Bailey, J., & Verspoor, K. (2016).** *Adjusting for Chance Clustering Comparison Measures.* Journal of Machine Learning Research (JMLR), 17(134), 1–32.

## Directory Structure

```text
Romano-2016/
├── metrics.py                         # Tsallis q-entropy H_q, NMI_q (Eq. 8), AMI_q (Eq. 12),
│                                      # Numba-accelerated exact Lemma 3 variance SMI_q (Eq. 13-15),
│                                      # closed-form O(k_A + k_B) q=2 variance, Theorem 3 limits
├── exp1_baselines_and_asymptotics.py  # Reproduces Sections 2.2, 3.2, 3.3 (Figs. 2, 3, 4, 5)
├── exp2_cluster_shape_preferences.py  # Reproduces Section 4 (Figs. 6, 7, 8, 9)
├── exp3_selection_bias.py             # Reproduces Section 5.2 selection bias (Fig. 10)
├── run_all.py                         # End-to-end verification & runner producing results/summary.json
├── README.md
└── results/
    ├── exp1_baselines_r.csv
    ├── exp1_baselines_imbalance.csv
    ├── exp1_asymptotics.csv
    ├── exp2_preferences.csv
    ├── exp3_selection_bias.csv
    ├── fig2_3_baselines_vs_r.png
    ├── fig4_baselines_vs_imbalance.png
    ├── fig5_asymptotic_hq.png
    ├── fig6_9_cluster_preferences.png
    ├── fig10_selection_bias.png
    └── summary.json
```

## How to Run

Run the full verification and experiment suite (~28s):

```bash
python run_all.py
```

Or run individual modules:

```bash
python metrics.py                         # Exact verification vs sklearn & Monte Carlo
python exp1_baselines_and_asymptotics.py  # Figs. 2-5
python exp2_cluster_shape_preferences.py  # Figs. 6-9
python exp3_selection_bias.py             # Fig. 10
```

## Implementation Notes

- **Catastrophic cancellation avoidance near $q = 1$**: Uses $\phi_q(n) = n \cdot \mathrm{expm1}((q-1)\ln n)/(q-1)$ for $q \ne 1$ and $n\ln n$ for $q=1$ in `metrics.py`, preserving full float64 precision in $\mathrm{Var}(\sum_{ij} n_{ij}^q)$ at $q = 1.001$ (identical to Eq. 12 and Eq. 15).
- **Exact Lemma 3 variance acceleration**: `mean_var_sum_phi_numba` and `mean_var_two_phis_numba` precompute $\sum_{i' \ne i} \mathbb{E}[\phi(n_{i'j'})]$ inside the outer loop and cache by sorted marginal sizes, reducing runtime for 45,000 exact $q \in \{1.001, 3\}$ evaluations in Fig. 10 to ~16.6s. For $q=2$, `mean_var_comb2_fast` uses the $O(k_A + k_B)$ closed-form variance.

## Reproduced Results Summary

### 1. Constant Baseline & Asymptotics (`exp1`, Figs. 2–5)

- **Varying $r \in \{2, 4, 6, 8, 10\}$ ($N=100, c=6$, 1,000 sims each)**: Unadjusted $\mathrm{NMI}_q$ depends strongly on $r$ and $q$ (negative for $q=0.9$, rising to ~0.87 for $q=2.0$), whereas $\max |\mathrm{mean}(\mathrm{AMI}_q)| \le 0.00054$ across all $q \in \{0.9, 1.0, 1.2, 2.0\}$.
- **Varying imbalance 50%–90% ($N=100, c=6, r=2$, 1,000 sims each)**: Unadjusted $\mathrm{NMI}_q$ drifts strongly with cluster imbalance (e.g., $q=2$ drops from ~0.63 to ~0.30), while $\max |\mathrm{mean}(\mathrm{AMI}_q)| \le 0.00043$.
- **Theorem 3 large-$N$ limit ($E[H_q(U,V)]$ vs $H_q(U)+H_q(V)-(q-1)H_q(U)H_q(V)$)**: Maximum absolute gap drops from `1.1104` at $N=50$ to `0.0417` at $N=1000$.

### 2. Cluster Shape Preferences: AMI vs. ARI (`exp2`, Figs. 6–9)

| Scenario | Contingency Structure | Crossover $q^*$ | $q=1$ ($\mathrm{AMI}$) | $q=2$ ($\mathrm{ARI}$) | Preferred Solution |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Fig. 7** (Purity bias) | $V=[50,50,50]$ | `1.3287` | $U_1: 0.7746 > U_2: 0.7410$ | $U_1: 0.7859 < U_2: 0.8090$ | AMI $\to$ pure $U_1$; ARI $\to$ balanced $U_2$ |
| **Fig. 8** (Unbalanced + small clusters) | $V=[10,10,10,70]$ | `1.6533` | $U_1: 0.6778 > U_2: 0.5050$ | $U_1: 0.7399 < U_2: 0.7768$ | **Use AMI** (recovers small clusters $U_1$) |
| **Fig. 9** (Balanced equal clusters) | $V=[25,25,25,25]$ | `1.2199` | $U_1: 0.5780 > U_2: 0.5069$ | $U_1: 0.4048 < U_2: 0.5647$ | **Use ARI** (recovers balanced $U_2$) |

### 3. Selection Bias Experiment (`exp3`, Fig. 10, $N=100, c=4$, 5,000 sims, target $1/9 \approx 0.1111$)

| Family | $q$ | Selection Probabilities across $r=2\dots 10$ | Max $|\Delta|$ from $1/9$ | TV Distance |
| :--- | :---: | :--- | :---: | :---: |
| $\mathrm{NMI}_q$ | `1.001` | `[0.001, 0.003, 0.003, 0.019, 0.039, 0.077, 0.156, 0.262, 0.440]` | `0.3287` | `0.5249` |
| $\mathrm{NMI}_q$ | `2.0` | `[0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.006, 0.117, 0.877]` | `0.7659` | `0.7716` |
| $\mathrm{NMI}_q$ | `3.0` | `[0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.002, 0.100, 0.898]` | `0.7869` | `0.7869` |
| $\mathrm{AMI}_q$ | `1.001` | `[0.060, 0.082, 0.089, 0.104, 0.113, 0.125, 0.143, 0.136, 0.147]` | `0.0515` | `0.1094` |
| $\mathrm{AMI}_q$ | `2.0` | `[0.088, 0.119, 0.126, 0.121, 0.119, 0.116, 0.114, 0.096, 0.101]` | `0.0235` | `0.0483` |
| $\mathrm{AMI}_q$ | `3.0` | `[0.109, 0.150, 0.146, 0.134, 0.118, 0.103, 0.094, 0.075, 0.071]` | `0.0401` | `0.1040` |
| **$\mathrm{SMI}_q$** | `1.001` | `[0.100, 0.120, 0.112, 0.112, 0.109, 0.112, 0.119, 0.106, 0.111]` | **`0.0115`** | **`0.0195`** |
| **$\mathrm{SMI}_q$** | `2.0` | `[0.099, 0.113, 0.114, 0.113, 0.115, 0.114, 0.116, 0.103, 0.112]` | **`0.0121`** | **`0.0200`** |
| **$\mathrm{SMI}_q$** | `3.0` | `[0.100, 0.112, 0.114, 0.110, 0.118, 0.113, 0.119, 0.102, 0.112]` | **`0.0113`** | **`0.0219`** |
