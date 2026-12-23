# Reproduction of Klede, Altstidl, Zanca & Eskofier (2023) — Synthetic Experiments

This directory reproduces the synthetic-data, Type II selection-bias, normal approximation, monotonicity, and runtime scaling experiments from:

> **Klede, K., Altstidl, T. R., Zanca, D., & Eskofier, B. (2023).** *p-value Adjustment for Monotonous, Unbiased, and Fast Clustering Comparison.* NeurIPS 2023, pp. 27113–27128.

*(Note: existing `email-Eu-core.txt.gz` and `email-Eu-core-department-labels.txt.gz` are preserved untouched for subsequent real-data experiments.)*

## Directory Structure

```text
Klede-2023/
├── metrics.py                        # Tsallis MI_q, RI, AMI_1, AMI_2 (ARI), exact O(k_A k_B) SMI_2 (Eq. 20),
│                                     # Phi(SMI_2), direct O(N^3) SMI_1, exact N<=7 PMI_q, parallel Numba
│                                     # permutation MC (PMI_1/PMI_2), scipy Patefield MC, Bell partition sampler
├── exp1_type2_selection_bias.py      # Reproduces Section 3.2 (Fig. 1a–f)
├── exp2_approx_and_monotonicity.py   # Reproduces Section 3.2/5.1 (Fig. 2a–c) & Section 4 Theorem 4.3 checks
├── exp3_runtime_scaling.py           # Reproduces Section 5 runtime scaling (Fig. 3a–b)
├── community_algos.py                # Fast Numba CSR Louvain, Leiden, Map Equation, LPA, Degree-Ordered LPA + self-test
├── exp4_real_email_eu_core.py        # Reproduces Section 6.2 & Fig. 4(c) community detection selection on email-Eu-core
├── run_all.py                        # End-to-end verification & runner producing results/summary.json (`--only-exp4` supported)
├── README.md
└── results/
    ├── exp1_type2_selection_bias.csv
    ├── exp2_approx_quality.csv
    ├── exp2_monotonicity.json
    ├── exp3_runtime_vs_N.csv
    ├── exp3_runtime_vs_error.csv
    ├── exp4_email_algo_selection.csv
    ├── exp4_email_algo_summary.csv
    ├── exp4_email_resolution_sweep.csv
    ├── fig1_type2_selection_bias.png
    ├── fig2_normal_approx.png
    ├── fig3_runtime_scaling.png
    ├── fig4_real_email_eu_core.png
    └── summary.json
```

## How to Run

Run the full verification, synthetic benchmarks, and real `email-Eu-core` suite:

```bash
python run_all.py
```

Or run only the real social-network experiment (updating `results/summary.json`):

```bash
python run_all.py --only-exp4
```

Or run individual modules:

```bash
python metrics.py                        # Verify Eq. (20) == Lemma 3, sklearn, and Appendix A Table 3
python community_algos.py                # Verify Louvain Q vs NetworkX, Leiden connectedness, MapEq codelength
python exp1_type2_selection_bias.py      # Fig. 1(a-f)
python exp2_approx_and_monotonicity.py   # Fig. 2(a-c) & Theorem 4.3 monotonicity checks
python exp3_runtime_scaling.py           # Fig. 3(a-b)
python exp4_real_email_eu_core.py        # Fig. 4(c) & wide Leiden resolution sweep
```

## Reproduced Results & Verified Mathematical Findings

### 0. Exact Checks & Appendix A Table 3 (`metrics.py`)

For $N=4$, $A = \{\{0,3\}, \{1,2\}\}$, $\mathcal{B} = $ all 7 two-cluster partitions, and $\mathcal{B}' = $ all 6 three-cluster partitions:
- Reproduced **all 17 baseline fractions** in Appendix A Table 3 to `< 1e-12`:
  `NMI = 1/7`, `RI = 1/3`, `AMI_1 = AMI_2 = 11/21`, `SMI_1 = SMI_2 = 25/42`.
- **Finite-$N$ nuance for $\mathrm{PMI}_q$**: Both $\mathrm{PMI}_1$ and $\mathrm{PMI}_2$ are strictly **Type I unbiased** (`mean == 1/2` on both $\mathcal{B}$ and $\mathcal{B}'$). However, because the discrete $N=4$ atoms are skewed (`{1/3, 1/2, 5/6}` on $\mathcal{B}$ vs. `{1/3, 5/6}` on $\mathcal{B}'$), $\mathrm{PMI}_q(A, B)$ is not pointwise equal to $1 - \mathrm{PMI}_q(A, \tilde{B})$ in Klede's Eq. (16), giving exact win probability `25/42` ($\approx 0.5952 \ne 0.5$) at $N=4$; as $N$ grows (e.g., $N=500$ below), $\mathrm{PMI}_q \to \mathrm{Uniform}[0,1]$ and becomes empirically Type II unbiased.

### 1. Type II Selection Bias (`exp1`, Fig. 1a–f, $N=500, k_A=10$, 5,000 reps, target $1/6 \approx 0.1667$)

| Metric | Selection Probabilities ($k_B \in \{2, 6, 10, 14, 18, 22\}$) | Max $|\Delta|$ from $1/6$ | TV Distance |
| :--- | :--- | :---: | :---: |
| `MI` | `[0.000, 0.000, 0.000, 0.000, 0.054, 0.945]` | `0.7787` | `0.7787` |
| `AMI_1` (AMI) | `[0.074, 0.128, 0.162, 0.196, 0.208, 0.232]` | `0.0929` | `0.1362` |
| **`PMI_1`** | `[0.166, 0.173, 0.168, 0.170, 0.157, 0.166]` | **`0.0094`** | **`0.0107`** |
| `RI` | `[0.000, 0.000, 0.000, 0.000, 0.000, 1.000]` | `0.8333` | `0.8333` |
| `AMI_2` (ARI) | `[0.100, 0.177, 0.194, 0.190, 0.169, 0.170]` | `0.0665` | `0.0665` |
| **`PMI_2`** | `[0.166, 0.169, 0.176, 0.168, 0.157, 0.164]` | **`0.0101`** | **`0.0134`** |
| **`Phi(SMI_2)`** | `[0.160, 0.169, 0.174, 0.171, 0.160, 0.166]` | **`0.0073`** | **`0.0140`** |

### 2. Normal CDF Approximation & Monotonicity (`exp2`, Fig. 2 & Theorem 4.3)

- **Fig. 2(a, b)** ($N=100$ fixed pair, 50,000 permutations): $\mathrm{SMI}_2 = 0.9686$, $\mathrm{PMI}_2 = 0.8373$, $\Phi(\mathrm{SMI}_2) = 0.8336$.
- **Fig. 2(c)** (1,000 Bell-uniform partition pairs per $N$):
  - $N=50$: Pearson $r = 0.99805$ (`MAE = 0.01918`)
  - $N=100$: Pearson $r = 0.99859$ (`MAE = 0.01611`)
  - $N=200$: Pearson $r = 0.99900$ (`MAE = 0.01348`)
  - $N=500$: Pearson $r = 0.99932$ (`MAE = 0.01097`)
  - $N=1000$: Pearson $r = 0.99945$ (`MAE = 0.00994`)
- **Theorem 4.3 Monotonicity Check ($N=6$, 651 valid perfect splits & merges, exact $6!$ perms)**:
  - **`PMI_2`**: `strict_inc = 606`, `ties = 45`, **`strict_dec = 0`** (non-decreasing monotonicity holds universally; discrete pigeonhole ties mean Theorem 4.3 guarantees weak monotonicity $\ge$ rather than strict $>$ on small $N$).
  - **`PMI_1`**: `strict_inc = 606`, `ties = 45`, **`strict_dec = 0`**. Verified numerically and via the Log-Sum Inequality that $g_q(x, y) = \phi_q(x+y) - \phi_q(x) - \phi_q(y)$ is superadditive for all $q \ge 1$ (including $q = 1$, failing only for $q < 1$ such as $q = 0.5$); Klede's Table 2 negative mark on `PMI_1` arose from holding $b'_{j_1}$ constant across rows in Eq. (9).
  - **`SMI_1` & `SMI_2`**: **`strict_dec = 5`** (concrete counterexample logged in `results/exp2_monotonicity.json`: on $A=[0,1,2,1,2,0]$, $B=[1,0,1,2,2,2] \to B'=[3,0,1,2,2,2]$, both drop from `-1.069045` to `-1.224745` under a valid perfect split).

### 3. Computational Runtime Scaling (`exp3`, Fig. 3a–b, $k_A=k_B=10$)

- **Panel (a) vs. $N$**:
  - `SMI_1` (direct Romano Eq. 13): `6.00 ms` ($N=50$) $\to$ `202.95 ms` ($N=200$) $\to$ `5494.45 ms` ($N=500$), confirming $\mathcal{O}(N^3)$ blow-up.
  - **`SMI_2` (Klede Eq. 20)**: flat $\mathcal{O}(1)$ in $N$, **`0.15–0.23 ms`** across $N = 100 \dots 100{,}000$ (`0.186 ms` at $N=10^5$).
  - `PMI_2` (MC Patefield, $a=0.01$): `18.5 ms` ($N=100$) $\to$ `49.2 ms` ($N=10^5$), tracing $\mathcal{O}(\log N)$.
- **Panel (b) vs. error $a$ ($N=1000$)**: MC `PMI_2` scales as $\mathcal{O}(a^{-2})$ (`7.76 ms` at $a=0.02$ to `3325.9 ms` at $a=0.001$), while $\Phi(\mathrm{SMI}_2)$ runs in **`0.221 ms`** with mean empirical error `0.01016`.


### 4. Real Social Network: `email-Eu-core` (`exp4`, Section 6.2 & Fig. 4c)

Evaluated on **100 random connected 30-department subsets** of the `email-Eu-core` GCC ($N=986, E=16{,}064$, 42 departments; mean subset size $\bar{N}_{\text{sub}} = 707.56$) using fast Numba-accelerated CSR implementations verified in `community_algos.py`:
- Louvain modularity matches `networkx.community.louvain_communities` within `0.0030` ($\gamma=1.0$) and `0.0015` ($\gamma=2.0$).
- Leiden modularity guarantees `disconnected=0` across all tested resolutions and `randomize` settings.
- Both flat (`k=31, L=8.8541 bits`) and hierarchical (`k=13, L=8.8325 bits`) Map Equation strictly reduce codelength vs. 1-community (`9.2035`) and singleton (`11.2035`) partitions.

> **Numerical precision note on $\Phi(\mathrm{SMI}_2)$**: On real graphs of size $N \sim 700$, observed $\mathrm{SMI}_2$ reaches `100–240+`, causing float64 $\Phi(\mathrm{SMI}_2)$ to saturate identically to `1.0` in **`2,142 / 2,200`** evaluations in 4A. Because $\Phi$ is strictly increasing, we rank $\mathrm{PMI}_2 \approx \Phi(\mathrm{SMI}_2)$ directly by exact $\mathrm{SMI}_2$.

#### 4A. Five Algorithm Families, 22 Parameter Configurations ($k_{\text{true}} = 30$)

| Metric | $\mathbb{E}[k_{\text{selected}}]$ | $\mathrm{std}(k)$ | $\mathrm{MAE}(k, 30)$ | `Leiden` | `Louvain` | `Map Eq.` | `LPA` | `Deg-LPA` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RI` | `39.23` | `8.08` | `10.91` | `0.81` | `0.18` | `0.01` | `0.00` | `0.00` |
| `AMI_1` (AMI) | `33.67` | `8.17` | **`7.49`** | `0.84` | `0.13` | `0.03` | `0.00` | `0.00` |
| `AMI_2` (ARI) | **`29.49`** | `9.63` | `8.41` | `0.81` | `0.18` | `0.01` | `0.00` | `0.00` |
| **`PMI_2`** (via `SMI_2`) | `22.96` | `12.46` | `13.16` | **`0.90`** | `0.10` | `0.00` | `0.00` | `0.00` |

#### 4B. Wide Leiden Resolution Sweep ($\gamma \in [0.5, 15.0]$, $\bar{k} \in [3.68, 195.56]$)

| Metric | $\mathbb{E}[k_{\text{selected}}]$ | $\mathrm{MAE}(k, 30)$ | Mean Selected $\gamma$ | Peak $\bar{k}$ of Mean Curve |
| :--- | :---: | :---: | :---: | :---: |
| `RI` | `40.59` | `12.11` | `3.76` | `42.72` ($\gamma=4.0$) |
| `AMI_1` (AMI) | `33.06` | **`6.74`** | `3.13` | `32.35` ($\gamma=3.0$) |
| `AMI_2` (ARI) | **`28.68`** | `7.40` | `2.75` | `25.71` ($\gamma=2.5$) |
| **`PMI_2`** (via `SMI_2`) | `24.73` | `11.63` | `2.47` | `25.71` ($\gamma=2.5$) |

Pairwise disagreements confirm substantive metric-dependent selection differences: `RI != AMI_2` on `64/100` (4A), `AMI_2 != PMI_2` on `77/100` (4A) and `56/100` (4B), and `RI != PMI_2` on `76/100` (4B). Consistent with Klede et al. (2023) Fig. 4(c), `RI` systematically over-splits (`E[k] ≈ 39–41`), while `PMI_2` selects Leiden most frequently (`90%`) and favors coarser partitions than `AMI_2` and `AMI_1` on these unequal-size real departments.
