# Reproduction of Newman, Cantwell & Young (2020)

This directory reproduces the experiments and theoretical comparisons from:

> **Newman, M. E. J., Cantwell, G. T., & Young, J. G. (2020).** *Improved mutual information measure for clustering (and community detection).* Physical Review E, 101(4), 042304.

*(Pre-existing dataset files `zachary.tar.bz2` and `wine-quality/*` are preserved untouched.)*

## Directory Structure

```text
Newman-2020/
├── metrics.py                    # I_0 (exact finite-sample MI), MI_plugin, exact Omega (2-row DP & general),
│                                 # Diaconis-Efron (Eq. 29-32), Békéssy (Eq. 26), RMI (Eq. 23), NRMI (Eq. 25),
│                                 # plus cross-paper NMI, AMI, ARI, VI_norm, SMI_2 and verify_metrics()
├── exp1_zachary_karate.py        # Reproduces Fig. 2 on zachary.tar.bz2 (DC-SBM 2-grp vs Max Modularity 4-grp)
├── exp2_wine_clustering.py       # Reproduces Fig. 3 (UCI Wine 178x12) & local wine-quality/ scaling benchmark
├── exp3_rmi_vs_ami_theory.py     # Section III.E & V: penalty scaling, negative random baseline, Omega accuracy
├── run_all.py                    # End-to-end verification & runner producing results/summary.json
├── zachary.tar.bz2               # Pre-existing Zachary karate club network (preserved untouched)
├── wine-quality/                 # Pre-existing UCI red/white wine quality CSVs (preserved untouched)
├── README.md
└── results/
    ├── exp1_zachary_karate.csv
    ├── exp2_uci_wine.csv
    ├── exp2_wine_quality.csv
    ├── exp3_penalty_scaling.csv
    ├── exp3_random_baselines.csv
    ├── exp3_omega_accuracy.csv
    ├── fig1_zachary_karate.png
    ├── fig2_uci_wine_repro.png
    ├── fig3_wine_quality_local.png
    ├── fig4_rmi_vs_ami_theory.png
    └── summary.json
```

## How to Run

Run the full verification and all 3 experiments (~95 seconds total):

```bash
python run_all.py
```

Or run individual scripts:

```bash
python metrics.py                  # Verify extremes, Zachary Fig. 2, Eq. (29-32), Eq. (34-36), sklearn
python exp1_zachary_karate.py      # Fig. 2 Zachary Karate Club
python exp2_wine_clustering.py     # Fig. 3 UCI Wine & local wine-quality/
python exp3_rmi_vs_ami_theory.py   # RMI vs AMI/ARI penalty, baselines, Omega approximations
```

## Implementation Notes

- **Logarithm base**: Base-2 logarithms (`bits`) are used throughout for `I_0`, `MI_plugin`, `RMI`, and `log2(Omega)/n`, matching Section IV of the paper directly.
- **Diaconis–Efron formula (Eq. 29–32)**: Note that `mu` uses `sum(y_s^2)` and `nu` uses `sum(x_r^2)` as printed in Eq. (32); this is verified symmetric under `(a, b) <-> (b, a)` (`< 1e-12`) and gives `Omega ≈ 422.75` vs. exact `428` (`1.23%` error) on Zachary's `2×4` table.
- **Datasets**: `exp1` loads the exact 34-node, 78-edge graph from `zachary.tar.bz2` (verified identical to `networkx.karate_club_graph()`). `exp2` Part A uses `sklearn.datasets.load_wine()` (the exact 178-sample, 3-cultivar UCI Wine dataset in Fig. 3, dropping `nonflavanoid_phenols` via `VarianceThreshold(0.02)`), and Part B evaluates the local `wine-quality/` red/white CSVs across `N=6,497`, `N=1,599`, and a stratified `N=152` subsample.

## Reproduced Results Summary

### 0. Exact Self-Tests (`metrics.py`)

- **Section III.D extremes**: 1-group partition gives `RMI = 0.0`; $n$-singleton partition gives exact `RMI = 0.0` (while `MI_plugin = H(s)`).
- **Section V Eq. (34)–(36)** on `(3,3) × (2,2,2)`: exact table enumeration confirms $\frac{1}{n}H(Q_{\text{hypergeom}}) = \mathbf{E}[I_0] = 0.420321\text{ bits} < \frac{1}{n}\log_2\Omega = 0.467892\text{ bits}$.
- **`AMI_sum` & `ARI`** match `scikit-learn` within `< 1e-12`.

### 1. Zachary Karate Club (`exp1`, Section IV & Fig. 2)

| Comparison | $\Omega_{\text{exact}}$ | $I_0$ (bits) | `RMI` (bits) | `RMI_DE` | `NRMI` | `NMI` | `AMI` | `ARI` | `SMI_2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fig. 2(a) exact**: DC-SBM 2-grp (`[[15,1],[0,18]]`) | **`16`** | `0.788` | **`0.670`** | `0.673` | `0.848` | `0.836` | `0.833` | `0.882` | `20.60` |
| **Fig. 2(b) exact**: Mod. 4-grp (`[[5,11,0,0],[0,1,6,11]]`) | **`428`** | **`0.807`** | `0.550` | `0.551` | `0.570` | `0.587` | `0.565` | `0.462` | `12.42` |
| **Algo**: DC-SBM 2-grp (`[17,17]`, err: node 10) vs Table 1 GT | `17` | `0.793` | **`0.672`** | `0.677` | `0.848` | `0.837` | `0.833` | `0.882` | `20.33` |
| **Algo**: Mod. 4-grp (`Q_max=0.41979`) vs Table 1 GT | `428` | **`0.913`** | `0.656` | `0.656` | `0.680` | `0.687` | `0.671` | `0.541` | `14.55` |

Matches Newman's Fig. 2 values (`0.788 / 0.670` and `0.807 / 0.550`) to all 3 decimal places, and our genuine algorithmic optima produce the exact same preference reversal (`I_0` picks 4-group; `RMI`, `NRMI`, `AMI`, `ARI`, and `SMI_2` all pick 2-group).

### 2. UCI Wine (`exp2` Part A, Fig. 3; 178 wines, 12 features)

| $K$ | $I_0$ (bits) | `RMI` (bits) | $\log_{10}\Omega$ | `NRMI` | `NMI` | `AMI` | `ARI` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2` | `0.617` | `0.553` | `3.40` | `0.471` | `0.484` | `0.480` | `0.382` |
| **`3`** (`5/178` err) | **`1.380`** | **`1.266`** | `6.15` | **`0.896`** | **`0.892`** | **`0.891`** | **`0.913`** |
| `4` | **`1.411`** | `1.253` | `8.46` | `0.811` | `0.813` | `0.811` | `0.769` |
| `5` | `1.360` | `1.170` | `10.17` | `0.736` | `0.733` | `0.728` | `0.703` |
| `6` | `1.386` | `1.182` | `10.96` | `0.744` | `0.736` | `0.730` | `0.717` |

Exact 3-decimal match to Newman p. 8 at $K=3$ (`1.380` and `1.266` bits). Standard $I_0$ rises above $K=3$ at $K=4$ (`1.411`) and $K=6$ (`1.386`), while `RMI`, `NRMI`, `NMI`, `AMI`, and `ARI` all peak cleanly at $K^*=3$.

### 3. Local `wine-quality/` Benchmark (`exp2` Part B)

| Task | $K^*_{I_0}$ | $K^*_{\text{RMI}}$ | $K^*_{\text{AMI}}$ | $K^*_{\text{ARI}}$ |
| :--- | :---: | :---: | :---: | :---: |
| `Red+White` (Color, `N=6,497`) | `2` | `2` | `2` | `2` |
| `Red` (Quality, `N=1,599`) | `12` | `12` | `9` | `7` |
| `Red Subsample` (Quality, `N=152`) | `12` | **`4`** | `5` | **`4`** |

When `N` is large (`6,497`), the $O(RS\log n/n)$ penalty is negligible; when `N` is small (`152`), `RMI` sharply suppresses over-splitting compared to unadjusted `I_0`.

### 4. Theory: Penalty Scaling, Negative Baselines & $\Omega(a,b)$ (`exp3`)

- **Penalty gap (`N=100, K=10`)**: `E[I_0] = 1.2642 bits` (hypergeometric) vs. `DE_pen = 1.3690 bits` (uniform, `1.08×`).
- **Random baseline (`N=100, K_ref=5, K=25`)**: `I_0 = 1.247 bits`, `AMI = -0.0006`, `ARI = -0.0001`, **`RMI = -0.101 bits`** (strictly negative because sending the contingency table wastes bits compared to sending `s` directly).
- **Approximation regimes (`exp3_omega_accuracy.csv`)**: Diaconis–Efron (Eq. 29) dominates in dense `2×S` tables (`max |err|/n = 0.0059 bits` at `N=40`), while Békéssy (Eq. 26) dominates in sparse `5×5` tables at `N=12` (`|err|/n = 0.0007 bits` vs. `0.0103` for DE).
