# 7224-clustering-experiments

Reproduction and verification experiments for the classic papers on
clustering comparison measures, done for MATH7224.

## Contents

Each directory is a self-contained reproduction of one paper, with the
same layout: a shared `metrics.py` implementing the measures, per-experiment
scripts `exp*.py`, a `run_all.py` end-to-end runner, and a `results/`
directory with CSV/PNG/JSON outputs and a `summary.json` verification report.
See the `README.md` inside each directory for details.

| Directory | Paper | Focus |
|---|---|---|
| [`Vinh-2010/`](Vinh-2010/) | Vinh, Epps & Bailey (2010), *JMLR* 11(95): 2837–2854 | Information theoretic measures for clustering comparison: variants, properties, normalization and correction for chance (Section 4, including real Golub ALL/AML Leukemia `exp4`) |
| [`Romano-2016/`](Romano-2016/) | Romano, Vinh, Bailey & Verspoor (2016), *JMLR* 17(134): 1–32 | Adjusting for chance clustering comparison measures: NMI_q / AMI_q, cluster-shape preferences, selection bias |
| [`Klede-2023/`](Klede-2023/) | Klede, Altstidl, Zanca & Eskofier (2023), *NeurIPS 2023*: 27113–27128 | p-value adjustment for monotonous, unbiased, and fast clustering comparison (SMI_q / PMI_q, including real `email-Eu-core` community selection `exp4`) |
| [`Newman-2020/`](Newman-2020/) | Newman, Cantwell & Young (2020), *Phys. Rev. E* 101(4): 042304 | Reduced mutual information (RMI), Zachary Karate Club, UCI Wine, and Diaconis–Efron / Békéssy approximations |

## Integrated Report (`report/`)

[`report/`](report/) contains the modular LaTeX draft integrating **Sections 1–4** (Introduction, Theoretical Foundations & Extensions, Experimental Reproductions, and the Working-Hours Empirical Extension), unified references, and Appendices A–B, along with the compiled PDF ([`report/main.pdf`](report/main.pdf)).

See [`report/BUILD.txt`](report/BUILD.txt) for compilation instructions and placeholders for adding the Abstract and Section 5 (Discussion and Conclusion).

## Running

Each experiment directory runs standalone, e.g.:

```bash
cd Vinh-2010
python run_all.py
```

Results are written to `results/` and verified against `results/summary.json`.
Dependencies: `numpy`, `scipy`, `numba`, `matplotlib` (see each README).

## Not tracked

- `*.txt.gz` raw data files (e.g. `Klede-2023/email-Eu-core*.txt.gz`,
  preserved locally for real-data experiments)
- `__pycache__/`
- LaTeX auxiliary build files (`*.aux`, `*.log`, `*.fls`, `*.fdb_latexmk`, etc.)
