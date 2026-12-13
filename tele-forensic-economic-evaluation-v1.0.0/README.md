# Economic Evaluation of Tele-Forensic Hub-and-Spoke Models for Medicolegal Death Investigation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25144934.svg)](https://doi.org/10.5281/zenodo.25144934)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](https://www.python.org/)

Official replication package (**v1.0.0**) for:

> **Meetes, P., Yubonpan, C., & Jumlongkul, A.**  
> *Economic Evaluation of Tele-Forensic Hub-and-Spoke Models for Medicolegal Death Investigation.*  
> Submitted to *Health Services and Outcomes Research Methodology* (Springer Nature).

---

## Overview

This repository contains the unified, self-contained Python decision-analytic model comparing three medicolegal death investigation frameworks in Thailand (2025 Thai Baht [THB], static one-year operational horizon):

- **Model A (GP-led Status Quo):** General practitioners perform external scene examinations and full autopsies at district hospitals.
- **Model B (Localized FP-led Reference Standard):** On-site board-certified forensic pathologists conduct both external examinations and full autopsies.
- **Model C (Tele-Forensic Hub-and-Spoke Hybrid):** Rural GPs conduct external examinations under remote FP tele-supervision, referring complex cases (31.0% base case) to regional FP hubs for full autopsy.

Running the single master script deterministically reproduces all Verification & Validation (V&V) assertions (**Supplementary Table S4**), all seven CSV summary tables (**Main Manuscript Tables 2–5** and **Supplementary Tables S5A–S5C**), and all four publication-grade 300 DPI figures (**Figures 1–4**) using fixed random seed `42` (validation stability check with seed `2025`).

---

## Repository Structure

```text
tele-forensic-economic-evaluation/
├── medicolegal_econ_model.py              # Unified deterministic, OWSA, scenario, and 10,000-iteration PSA script (v1.0.0)
├── requirements.txt                       # Python dependency specification
├── README.md                              # Repository documentation and replication guide
├── LICENSE                                # MIT License
└── outputs/
    ├── tables/
    │   ├── Table2_BaseCase_and_Cohort.csv
    │   ├── Table3A_BreakEven_E_star_C_vs_A.csv
    │   ├── Table3B_TwoWay_Volume_BreakEven_B_vs_C.csv
    │   ├── Table3C_Workforce_Capacity.csv
    │   ├── Table4A_OWSA_Tornado.csv
    │   ├── Table4B_Structural_Scenarios.csv
    │   └── Table5_PSA_Summary_10k.csv
    └── figures/
        ├── Figure1_Decision_Tree.png
        ├── Figure2_Tornado_OWSA.png
        ├── Figure3_Threshold_and_TwoWay_Matrix.png
        └── Figure4_PSA_Cost_Optimality_Curves.png
```

---

## Quick Start & Reproducibility

### 1. Environment Setup
Requires **Python 3.11+** (`numpy`, `pandas`, `matplotlib`).

```bash
git clone https://github.com/phobtham-mee/tele-forensic-economic-evaluation.git
cd tele-forensic-economic-evaluation
pip install -r requirements.txt
```

### 2. Run Full Replication & Automated V&V Audit

```bash
python medicolegal_econ_model.py
```

Expected console verification output:

```text
[V&V AUDIT PASSED] Closed-form analytical and extreme-value boundary tests verified.
[DONE] All tables saved to outputs/tables/ and 300 DPI figures saved to outputs/figures/.
[V&V PSA STABILITY] Seed 42 vs. Seed 2025 mean (TC_C - TC_A) delta: 15.81 THB
```

---

## Key Replicated Benchmarks (Base Case: $E_{\text{cost}} = 100{,}000\text{ THB}$, $p_{\text{aut}} = 31.0\%$)

| Strategy | Direct Variable Cost ($C_i$, THB) | Discrepancy Prob. ($P_{\text{error},i}$) | Expected Variable Societal Cost ($TC_i$, THB) | Incremental vs. Model A (THB) |
| :--- | :---: | :---: | :---: | :---: |
| **Model A (GP-led)** | 2,130 | 43.00% | 45,130 | Reference |
| **Model C (Hybrid)** | 3,629 | 21.73% | 25,359 | −19,771 |
| **Model B (Localized FP)** | 3,195 | 5.00% | 8,195 | −36,935 |

- **Break-even threshold ($E^*_{\text{C vs A}}$):** `7,047 THB` (existing hub capacity, $FC_C = 0$) or `16,450 THB` (new setup $FC_C = 200{,}000\text{ THB/yr}$ at $N = 100$).
- **Single-FP catchment capacity (NAME 250-autopsy cap, $H_{\text{avail}} = 1{,}600\text{ h/yr}$):** `493` (Model B) vs. `806` (Model C) accepted investigations/year (`+63.5%`).
- **10,000-Iteration Monte Carlo PSA (Seed = 42):** Model C is cost-optimal vs. Model A in `98.19%` of iterations on variable costs (mean $TC_C - TC_A = -19{,}826\text{ THB}$; 95% UI: `−60,377` to `−747 THB`).

---

## Citation

If you use this model or code, please cite the manuscript and the versioned Zenodo archive:

```bibtex
@software{meetes_2026_teleforensic,
  author       = {Meetes, Phobtham and Yubonpan, Chatngern and Jumlongkul, Arnon},
  title        = {Economic Evaluation of Tele-Forensic Hub-and-Spoke Models for Medicolegal Death Investigation: Replication Code and Outputs},
  version      = {v1.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25144934},
  url          = {https://doi.org/10.5281/zenodo.25144934}
}
```

---

## Contact & License

- **Corresponding Author:** Arnon Jumlongkul, School of Medicine & Forensic Medicine Unit, Mae Fah Luang University, Chiang Rai, Thailand (`arnon.jum@mfu.ac.th`; ORCID: `0000-0002-4333-7186`).
- **License:** Distributed under the [MIT License](LICENSE).
