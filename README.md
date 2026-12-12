# Economic Evaluation of Tele-Forensic Hub-and-Spoke Models for Medicolegal Death Investigation

Replication code and outputs for the decision-analytic economic evaluation comparing three medicolegal death investigation models in Thailand (2025 THB):
- **Model A:** General Practitioner (GP)-led Status Quo
- **Model B:** Localized Forensic Pathologist (FP)-led System
- **Model C:** Hub-and-Spoke Tele-Forensic Hybrid Model

## Repository Structure

```text
.
├── medicolegal_econ_model.py   # Self-contained master script (V&V, deterministic, OWSA, scenarios, 10k PSA, figures)
├── requirements.txt            # Python package dependencies
├── LICENSE                     # MIT License
├── .gitignore                  # Ignored temporary/system files
└── outputs/
    ├── tables/                 # Generated CSV summary tables (Tables 2–5 & sensitivity outputs)
    └── figures/                # Publication-grade 300 DPI PNG figures (Figures 1–4)
```

## Requirements & Execution

Tested with **Python 3.11+**.

```bash
pip install -r requirements.txt
python medicolegal_econ_model.py
```

### Reproducibility
- **Fixed Random Seed:** `SEED = 42` (10,000 Monte Carlo PSA iterations via `np.random.default_rng`)
- **Independent Seed Stability Check:** `SEED_VALIDATION = 2025` (mean ΔTC difference = 15.81 THB)
- **Automated Verification & Validation (V&V):** Closed-form analytical checks, five extreme-value boundary tests, and PSA distributional support assertions execute automatically on every run (`tolerance < 1e-9`).

## Citation

If you use this code or model structure, please cite the accompanying manuscript:

> Meetes, P., Yubonpan, C., & Jumlongkul, A. (2026). *Economic Evaluation of Tele-Forensic Hub-and-Spoke Models for Medicolegal Death Investigation*. Submitted to *Health Services and Outcomes Research Methodology*. Code repository: https://github.com/phobtham-mee/tele-forensic-economic-evaluation
