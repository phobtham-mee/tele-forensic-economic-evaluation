# ==============================================================================
# MASTER PYTHON SCRIPT: ECONOMIC EVALUATION OF THAI MEDICOLEGAL MODELS (2025 THB)
# Models: A (GP-led Status Quo), B (Localized FP-led), C (Tele-Forensic Hybrid)
# Reproducibility: Fixed Random Seed = 42 | N_ITER = 10,000 | Python 3.11+
# Dependencies: NumPy, pandas, Matplotlib (single-cell execution in Google Colab)
# Figure Typography: LaTeX mathtext subscripts/superscripts (300 DPI)
# ==============================================================================

import math
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ------------------------------------------------------------------------------
# 0. CONFIGURATION & OUTPUT DIRECTORY
# ------------------------------------------------------------------------------
SEED = 42
SEED_VALIDATION = 2025
N_ITER = 10000
COHORT_N = 10000
OUT_DIR = "outputs"
TABLE_DIR = os.path.join(OUT_DIR, "tables")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe Okabe-Ito palette
COL_A = "#D55E00"  # Vermilion (Model A)
COL_B = "#0072B2"  # Blue (Model B)
COL_C = "#009E73"  # Bluish Green (Model C)

# ------------------------------------------------------------------------------
# 1. BASE-CASE PARAMETERS (TABLE 1, 2025 THB)
# ------------------------------------------------------------------------------
BASE = {
    "p_aut": 0.310,
    "C_scene_GP": 1200.0,
    "C_aut_GP": 3000.0,
    "C_scene_FP": 1800.0,
    "C_aut_FP": 4500.0,
    "C_tele_FP": 600.0,
    "C_trans": 1400.0,
    "P_err_GP": 0.430,
    "P_err_FP": 0.050,
    "P_err_Hyb_ext": 0.270,
    "delta_scene": 0.050,
    "E_cost": 100000.0,
    # Fixed costs & workforce capacity
    "FC_C_existing": 0.0,
    "FC_C_new": 200000.0,
    "delta_FC_base": 1000000.0,
    "N_ref": 100,
    "H_avail": 1600.0,
    "NAME_cap": 250,
    "t_scene_FP": 2.0,
    "t_tele_FP": 0.5,
    "t_aut_FP": 4.0,
}

# ------------------------------------------------------------------------------
# 2. CORE DECISION-TREE EVALUATION ENGINE
# ------------------------------------------------------------------------------
def evaluate_models(p, model_B_transport=False, fp_err_cost_mult=1.0, fp_err_override=None):
    """
    Evaluates direct variable costs (C), expected discrepancy probabilities (P_err),
    downstream discrepancy costs (DC), and expected variable societal costs (TC).
    Supports both scalar (deterministic) and vectorized NumPy array (PSA) inputs.
    """
    p_aut = p["p_aut"]
    p_ext = 1.0 - p_aut

    # Direct Variable Costs (C_i)
    C_A = p["C_scene_GP"] + p_aut * p["C_aut_GP"]
    C_B = p["C_scene_FP"] + p_aut * p["C_aut_FP"]
    if model_B_transport:
        C_B = C_B + p_aut * p["C_trans"]
    C_C = p["C_scene_GP"] + p["C_tele_FP"] + p_aut * (p["C_aut_FP"] + p["C_trans"])

    # Branch Discrepancy Probabilities (with consistent upper-bound clipping <= 1.0)
    P_err_GP = p["P_err_GP"]
    P_err_FP = p["P_err_FP"] if fp_err_override is None else fp_err_override
    P_err_Hyb_ext = p["P_err_Hyb_ext"]
    eff_delta = np.minimum(1.0 - P_err_FP, p["delta_scene"])
    P_err_Hyb_aut = P_err_FP + eff_delta

    P_err_A = p_ext * P_err_GP + p_aut * P_err_GP
    P_err_B = p_ext * P_err_FP + p_aut * P_err_FP
    P_err_C = p_ext * P_err_Hyb_ext + p_aut * P_err_Hyb_aut

    # Expected Downstream Cost (DC_i)
    E_cost = p["E_cost"]
    DC_A = P_err_A * E_cost
    DC_B = P_err_B * (E_cost * fp_err_cost_mult)
    DC_C = (p_ext * P_err_Hyb_ext * E_cost) + (
        p_aut * (P_err_FP * fp_err_cost_mult + eff_delta) * E_cost
    )

    return {
        "C_A": C_A, "C_B": C_B, "C_C": C_C,
        "P_err_A": P_err_A, "P_err_B": P_err_B, "P_err_C": P_err_C,
        "DC_A": DC_A, "DC_B": DC_B, "DC_C": DC_C,
        "TC_A": C_A + DC_A, "TC_B": C_B + DC_B, "TC_C": C_C + DC_C,
    }

# ------------------------------------------------------------------------------
# 2B. VERIFICATION & VALIDATION (V&V) AUDIT SUITE (METHODS SECTION 2.8)
# ------------------------------------------------------------------------------
def run_verification_audit():
    rb = evaluate_models(BASE)
    assert abs(rb["C_A"] - 2130.0) < 1e-9
    assert abs(rb["C_B"] - 3195.0) < 1e-9
    assert abs(rb["C_C"] - 3629.0) < 1e-9
    assert abs(rb["P_err_A"] - 0.430) < 1e-9
    assert abs(rb["P_err_B"] - 0.050) < 1e-9
    assert abs(rb["P_err_C"] - 0.2173) < 1e-9
    assert abs(rb["TC_A"] - 45130.0) < 1e-9
    assert abs(rb["TC_B"] - 8195.0) < 1e-9
    assert abs(rb["TC_C"] - 25359.0) < 1e-9

    r0 = evaluate_models({**BASE, "p_aut": 0.0})
    assert abs(r0["C_A"] - BASE["C_scene_GP"]) < 1e-9
    assert abs(r0["C_B"] - BASE["C_scene_FP"]) < 1e-9
    assert abs(r0["C_C"] - (BASE["C_scene_GP"] + BASE["C_tele_FP"])) < 1e-9
    assert abs(r0["P_err_C"] - BASE["P_err_Hyb_ext"]) < 1e-9

    r1 = evaluate_models({**BASE, "p_aut": 1.0})
    assert abs(r1["C_C"] - (BASE["C_scene_GP"] + BASE["C_tele_FP"] + BASE["C_aut_FP"] + BASE["C_trans"])) < 1e-9
    assert abs(r1["P_err_C"] - (BASE["P_err_FP"] + BASE["delta_scene"])) < 1e-9

    re0 = evaluate_models({**BASE, "E_cost": 0.0})
    assert abs(re0["TC_A"] - re0["C_A"]) < 1e-9
    assert abs(re0["TC_B"] - re0["C_B"]) < 1e-9
    assert abs(re0["TC_C"] - re0["C_C"]) < 1e-9

    req = evaluate_models({**BASE, "P_err_GP": 0.20, "P_err_FP": 0.20, "P_err_Hyb_ext": 0.20, "delta_scene": 0.0})
    assert abs(req["P_err_A"] - 0.20) < 1e-9
    assert abs(req["P_err_B"] - 0.20) < 1e-9
    assert abs(req["P_err_C"] - 0.20) < 1e-9
    assert abs((req["TC_C"] - req["TC_A"]) - (req["C_C"] - req["C_A"])) < 1e-9

    rcap = evaluate_models({**BASE, "P_err_FP": 0.95, "delta_scene": 0.10})
    assert abs(rcap["DC_C"] - rcap["P_err_C"] * BASE["E_cost"]) < 1e-9

    print("[V&V AUDIT PASSED] Closed-form analytical and extreme-value boundary tests verified.")

def sample_psa_inputs(seed, n_iter):
    rng = np.random.default_rng(seed)
    mu_ecost = np.log(100000.0) - 0.5 * (0.50 ** 2)
    return {
        "p_aut": rng.beta(31.00, 69.00, n_iter),
        "C_scene_GP": rng.gamma(100.0, 12.0, n_iter),
        "C_aut_GP": rng.gamma(100.0, 30.0, n_iter),
        "C_scene_FP": rng.gamma(100.0, 18.0, n_iter),
        "C_aut_FP": rng.gamma(100.0, 45.0, n_iter),
        "C_tele_FP": rng.gamma(25.0, 24.0, n_iter),
        "C_trans": rng.gamma(40.0, 35.0, n_iter),
        "P_err_GP": rng.beta(14.19, 18.81, n_iter),
        "P_err_FP": rng.beta(4.70, 89.30, n_iter),
        "P_err_Hyb_ext": rng.beta(15.12, 40.88, n_iter),
        "delta_scene": rng.beta(4.70, 89.30, n_iter),
        "E_cost": rng.lognormal(mu_ecost, 0.50, n_iter),
    }

def main():
    run_verification_audit()

    # 3. Deterministic Base Case & 10,000-Case Cohort
    res_base = evaluate_models(BASE)
    table2_df = pd.DataFrame([
        {
            "Model": "Model A (GP-led Status Quo)",
            "Direct_Variable_Cost_THB": res_base["C_A"],
            "Discrepancy_Prob_Pct": res_base["P_err_A"] * 100,
            "Discrepancies_per_10k": res_base["P_err_A"] * COHORT_N,
            "Downstream_Cost_THB": res_base["DC_A"],
            "Total_Variable_Societal_Cost_THB": res_base["TC_A"],
            "Incremental_Cost_vs_A_THB": 0.0,
            "Discrepancies_Averted_per_10k_vs_A": 0.0,
        },
        {
            "Model": "Model C (Tele-Forensic Hybrid)",
            "Direct_Variable_Cost_THB": res_base["C_C"],
            "Discrepancy_Prob_Pct": res_base["P_err_C"] * 100,
            "Discrepancies_per_10k": res_base["P_err_C"] * COHORT_N,
            "Downstream_Cost_THB": res_base["DC_C"],
            "Total_Variable_Societal_Cost_THB": res_base["TC_C"],
            "Incremental_Cost_vs_A_THB": res_base["TC_C"] - res_base["TC_A"],
            "Discrepancies_Averted_per_10k_vs_A": (res_base["P_err_A"] - res_base["P_err_C"]) * COHORT_N,
        },
        {
            "Model": "Model B (Localized FP-led)",
            "Direct_Variable_Cost_THB": res_base["C_B"],
            "Discrepancy_Prob_Pct": res_base["P_err_B"] * 100,
            "Discrepancies_per_10k": res_base["P_err_B"] * COHORT_N,
            "Downstream_Cost_THB": res_base["DC_B"],
            "Total_Variable_Societal_Cost_THB": res_base["TC_B"],
            "Incremental_Cost_vs_A_THB": res_base["TC_B"] - res_base["TC_A"],
            "Discrepancies_Averted_per_10k_vs_A": (res_base["P_err_A"] - res_base["P_err_B"]) * COHORT_N,
        },
    ])
    table2_df.to_csv(os.path.join(TABLE_DIR, "Table2_BaseCase_and_Cohort.csv"), index=False)

    # 4. Break-Even & Workforce Capacity
    fc_c_grid = [0, 100000, 200000, 300000, 500000]
    be_c_vs_a_df = pd.DataFrame([
        {
            "FC_C_THB_per_yr": fc_c,
            "Amortized_Fixed_per_Case_N100": fc_c / BASE["N_ref"],
            "BreakEven_E_star_C_vs_A_THB": ((res_base["C_C"] + fc_c / BASE["N_ref"]) - res_base["C_A"]) / (res_base["P_err_A"] - res_base["P_err_C"]),
            "Annual_Net_Savings_N100_E100k": (res_base["TC_A"] * BASE["N_ref"]) - (fc_c + res_base["TC_C"] * BASE["N_ref"]),
        }
        for fc_c in fc_c_grid
    ])
    be_c_vs_a_df.to_csv(os.path.join(TABLE_DIR, "Table3A_BreakEven_E_star_C_vs_A.csv"), index=False)

    delta_fc_list = [500000, 1000000, 1500000, 2000000]
    ecost_list = [25000, 50000, 100000, 150000, 200000, 250000]
    matrix_inv = np.zeros((len(delta_fc_list), len(ecost_list)), dtype=int)
    matrix_str = pd.DataFrame(index=[f"{d/1e6:.1f}M" for d in delta_fc_list],
                              columns=[f"{e//1000}k" for e in ecost_list])
    for i, d_fc in enumerate(delta_fc_list):
        for j, ec in enumerate(ecost_list):
            diff_tc = (res_base["C_C"] + res_base["P_err_C"] * ec) - (res_base["C_B"] + res_base["P_err_B"] * ec)
            n_inv = math.ceil(d_fc / diff_tc)
            n_aut = math.ceil(BASE["p_aut"] * n_inv)
            matrix_inv[i, j] = n_inv
            matrix_str.iloc[i, j] = f"{n_inv} ({n_aut})"
    matrix_str.to_csv(os.path.join(TABLE_DIR, "Table3B_TwoWay_Volume_BreakEven_B_vs_C.csv"))

    h_B = BASE["t_scene_FP"] + BASE["p_aut"] * BASE["t_aut_FP"]
    h_C = BASE["t_tele_FP"] + BASE["p_aut"] * BASE["t_aut_FP"]
    cap_name_inv = math.floor(BASE["NAME_cap"] / BASE["p_aut"])
    cap_df = pd.DataFrame([
        {
            "H_avail_hrs_per_yr": int(h_av),
            "Model_B_TimeCap_Cases": math.floor(h_av / h_B),
            "Model_C_TimeCap_Cases": math.floor(h_av / h_C),
            "NAME_AutopsyCap_Cases": cap_name_inv,
            "Model_B_Binding_Max_Cases": min(math.floor(h_av / h_B), cap_name_inv),
            "Model_C_Binding_Max_Cases": min(math.floor(h_av / h_C), cap_name_inv),
            "Capacity_Gain_Cases": min(math.floor(h_av / h_C), cap_name_inv) - min(math.floor(h_av / h_B), cap_name_inv),
            "Capacity_Gain_Pct": (min(math.floor(h_av / h_C), cap_name_inv) / min(math.floor(h_av / h_B), cap_name_inv) - 1.0) * 100.0,
        }
        for h_av in [1200.0, 1600.0, 1800.0]
    ])
    cap_df.to_csv(os.path.join(TABLE_DIR, "Table3C_Workforce_Capacity.csv"), index=False)

    # 5. OWSA & Structural Scenarios
    OWSA_RANGES = {
        "E_cost": (
            0.0, 500000.0,
            "Composite discrepancy cost (E_cost)\n[0 – 500,000 THB]",
            r"Composite discrepancy cost ($E_{\mathrm{cost}}$)" + "\n[0 – 500,000 THB]",
        ),
        "P_err_GP": (
            0.250, 0.750,
            "GP discrepancy probability (P_err,GP)\n[25.0% – 75.0%]",
            r"GP discrepancy probability ($P_{\mathrm{err{,}GP}}$)" + "\n[25.0% – 75.0%]",
        ),
        "P_err_Hyb_ext": (
            0.100, 0.430,
            "Hybrid spoke triage discrepancy (P_err,Hyb_ext)\n[10.0% – 43.0%]",
            r"Hybrid spoke triage discrepancy ($P_{\mathrm{err{,}Hyb{,}ext}}$)" + "\n[10.0% – 43.0%]",
        ),
        "p_aut": (
            0.200, 0.450,
            "Autopsy referral proportion (p_aut)\n[20.0% – 45.0%]",
            r"Autopsy referral proportion ($p_{\mathrm{aut}}$)" + "\n[20.0% – 45.0%]",
        ),
        "delta_scene": (
            0.000, 0.100,
            "Scene-evidence-loss penalty (delta_scene)\n[0.0% – 10.0%]",
            r"Scene-evidence-loss penalty ($\delta_{\mathrm{scene}}$)" + "\n[0.0% – 10.0%]",
        ),
        "P_err_FP": (
            0.000, 0.100,
            "FP unresolved ceiling (P_err,FP)\n[0.0% – 10.0%]",
            r"FP unresolved ceiling ($P_{\mathrm{err{,}FP}}$)" + "\n[0.0% – 10.0%]",
        ),
        "C_tele_FP": (
            0.0, 1800.0,
            "FP tele-supervision fee (C_tele,FP)\n[0 – 1,800 THB]",
            r"FP tele-supervision fee ($C_{\mathrm{tele{,}FP}}$)" + "\n[0 – 1,800 THB]",
        ),
        "C_aut_FP": (
            3000.0, 6000.0,
            "FP full autopsy fee (C_aut,FP)\n[3,000 – 6,000 THB]",
            r"FP full autopsy fee ($C_{\mathrm{aut{,}FP}}$)" + "\n[3,000 – 6,000 THB]",
        ),
        "C_aut_GP": (
            2250.0, 3750.0,
            "GP full autopsy fee (C_aut,GP)\n[2,250 – 3,750 THB]",
            r"GP full autopsy fee ($C_{\mathrm{aut{,}GP}}$)" + "\n[2,250 – 3,750 THB]",
        ),
        "C_trans": (
            800.0, 1900.0,
            "Spoke-to-Hub transport cost (C_trans)\n[800 – 1,900 THB]",
            r"Spoke-to-Hub transport cost ($C_{\mathrm{trans}}$)" + "\n[800 – 1,900 THB]",
        ),
    }
    base_diff_CA = res_base["TC_C"] - res_base["TC_A"]
    owsa_df = pd.DataFrame([
        {
            "Parameter": k, "Label": lbl, "PlotLabel": plbl, "Low_Input": lo, "High_Input": hi,
            "Diff_at_Low_THB": evaluate_models({**BASE, k: lo})["TC_C"] - evaluate_models({**BASE, k: lo})["TC_A"],
            "Diff_at_High_THB": evaluate_models({**BASE, k: hi})["TC_C"] - evaluate_models({**BASE, k: hi})["TC_A"],
            "Spread_THB": abs((evaluate_models({**BASE, k: hi})["TC_C"] - evaluate_models({**BASE, k: hi})["TC_A"]) -
                              (evaluate_models({**BASE, k: lo})["TC_C"] - evaluate_models({**BASE, k: lo})["TC_A"])),
        }
        for k, (lo, hi, lbl, plbl) in OWSA_RANGES.items()
    ]).sort_values("Spread_THB", ascending=False).reset_index(drop=True)
    owsa_df.drop(columns=["PlotLabel"]).to_csv(os.path.join(TABLE_DIR, "Table4A_OWSA_Tornado.csv"), index=False)

    r_null = evaluate_models({**BASE, "P_err_Hyb_ext": 0.430})
    r_b1 = evaluate_models(BASE, fp_err_override=0.0)
    r_b2 = evaluate_models(BASE, fp_err_cost_mult=0.0)
    r_b3 = evaluate_models(BASE, fp_err_cost_mult=0.25)
    r_d  = evaluate_models(BASE, model_B_transport=True)

    scen_df = pd.DataFrame([
        ("Base Case", res_base["TC_A"], res_base["TC_B"], res_base["TC_C"]),
        ("(a) Null Tele-Supervision Effect (P_err,Hyb_ext = 43.0%)", r_null["TC_A"], r_null["TC_B"], r_null["TC_C"]),
        ("(b1) Preventable FP Error Only (P_err,FP = 0.0%)", r_b1["TC_A"], r_b1["TC_B"], r_b1["TC_C"]),
        ("(b2) Inconclusive FP Penalty = 0% of E_cost", r_b2["TC_A"], r_b2["TC_B"], r_b2["TC_C"]),
        ("(b3) Inconclusive FP Penalty = 25% of E_cost", r_b3["TC_A"], r_b3["TC_B"], r_b3["TC_C"]),
        ("(c1) New Model C Setup (FC_C = 200k/yr, N = 100)", res_base["TC_A"], res_base["TC_B"], res_base["TC_C"] + 2000.0),
        ("(c2) New Model C Setup (FC_C = 500k/yr, N = 100)", res_base["TC_A"], res_base["TC_B"], res_base["TC_C"] + 5000.0),
        ("(d) Model B Incurs Equivalent Body Transport", r_d["TC_A"], r_d["TC_B"], r_d["TC_C"]),
    ], columns=["Scenario", "TC_A_THB", "TC_B_THB", "TC_C_THB"])
    scen_df["Diff_C_minus_A_THB"] = scen_df["TC_C_THB"] - scen_df["TC_A_THB"]
    scen_df["Diff_B_minus_C_THB"] = scen_df["TC_B_THB"] - scen_df["TC_C_THB"]
    scen_df.to_csv(os.path.join(TABLE_DIR, "Table4B_Structural_Scenarios.csv"), index=False)

    # 6. PSA
    psa_inputs = sample_psa_inputs(SEED, N_ITER)
    psa_res = evaluate_models(psa_inputs)
    for k in ["p_aut", "P_err_GP", "P_err_FP", "P_err_Hyb_ext", "delta_scene"]:
        assert np.all((psa_inputs[k] >= 0.0) & (psa_inputs[k] <= 1.0))
    for k in ["C_scene_GP", "C_aut_GP", "C_scene_FP", "C_aut_FP", "C_tele_FP", "C_trans", "E_cost"]:
        assert np.all(psa_inputs[k] > 0.0)

    psa_check = evaluate_models(sample_psa_inputs(SEED_VALIDATION, N_ITER))
    seed_delta = abs(np.mean(psa_res["TC_C"] - psa_res["TC_A"]) - np.mean(psa_check["TC_C"] - psa_check["TC_A"]))

    def summarize(arr):
        return {"Mean": np.mean(arr), "SD": np.std(arr, ddof=1), "Median": np.median(arr),
                "UI_2.5": np.percentile(arr, 2.5), "UI_97.5": np.percentile(arr, 97.5)}

    psa_metrics = [
        ("Direct Cost C_A (THB)", psa_res["C_A"]),
        ("Direct Cost C_B (THB)", psa_res["C_B"]),
        ("Direct Cost C_C (THB)", psa_res["C_C"]),
        ("Discrepancy Prob P_err_A (%)", psa_res["P_err_A"] * 100),
        ("Discrepancy Prob P_err_B (%)", psa_res["P_err_B"] * 100),
        ("Discrepancy Prob P_err_C (%)", psa_res["P_err_C"] * 100),
        ("Societal Cost TC_A (THB)", psa_res["TC_A"]),
        ("Societal Cost TC_B (THB)", psa_res["TC_B"]),
        ("Societal Cost TC_C (THB)", psa_res["TC_C"]),
        ("Incremental TC (C - A) (THB)", psa_res["TC_C"] - psa_res["TC_A"]),
        ("Incremental TC (B - A) (THB)", psa_res["TC_B"] - psa_res["TC_A"]),
        ("Incremental TC (B - C) (THB)", psa_res["TC_B"] - psa_res["TC_C"]),
    ]
    psa_df = pd.DataFrame([{"Metric": m, **summarize(a)} for m, a in psa_metrics])
    psa_df.to_csv(os.path.join(TABLE_DIR, "Table5_PSA_Summary_10k.csv"), index=False)

    # 7. Figures (300 DPI, LaTeX mathtext formatting)
    # Figure 1
    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    ax.set_xlim(0, 11.2); ax.set_ylim(0, 6.2); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(patches.Rectangle((0.25, 2.85), 0.50, 0.50, facecolor="#333333", edgecolor="black", zorder=5))
    ax.text(0.50, 2.68, "Decision\nNode", ha="center", va="top", fontsize=9, fontweight="bold")
    ax.plot([0.75, 1.15], [3.10, 3.10], color="#333333", lw=2.0, zorder=3)
    models_spec = [
        (
            5.10,
            "Model A: GP-led Status Quo\n" + r"($C_A$ = 2,130 THB | $P_{\mathrm{error{,}A}}$ = 43.0%)",
            COL_A,
            r"External only (69%): GP | $P_{\mathrm{err{,}GP}}$ = 43.0%",
            r"Full Autopsy (31%): GP | $P_{\mathrm{err{,}GP}}$ = 43.0%",
        ),
        (
            3.10,
            "Model B: Localized FP-led\n" + r"($C_B$ = 3,195 THB | $P_{\mathrm{error{,}B}}$ = 5.0%)",
            COL_B,
            r"External only (69%): On-site FP | $P_{\mathrm{err{,}FP}}$ = 5.0%",
            r"Full Autopsy (31%): On-site FP | $P_{\mathrm{err{,}FP}}$ = 5.0%",
        ),
        (
            1.10,
            "Model C: Tele-Forensic Hybrid\n" + r"($C_C$ = 3,629 THB | $P_{\mathrm{error{,}C}}$ = 21.73%)",
            COL_C,
            r"External only (69%): GP + Tele-FP | $P_{\mathrm{err{,}Hyb{,}ext}}$ = 27.0%",
            r"Transfer + Hub FP Autopsy (31%) | $P_{\mathrm{err{,}Hyb{,}aut}}$ = 10.0%",
        ),
    ]
    for y_m, m_title, col, txt_ext, txt_aut in models_spec:
        ax.plot([1.15, 1.15, 4.15], [3.10, y_m, y_m], color=col, lw=2.0, zorder=2)
        ax.text(2.68, y_m, m_title, color=col, fontweight="bold", fontsize=8.8, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=col, lw=1.3), zorder=6)
        ax.add_patch(patches.Circle((4.30, y_m), 0.16, facecolor=col, edgecolor="black", zorder=5))
        y_up, y_dn = y_m + 0.44, y_m - 0.44
        ax.plot([4.46, 6.60], [y_m, y_up], color=col, lw=1.6, ls="-")
        ax.plot([4.46, 6.60], [y_m, y_dn], color=col, lw=1.6, ls="--")
        ax.add_patch(patches.Polygon([[6.60, y_up], [6.86, y_up + 0.14], [6.86, y_up - 0.14]], facecolor=col, edgecolor="black"))
        ax.add_patch(patches.Polygon([[6.60, y_dn], [6.86, y_dn + 0.14], [6.86, y_dn - 0.14]], facecolor=col, edgecolor="black"))
        ax.text(7.02, y_up, txt_ext, va="center", fontsize=8.8)
        ax.text(7.02, y_dn, txt_aut, va="center", fontsize=8.8)
    ax.plot([0.30, 0.85], [0.22, 0.22], color="#333333", lw=1.6, ls="-")
    ax.text(0.98, 0.22, r"Solid branch: External exam only ($1 - p_{\mathrm{aut}}$ = 69.0%)", va="center", fontsize=8.5)
    ax.plot([5.70, 6.25], [0.22, 0.22], color="#333333", lw=1.6, ls="--")
    ax.text(6.38, 0.22, r"Dashed branch: Full autopsy referral ($p_{\mathrm{aut}}$ = 31.0%)", va="center", fontsize=8.5)
    ax.set_title("Figure 1. Decision-Analytic Tree of Thai Medicolegal Death Investigation Models (2025 THB)", pad=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Figure1_Decision_Tree.png"), bbox_inches="tight")
    plt.close()

    # Figure 2
    owsa_plot = owsa_df.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for i, row in owsa_plot.iterrows():
        ax.barh(i, (row["Diff_at_Low_THB"] - base_diff_CA) / 1000.0, left=base_diff_CA / 1000.0,
                height=0.62, color=COL_B, alpha=0.85, label="Low parameter bound" if i == 0 else "")
        ax.barh(i, (row["Diff_at_High_THB"] - base_diff_CA) / 1000.0, left=base_diff_CA / 1000.0,
                height=0.62, color=COL_A, alpha=0.85, label="High parameter bound" if i == 0 else "")
    ax.axvline(base_diff_CA / 1000.0, color="black", lw=1.3, ls="--", label=f"Base case ({base_diff_CA:,.0f} THB)")
    ax.axvline(0.0, color="#444444", lw=1.2, ls="-", label="Cost-neutrality threshold (0 THB)")
    ax.set_yticks(range(len(owsa_plot)))
    ax.set_yticklabels(owsa_plot["PlotLabel"], fontsize=8.8)
    ax.set_xlabel(r"Incremental Variable Societal Cost: $TC_C - TC_A$ (Thousand 2025 THB / Case)" + "\n← Favors Model C (Cost-Saving)  |  Favors Model A →")
    ax.set_title("Figure 2. One-Way Sensitivity Analysis (Tornado Diagram): Model C vs. Model A")
    ax.legend(loc="lower left", frameon=True, facecolor="white")
    ax.grid(axis="x", ls=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Figure2_Tornado_OWSA.png"), bbox_inches="tight")
    plt.close()

    # Figure 3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ec_vec = np.linspace(0, 140000, 281)
    ax1.plot(ec_vec / 1000, (res_base["C_A"] + res_base["P_err_A"] * ec_vec) / 1000, color=COL_A, lw=2.2, label="Model A (GP-led)")
    ax1.plot(ec_vec / 1000, (res_base["C_C"] + res_base["P_err_C"] * ec_vec) / 1000, color=COL_C, lw=2.2, label=r"Model C (Hybrid, $FC_C$ = 0)")
    ax1.plot(ec_vec / 1000, (res_base["C_C"] + 2000.0 + res_base["P_err_C"] * ec_vec) / 1000, color=COL_C, lw=1.8, ls="--", label=r"Model C (Hybrid, $FC_C$ = 200k/yr, $N$ = 100)")
    ax1.plot(ec_vec / 1000, (res_base["C_B"] + res_base["P_err_B"] * ec_vec) / 1000, color=COL_B, lw=2.2, label="Model B (Localized FP-led, var. only)")
    ax1.axvline(7.047, color=COL_C, lw=1.1, ls=":", alpha=0.85)
    ax1.axvline(16.450, color=COL_C, lw=1.1, ls="-.", alpha=0.75)
    ax1.annotate(r"$E^*$ = 7,047 THB" + "\n" + r"($FC_C$ = 0)", xy=(7.05, 5.16), xytext=(24, 34),
                 arrowprops=dict(arrowstyle="->", color=COL_C, lw=1.2), fontsize=8.5, color=COL_C, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COL_C, alpha=0.9))
    ax1.annotate(r"$E^*$ = 16,450 THB" + "\n" + r"($FC_C$ = 200k/yr)", xy=(16.45, 9.20), xytext=(72, 13.5),
                 arrowprops=dict(arrowstyle="->", color=COL_C, lw=1.2), fontsize=8.5, color=COL_C,
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COL_C, alpha=0.9))
    ax1.set_xlim(0, 140)
    ax1.set_xlabel(r"Composite Discrepancy Cost, $E_{\mathrm{cost}}$ (Thousand 2025 THB)")
    ax1.set_ylabel("Expected Societal Cost per Case (Thousand 2025 THB)")
    ax1.set_title(r"A. One-Way Threshold Analysis Across $E_{\mathrm{cost}}$")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.2)
    ax1.grid(ls=":", alpha=0.5)

    ax2.imshow(np.log10(matrix_inv), cmap="YlGnBu", aspect="auto")
    ax2.set_xticks(range(len(ecost_list))); ax2.set_xticklabels([f"{e//1000}k" for e in ecost_list])
    ax2.set_yticks(range(len(delta_fc_list))); ax2.set_yticklabels([f"{d/1e6:.1f}M" for d in delta_fc_list])
    ax2.set_xlabel(r"Composite Discrepancy Cost, $E_{\mathrm{cost}}$ (2025 THB)")
    ax2.set_ylabel(r"Incremental Annual Fixed Cost, $\Delta FC$ (2025 THB/yr)")
    ax2.set_title(r"B. Break-Even Annual Volume $N^*_{\mathrm{inv}}$ ($N^*_{\mathrm{aut}}$)" + "\nTransition from Model C to Model B")
    for i in range(len(delta_fc_list)):
        for j in range(len(ecost_list)):
            n_inv = int(matrix_inv[i, j])
            n_aut = math.ceil(BASE["p_aut"] * n_inv)
            txt_col = "white" if np.log10(n_inv) > 2.15 else "black"
            ax2.text(j, i, f"{n_inv}\n({n_aut})", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
    plt.suptitle("Figure 3. Threshold and Two-Way Fixed-Cost Break-Even Analyses", y=1.02, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Figure3_Threshold_and_TwoWay_Matrix.png"), bbox_inches="tight")
    plt.close()

    # Figure 4
    ec_grid = np.linspace(0, 300000, 301)
    p_c_fc0, p_c_fc200, p_opt_A, p_opt_B, p_opt_C = [], [], [], [], []
    for ec in ec_grid:
        tca = psa_res["C_A"] + psa_res["P_err_A"] * ec
        tcb = psa_res["C_B"] + psa_res["P_err_B"] * ec
        tcc = psa_res["C_C"] + psa_res["P_err_C"] * ec
        p_c_fc0.append(np.mean(tcc < tca) * 100)
        p_c_fc200.append(np.mean((tcc + 2000.0) < tca) * 100)
        idx_fc = np.argmin(np.vstack([tca, tcb + 12000.0, tcc + 2000.0]), axis=0)
        p_opt_A.append(np.mean(idx_fc == 0) * 100)
        p_opt_B.append(np.mean(idx_fc == 1) * 100)
        p_opt_C.append(np.mean(idx_fc == 2) * 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
    ax1.plot(ec_grid / 1000, p_c_fc0, color=COL_C, lw=2.3, label=r"Model C vs. A (Existing hub, $FC_C$ = 0)")
    ax1.plot(ec_grid / 1000, p_c_fc200, color=COL_C, lw=2.0, ls="--", label=r"Model C vs. A (New hub, $FC_C$ = 200k/yr, $N$ = 100)")
    ax1.axhline(95, color="#555555", lw=1.0, ls=":", label="95% probability benchmark")
    ax1.axvline(100, color="#888888", lw=1.0, ls="-.", alpha=0.7)
    ax1.text(105, 50, "Base-case\n" + r"$E_{\mathrm{cost}}$ = 100k", fontsize=8.5, color="#444444",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.9))
    ax1.set_xlabel(r"Composite Discrepancy Cost, $E_{\mathrm{cost}}$ (Thousand 2025 THB)")
    ax1.set_ylabel("Probability of Being Cost-Optimal (%)")
    ax1.set_title("A. Workforce-Constrained Rural Setting\n(Model C vs. Model A Only)")
    ax1.set_ylim(-2, 104)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)
    ax1.grid(ls=":", alpha=0.5)

    ax2.plot(ec_grid / 1000, p_opt_A, color=COL_A, lw=2.2, label="Model A (GP-led Status Quo)")
    ax2.plot(ec_grid / 1000, p_opt_C, color=COL_C, lw=2.2, label=r"Model C (Hybrid, $FC_C$ = 200k/yr)")
    ax2.plot(ec_grid / 1000, p_opt_B, color=COL_B, lw=2.2, label=r"Model B (Localized FP, $\Delta FC$ = 1.0M/yr)")
    ax2.axvline(100, color="#888888", lw=1.0, ls="-.", alpha=0.7)
    ax2.set_xlabel(r"Composite Discrepancy Cost, $E_{\mathrm{cost}}$ (Thousand 2025 THB)")
    ax2.set_title("B. Unconstrained Comparison with Amortized Fixed Cost\n" + r"(Reference District Volume $N$ = 100 Cases/Year)")
    ax2.legend(loc="center right", frameon=True, facecolor="white", fontsize=8.5)
    ax2.grid(ls=":", alpha=0.5)
    plt.suptitle("Figure 4. Probabilistic Sensitivity Analysis: Cost-Optimality Probability Curves (10,000 Iterations)", y=1.02, fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "Figure4_PSA_Cost_Optimality_Curves.png"), bbox_inches="tight")
    plt.close()

    print(f"[DONE] All tables saved to {TABLE_DIR}/ and 300 DPI figures saved to {FIG_DIR}/.")
    print(f"[V&V PSA STABILITY] Seed {SEED} vs. Seed {SEED_VALIDATION} mean (TC_C - TC_A) delta: {seed_delta:,.2f} THB")

if __name__ == "__main__":
    main()
