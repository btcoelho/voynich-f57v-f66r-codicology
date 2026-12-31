import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT_JSON = os.path.join(RESULTS, "two_level_consolidated_v2_2.json")


def load_json(name):
    with open(os.path.join(RESULTS, name), "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    # Optionally re-run all constituent scripts if --rerun is passed
    if "--rerun" in sys.argv:
        for sc in (
            "exp_mod8_physics_of_the_line.py",
            "exp_mod8b_audit.py",
            "exp_mod8c_confirmatory_two_tests.py",
            "exp_mod8e_fast_physical_checks.py",
        ):
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", sc)], check=True)

    m8 = load_json("mod8_physics_of_the_line.json")
    m8b = load_json("mod8b_audit.json")
    m8c = load_json("mod8c_confirmatory_two_tests.json")
    m8e = load_json("mod8e_direct_physical_checks.json")

    consolidated = {
        "version": "v2.2.0",
        "evidence_tiers": [
            {"result": "Assimetria m/g em Currier B", "status": "Replicada"},
            {"result": "Adaptação física de H3 em Q=T", "status": "Confirmada por medição física alinhada"},
            {"result": "Adaptação física em H2 e H3 fora de Q=T", "status": "Promissora, ainda dependente sobretudo do proxy"},
        ],
        "1_round7_replication": {
            "Currier_B": m8["phase2_q1_generalization"]["global_and_currier"]["Currier_B"],
            "Currier_A": m8["phase2_q1_generalization"]["global_and_currier"]["Currier_A"],
            "All_prose": m8["phase2_q1_generalization"]["global_and_currier"]["All_prose"],
            "drop_Q_T_global": m8["phase2_q1_generalization"]["leave_one_quire_out_gaps"]["drop_Q_T"],
        },
        "2_double_dissociation_hand_vs_function": {
            "by_hand_para_end_mg_gap": m8["phase2_q1_generalization"]["by_hand"],
            "quire_bootstrap_hand_diffs": m8["phase2_q1_generalization"]["quire_bootstrap_hand_differences"],
            "by_function_global": m8["phase2_q2_functional_interaction"]["global_by_function"],
            "within_hand_by_function": m8["phase2_q2_functional_interaction"]["within_hand_by_function"],
        },
        "3_visual_contrasts_H1_H2_H3_quire_boot": {
            "full_width_end_minus_interior": m8b["objective1_and_2_full_width_by_hand_quire_boot"],
            "paired_full_minus_short": m8b["objective1_and_2_paired_full_minus_short_by_hand_quire_boot"],
            "loqo_sensitivity": m8b["objective2_loqo_sensitivity"],
            "joint_eva_visual_calibration_500books": m8b["objective3_joint_eva_visual_calibration"],
            "H2_without_mg_median_and_direct": {
                "14_folios_mean_and_median": {
                    "mean": m8c["test1_H2_without_mg"]["all_lines_mean_Full_minus_Short_bh"],
                    "median": m8c["test1_H2_without_mg"]["all_lines_median_Full_minus_Short_bh"],
                    "corr_dbh_vs_mg_rate": m8c["test1_H2_without_mg"]["corr_folio_dbh_vs_mg_rate"],
                },
                "direct_DP_aligned": m8e["verification_A_H2_without_mg_direct"],
            },
        },
        "4_H3_outside_QT": {
            "in_QT_mg_gap": m8c["test2_H3_outside_QT_and_S146_proxy"]["H3_in_QT_mg_gap"],
            "out_QT_mg_gap": m8c["test2_H3_outside_QT_and_S146_proxy"]["H3_out_QT_mg_gap"],
        },
        "5_overhead_space_proxy_and_physical": {
            "word_count_proxy_prev_le4_vs_ge7": m8c["test2_H3_outside_QT_and_S146_proxy"]["study146_overhead_space_proxy_by_hand"],
            "physical_60px_at_2000px": m8e["verification_B_study146_actual_physical_overhead_space"],
            "aligned_folios_counts": m8e["aligned_folios_r_ge_0.65"],
        },
        "6_limitations": [
            "Line-level DP alignment (r >= 0.65) over mod3f1 components retained 41 folios (32 H1, 5 H2, 2 H3_in_QT, 2 H3_out_QT), leaving H2 non-m/g short lines (n=3), H2 open-space sites (n=3), and H3_out_QT open-space sites (n=1) underpowered.",
            "mod3f1 visual components (seg_conf >= 0.75) show a median 0.863 component-to-EVA-character ratio across 144/148 folios (count compatibility, not 1:1 glyph-identification accuracy; merges and splits coexist).",
            "Visual features are extracted without EVA, but folio sample selection (pure prose via true_class==0) and line-width alignment checks use ZL3b metadata.",
            "H3 horizontal narrowing (-3.573 px) is concentrated in Quire T (22/26 H3 folios), so its 3-quire cluster bootstrap CI crosses zero ([-3.921, +2.141], p = 0.066).",
        ],
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(consolidated, f, indent=2, ensure_ascii=False)
    print("Consolidated JSON written to:", OUT_JSON)


if __name__ == "__main__":
    main()
