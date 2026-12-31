import json
from collections import Counter, defaultdict

REPO_RES = "/home/antigravity/btcoelho/voynich-f57v-f66r-codicology/results"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod5_functional_map.json"


def main():
    cat = json.load(open(f"{REPO_RES}/codex_structural_catalog.json"))
    m3d = json.load(open(f"{REPO_RES}/mod3d_final_audit.json"))
    exp3b = json.load(open(f"{REPO_RES}/exp3b_f66r_rarity.json"))

    # Load mod4 visual folio metrics from scratch/mod3f1 if needed, or mod4 JSON
    # Wait: mod4_variance_decomposition.json has summaries; mod3f1_components has per-folio,
    # let's stick strictly to existing JSON outputs in results/ first!
    cat_by_fol = {r["folio"]: r for r in cat["folio_records"]}
    m3d_by_fol = {r["folio"]: r for r in m3d["task4_whole_folio_audit"]["all_224_folio_predictions"]}
    marg_by_fol = {r["folio"]: r for r in cat["marginal_catalog_all"]}

    # Build unified 224-folio functional map
    unified = []
    class_pred_means = defaultdict(list)
    for fol, m in m3d_by_fol.items():
        class_pred_means[m["true_class"]].append(m["pred_ord_score"])
    cls_mean = {c: sum(v) / len(v) for c, v in class_pred_means.items()}

    # Identify quire boundary folios (first/last folio of each quire in folio_records order)
    quire_folios = defaultdict(list)
    for r in cat["folio_records"]:
        quire_folios[r["Q"]].append(r["folio"])
    quire_boundaries = set()
    for q, flist in quire_folios.items():
        if flist:
            quire_boundaries.add(flist[0])
            quire_boundaries.add(flist[-1])

    # Identify section-transition folios (I changes from previous or next folio)
    fol_order = [r["folio"] for r in cat["folio_records"]]
    sec_transitions = set()
    for i, r in enumerate(cat["folio_records"]):
        prev_i = cat["folio_records"][i - 1]["I"] if i > 0 else None
        next_i = cat["folio_records"][i + 1]["I"] if i + 1 < len(cat["folio_records"]) else None
        if (prev_i and prev_i != r["I"]) or (next_i and next_i != r["I"]):
            sec_transitions.add(r["folio"])

    for r in cat["folio_records"]:
        fol = r["folio"]
        if fol not in m3d_by_fol:
            continue
        m = m3d_by_fol[fol]
        tc = m["true_class"]
        resid = m["pred_ord_score"] - cls_mean[tc]
        unified.append({
            "folio": fol,
            "Q": r["Q"],
            "B": r["B"],
            "I": r["I"],
            "H": r["H"],
            "L": r["L"],
            "X": r["X"],
            "layout": r["layout"],
            "l0_lines": r["l0_lines"],
            "lx_lines": r["lx_lines"],
            "rare_signs_n": r["rare_signs_n"],
            "is_quire_boundary": fol in quire_boundaries,
            "is_section_transition": fol in sec_transitions,
            "true_class": tc,
            "true_ord": m["true_ord_mean"],
            "pred_ord": m["pred_ord_score"],
            "resid_from_class": round(resid, 4),
        })

    # 1. Cross-section & Quire functional profile
    by_section = defaultdict(list)
    by_quire = defaultdict(list)
    for u in unified:
        by_section[u["I"]].append(u)
        by_quire[u["Q"]].append(u)

    sec_summary = {}
    for sec, lst in sorted(by_section.items()):
        sec_summary[sec] = {
            "n_folios": len(lst),
            "hands": sorted({x["H"] for x in lst if x["H"] != "?"}),
            "mean_true_ord": round(sum(x["true_ord"] for x in lst) / len(lst), 3),
            "mean_pred_ord": round(sum(x["pred_ord"] for x in lst) / len(lst), 3),
            "n_marginal_or_X": sum(1 for x in lst if x["l0_lines"] > 0 or x["lx_lines"] > 0 or x["X"]),
            "total_rare_signs": sum(x["rare_signs_n"] for x in lst),
        }

    # 2. Top Functional Anomalies (Prose/Mixed folios with highest positive residual -> "label-like writing";
    #    and Diagram/Mixed folios with most negative residual -> "prose-like writing")
    non_diag = [u for u in unified if u["true_class"] in (0, 1)]
    top_label_like_prose = sorted(non_diag, key=lambda x: -x["pred_ord"])[:15]
    pure_prose = [u for u in unified if u["true_class"] == 0]
    top_label_like_pure_prose = sorted(pure_prose, key=lambda x: -x["pred_ord"])[:12]

    diag_or_mixed = [u for u in unified if u["true_class"] in (1, 2)]
    top_prose_like_diag = sorted(diag_or_mixed, key=lambda x: x["resid_from_class"])[:10]

    # 3. Structural Seams Test: Do marginal/X/L0>=4/rare-sign/top-anomalous folios cluster at quire boundaries or section transitions?
    special_fols = {u["folio"] for u in unified if (u["I"] == "T" or u["X"] or u["l0_lines"] >= 4 or u["rare_signs_n"] >= 2)}
    n_tot = len(unified)
    n_spec = len(special_fols)
    n_qb = sum(1 for u in unified if u["is_quire_boundary"])
    n_st = sum(1 for u in unified if u["is_section_transition"])
    spec_in_qb = sum(1 for u in unified if u["folio"] in special_fols and u["is_quire_boundary"])
    spec_in_st = sum(1 for u in unified if u["folio"] in special_fols and u["is_section_transition"])

    # Also check top-15 label-like non-diagram folios in quire boundaries / section transitions / L0 / X
    top15_qb = sum(1 for u in top_label_like_prose if u["is_quire_boundary"])
    top15_st = sum(1 for u in top_label_like_prose if u["is_section_transition"])
    top15_hands = Counter(u["H"] for u in top_label_like_prose)
    top15_secs = Counter(u["I"] for u in top_label_like_prose)

    # 4. Distant-section recurring structure: compare the 3 "apparatus/marginal index" folios (f49v, f66r, f76r)
    #    and the "label-like prose" folios (f58r/v, f99v, etc.)
    bridge_folios = [u for u in unified if u["folio"] in ("f49v", "f57v", "f58r", "f58v", "f66r", "f75v", "f76r", "f99v", "f116v")]

    out = {
        "n_unified_folios": n_tot,
        "class_pred_means": {str(k): round(v, 4) for k, v in cls_mean.items()},
        "section_functional_map": sec_summary,
        "top15_label_like_non_diagram_folios": top_label_like_prose,
        "top12_label_like_pure_prose_folios": top_label_like_pure_prose,
        "top10_prose_like_diagram_or_mixed_folios": top_prose_like_diag,
        "seams_enrichment": {
            "n_special_folios_T_X_L0ge4_rarege2": n_spec,
            "special_in_quire_boundary": f"{spec_in_qb}/{n_spec} ({round(100*spec_in_qb/n_spec,1)}%) vs base {n_qb}/{n_tot} ({round(100*n_qb/n_tot,1)}%)",
            "special_in_section_transition": f"{spec_in_st}/{n_spec} ({round(100*spec_in_st/n_spec,1)}%) vs base {n_st}/{n_tot} ({round(100*n_st/n_tot,1)}%)",
            "top15_label_like_in_quire_boundary": f"{top15_qb}/15",
            "top15_label_like_in_section_transition": f"{top15_st}/15",
            "top15_hands": dict(top15_hands),
            "top15_sections": dict(top15_secs),
        },
        "key_bridge_and_anomalous_folios": bridge_folios,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== 1. SECTION FUNCTIONAL MAP ===")
    for sec, info in sec_summary.items():
        print(f"  I={sec:2s} (n={info['n_folios']:3d}, H={info['hands']}): true_ord={info['mean_true_ord']:.3f} | pred_ord={info['mean_pred_ord']:.3f} | marg/X={info['n_marginal_or_X']:2d} | rare={info['total_rare_signs']}")

    print("\n=== 2. TOP 10 LABEL-LIKE NON-DIAGRAM FOLIOS (Highest pred_ord among class 0/1) ===")
    for u in top_label_like_prose[:10]:
        print(f"  {u['folio']:6s} (Q={u['Q']} H={u['H']} I={u['I']} cls={u['true_class']}): pred={u['pred_ord']:.3f} (resid={u['resid_from_class']:+.3f}) | L0={u['l0_lines']} X={u['X']} qb={u['is_quire_boundary']} st={u['is_section_transition']}")

    print("\n=== 3. TOP 8 LABEL-LIKE PURE PROSE FOLIOS (cls == 0) ===")
    for u in top_label_like_pure_prose[:8]:
        print(f"  {u['folio']:6s} (Q={u['Q']} H={u['H']} I={u['I']}): pred={u['pred_ord']:.3f} | qb={u['is_quire_boundary']} st={u['is_section_transition']} rare={u['rare_signs_n']}")

    print("\n=== 4. SEAMS ENRICHMENT & KEY BRIDGE FOLIOS ===")
    print(" ", out["seams_enrichment"])
    for u in bridge_folios:
        print(f"  {u['folio']:6s} (Q={u['Q']} B={u['B']} H={u['H']} I={u['I']} cls={u['true_class']}): true={u['true_ord']:.2f}, pred={u['pred_ord']:.3f}, L0={u['l0_lines']}, X={u['X']}, rare={u['rare_signs_n']}, qb={u['is_quire_boundary']}, st={u['is_section_transition']}")


if __name__ == "__main__":
    main()
