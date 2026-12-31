import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
CAT_PATH = "/home/antigravity/btcoelho/voynich-f57v-f66r-codicology/results/codex_structural_catalog.json"
M3D_PATH = "/home/antigravity/btcoelho/voynich-f57v-f66r-codicology/results/mod3d_final_audit.json"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod6b_opening_organization.json"


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path):
    headers = {}
    folios = defaultdict(list)
    folio_order = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                headers[fol] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                folio_order.append(fol)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                is_p_start = "<%>" in text
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                folios[fol].append({
                    "line": lnum,
                    "lt": lt,
                    "is_para_start": is_p_start,
                    "tokens": toks,
                })
    return folio_order, headers, folios


def cosine(c1, c2):
    keys = set(c1) | set(c2)
    num = sum(c1[k] * c2[k] for k in keys)
    d1 = math.sqrt(sum(v * v for v in c1.values()))
    d2 = math.sqrt(sum(v * v for v in c2.values()))
    return round(num / (d1 * d2), 4) if d1 and d2 else 0.0


def jaccard(s1, s2):
    if not s1 and not s2:
        return 0.0
    u = len(s1 | s2)
    return round(len(s1 & s2) / u, 4) if u else 0.0


def folio_profile(fol, lines, hdr, m3d_rec):
    max_line = max((x["line"] for x in lines), default=1)
    p_lines = [x for x in lines if x["lt"].startswith("P")]
    l0_lines = [x for x in lines if x["lt"] == "L0"]
    l0_single_items = [
        (x["line"], round(x["line"] / max_line, 3), x["tokens"][0])
        for x in l0_lines if len(x["tokens"]) == 1 and len(x["tokens"][0]) <= 2
    ]
    # Isolated 1-2 char tokens in any non-prose locus (L*, C*, R*)
    nonp_single = []
    for x in lines:
        if not x["lt"].startswith("P"):
            for t in x["tokens"]:
                if len(t) <= 2:
                    nonp_single.append((x["line"], round(x["line"] / max_line, 3), t))

    p_toks = [t for x in p_lines for t in x["tokens"]]
    p_starts_para = p_lines[0]["is_para_start"] if p_lines else None
    l0_norm_ys = [y for _, y, _ in l0_single_items]

    return {
        "folio": fol,
        "Q": hdr.get("Q", ""),
        "B": hdr.get("B", ""),
        "H": hdr.get("H", ""),
        "I": hdr.get("I", ""),
        "L": hdr.get("L", ""),
        "X": hdr.get("X", ""),
        "max_line": max_line,
        "n_prose_lines": len(p_lines),
        "n_prose_tokens": len(p_toks),
        "mean_wpl": round(len(p_toks) / len(p_lines), 2) if p_lines else 0.0,
        "prose_starts_para": p_starts_para,
        "prose_counter": Counter(p_toks),
        "prose_types": set(p_toks),
        "n_L0_total": len(l0_lines),
        "n_L0_single": len(l0_single_items),
        "l0_single_items": l0_single_items,
        "l0_single_counter": Counter(t for _, _, t in l0_single_items),
        "l0_norm_y_mean": round(sum(l0_norm_ys) / len(l0_norm_ys), 3) if l0_norm_ys else None,
        "l0_norm_y_span": [min(l0_norm_ys), max(l0_norm_ys)] if l0_norm_ys else None,
        "n_nonp_single": len(nonp_single),
        "nonp_single_counter": Counter(t for _, _, t in nonp_single),
        "pred_ord": round(m3d_rec["pred_ord_score"], 4) if m3d_rec else None,
    }


def analyze_opening(a, b, kind="consecutive"):
    same_Q = (a["Q"] == b["Q"])
    same_H = (a["H"] == b["H"])
    same_I = (a["I"] == b["I"])
    same_L = (a["L"] == b["L"])
    prose_jac = jaccard(a["prose_types"], b["prose_types"])
    prose_cos = cosine(a["prose_counter"], b["prose_counter"])
    l0_cos = cosine(a["l0_single_counter"], b["l0_single_counter"])
    l0_jac = jaccard(set(a["l0_single_counter"]), set(b["l0_single_counter"]))
    nonp_cos = cosine(a["nonp_single_counter"], b["nonp_single_counter"])
    nonp_jac = jaccard(set(a["nonp_single_counter"]), set(b["nonp_single_counter"]))
    pred_diff = round(abs(b["pred_ord"] - a["pred_ord"]), 4) if (a["pred_ord"] is not None and b["pred_ord"] is not None) else None

    # Columnar line-number / normalized-y correspondence if both have L0_single
    col_corr = None
    if a["l0_single_items"] and b["l0_single_items"]:
        ya = [y for _, y, _ in a["l0_single_items"]]
        yb = [y for _, y, _ in b["l0_single_items"]]
        la = [ln for ln, _, _ in a["l0_single_items"]]
        lb = [ln for ln, _, _ in b["l0_single_items"]]
        col_corr = {
            "left_lines": la,
            "right_lines": lb,
            "left_y_range": [min(ya), max(ya)],
            "right_y_range": [min(yb), max(yb)],
            "y_range_overlap": round(max(0.0, min(max(ya), max(yb)) - max(min(ya), min(yb))), 3),
        }

    return {
        "opening": f"{a['folio']}–{b['folio']}",
        "kind": kind,
        "left": a["folio"], "right": b["folio"],
        "Q_pair": f"{a['Q']}/{b['Q']}", "same_Q": same_Q,
        "H_pair": f"{a['H']}/{b['H']}", "same_H": same_H,
        "I_pair": f"{a['I']}/{b['I']}", "same_I": same_I,
        "L_pair": f"{a['L']}/{b['L']}", "same_L": same_L,
        "left_prose_lines": a["n_prose_lines"], "right_prose_lines": b["n_prose_lines"],
        "left_wpl": a["mean_wpl"], "right_wpl": b["mean_wpl"],
        "right_starts_para": b["prose_starts_para"],
        "prose_jaccard": prose_jac,
        "prose_cosine": prose_cos,
        "pred_ord_pair": [a["pred_ord"], b["pred_ord"]],
        "pred_ord_abs_diff": pred_diff,
        "left_L0_single": a["n_L0_single"], "right_L0_single": b["n_L0_single"],
        "left_L0_total": a["n_L0_total"], "right_L0_total": b["n_L0_total"],
        "L0_single_cosine": l0_cos, "L0_single_jaccard": l0_jac,
        "left_nonp_single": a["n_nonp_single"], "right_nonp_single": b["n_nonp_single"],
        "nonp_single_cosine": nonp_cos, "nonp_single_jaccard": nonp_jac,
        "columnar_correspondence": col_corr,
    }


def summarize_openings(ops):
    if not ops:
        return {"n": 0}
    n = len(ops)
    p_jacs = [o["prose_jaccard"] for o in ops if o["left_prose_lines"] > 0 and o["right_prose_lines"] > 0]
    p_coss = [o["prose_cosine"] for o in ops if o["left_prose_lines"] > 0 and o["right_prose_lines"] > 0]
    p_diffs = [o["pred_ord_abs_diff"] for o in ops if o["pred_ord_abs_diff"] is not None]
    r_para = [o["right_starts_para"] for o in ops if o["right_starts_para"] is not None]
    return {
        "n": n,
        "n_with_prose_both_sides": len(p_jacs),
        "mean_prose_jaccard": round(sum(p_jacs) / len(p_jacs), 4) if p_jacs else None,
        "mean_prose_cosine": round(sum(p_coss) / len(p_coss), 4) if p_coss else None,
        "mean_pred_ord_abs_diff": round(sum(p_diffs) / len(p_diffs), 4) if p_diffs else None,
        "pct_right_starts_para": round(100 * sum(1 for x in r_para if x) / len(r_para), 1) if r_para else None,
    }


def main():
    random.seed(42)
    folio_order, headers, folios = parse_zl(ZL_PATH)
    m3d = json.load(open(M3D_PATH))
    m3d_by_fol = {x["folio"]: x for x in m3d["task4_whole_folio_audit"]["all_224_folio_predictions"]}

    profs = {}
    for fol in folio_order:
        profs[fol] = folio_profile(fol, folios[fol], headers.get(fol, {}), m3d_by_fol.get(fol))

    # Build ALL consecutive (verso, recto) openings
    openings = []
    for i in range(len(folio_order) - 1):
        fa, fb = folio_order[i], folio_order[i + 1]
        if "v" in fa and "r" in fb:
            openings.append(analyze_opening(profs[fa], profs[fb], kind="consecutive"))

    # Add f57v-f66r physical bifolium diptych
    diptych_57_66 = analyze_opening(profs["f57v"], profs["f66r"], kind="physical_diptych_Q8_B1")

    # 1. Test non-random co-occurrence of L0_single >= 5 across ALL consecutive openings
    n_ops = len(openings)
    both_l0 = [o for o in openings if o["left_L0_single"] >= 5 and o["right_L0_single"] >= 5]
    left_only_l0 = [o for o in openings if o["left_L0_single"] >= 5 and o["right_L0_single"] < 5]
    right_only_l0 = [o for o in openings if o["left_L0_single"] < 5 and o["right_L0_single"] >= 5]

    # Permutation test: shuffle right-side pages across all 100 consecutive openings (and within same-Q openings)
    left_flags = [o["left_L0_single"] >= 5 for o in openings]
    right_flags = [o["right_L0_single"] >= 5 for o in openings]
    obs_both = sum(1 for a, b in zip(left_flags, right_flags) if a and b)
    n_perm = 10000
    ge_both_all = 0
    for _ in range(n_perm):
        rf = right_flags[:]
        random.shuffle(rf)
        if sum(1 for a, b in zip(left_flags, rf) if a and b) >= obs_both:
            ge_both_all += 1

    # Within Quire M (H=2) consecutive openings: how many openings, and probability f75v & f76r face each other
    qm_ops = [o for o in openings if o["Q_pair"] == "M/M"]
    qm_left_flags = [o["left_L0_single"] >= 5 for o in qm_ops]
    qm_right_flags = [o["right_L0_single"] >= 5 for o in qm_ops]
    # Exact probability in Q=M: 1 left page out of len(qm_ops) and 1 right page out of len(qm_ops) match = 1 / len(qm_ops)
    p_qm_exact = round(1 / len(qm_ops), 4) if qm_ops else None

    # Same test for nonp_single >= 5 (isolated 1-2 char tokens in any non-prose locus)
    both_nonp = [o for o in openings if o["left_nonp_single"] >= 5 and o["right_nonp_single"] >= 5]
    np_left = [o["left_nonp_single"] >= 5 for o in openings]
    np_right = [o["right_nonp_single"] >= 5 for o in openings]
    obs_both_np = sum(1 for a, b in zip(np_left, np_right) if a and b)
    ge_both_np = 0
    for _ in range(n_perm):
        rf = np_right[:]
        random.shuffle(rf)
        if sum(1 for a, b in zip(np_left, rf) if a and b) >= obs_both_np:
            ge_both_np += 1

    # 2. Key openings & other marginal openings
    key_names = ["f75v–f76r", "f49v–f50r", "f65v–f66r", "f68v1–f69r"]
    other_marginal_ops = [
        o for o in openings
        if o["opening"] not in key_names and (o["left_L0_total"] > 0 or o["right_L0_total"] > 0 or o["left_nonp_single"] >= 3 or o["right_nonp_single"] >= 3)
    ]

    # 3. Matched control openings (same H_pair, same I_pair where available, prose on both sides, no L0_single)
    def matched_controls(target):
        # Tier 1: same H_pair and same I_pair and prose both sides, no L0_single
        c1 = [
            o for o in openings
            if o["opening"] != target["opening"]
            and o["H_pair"] == target["H_pair"]
            and o["I_pair"] == target["I_pair"]
            and o["left_prose_lines"] > 0 and o["right_prose_lines"] > 0
            and o["left_L0_single"] == 0 and o["right_L0_single"] == 0
        ]
        # Tier 2: same H_pair and prose both sides, no L0_single
        c2 = [
            o for o in openings
            if o["opening"] != target["opening"]
            and o["H_pair"] == target["H_pair"]
            and o["left_prose_lines"] > 0 and o["right_prose_lines"] > 0
            and o["left_L0_single"] == 0 and o["right_L0_single"] == 0
        ]
        return {"tier1_same_H_I": summarize_openings(c1), "tier2_same_H": summarize_openings(c2)}

    op_by_name = {o["opening"]: o for o in openings}
    key_comparisons = {}
    for kn in key_names:
        o = op_by_name[kn]
        key_comparisons[kn] = {
            "opening_data": o,
            "matched_controls": matched_controls(o),
        }
    key_comparisons["f57v–f66r"] = {
        "opening_data": diptych_57_66,
        "matched_controls": matched_controls(diptych_57_66),
    }

    # Global baseline across all same-Q consecutive prose openings vs cross-Q prose openings
    same_q_prose = [o for o in openings if o["same_Q"] and o["left_prose_lines"] > 0 and o["right_prose_lines"] > 0]
    diff_q_prose = [o for o in openings if not o["same_Q"] and o["left_prose_lines"] > 0 and o["right_prose_lines"] > 0]

    # Repertoire cosine permutation test for f75v-f76r and f57v-f66r vs random pairs of L0/nonp-bearing folios
    nonp5_fols = [f for f, p in profs.items() if p["n_nonp_single"] >= 5]
    pair_cosines = []
    for i in range(len(nonp5_fols)):
        for j in range(i + 1, len(nonp5_fols)):
            pair_cosines.append(cosine(profs[nonp5_fols[i]]["nonp_single_counter"], profs[nonp5_fols[j]]["nonp_single_counter"]))

    out = {
        "universe": {
            "total_consecutive_openings": n_ops,
            "same_Q_openings": sum(1 for o in openings if o["same_Q"]),
            "cross_Q_openings": sum(1 for o in openings if not o["same_Q"]),
            "same_Q_prose_baseline": summarize_openings(same_q_prose),
            "cross_Q_prose_baseline": summarize_openings(diff_q_prose),
        },
        "cooccurrence_tests": {
            "L0_single_ge5": {
                "both_sides": [o["opening"] for o in both_l0],
                "left_only": [o["opening"] for o in left_only_l0],
                "right_only": [o["opening"] for o in right_only_l0],
                "p_perm_all_100_openings": round(ge_both_all / n_perm, 4),
                "quire_M_n_openings": len(qm_ops),
                "p_exact_within_quire_M": p_qm_exact,
            },
            "any_nonp_single_ge5": {
                "n_both_sides": len(both_nonp),
                "both_sides": [(o["opening"], o["left_nonp_single"], o["right_nonp_single"], o["nonp_single_cosine"]) for o in both_nonp],
                "p_perm_all_100_openings": round(ge_both_np / n_perm, 4),
            },
        },
        "key_openings_vs_matched_controls": key_comparisons,
        "other_marginal_or_isolated_openings_n": len(other_marginal_ops),
        "other_marginal_or_isolated_openings": other_marginal_ops,
        "nonp_ge5_all_pairs_cosine_baseline": {
            "n_folios_nonp_ge5": len(nonp5_fols),
            "n_pairs": len(pair_cosines),
            "mean_cosine": round(sum(pair_cosines) / len(pair_cosines), 4) if pair_cosines else None,
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== UNIVERSE & BASELINES ===")
    print("Total consecutive openings:", n_ops, "| same_Q:", out["universe"]["same_Q_openings"], "| cross_Q:", out["universe"]["cross_Q_openings"])
    print("Same-Q prose baseline:", out["universe"]["same_Q_prose_baseline"])
    print("Cross-Q prose baseline:", out["universe"]["cross_Q_prose_baseline"])

    print("\n=== CO-OCCURRENCE TESTS ===")
    print("L0_single >= 5:", out["cooccurrence_tests"]["L0_single_ge5"])
    print("Any non-prose single >= 5:", out["cooccurrence_tests"]["any_nonp_single_ge5"])
    print("Non-prose single >= 5 all-pairs mean cosine:", out["nonp_ge5_all_pairs_cosine_baseline"])

    print("\n=== KEY OPENINGS VS MATCHED CONTROLS ===")
    for k, v in key_comparisons.items():
        o = v["opening_data"]
        print(f"\n[{k}] ({o['kind']}): Q={o['Q_pair']} H={o['H_pair']} I={o['I_pair']} | prose_lines=({o['left_prose_lines']},{o['right_prose_lines']}) wpl=({o['left_wpl']},{o['right_wpl']}) R_para={o['right_starts_para']}")
        print(f"   prose_jac={o['prose_jaccard']} prose_cos={o['prose_cosine']} | pred_ord={o['pred_ord_pair']} (diff={o['pred_ord_abs_diff']})")
        print(f"   L0_single=({o['left_L0_single']},{o['right_L0_single']}) cos={o['L0_single_cosine']} jac={o['L0_single_jaccard']} | nonp_single=({o['left_nonp_single']},{o['right_nonp_single']}) nonp_cos={o['nonp_single_cosine']}")
        if o["columnar_correspondence"]:
            print(f"   columnar_corr: {o['columnar_correspondence']}")
        print(f"   matched_controls: {v['matched_controls']}")

    print(f"\nOther openings with L0 or nonp_single >= 3: n={len(other_marginal_ops)}")


if __name__ == "__main__":
    main()
