import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
M3D_PATH = "/home/antigravity/btcoelho/voynich-f57v-f66r-codicology/results/mod3d_final_audit.json"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod7_integrated_documentary_test.json"


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path):
    headers = {}
    folios = defaultdict(list)
    rare_signs = defaultdict(int)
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
                rare_signs[fol] += len(re.findall(r"@\d+;", text_nc))
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                folios[fol].append({
                    "line": lnum,
                    "lt": lt,
                    "is_para_start": is_p_start,
                    "tokens": toks,
                })
    return folio_order, headers, folios, rare_signs


def auc_score(y_true, y_score):
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def main():
    random.seed(42)
    folio_order, headers, folios, rare_signs = parse_zl(ZL_PATH)
    m3d = json.load(open(M3D_PATH))
    m3d_by_fol = {x["folio"]: x for x in m3d["task4_whole_folio_audit"]["all_224_folio_predictions"]}

    recs = {}
    for fol in folio_order:
        hdr = headers.get(fol, {})
        lines = folios[fol]
        p_lines = [x for x in lines if x["lt"].startswith("P")]
        p_toks = [t for x in p_lines for t in x["tokens"]]
        n_para = sum(1 for x in p_lines if x["is_para_start"])
        nonp_lines = [x for x in lines if not x["lt"].startswith("P")]
        nonp_toks = [t for x in nonp_lines for t in x["tokens"]]
        nonp_12 = [t for t in nonp_toks if len(t) <= 2]
        nonp_1 = [t for t in nonp_12 if len(t) == 1]
        l0_lines = [x for x in lines if x["lt"] == "L0"]
        l0_single = [(x["line"], x["tokens"][0]) for x in l0_lines if len(x["tokens"]) == 1 and len(x["tokens"][0]) <= 2]
        other_l = [x for x in lines if x["lt"].startswith("L") and x["lt"] != "L0"]
        ring_cr = [x for x in lines if x["lt"].startswith(("C", "R"))]
        recs[fol] = {
            "folio": fol,
            "Q": hdr.get("Q", ""), "H": hdr.get("H", ""), "I": hdr.get("I", ""), "X": hdr.get("X", ""),
            "has_X": bool(hdr.get("X", "")),
            "rare_signs_n": rare_signs.get(fol, 0),
            "n_prose_lines": len(p_lines),
            "n_prose_tokens": len(p_toks),
            "n_paragraphs": n_para,
            "mean_wpl": round(len(p_toks) / len(p_lines), 2) if p_lines else 0.0,
            "n_nonp_tokens": len(nonp_toks),
            "mean_nonp_len": round(sum(len(t) for t in nonp_toks) / len(nonp_toks), 2) if nonp_toks else None,
            "n_nonp_12": len(nonp_12),
            "pct_1char_of_12": round(100 * len(nonp_1) / len(nonp_12), 1) if nonp_12 else None,
            "n_L0_single": len(l0_single),
            "l0_single_seq": l0_single,
            "n_other_L": len(other_l),
            "n_ring_CR": len(ring_cr),
            "pred_ord": round(m3d_by_fol[fol]["pred_ord_score"], 4) if fol in m3d_by_fol else None,
        }

    # =========================================================================
    # COMPONENT 1: BLIND PREDICTION (TRAINED/DEFINED ONLY ON {f49v, f66r, f76r})
    # =========================================================================
    train_3 = ["f49v", "f66r", "f76r"]
    # Fixed documentary rules derived strictly from min/bounds of {f49v, f66r, f76r}:
    #   Rule Doc-Strict: n_prose_lines >= 25 AND has_X AND rare_signs_n >= 1 AND n_other_L <= 1
    #   Rule Doc-Relaxed (prose+no-diagram): n_prose_lines >= 25 AND n_other_L <= 1 AND n_ring_CR == 0
    # Continuous documentary score (0-4 points, blind to L0/1-char):
    #   +1 if n_prose_lines >= 25; +1 if has_X; +1 if rare_signs_n >= 1; +1 if (n_other_L <= 1 and n_ring_CR == 0)
    held_out_all = [recs[f] for f in folio_order if f not in train_3]

    # Evaluate on ALL held-out folios that have >= 1 isolated 1-2 char sign (n_nonp_12 >= 1)
    # Target: is_1char_dominant (pct_1char_of_12 >= 50.0 vs < 50.0)
    ho_with_12 = [r for r in held_out_all if r["n_nonp_12"] >= 1]
    y_1ch = [1 if r["pct_1char_of_12"] >= 50.0 else 0 for r in ho_with_12]
    doc_scores_12 = [
        (1 if r["n_prose_lines"] >= 25 else 0)
        + (1 if r["has_X"] else 0)
        + (1 if r["rare_signs_n"] >= 1 else 0)
        + (1 if (r["n_other_L"] <= 1 and r["n_ring_CR"] == 0) else 0)
        for r in ho_with_12
    ]
    # Also test Rule Doc-Strict across ALL 223 held-out folios predicting n_L0_single >= 5
    strict_preds = [
        r["folio"] for r in held_out_all
        if r["n_prose_lines"] >= 25 and r["has_X"] and r["rare_signs_n"] >= 1 and r["n_other_L"] <= 1
    ]
    score_ge3_preds = [
        (r["folio"], r["Q"], r["H"], r["I"], r["n_prose_lines"], r["has_X"], r["rare_signs_n"], r["n_L0_single"], r["n_nonp_12"], r["pct_1char_of_12"])
        for r in held_out_all
        if ((1 if r["n_prose_lines"] >= 25 else 0) + (1 if r["has_X"] else 0) + (1 if r["rare_signs_n"] >= 1 else 0) + (1 if (r["n_other_L"] <= 1 and r["n_ring_CR"] == 0) else 0)) >= 3
    ]

    # Reverse blind test: Using ONLY sign length (pct_1char_of_12 >= 80%, min of {f49v,f66r,f76r} is 93.3%)
    # on ho_with_12 (n_nonp_12 >= 3 to avoid 1-token noise), predict extensive prose (n_prose_lines >= 20)
    ho_ge3_12 = [r for r in held_out_all if r["n_nonp_12"] >= 3]
    y_ext_prose = [1 if r["n_prose_lines"] >= 20 else 0 for r in ho_ge3_12]
    s_pct1ch = [r["pct_1char_of_12"] for r in ho_ge3_12]
    auc_rev = auc_score(y_ext_prose, s_pct1ch)
    pred_pos_rev = [r for r in ho_ge3_12 if r["pct_1char_of_12"] >= 80.0]
    tp_rev = sum(1 for r in pred_pos_rev if r["n_prose_lines"] >= 20)

    comp1 = {
        "training_folios": train_3,
        "held_out_total": len(held_out_all),
        "forward_doc_to_1char_on_ho_with_12": {
            "n_folios": len(ho_with_12),
            "n_1char_dominant_ge50": sum(y_1ch),
            "auc_doc_score_4pt": auc_score(y_1ch, doc_scores_12),
            "doc_strict_4of4_matches_in_all_223": strict_preds,
            "doc_score_ge3_matches_in_all_223_n": len(score_ge3_preds),
            "doc_score_ge3_matches": score_ge3_preds,
        },
        "reverse_1char_to_ext_prose_on_ho_ge3_12": {
            "n_folios": len(ho_ge3_12),
            "n_ext_prose_ge20": sum(y_ext_prose),
            "auc_pct_1char": auc_rev,
            "rule_pct1ch_ge80_predicted": [(r["folio"], r["I"], r["n_prose_lines"], r["n_nonp_12"], r["pct_1char_of_12"]) for r in pred_pos_rev],
            "precision": round(tp_rev / len(pred_pos_rev), 4) if pred_pos_rev else None,
        },
    }

    # =========================================================================
    # COMPONENT 2: FUNCTION CONTROLS (4 CLASSES)
    # =========================================================================
    c_ext_prose = [r for r in recs.values() if r["n_prose_lines"] >= 20 and r["n_nonp_12"] == 0 and r["n_other_L"] == 0 and r["n_ring_CR"] == 0]
    c_balneo = [r for r in recs.values() if r["I"] == "B" and r["n_other_L"] > 0 and r["folio"] != "f75v"]
    c_diag = [r for r in recs.values() if r["I"] in ("A", "C", "Z") and r["n_ring_CR"] > 0]
    c_marginal = [recs[f] for f in ["f49v", "f66r", "f76r"]]

    def summarize_class(lst):
        n = len(lst)
        preds = [r["pred_ord"] for r in lst if r["pred_ord"] is not None]
        p1ch = [r["pct_1char_of_12"] for r in lst if r["pct_1char_of_12"] is not None]
        mlen = [r["mean_nonp_len"] for r in lst if r["mean_nonp_len"] is not None]
        return {
            "n": n,
            "mean_prose_lines": round(sum(r["n_prose_lines"] for r in lst) / n, 1),
            "mean_wpl": round(sum(r["mean_wpl"] for r in lst) / n, 2),
            "mean_paragraphs": round(sum(r["n_paragraphs"] for r in lst) / n, 2),
            "pct_has_X": round(100 * sum(1 for r in lst if r["has_X"]) / n, 1),
            "mean_rare_signs": round(sum(r["rare_signs_n"] for r in lst) / n, 2),
            "mean_pred_ord": round(sum(preds) / len(preds), 4) if preds else None,
            "n_with_12_tokens": len(p1ch),
            "mean_pct_1char_of_12": round(sum(p1ch) / len(p1ch), 1) if p1ch else None,
            "mean_nonp_token_len": round(sum(mlen) / len(mlen), 2) if mlen else None,
        }

    comp2 = {
        "Class1_Pure_Extensive_Prose": summarize_class(c_ext_prose),
        "Class2_Balneological_Labels_excl_f75v": summarize_class(c_balneo),
        "Class3_Diagrammatic_Rings_Labels": summarize_class(c_diag),
        "Class4_Marginal_Apparatus_3": summarize_class(c_marginal),
        "f75v_hybrid": summarize_class([recs["f75v"]]),
    }

    # =========================================================================
    # COMPONENT 3: SPATIAL & SEQUENTIAL ANALYSIS OF 1-CHAR SIGNS
    # =========================================================================
    spatial = {}
    for fol in ["f49v", "f66r", "f76r", "f75v"]:
        seq_items = recs[fol]["l0_single_seq"]
        lnums = [ln for ln, _ in seq_items]
        glyphs = [g for _, g in seq_items]
        deltas = [lnums[i + 1] - lnums[i] for i in range(len(lnums) - 1)]
        contiguous_steps = sum(1 for d in deltas if d == 1)
        adj_repeats = sum(1 for i in range(len(glyphs) - 1) if glyphs[i] == glyphs[i + 1])
        # Permutation test for adjacent repeats (is sequence clustered or dispersed vs random order?)
        n_perm = 5000
        ge_rep = le_rep = 0
        mean_perm_rep = 0.0
        for _ in range(n_perm):
            sh = glyphs[:]
            random.shuffle(sh)
            rep = sum(1 for i in range(len(sh) - 1) if sh[i] == sh[i + 1])
            mean_perm_rep += rep
            if rep >= adj_repeats:
                ge_rep += 1
            if rep <= adj_repeats:
                le_rep += 1
        mean_perm_rep /= n_perm

        # Also check autocorrelation at lag 1..3 (exact glyph match)
        lag_matches = {}
        for lag in (1, 2, 3):
            if len(glyphs) > lag:
                obs = sum(1 for i in range(len(glyphs) - lag) if glyphs[i] == glyphs[i + lag])
                lag_matches[f"lag_{lag}"] = f"{obs}/{len(glyphs) - lag}"

        spatial[fol] = {
            "n_L0_single": len(seq_items),
            "n_prose_lines": recs[fol]["n_prose_lines"],
            "n_paragraphs": recs[fol]["n_paragraphs"],
            "line_range": [min(lnums), max(lnums)],
            "mean_line_step": round(sum(deltas) / len(deltas), 2) if deltas else None,
            "contiguous_step1_frac": round(contiguous_steps / len(deltas), 3) if deltas else None,
            "adjacent_repeats_obs": adj_repeats,
            "adjacent_repeats_perm_mean": round(mean_perm_rep, 2),
            "p_adj_rep_ge": round(ge_rep / n_perm, 4),
            "p_adj_rep_le": round(le_rep / n_perm, 4),
            "lag_matches": lag_matches,
            "sequence": glyphs,
        }

    out = {
        "component1_blind_prediction": comp1,
        "component2_function_controls": comp2,
        "component3_spatial_and_sequential": spatial,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== COMPONENT 1: BLIND PREDICTION (TRAINED ON f49v, f66r, f76r) ===")
    print("Forward (doc -> 1-char regime on held-out w/ 1-2 char tokens):", comp1["forward_doc_to_1char_on_ho_with_12"])
    print("Reverse (1-char >= 80% -> extensive prose on held-out w/ >=3 1-2 char tokens):", comp1["reverse_1char_to_ext_prose_on_ho_ge3_12"])

    print("\n=== COMPONENT 2: FUNCTION CONTROLS (4 CLASSES) ===")
    for k, v in comp2.items():
        print(f"  {k}: {v}")

    print("\n=== COMPONENT 3: SPATIAL & SEQUENTIAL ANALYSIS ===")
    for fol, s in spatial.items():
        print(f"  {fol}: n={s['n_L0_single']} lines={s['line_range']} mean_step={s['mean_line_step']} step1_frac={s['contiguous_step1_frac']} adj_rep={s['adjacent_repeats_obs']} (perm_mean={s['adjacent_repeats_perm_mean']}, p_ge={s['p_adj_rep_ge']}, p_le={s['p_adj_rep_le']}) lags={s['lag_matches']}")


if __name__ == "__main__":
    main()
