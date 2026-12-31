import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
CAT_PATH = "/home/antigravity/btcoelho/voynich-f57v-f66r-codicology/results/codex_structural_catalog.json"
M3D_PATH = "/home/antigravity/btcoelho/voynich-f57v-f66r-codicology/results/mod3d_final_audit.json"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod6_marginal_conventions.json"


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
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                headers[fol] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                is_p_start = "<%>" in text
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                rare_signs[fol] += len(re.findall(r"@\d+;", text_nc))
                raw_toks = [t for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [clean_word(t) for t in raw_toks]
                toks = [t for t in toks if t]
                folios[fol].append({
                    "line": lnum,
                    "lt": lt,
                    "raw_ltype": ltype,
                    "is_para_start": is_p_start,
                    "tokens": toks,
                })
    return headers, folios, rare_signs


def cosine(c1, c2):
    keys = set(c1) | set(c2)
    num = sum(c1[k] * c2[k] for k in keys)
    d1 = math.sqrt(sum(v * v for v in c1.values()))
    d2 = math.sqrt(sum(v * v for v in c2.values()))
    return round(num / (d1 * d2), 4) if d1 and d2 else 0.0


def folio_metrics(fol, lines, hdr, m3d_rec, rare_n):
    p_lines = [x for x in lines if x["lt"].startswith("P")]
    l0_lines = [x for x in lines if x["lt"] == "L0"]
    l_other_lines = [x for x in lines if x["lt"].startswith("L") and x["lt"] != "L0"]
    l0_single = [x["tokens"][0] for x in l0_lines if len(x["tokens"]) == 1 and len(x["tokens"][0]) <= 2]
    n_p = len(p_lines)
    n_p_toks = sum(len(x["tokens"]) for x in p_lines)
    n_para = sum(1 for x in p_lines if x["is_para_start"])
    return {
        "folio": fol,
        "Q": hdr.get("Q", ""),
        "B": hdr.get("B", ""),
        "H": hdr.get("H", ""),
        "I": hdr.get("I", ""),
        "X": hdr.get("X", ""),
        "has_X": bool(hdr.get("X", "")),
        "n_prose_lines": n_p,
        "n_prose_tokens": n_p_toks,
        "n_paragraphs": n_para,
        "mean_words_per_prose_line": round(n_p_toks / n_p, 2) if n_p else 0.0,
        "n_L0_total": len(l0_lines),
        "n_L0_single": len(l0_single),
        "ratio_L0_single_to_prose": round(len(l0_single) / n_p, 3) if n_p else 0.0,
        "n_L_other": len(l_other_lines),
        "rare_signs_n": rare_n,
        "pred_ord_score": round(m3d_rec["pred_ord_score"], 4) if m3d_rec else None,
        "l0_single_counter": Counter(l0_single),
    }


def summarize_group(recs):
    if not recs:
        return {"n": 0}
    n = len(recs)
    preds = [r["pred_ord_score"] for r in recs if r["pred_ord_score"] is not None]
    return {
        "n": n,
        "mean_prose_lines": round(sum(r["n_prose_lines"] for r in recs) / n, 2),
        "mean_words_per_prose_line": round(sum(r["mean_words_per_prose_line"] for r in recs) / n, 2),
        "mean_paragraphs": round(sum(r["n_paragraphs"] for r in recs) / n, 2),
        "mean_L0_single": round(sum(r["n_L0_single"] for r in recs) / n, 2),
        "pct_has_X": round(100 * sum(1 for r in recs if r["has_X"]) / n, 1),
        "pct_has_rare_signs": round(100 * sum(1 for r in recs if r["rare_signs_n"] > 0) / n, 1),
        "mean_rare_signs": round(sum(r["rare_signs_n"] for r in recs) / n, 2),
        "mean_pred_ord": round(sum(preds) / len(preds), 4) if preds else None,
    }


def main():
    random.seed(42)
    headers, folios, rare_signs = parse_zl(ZL_PATH)
    cat = json.load(open(CAT_PATH))
    m3d = json.load(open(M3D_PATH))
    m3d_by_fol = {x["folio"]: x for x in m3d["task4_whole_folio_audit"]["all_224_folio_predictions"]}
    all_224 = sorted(m3d_by_fol.keys())

    metrics = {}
    for fol in all_224:
        metrics[fol] = folio_metrics(fol, folios[fol], headers.get(fol, {}), m3d_by_fol.get(fol), rare_signs.get(fol, 0))

    # =========================================================================
    # PART 1: CONFIRMATORY MATCHED CONTROLS ON THE 3 DISCOVERY CASES
    # =========================================================================
    discovery_cases = ["f49v", "f76r", "f66r"]
    matched_results = {}
    for fol in discovery_cases:
        c = metrics[fol]
        # Tier 1: Same Quire + Same Hand + Prose >= 10 (excluding discovery cases)
        t1 = [
            r for f, r in metrics.items()
            if f not in discovery_cases and r["Q"] == c["Q"] and r["H"] == c["H"] and r["n_prose_lines"] >= 10
        ]
        # Tier 2: Same Hand + Same Section + Prose >= 10 (excluding discovery cases)
        t2 = [
            r for f, r in metrics.items()
            if f not in discovery_cases and r["H"] == c["H"] and r["I"] == c["I"] and r["n_prose_lines"] >= 10
        ]
        # Tier 3: Same Hand (any section) + Prose >= 10 (excluding discovery cases)
        t3 = [
            r for f, r in metrics.items()
            if f not in discovery_cases and r["H"] == c["H"] and r["n_prose_lines"] >= 10
        ]
        # Compute percentile / z-like comparison within Tier 2 (or Tier 3 if Tier 2 empty)
        ref = t2 if len(t2) >= 3 else t3
        matched_results[fol] = {
            "case": {k: v for k, v in c.items() if k != "l0_single_counter"},
            "tier1_same_Q_H_prose": summarize_group(t1),
            "tier2_same_H_I_prose": summarize_group(t2),
            "tier3_same_H_prose": summarize_group(t3),
            "delta_vs_ref": {
                "ref_used": "tier2_same_H_I" if len(t2) >= 3 else "tier3_same_H",
                "ref_n": len(ref),
                "delta_prose_lines": round(c["n_prose_lines"] - summarize_group(ref)["mean_prose_lines"], 2),
                "delta_words_per_line": round(c["mean_words_per_prose_line"] - summarize_group(ref)["mean_words_per_prose_line"], 2),
                "delta_pred_ord": round(c["pred_ord_score"] - summarize_group(ref)["mean_pred_ord"], 4),
            }
        }

    # =========================================================================
    # PART 2: PRE-REGISTERED OUT-OF-SAMPLE VALIDATION ON REMAINING 221 FOLIOS
    # Pre-registered inclusion criteria (fixed BEFORE scanning):
    #   Criterion A: n_prose_lines >= 15 (continuous running prose body)
    #   Criterion B: n_L0_single >= 5 (isolated 1-2 char L0 marginal glyph column)
    # =========================================================================
    validation_pool = [r for f, r in metrics.items() if f not in discovery_cases]
    selected_oos = sorted(
        [r for r in validation_pool if r["n_prose_lines"] >= 15 and r["n_L0_single"] >= 5],
        key=lambda x: -x["n_L0_single"]
    )
    # Also record near-misses (n_prose_lines >= 15 and 1 <= n_L0_single < 5) and low-prose L0_single >= 5
    near_miss_prose = sorted(
        [r for r in validation_pool if r["n_prose_lines"] >= 15 and 1 <= r["n_L0_single"] < 5],
        key=lambda x: -x["n_L0_single"]
    )
    low_prose_l0 = sorted(
        [r for r in validation_pool if r["n_prose_lines"] < 15 and r["n_L0_single"] >= 5],
        key=lambda x: -x["n_L0_single"]
    )

    # Pooled L0 single-glyph profile from discovery set (f49v, f76r, f66r)
    disc_l0_pool = Counter()
    for fol in discovery_cases:
        disc_l0_pool.update(metrics[fol]["l0_single_counter"])

    # For each OOS selected folio, compare against its own same-Hand (prose >= 15) control
    oos_comparisons = []
    for r in selected_oos:
        ctrl = [
            x for x in validation_pool
            if x["folio"] != r["folio"] and x["H"] == r["H"] and x["n_prose_lines"] >= 15 and x["n_L0_single"] == 0
        ]
        if not ctrl:
            ctrl = [
                x for x in validation_pool
                if x["folio"] != r["folio"] and x["n_prose_lines"] >= 15 and x["n_L0_single"] == 0
            ]
        cs = summarize_group(ctrl)
        oos_comparisons.append({
            "folio": r["folio"],
            "Q": r["Q"], "H": r["H"], "I": r["I"], "X": r["X"],
            "n_prose_lines": r["n_prose_lines"],
            "mean_words_per_prose_line": r["mean_words_per_prose_line"],
            "n_paragraphs": r["n_paragraphs"],
            "n_L0_single": r["n_L0_single"],
            "ratio_L0_single_to_prose": r["ratio_L0_single_to_prose"],
            "rare_signs_n": r["rare_signs_n"],
            "pred_ord_score": r["pred_ord_score"],
            "cosine_to_discovery_L0": cosine(r["l0_single_counter"], disc_l0_pool),
            "top_L0_glyphs": r["l0_single_counter"].most_common(6),
            "ctrl_same_H_prose15_noL0_n": cs["n"],
            "ctrl_mean_prose_lines": cs["mean_prose_lines"],
            "ctrl_mean_words_per_line": cs["mean_words_per_prose_line"],
            "ctrl_pct_has_X": cs["pct_has_X"],
            "ctrl_pct_has_rare": cs["pct_has_rare_signs"],
            "ctrl_mean_pred_ord": cs["mean_pred_ord"],
        })

    # Global OOS confirmatory test: selected_oos vs all other prose >= 15 folios (n_L0_single == 0)
    non_l0_prose15 = [r for r in validation_pool if r["n_prose_lines"] >= 15 and r["n_L0_single"] == 0]

    # Permutation test on OOS selected vs non_l0_prose15 (if selected_oos non-empty)
    perm_p = {}
    if selected_oos:
        k = len(selected_oos)
        pool_all = selected_oos + non_l0_prose15
        obs_wpl = sum(r["mean_words_per_prose_line"] for r in selected_oos) / k
        obs_x = sum(1 for r in selected_oos if r["has_X"]) / k
        obs_rare = sum(1 for r in selected_oos if r["rare_signs_n"] > 0) / k
        obs_pred = sum(r["pred_ord_score"] for r in selected_oos) / k
        n_perm = 2000
        ge_wpl = ge_x = ge_rare = le_pred = 0
        for _ in range(n_perm):
            samp = random.sample(pool_all, k)
            if sum(r["mean_words_per_prose_line"] for r in samp) / k >= obs_wpl:
                ge_wpl += 1
            if sum(1 for r in samp if r["has_X"]) / k >= obs_x:
                ge_x += 1
            if sum(1 for r in samp if r["rare_signs_n"] > 0) / k >= obs_rare:
                ge_rare += 1
            if sum(r["pred_ord_score"] for r in samp) / k <= obs_pred:
                le_pred += 1
        perm_p = {
            "n_perm": n_perm,
            "p_words_per_line_ge": round(ge_wpl / n_perm, 4),
            "p_has_X_ge": round(ge_x / n_perm, 4),
            "p_has_rare_ge": round(ge_rare / n_perm, 4),
            "p_pred_ord_le": round(le_pred / n_perm, 4),
        }

    out = {
        "part1_matched_controls_discovery": matched_results,
        "part2_preregistered_oos_validation": {
            "criteria": "n_prose_lines >= 15 AND n_L0_single >= 5 (excluding f49v, f76r, f66r)",
            "n_validation_pool": len(validation_pool),
            "n_selected_oos": len(selected_oos),
            "selected_oos_folios": oos_comparisons,
            "selected_oos_summary": summarize_group(selected_oos),
            "control_prose15_noL0_summary": summarize_group(non_l0_prose15),
            "permutation_tests_oos_vs_ctrl": perm_p,
            "near_miss_prose15_L0_1to4_n": len(near_miss_prose),
            "near_miss_prose15_L0_1to4_folios": [
                {
                    "folio": r["folio"], "Q": r["Q"], "H": r["H"], "I": r["I"], "X": r["X"],
                    "n_prose_lines": r["n_prose_lines"], "n_L0_single": r["n_L0_single"],
                    "rare_signs_n": r["rare_signs_n"], "pred_ord_score": r["pred_ord_score"],
                }
                for r in near_miss_prose
            ],
            "low_prose_lt15_L0_ge5_n": len(low_prose_l0),
            "low_prose_lt15_L0_ge5_folios": [
                {
                    "folio": r["folio"], "Q": r["Q"], "H": r["H"], "I": r["I"], "X": r["X"],
                    "n_prose_lines": r["n_prose_lines"], "n_L0_single": r["n_L0_single"],
                    "rare_signs_n": r["rare_signs_n"], "pred_ord_score": r["pred_ord_score"],
                }
                for r in low_prose_l0
            ],
        }
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== PART 1: MATCHED CONTROLS FOR DISCOVERY SET ===")
    for fol in discovery_cases:
        mr = matched_results[fol]
        print(f"{fol}: delta vs {mr['delta_vs_ref']['ref_used']} (n={mr['delta_vs_ref']['ref_n']}):", mr["delta_vs_ref"])
        print("   Tier1 (same Q+H):", mr["tier1_same_Q_H_prose"])

    print("\n=== PART 2: PRE-REGISTERED OOS VALIDATION (n_prose >= 15 & n_L0_single >= 5) ===")
    print(f"Selected OOS: n={len(selected_oos)} | Near-miss (1-4): n={len(near_miss_prose)} | Low-prose L0>=5: n={len(low_prose_l0)}")
    print("OOS summary:", out["part2_preregistered_oos_validation"]["selected_oos_summary"])
    print("Ctrl (prose>=15, L0_single==0) summary:", out["part2_preregistered_oos_validation"]["control_prose15_noL0_summary"])
    print("Perm p-values:", perm_p)
    for x in oos_comparisons:
        print(f"  OOS {x['folio']} (Q={x['Q']}, H={x['H']}, I={x['I']}, X={x['X']}): prose={x['n_prose_lines']}, wpl={x['mean_words_per_prose_line']}, L0s={x['n_L0_single']}, rare={x['rare_signs_n']}, pred={x['pred_ord_score']}, cos={x['cosine_to_discovery_L0']} | ctrl_wpl={x['ctrl_mean_words_per_line']}, ctrl_pred={x['ctrl_mean_pred_ord']}")
    print("\nNear-miss (prose>=15, L0_single 1..4):", [(r["folio"], r["Q"], r["H"], r["I"], r["X"], r["n_L0_single"], r["rare_signs_n"], r["pred_ord_score"]) for r in near_miss_prose])
    print("Low-prose (prose<15, L0_single>=5):", [(r["folio"], r["Q"], r["H"], r["I"], r["X"], r["n_prose_lines"], r["n_L0_single"], r["rare_signs_n"]) for r in low_prose_l0])


if __name__ == "__main__":
    main()
