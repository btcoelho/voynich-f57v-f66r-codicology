import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
MOD5_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod5_functional_map.json"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod5b_targeted_checks.json"


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path):
    headers = {}
    folios = defaultdict(list)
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
                raw_toks = [t for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [clean_word(t) for t in raw_toks]
                toks = [t for t in toks if t]
                folios[fol].append({
                    "line": lnum,
                    "lt": lt,
                    "is_para_start": is_p_start,
                    "tokens": toks,
                })
    return headers, folios


def cosine(c1, c2):
    keys = set(c1) | set(c2)
    num = sum(c1[k] * c2[k] for k in keys)
    d1 = math.sqrt(sum(v * v for v in c1.values()))
    d2 = math.sqrt(sum(v * v for v in c2.values()))
    return round(num / (d1 * d2), 4) if d1 and d2 else 0.0


def main():
    random.seed(42)
    headers, folios = parse_zl(ZL_PATH)
    mod5 = json.load(open(MOD5_JSON))

    # Reconstruct full 224-folio table from mod3d + codex_structural_catalog via mod5 or direct
    cat = json.load(open("/home/antigravity/btcoelho/voynich-f57v-f66r-codicology/results/codex_structural_catalog.json"))
    m3d = json.load(open("/home/antigravity/btcoelho/voynich-f57v-f66r-codicology/results/mod3d_final_audit.json"))
    m3d_by_fol = {x["folio"]: x for x in m3d["task4_whole_folio_audit"]["all_224_folio_predictions"]}
    cat_by_fol = {x["folio"]: x for x in cat["folio_records"]}

    # --- CHECK 1: Pharmaceutical (I=P) sensitivity ---
    pharma = sorted([m3d_by_fol[f] for f, r in cat_by_fol.items() if r["I"] == "P" and f in m3d_by_fol], key=lambda x: -x["pred_ord_score"])
    p_scores = [x["pred_ord_score"] for x in pharma]
    p_no_f99v = [x["pred_ord_score"] for x in pharma if x["folio"] != "f99v"]
    p_no_top3 = [x["pred_ord_score"] for x in pharma[3:]]
    p_by_q = {}
    for q in sorted({x["Q"] for x in pharma}):
        sub = [x["pred_ord_score"] for x in pharma if x["Q"] != q]
        q_only = [x["pred_ord_score"] for x in pharma if x["Q"] == q]
        p_by_q[f"drop_Q_{q}"] = round(sum(sub) / len(sub), 4)
        p_by_q[f"only_Q_{q}_n{len(q_only)}"] = round(sum(q_only) / len(q_only), 4)

    # Also check I=P prose-only tokens vs Herbal I=H prose-only tokens
    def prose_morph(fol_list):
        toks = []
        for f in fol_list:
            for ln in folios[f]:
                if ln["lt"].startswith("P"):
                    toks.extend(ln["tokens"])
        n = len(toks)
        return {
            "n_prose_tokens": n,
            "q_pct": round(100 * sum(1 for t in toks if t.startswith("q")) / n, 2),
            "no_chsh_pct": round(100 * sum(1 for t in toks if "ch" not in t and "sh" not in t) / n, 2),
            "ary_pct": round(100 * sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n, 2),
        }

    check1 = {
        "n_folios": len(pharma),
        "all_mean_pred_ord": round(sum(p_scores) / len(p_scores), 4),
        "without_f99v_mean": round(sum(p_no_f99v) / len(p_no_f99v), 4),
        "without_top3_mean": round(sum(p_no_top3) / len(p_no_top3), 4),
        "quire_sensitivity": p_by_q,
        "per_folio_ranked": [(x["folio"], x["Q"], x["true_ord_mean"], x["pred_ord_score"]) for x in pharma],
        "pharma_prose_only_vs_herbal_prose_only": {
            "Pharma_P_prose": prose_morph([x["folio"] for x in pharma]),
            "Herbal_H_prose": prose_morph([f for f, r in cat_by_fol.items() if r["I"] == "H"]),
        },
    }

    # --- CHECK 2: Marginal Apparatus (f49v, f76r, f66r) vs same-Hand/same-Section controls ---
    apparatus_fols = ["f49v", "f76r", "f66r"]
    app_details = {}
    l0_counters = {}
    for fol in apparatus_fols:
        lines = folios[fol]
        p_lines = [x for x in lines if x["lt"].startswith("P")]
        l0_lines = [x for x in lines if x["lt"] == "L0"]
        # For f66r, separate 1-15 (words) and 16-49 (34 single-glyph indices)
        l0_single = [x["tokens"][0] for x in l0_lines if len(x["tokens"]) == 1 and len(x["tokens"][0]) <= 2]
        l0_counters[fol] = Counter(l0_single)
        n_paras = sum(1 for x in p_lines if x["is_para_start"])
        mean_words_per_line = round(sum(len(x["tokens"]) for x in p_lines) / len(p_lines), 2) if p_lines else 0.0
        cat_r = cat_by_fol[fol]
        m3d_r = m3d_by_fol[fol]
        app_details[fol] = {
            "Q": cat_r["Q"], "B": cat_r["B"], "H": cat_r["H"], "I": cat_r["I"], "X": cat_r["X"],
            "n_prose_lines": len(p_lines),
            "n_paragraphs": n_paras,
            "mean_words_per_prose_line": mean_words_per_line,
            "n_L0_total": len(l0_lines),
            "n_L0_single_glyphs": len(l0_single),
            "ratio_L0_single_to_prose_lines": round(len(l0_single) / len(p_lines), 3) if p_lines else 0.0,
            "rare_signs_n": cat_r["rare_signs_n"],
            "pred_ord": m3d_r["pred_ord_score"],
            "top_L0_glyphs": l0_counters[fol].most_common(8),
        }

    l0_similarity = {
        "cosine_f49v_f76r": cosine(l0_counters["f49v"], l0_counters["f76r"]),
        "cosine_f49v_f66r": cosine(l0_counters["f49v"], l0_counters["f66r"]),
        "cosine_f76r_f66r": cosine(l0_counters["f76r"], l0_counters["f66r"]),
        "shared_glyphs_all3": sorted(set(l0_counters["f49v"]) & set(l0_counters["f76r"]) & set(l0_counters["f66r"])),
    }

    # Same-hand controls (H1 in Herbal, H2 in Balneo/Herbal, H5 in Herbal)
    def hand_prose_stats(h, sec=None):
        sub = [f for f, r in cat_by_fol.items() if r["H"] == h and (sec is None or r["I"] == sec) and f not in apparatus_fols and r["prose_tokens"] > 0]
        pl_counts = []
        para_counts = []
        wpl = []
        preds = []
        for f in sub:
            pls = [x for x in folios[f] if x["lt"].startswith("P")]
            if pls:
                pl_counts.append(len(pls))
                para_counts.append(sum(1 for x in pls if x["is_para_start"]))
                wpl.append(sum(len(x["tokens"]) for x in pls) / len(pls))
            if f in m3d_by_fol:
                preds.append(m3d_by_fol[f]["pred_ord_score"])
        return {
            "n_folios": len(sub),
            "mean_prose_lines": round(sum(pl_counts) / len(pl_counts), 1),
            "mean_paragraphs": round(sum(para_counts) / len(para_counts), 2),
            "mean_words_per_line": round(sum(wpl) / len(wpl), 2),
            "mean_pred_ord": round(sum(preds) / len(preds), 3),
        }

    check2 = {
        "apparatus_folios": app_details,
        "L0_glyph_repertoire_similarity": l0_similarity,
        "same_hand_controls": {
            "H1_Herbal_ctrl": hand_prose_stats("1", "H"),
            "H2_Balneo_ctrl": hand_prose_stats("2", "B"),
            "H5_all_ctrl": hand_prose_stats("5", None),
        },
    }

    # --- CHECK 3: Morphological Anomalies in Pure Prose (Top 8 vs Normal Pure Prose) ---
    pure_prose_fols = [x["folio"] for x in m3d_by_fol.values() if x["true_class"] == 0]
    pure_prose_sorted = sorted(pure_prose_fols, key=lambda f: -m3d_by_fol[f]["pred_ord_score"])
    top8_anom = pure_prose_sorted[:8]
    normal_prose = [f for f in pure_prose_fols if m3d_by_fol[f]["pred_ord_score"] < 0.70]

    fol_toks = {}
    for f in pure_prose_fols:
        toks = [t for x in folios[f] if x["lt"].startswith("P") for t in x["tokens"]]
        fol_toks[f] = toks

    # Pairwise Jaccard among top 8 vs 500 random 8-folio samples from pure prose
    def mean_pairwise_jaccard(flist):
        vals = []
        sets = [set(fol_toks[f]) for f in flist]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                u = len(sets[i] | sets[j])
                vals.append(len(sets[i] & sets[j]) / u if u else 0.0)
        return sum(vals) / len(vals)

    obs_jacc = mean_pairwise_jaccard(top8_anom)
    rand_jaccs = [mean_pairwise_jaccard(random.sample(pure_prose_fols, 8)) for _ in range(500)]
    p_jacc = sum(1 for v in rand_jaccs if v >= obs_jacc) / len(rand_jaccs)

    def spatial_profile(flist):
        n_toks = [len(fol_toks[f]) for f in flist]
        n_lines = [len([x for x in folios[f] if x["lt"].startswith("P")]) for f in flist]
        n_paras = [sum(1 for x in folios[f] if x["lt"].startswith("P") and x["is_para_start"]) for f in flist]
        wpl = [nt / nl for nt, nl in zip(n_toks, n_lines)]
        return {
            "n_folios": len(flist),
            "mean_tokens": round(sum(n_toks) / len(flist), 1),
            "mean_lines": round(sum(n_lines) / len(flist), 1),
            "mean_paragraphs": round(sum(n_paras) / len(flist), 2),
            "mean_words_per_line": round(sum(wpl) / len(flist), 2),
        }

    check3 = {
        "top8_anomalous_pure_prose": top8_anom,
        "mean_pairwise_jaccard_top8": round(obs_jacc, 4),
        "random_8folio_jaccard_mean": round(sum(rand_jaccs) / len(rand_jaccs), 4),
        "p_jaccard_ge_obs": round(p_jacc, 4),
        "spatial_top8": spatial_profile(top8_anom),
        "spatial_normal_pred_lt_0.70": spatial_profile(normal_prose),
    }

    out = {"check1_pharma": check1, "check2_marginal_apparatus": check2, "check3_prose_anomalies": check3}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== CHECK 1: PHARMACEUTICAL (I=P) ===")
    print(f"  All (n={check1['n_folios']}): {check1['all_mean_pred_ord']} | No f99v: {check1['without_f99v_mean']} | No top-3: {check1['without_top3_mean']}")
    print("  Quire sensitivity:", check1["quire_sensitivity"])
    print("  Prose-only comparison:", check1["pharma_prose_only_vs_herbal_prose_only"])

    print("\n=== CHECK 2: MARGINAL APPARATUS (f49v, f76r, f66r) ===")
    for fol, d in app_details.items():
        print(f"  {fol}: {d}")
    print("  L0 repertoire similarity:", l0_similarity)
    print("  Same-hand controls:", check2["same_hand_controls"])

    print("\n=== CHECK 3: PURE-PROSE MORPHOLOGICAL ANOMALIES (TOP 8) ===")
    print(" ", check3)


if __name__ == "__main__":
    main()
