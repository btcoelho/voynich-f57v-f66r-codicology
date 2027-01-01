import json
import math
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "m21_q8_dependency_correspondence_rings.json")

random.seed(42)


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    return w.replace("-", "").strip()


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
                if fol not in folio_order:
                    folio_order.append(fol)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                is_para_start = ltype.startswith("@") or "<%>" in text
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({
                        "line": lnum,
                        "lt": lt,
                        "is_para_start": is_para_start,
                        "tokens": toks,
                    })
    return headers, folios, folio_order


def main():
    headers, folios, folio_order = parse_zl(ZL_PATH)

    valid_folios = []
    all_prose, all_labels, all_rings = [], [], []
    sec_tokens = defaultdict(list)
    sec_bigrams = defaultdict(list)

    for fol in folio_order:
        if fol not in folios:
            continue
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        valid_folios.append(fol)
        cur_para = None
        for ln in folios[fol]:
            toks = ln["tokens"]
            sec_tokens[sec].extend(toks)
            for i in range(len(toks) - 1):
                sec_bigrams[sec].append((toks[i], toks[i + 1]))
            if ln["lt"].startswith("P"):
                if ln["is_para_start"] or cur_para is None:
                    if cur_para is not None:
                        all_prose.append(cur_para)
                    cur_para = {"folio": fol, "Q": q, "H": h, "I": sec, "tokens": list(toks)}
                else:
                    cur_para["tokens"].extend(toks)
            else:
                if cur_para is not None:
                    all_prose.append(cur_para)
                    cur_para = None
                if ln["lt"].startswith("L"):
                    all_labels.append({"folio": fol, "Q": q, "H": h, "I": sec, "lt": ln["lt"], "tokens": toks})
                elif ln["lt"] in ("Cc", "Cr"):
                    all_rings.append({"folio": fol, "Q": q, "H": h, "I": sec, "lt": ln["lt"], "tokens": toks})
        if cur_para is not None:
            all_prose.append(cur_para)

    # Global token & bigram counts
    global_counts = Counter()
    for sec, toks in sec_tokens.items():
        global_counts.update(toks)
    top200 = {w for w, _ in global_counts.most_common(200)}
    rare_vocab = {w for w, c in global_counts.items() if 2 <= c <= 15 and w not in top200}

    # ---------------------------------------------------------
    # Q8.1: Module Dependency via Rare Tokens & Rare Bigrams
    # ---------------------------------------------------------
    sections = ["H", "P", "A", "C", "Z", "B", "S", "T"]
    sec_rare_sets = {s: {t for t in sec_tokens[s] if t in rare_vocab} for s in sections}
    total_toks_all = sum(len(sec_tokens[s]) for s in sections)

    # Expected overlap under independence (proportional to section token share)
    rare_pair_matrix = {}
    for s1 in sections:
        rare_pair_matrix[s1] = {}
        for s2 in sections:
            if s1 == s2:
                rare_pair_matrix[s1][s2] = {"shared": len(sec_rare_sets[s1]), "oe": 1.0}
                continue
            shared = len(sec_rare_sets[s1] & sec_rare_sets[s2])
            # Hypergeometric-like expectation: for each rare token with global count k >= 2,
            # P(in s1 and in s2) ≈ 1 - (1-p1)^k - (1-p2)^k + (1-p1-p2)^k
            p1 = len(sec_tokens[s1]) / total_toks_all
            p2 = len(sec_tokens[s2]) / total_toks_all
            exp = 0.0
            for w in rare_vocab:
                k = global_counts[w]
                prob = 1.0 - (1.0 - p1) ** k - (1.0 - p2) ** k + (1.0 - p1 - p2) ** k
                exp += max(0.0, prob)
            oe = shared / exp if exp > 0 else 0.0
            rare_pair_matrix[s1][s2] = {"shared": shared, "expected": round(exp, 1), "oe": round(oe, 2)}

    # Rare bigrams (both tokens not in top-100, global bigram count >= 2)
    top100 = {w for w, _ in global_counts.most_common(100)}
    bg_global = Counter()
    for s in sections:
        bg_global.update(sec_bigrams[s])
    rare_bgs = {bg for bg, c in bg_global.items() if c >= 2 and (bg[0] not in top100 or bg[1] not in top100)}
    sec_bg_sets = {s: {bg for bg in sec_bigrams[s] if bg in rare_bgs} for s in sections}
    bg_pair_matrix = {}
    for s1 in sections:
        bg_pair_matrix[s1] = {}
        for s2 in sections:
            if s1 == s2:
                bg_pair_matrix[s1][s2] = len(sec_bg_sets[s1])
            else:
                bg_pair_matrix[s1][s2] = len(sec_bg_sets[s1] & sec_bg_sets[s2])

    # Top shared rare pairs (excluding self)
    top_rare_oe_pairs = []
    for i, s1 in enumerate(sections):
        for s2 in sections[i + 1:]:
            d = rare_pair_matrix[s1][s2]
            top_rare_oe_pairs.append({
                "pair": f"{s1}-{s2}",
                "shared_rare_tokens": d["shared"],
                "expected": d["expected"],
                "oe": d["oe"],
                "shared_rare_bigrams": bg_pair_matrix[s1][s2],
            })
    top_rare_oe_pairs.sort(key=lambda x: -x["oe"])

    # ---------------------------------------------------------
    # Q8.2: Inventory-to-Prose Passage Correspondence (Freq-Matched Permutation)
    # ---------------------------------------------------------
    # Focus on: (1) Labels_H -> Prose_H, Prose_S; (2) Rings_C -> Prose_S, Prose_H; (3) Labels_P -> Prose_P, Prose_S
    prose_tok_counts = Counter(t for p in all_prose for t in p["tokens"])
    # Pool of prose tokens grouped by frequency bin for frequency-matched null sampling
    freq_bins = defaultdict(list)
    for w, c in prose_tok_counts.items():
        b = "f1" if c == 1 else "f2_5" if c <= 5 else "f6_15" if c <= 15 else "f16_50" if c <= 50 else "fgt50"
        freq_bins[b].append(w)

    def freq_bin(w):
        c = prose_tok_counts.get(w, 0)
        if c == 0:
            return None
        return "f1" if c == 1 else "f2_5" if c <= 5 else "f6_15" if c <= 15 else "f16_50" if c <= 50 else "fgt50"

    prose_by_sec = defaultdict(list)
    for p in all_prose:
        prose_by_sec[p["I"]].append({"folio": p["folio"], "vocab": set(p["tokens"])})

    rng = random.Random(42)

    def test_inventory_clustering(inv_tokens, target_sec, n_perm=1000):
        # Use rare/medium inventory tokens that exist in global prose (1 <= prose_count <= 15)
        inv_rare = sorted({t for t in inv_tokens if 1 <= prose_tok_counts.get(t, 0) <= 15})
        if len(inv_rare) < 5:
            return None
        paras = prose_by_sec[target_sec]
        hit_counts = [len(p["vocab"] & set(inv_rare)) for p in paras]
        obs_total_hits = sum(hit_counts)
        obs_paras_ge2 = sum(1 for c in hit_counts if c >= 2)
        obs_max_in_para = max(hit_counts) if hit_counts else 0

        # Frequency-matched null: replace each token in inv_rare with a random prose token from the same freq_bin
        inv_bins = [freq_bin(t) for t in inv_rare]
        perm_totals, perm_ge2, perm_max = [], [], []
        for _ in range(n_perm):
            null_set = {rng.choice(freq_bins[b]) for b in inv_bins}
            hc = [len(p["vocab"] & null_set) for p in paras]
            perm_totals.append(sum(hc))
            perm_ge2.append(sum(1 for c in hc if c >= 2))
            perm_max.append(max(hc) if hc else 0)

        return {
            "n_inv_rare_in_prose_1_15": len(inv_rare),
            "target_prose_sec": target_sec,
            "n_target_paras": len(paras),
            "obs_total_para_hits": obs_total_hits,
            "perm_mean_para_hits": round(sum(perm_totals) / n_perm, 2),
            "perm_p_total_hits": round((sum(1 for x in perm_totals if x >= obs_total_hits) + 1) / (n_perm + 1), 4),
            "obs_paras_ge2_hits": obs_paras_ge2,
            "perm_mean_paras_ge2": round(sum(perm_ge2) / n_perm, 2),
            "perm_p_paras_ge2": round((sum(1 for x in perm_ge2 if x >= obs_paras_ge2) + 1) / (n_perm + 1), 4),
            "obs_max_hits_single_para": obs_max_in_para,
            "perm_mean_max_hits": round(sum(perm_max) / n_perm, 2),
        }

    lbls_by_sec = defaultdict(list)
    for l in all_labels:
        lbls_by_sec[l["I"]].extend(l["tokens"])
    rings_by_sec = defaultdict(list)
    for r in all_rings:
        rings_by_sec[r["I"]].extend(r["tokens"])

    q8_2_tests = {
        "Labels_H_to_Prose_H": test_inventory_clustering(lbls_by_sec["H"], "H"),
        "Labels_H_to_Prose_S": test_inventory_clustering(lbls_by_sec["H"], "S"),
        "Labels_P_to_Prose_P": test_inventory_clustering(lbls_by_sec["P"], "P"),
        "Labels_P_to_Prose_S": test_inventory_clustering(lbls_by_sec["P"], "S"),
        "Rings_C_to_Prose_S": test_inventory_clustering(rings_by_sec["C"], "S"),
        "Rings_C_to_Prose_H": test_inventory_clustering(rings_by_sec["C"], "H"),
        "Rings_C_to_Prose_B": test_inventory_clustering(rings_by_sec["C"], "B"),
        "Rings_Z_to_Prose_S": test_inventory_clustering(rings_by_sec["Z"], "S"),
        "Rings_A_to_Prose_S": test_inventory_clustering(rings_by_sec["A"], "S"),
    }

    # ---------------------------------------------------------
    # Q8.3: Per-Ring & Per-Folio Internal Consistency + Linear Inventory Comparison
    # ---------------------------------------------------------
    rings_non_f57v = [r for r in all_rings if len(r["tokens"]) >= 6 and r["folio"] != "f57v"]
    per_ring_effects = []
    for r in rings_non_f57v:
        toks = r["tokens"]
        nt = len(toks)
        obs_same_o = sum(1 for i in range(nt - 1) if toks[i].startswith("o") == toks[i + 1].startswith("o")) / (nt - 1)
        # Expected analytical P(same o) under random permutation of this ring's tokens:
        no = sum(1 for t in toks if t.startswith("o"))
        n1 = nt - no
        exp_same_o = ((no * (no - 1)) + (n1 * (n1 - 1))) / (nt * (nt - 1))
        delta_o = obs_same_o - exp_same_o

        o_beg2 = sum(1 for t in toks[:2] if t.startswith("o")) / 2.0
        o_int = sum(1 for t in toks[2:-2] if t.startswith("o")) / (nt - 4)
        m_end2 = sum(1 for t in toks[-2:] if t.endswith("m")) / 2.0
        m_int = sum(1 for t in toks[2:-2] if t.endswith("m")) / (nt - 4)

        per_ring_effects.append({
            "folio": r["folio"],
            "I": r["I"],
            "H": r["H"],
            "n_tokens": nt,
            "delta_same_o": round(delta_o, 4),
            "o_open_minus_int": round(o_beg2 - o_int, 4),
            "m_close_minus_int": round(m_end2 - m_int, 4),
        })

    # Aggregate & Leave-top-3-extreme-folios-out jackknife
    deltas = [x["delta_same_o"] for x in per_ring_effects]
    o_opens = [x["o_open_minus_int"] for x in per_ring_effects]
    m_closes = [x["m_close_minus_int"] for x in per_ring_effects]

    # Group by folio
    by_fol_ring = defaultdict(list)
    for x in per_ring_effects:
        by_fol_ring[x["folio"]].append(x)
    fol_means = {f: sum(x["delta_same_o"] for x in xs) / len(xs) for f, xs in by_fol_ring.items()}
    # Remove 3 most negative folios
    sorted_fols = sorted(fol_means.items(), key=lambda kv: kv[1])
    excl3_fols = {f for f, _ in sorted_fols[:3]}
    deltas_excl3 = [x["delta_same_o"] for x in per_ring_effects if x["folio"] not in excl3_fols]

    # By section A, C, Z
    by_sec_ring = {}
    for sec in ("A", "C", "Z"):
        sub = [x for x in per_ring_effects if x["I"] == sec]
        if sub:
            by_sec_ring[sec] = {
                "n_rings": len(sub),
                "mean_delta_same_o": round(sum(x["delta_same_o"] for x in sub) / len(sub), 4),
                "pct_rings_neg_delta_o": round(100 * sum(1 for x in sub if x["delta_same_o"] < 0) / len(sub), 1),
                "mean_o_open_minus_int": round(sum(x["o_open_minus_int"] for x in sub) / len(sub), 4),
                "mean_m_close_minus_int": round(sum(x["m_close_minus_int"] for x in sub) / len(sub), 4),
            }

    # Linear comparator: Starred Recipes prose paragraphs (S, length 15..50w) vs f66r.1-15 vs Rings
    s_short_paras = [p for p in all_prose if p["I"] == "S" and 15 <= len(p["tokens"]) <= 50]
    s_deltas, s_o_opens, s_m_closes = [], [], []
    for p in s_short_paras:
        toks = p["tokens"]
        nt = len(toks)
        obs = sum(1 for i in range(nt - 1) if toks[i].startswith("o") == toks[i + 1].startswith("o")) / (nt - 1)
        no = sum(1 for t in toks if t.startswith("o"))
        n1 = nt - no
        exp = ((no * (no - 1)) + (n1 * (n1 - 1))) / (nt * (nt - 1))
        s_deltas.append(obs - exp)
        s_o_opens.append((sum(1 for t in toks[:2] if t.startswith("o")) / 2.0) - (sum(1 for t in toks[2:-2] if t.startswith("o")) / (nt - 4)))
        s_m_closes.append((sum(1 for t in toks[-2:] if t.endswith("m")) / 2.0) - (sum(1 for t in toks[2:-2] if t.endswith("m")) / (nt - 4)))

    q8_3 = {
        "n_rings_ge6w_excl_f57v": len(per_ring_effects),
        "n_folios": len(by_fol_ring),
        "mean_delta_same_o": round(sum(deltas) / len(deltas), 4),
        "pct_rings_neg_delta_o": round(100 * sum(1 for d in deltas if d < 0) / len(deltas), 1),
        "pct_folios_neg_mean_delta_o": round(100 * sum(1 for v in fol_means.values() if v < 0) / len(fol_means), 1),
        "mean_delta_same_o_excl_top3_folios": round(sum(deltas_excl3) / len(deltas_excl3), 4),
        "top3_most_negative_folios_excluded": [f"{f} ({round(v, 3)})" for f, v in sorted_fols[:3]],
        "mean_o_open_minus_int": round(sum(o_opens) / len(o_opens), 4),
        "pct_rings_pos_o_open": round(100 * sum(1 for v in o_opens if v > 0) / len(o_opens), 1),
        "mean_m_close_minus_int": round(sum(m_closes) / len(m_closes), 4),
        "pct_rings_pos_m_close": round(100 * sum(1 for v in m_closes if v > 0) / len(m_closes), 1),
        "by_section": by_sec_ring,
        "linear_comparator_S_paragraphs_15_50w": {
            "n_paras": len(s_short_paras),
            "mean_delta_same_o": round(sum(s_deltas) / len(s_deltas), 4),
            "pct_neg_delta_o": round(100 * sum(1 for d in s_deltas if d < 0) / len(s_deltas), 1),
            "mean_o_open_minus_int": round(sum(s_o_opens) / len(s_o_opens), 4),
            "mean_m_close_minus_int": round(sum(s_m_closes) / len(s_m_closes), 4),
        },
    }

    out = {
        "experiment": "M21_Q8_Dependency_Correspondence_Rings",
        "Q8_1_module_dependency": {
            "n_rare_vocab_global_2_15_excl_top200": len(rare_vocab),
            "top_rare_oe_pairs": top_rare_oe_pairs[:12],
            "bottom_rare_oe_pairs": top_rare_oe_pairs[-6:],
            "rare_pair_matrix": rare_pair_matrix,
            "rare_bigram_matrix": bg_pair_matrix,
        },
        "Q8_2_inventory_to_prose_correspondence": q8_2_tests,
        "Q8_3_ring_internal_consistency_vs_linear": q8_3,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {OUT_JSON}")
    print("Q8.1 Top Rare O/E Pairs:", json.dumps(top_rare_oe_pairs[:8], indent=2))
    print("Q8.2 Inventory->Prose:", json.dumps({k: v for k, v in q8_2_tests.items() if v}, indent=2))
    print("Q8.3 Rings vs Linear:", json.dumps(q8_3, indent=2))


if __name__ == "__main__":
    main()
