import json
import math
import random
import re
from collections import Counter

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/exp7_results.json"

M15_WORDS = [
    "rary", "rals", "qor", "dary", "ykeol",
    "saly", "salf", "fary", "qotesy", "ykaly",
    "doly", "saiin", "qokal", "qolsa", "raral"
]
M15_SET = set(M15_WORDS)


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path):
    headers = {}
    folios = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                hdr = m_hdr.group(2)
                meta = dict(re.findall(r"\$([A-Z])=([^\s>]+)", hdr))
                headers[fol] = meta
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                text_nc = re.sub(r"<!.*?>", "", text)
                raw_toks = [t for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [clean_word(t) for t in raw_toks]
                toks = [t for t in toks if t]
                folios.setdefault(fol, []).append({
                    "line": lnum,
                    "locus_type": ltype,
                    "tokens": toks,
                })
    return headers, folios


def profile(toks, corpus_counts):
    n = len(toks)
    if n == 0:
        return None
    return {
        "n": n,
        "no_chsh_pct": round(100 * sum(1 for t in toks if "ch" not in t and "sh" not in t) / n, 2),
        "ary_aly_oly_pct": round(100 * sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n, 2),
        "r_pct": round(100 * sum(1 for t in toks if t.startswith("r")) / n, 2),
        "q_pct": round(100 * sum(1 for t in toks if t.startswith("q")) / n, 2),
        "hapax_pct": round(100 * sum(1 for t in toks if corpus_counts[t] == 1) / n, 2),
    }


def main():
    random.seed(42)
    headers, folios = parse_zl(ZL_PATH)

    # Corpus-wide word counts
    corpus_counts = Counter()
    fol_tokens = {}
    for fol, lines in folios.items():
        toks = []
        for x in lines:
            toks.extend(x["tokens"])
            corpus_counts.update(x["tokens"])
        if toks:
            fol_tokens[fol] = toks

    # Exclude f66r.1-15 from f66r body for comparison
    fol_body_tokens = {}
    for fol, lines in folios.items():
        toks = []
        for x in lines:
            if fol == "f66r" and 1 <= x["line"] <= 15:
                continue
            toks.extend(x["tokens"])
        if toks:
            fol_body_tokens[fol] = toks

    # --- 7A: Hand 5 signature across all Hand 5 folios & labels ---
    h5_folios = sorted([fol for fol, m in headers.items() if m.get("H") == "5"])
    h5_folio_profiles = []
    h5_all_prose = []
    h5_all_labels = []
    for fol in h5_folios:
        lines = folios.get(fol, [])
        prose = []
        lbls = []
        for x in lines:
            if fol == "f66r" and 1 <= x["line"] <= 15:
                continue
            if "P" in x["locus_type"]:
                prose.extend(x["tokens"])
                h5_all_prose.extend(x["tokens"])
            elif "L" in x["locus_type"]:
                lbls.extend(x["tokens"])
                h5_all_labels.extend(x["tokens"])
        p_prof = profile(prose, corpus_counts)
        if p_prof:
            h5_folio_profiles.append({
                "folio": fol,
                "Q": headers[fol].get("Q", "?"),
                "I": headers[fol].get("I", "?"),
                "prose_profile": p_prof,
                "n_label_tokens": len(lbls),
                "label_tokens_sample": lbls[:10],
            })

    # Also check rolling 15-word windows across ALL Hand 5 prose to see if ANY 15-word slice matches f66r.1-15
    h5_win_max_ary = 0.0
    h5_win_max_r = 0.0
    h5_win_zero_chsh_and_ary40 = 0
    h5_total_windows = max(0, len(h5_all_prose) - 14)
    for i in range(h5_total_windows):
        w = h5_all_prose[i:i + 15]
        no_chsh = sum(1 for t in w if "ch" not in t and "sh" not in t) / 15.0
        ary = sum(1 for t in w if t.endswith(("ary", "aly", "oly"))) / 15.0
        r_r = sum(1 for t in w if t.startswith("r")) / 15.0
        if ary > h5_win_max_ary:
            h5_win_max_ary = ary
        if r_r > h5_win_max_r:
            h5_win_max_r = r_r
        if no_chsh == 1.0 and ary >= 0.40:
            h5_win_zero_chsh_and_ary40 += 1

    res_7A = {
        "f66r_m15_profile": profile(M15_WORDS, corpus_counts),
        "h5_n_folios": len(h5_folios),
        "h5_folios_list": h5_folios,
        "h5_all_prose_profile": profile(h5_all_prose, corpus_counts),
        "h5_all_other_labels_profile": profile(h5_all_labels, corpus_counts),
        "h5_rolling_15w_windows": {
            "total_windows": h5_total_windows,
            "max_ary_aly_oly_pct": round(100 * h5_win_max_ary, 2),
            "max_r_pct": round(100 * h5_win_max_r, 2),
            "windows_100pct_no_chsh_AND_40pct_ary": h5_win_zero_chsh_and_ary40,
        },
        "h5_per_folio": h5_folio_profiles,
    }

    # --- 7B: Systematic lexical transformations between f58r/v and the 10 unshared M15 words ---
    f58_types = set(fol_body_tokens["f58r"]) | set(fol_body_tokens["f58v"])
    unshared_m15 = [w for w in M15_WORDS if w not in f58_types]

    def find_transforms(w, target_set):
        hits = []
        # 1. Strip 1-char prefix (e.g. r-ary -> ary)
        if len(w) > 2 and w[1:] in target_set:
            hits.append(f"strip_prefix({w[0]}-) -> {w[1:]}")
        # 2. Strip -y suffix (dary -> dar, doly -> dol, saly -> sal)
        if w.endswith("y") and w[:-1] in target_set:
            hits.append(f"strip_suffix(-y) -> {w[:-1]}")
        # 3. Swap initial y <-> o (ykeol -> okeol, ykaly -> okaly)
        if w.startswith("y") and ("o" + w[1:]) in target_set:
            hits.append(f"y->o -> {'o' + w[1:]}")
        if w.startswith("o") and ("y" + w[1:]) in target_set:
            hits.append(f"o->y -> {'y' + w[1:]}")
        # 4. Swap r <-> l anywhere (dary <-> daly, saly <-> sary)
        for i, ch in enumerate(w):
            if ch == "r":
                cand = w[:i] + "l" + w[i + 1:]
                if cand in target_set:
                    hits.append(f"r->l -> {cand}")
            elif ch == "l":
                cand = w[:i] + "r" + w[i + 1:]
                if cand in target_set:
                    hits.append(f"l->r -> {cand}")
        # 5. Swap initial consonant (dary -> sary/kary, doly -> qoly/loly, etc.)
        for c in "qdtkpsylor":
            cand = c + w[1:]
            if cand != w and cand in target_set:
                hits.append(f"init({w[0]}->{c}) -> {cand}")
        # 6. Strip last char (rals -> ral, salf -> sal)
        if len(w) > 2 and w[:-1] in target_set and not w.endswith("y"):
            hits.append(f"strip_last(-{w[-1]}) -> {w[:-1]}")
        return hits

    transforms_f58 = {w: find_transforms(w, f58_types) for w in unshared_m15}
    # Compare transform hit rate on f58r/v against other $I=S folio pairs of ~750 tokens
    stars_fols = sorted([fol for fol, m in headers.items() if m.get("I") == "S" and fol not in ("f58r", "f58v")])
    other_s_pair_counts = []
    for i in range(0, len(stars_fols) - 1, 2):
        f1, f2 = stars_fols[i], stars_fols[i + 1]
        tset = set(fol_body_tokens[f1]) | set(fol_body_tokens[f2])
        cnt = sum(1 for w in unshared_m15 if find_transforms(w, tset))
        other_s_pair_counts.append({"pair": f"{f1}+{f2}", "n_tokens": len(fol_body_tokens[f1]) + len(fol_body_tokens[f2]), "transform_hits": cnt})

    res_7B = {
        "unshared_in_f58rv": unshared_m15,
        "f58rv_transform_hits_n": sum(1 for v in transforms_f58.values() if v),
        "f58rv_transforms": transforms_f58,
        "other_I_S_pairs": other_s_pair_counts,
    }

    # --- 7C: Cross-hand IDF overlap across ALL quires ---
    df = Counter()
    for fol, toks in fol_body_tokens.items():
        for w in set(toks):
            df[w] += 1
    N_fols = len(fol_body_tokens)
    idf = {w: math.log(N_fols / df[w]) for w in df}
    fol_types = {fol: set(toks) for fol, toks in fol_body_tokens.items()}

    # For every quire, find all pairs of folios (A, B) with H_A != H_B and n >= 50
    quire_folios = {}
    for fol, toks in fol_body_tokens.items():
        if len(toks) >= 50:
            q = headers.get(fol, {}).get("Q", "?")
            quire_folios.setdefault(q, []).append(fol)

    cross_hand_pairs = []
    for q, flist in sorted(quire_folios.items()):
        for i in range(len(flist)):
            for j in range(i + 1, len(flist)):
                fa, fb = flist[i], flist[j]
                ha, hb = headers[fa].get("H", "?"), headers[fb].get("H", "?")
                if ha != hb and ha != "?" and hb != "?":
                    ov = fol_types[fa] & fol_types[fb]
                    idf_ov = sum(idf[w] for w in ov)
                    # Normalized by geometric mean of log(n)
                    idf_jaccard = idf_ov / (sum(idf[w] for w in (fol_types[fa] | fol_types[fb])))
                    cross_hand_pairs.append({
                        "Q": q,
                        "fa": fa, "Ha": ha, "na": len(fol_body_tokens[fa]),
                        "fb": fb, "Hb": hb, "nb": len(fol_body_tokens[fb]),
                        "shared_types": len(ov),
                        "idf_sum": round(idf_ov, 2),
                        "idf_jaccard": round(idf_jaccard, 4),
                    })
    cross_hand_pairs.sort(key=lambda x: (-x["idf_jaccard"], -x["idf_sum"]))

    # --- 7D: Control with real 15-word lists from different hands & folios ---
    # Sample 50 contiguous 15-word slices from each Hand (1, 2, 3, 4, 5)
    hand_slices = {h: [] for h in ("1", "2", "3", "4", "5")}
    for fol, lines in folios.items():
        h = headers.get(fol, {}).get("H", "?")
        q = headers.get(fol, {}).get("Q", "?")
        if h not in hand_slices or q == "?":
            continue
        toks = fol_body_tokens.get(fol, [])
        if len(toks) >= 30:
            for start in range(0, len(toks) - 14, 15):
                hand_slices[h].append((fol, q, h, toks[start:start + 15]))

    cand_folios = [fol for fol, toks in fol_body_tokens.items() if len(toks) >= 50]
    fol_ary = {
        fol: 100.0 * sum(1 for t in fol_body_tokens[fol] if t.endswith(("ary", "aly", "oly"))) / len(fol_body_tokens[fol])
        for fol in cand_folios
    }

    res_7D = {}
    for h in ("1", "2", "3", "4", "5"):
        pool = hand_slices[h]
        samp = random.sample(pool, min(50, len(pool)))
        same_q = 0
        same_q_diff_h = 0
        same_q_diff_h_ary7 = 0
        ge_idf_12 = 0
        all_cond = 0
        for s_fol, s_q, s_h, words in samp:
            wset = set(words)
            best_sc = -1.0
            best_fol = None
            for cfol in cand_folios:
                if cfol == s_fol:
                    continue
                ov = wset & fol_types[cfol]
                sc = sum(idf.get(w, 0.0) for w in ov)
                if sc > best_sc:
                    best_sc = sc
                    best_fol = cfol
            bq = headers.get(best_fol, {}).get("Q", "?")
            bh = headers.get(best_fol, {}).get("H", "?")
            bary = fol_ary[best_fol]
            if bq == s_q:
                same_q += 1
                if bh != s_h:
                    same_q_diff_h += 1
                    if bary >= 7.0:
                        same_q_diff_h_ary7 += 1
                        if best_sc >= 12.164:
                            all_cond += 1
            if best_sc >= 12.164:
                ge_idf_12 += 1
        res_7D[f"Hand_{h}"] = {
            "n_lists": len(samp),
            "best_same_quire": same_q,
            "best_same_quire_diff_hand": same_q_diff_h,
            "best_same_quire_diff_hand_ary7": same_q_diff_h_ary7,
            "best_ge_idf_12.164": ge_idf_12,
            "best_all_4_criteria": all_cond,
        }

    out = {
        "7A_hand5_signature": res_7A,
        "7B_lexical_transforms": res_7B,
        "7C_cross_hand_quire_pairs_top15": cross_hand_pairs[:15],
        "7C_total_cross_hand_pairs": len(cross_hand_pairs),
        "7D_15w_slice_controls_by_hand": res_7D,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== 7A: HAND 5 SIGNATURE ===")
    print("  f66r.1-15      :", res_7A["f66r_m15_profile"])
    print("  H5 all prose   :", res_7A["h5_all_prose_profile"])
    print("  H5 other labels:", res_7A["h5_all_other_labels_profile"])
    print("  H5 rolling 15w :", res_7A["h5_rolling_15w_windows"])
    for fp in h5_folio_profiles:
        p = fp["prose_profile"]
        print(f"    {fp['folio']:5s} (Q={fp['Q']} I={fp['I']} n={p['n']:3d}): no_chsh={p['no_chsh_pct']:5.2f}%, ary={p['ary_aly_oly_pct']:5.2f}%, r-={p['r_pct']:4.2f}%, q-={p['q_pct']:5.2f}%, hapax={p['hapax_pct']:5.2f}%")

    print("\n=== 7B: LEXICAL TRANSFORMS (10 UNSHARED WORDS -> f58r/v) ===")
    print(f"  f58r/v hits: {res_7B['f58rv_transform_hits_n']}/10")
    for w, hs in transforms_f58.items():
        print(f"    {w:8s}: {hs}")
    print("  Other $I=S pairs:", other_s_pair_counts)

    print(f"\n=== 7C: CROSS-HAND PAIRS IN SAME QUIRE (total={len(cross_hand_pairs)}) ===")
    for r in cross_hand_pairs[:10]:
        print(f"  Q={r['Q']}: {r['fa']}(H{r['Ha']}) <-> {r['fb']}(H{r['Hb']}) | shared={r['shared_types']}, idf_sum={r['idf_sum']}, idf_jacc={r['idf_jaccard']}")

    print("\n=== 7D: 15-WORD LIST CONTROLS BY HAND ===")
    for k, v in res_7D.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
