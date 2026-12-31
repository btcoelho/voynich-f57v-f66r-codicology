import json
import math
import random
import re
from collections import Counter

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/exp6b_results.json"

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


def lev1(a, b):
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) == 1
    if la > lb:
        a, b = b, a
    # la + 1 == lb
    i = j = diff = 0
    while i < len(a) and j < len(b):
        if a[i] != b[j]:
            diff += 1
            if diff > 1:
                return False
            j += 1
        else:
            i += 1
            j += 1
    return True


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


def main():
    random.seed(42)
    headers, folios = parse_zl(ZL_PATH)

    # Build per-folio token lists (excluding f66r.1-15 from f66r body)
    fol_tokens = {}
    fol_label_tokens = {}
    for fol, lines in folios.items():
        toks = []
        lbl_toks = []
        for x in lines:
            if fol == "f66r" and 1 <= x["line"] <= 15:
                continue
            toks.extend(x["tokens"])
            if "L" in x["locus_type"]:
                lbl_toks.extend(x["tokens"])
        if toks:
            fol_tokens[fol] = toks
        if lbl_toks:
            fol_label_tokens[fol] = lbl_toks

    # Document frequency across all folios
    df = Counter()
    for fol, toks in fol_tokens.items():
        for w in set(toks):
            df[w] += 1
    N_fols = len(fol_tokens)
    idf = {w: math.log(N_fols / df[w]) for w in df}

    # --- 6A: IDF-weighted lexical selection & unshared Lev-1 proximity ---
    fol_types = {fol: set(toks) for fol, toks in fol_tokens.items()}
    unshared_in_f58r = [w for w in M15_WORDS if w not in fol_types["f58r"]]

    scores_6A = []
    for fol, toks in fol_tokens.items():
        n = len(toks)
        if n < 50:
            continue
        tset = fol_types[fol]
        shared = sorted(M15_SET & tset)
        idf_sum = sum(idf.get(w, math.log(N_fols)) for w in shared)
        idf_norm = idf_sum / math.log(n)
        # How many of the 15 M15 words have at least one Lev-1 neighbor in this folio?
        lev1_m15_hits = sum(1 for w in M15_WORDS if any(lev1(w, t) for t in tset))
        # How many of the 10 words unshared with f58r have a Lev-1 neighbor?
        lev1_unshared_hits = sum(1 for w in unshared_in_f58r if any(lev1(w, t) for t in tset))
        ary_pct = 100.0 * sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n
        scores_6A.append({
            "folio": fol,
            "Q": headers.get(fol, {}).get("Q", "?"),
            "I": headers.get(fol, {}).get("I", "?"),
            "H": headers.get(fol, {}).get("H", "?"),
            "n_tokens": n,
            "shared_n": len(shared),
            "shared": shared,
            "idf_sum": round(idf_sum, 3),
            "idf_norm": round(idf_norm, 3),
            "lev1_m15_hits": lev1_m15_hits,
            "lev1_unshared_hits": lev1_unshared_hits,
            "ary_aly_oly_pct": round(ary_pct, 2),
        })

    by_idf_sum = sorted(scores_6A, key=lambda x: (-x["idf_sum"], -x["shared_n"], x["folio"]))
    by_idf_norm = sorted(scores_6A, key=lambda x: (-x["idf_norm"], -x["idf_sum"], x["folio"]))
    by_lev1_m15 = sorted(scores_6A, key=lambda x: (-x["lev1_m15_hits"], -x["idf_sum"], x["folio"]))

    f58r_rank_idf = next(i + 1 for i, x in enumerate(by_idf_sum) if x["folio"] == "f58r")
    f58r_rank_norm = next(i + 1 for i, x in enumerate(by_idf_norm) if x["folio"] == "f58r")
    f58r_rank_lev1 = next(i + 1 for i, x in enumerate(by_lev1_m15) if x["folio"] == "f58r")

    # --- 6B: Neighborhood analysis (Morphological + Syntagmatic inside f58r/v) ---
    # 1. Compare Lev-1 neighbors of the 10 unshared M15 words in f58r vs comparable folios (250 <= n <= 500)
    comp_fols = [x for x in scores_6A if 250 <= x["n_tokens"] <= 500 and x["folio"] != "f58r"]
    comp_lev1_unshared = [x["lev1_unshared_hits"] for x in comp_fols]
    f58r_lev1_unshared = next(x["lev1_unshared_hits"] for x in scores_6A if x["folio"] == "f58r")
    f58v_lev1_unshared = next(x["lev1_unshared_hits"] for x in scores_6A if x["folio"] == "f58v")
    p_lev1_unshared_vs_comp = sum(1 for v in comp_lev1_unshared if v >= f58r_lev1_unshared) / len(comp_lev1_unshared)

    # Which unshared M15 words have Lev-1 neighbors in f58r and f58v?
    f58_lev1_details = {}
    for fol in ("f58r", "f58v"):
        tset = fol_types[fol]
        f58_lev1_details[fol] = {
            w: sorted([t for t in tset if lev1(w, t)])
            for w in M15_WORDS
            if w not in tset
        }

    # 2. Syntagmatic +-2 window around the 17 occurrences of shared M15 words in f58r/v
    win_ary = 0
    win_total = 0
    bg_ary = 0
    bg_total = 0
    for fol in ("f58r", "f58v"):
        for x in folios[fol]:
            toks = x["tokens"]
            L = len(toks)
            hit_idxs = [i for i, t in enumerate(toks) if t in M15_SET]
            win_idxs = set()
            for hi in hit_idxs:
                for j in range(max(0, hi - 2), min(L, hi + 3)):
                    if j != hi:
                        win_idxs.add(j)
            for j, t in enumerate(toks):
                is_ary = t.endswith(("ary", "aly", "oly"))
                if j in win_idxs:
                    win_total += 1
                    if is_ary:
                        win_ary += 1
                elif j not in hit_idxs:
                    bg_total += 1
                    if is_ary:
                        bg_ary += 1

    # --- 6C: Morphological convergence vs divergence ---
    def morph_profile(toks):
        n = len(toks)
        return {
            "n": n,
            "ary_aly_oly_pct": round(100 * sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n, 2),
            "q_pct": round(100 * sum(1 for t in toks if t.startswith("q")) / n, 2),
            "r_pct": round(100 * sum(1 for t in toks if t.startswith("r")) / n, 2),
            "s_pct": round(100 * sum(1 for t in toks if t.startswith("s")) / n, 2),
            "no_chsh_pct": round(100 * sum(1 for t in toks if "ch" not in t and "sh" not in t) / n, 2),
            "mean_len": round(sum(len(t) for t in toks) / n, 2),
        }

    f58_all = fol_tokens["f58r"] + fol_tokens["f58v"]
    f58_ary_toks = [t for t in f58_all if t.endswith(("ary", "aly", "oly"))]
    all_prose_toks = [
        t for fol, lines in folios.items()
        for x in lines if "P" in x["locus_type"]
        for t in x["tokens"]
    ]
    profiles_6C = {
        "f66r_m15": morph_profile(M15_WORDS),
        "f58r": morph_profile(fol_tokens["f58r"]),
        "f58v": morph_profile(fol_tokens["f58v"]),
        "f58rv_ary_subset": morph_profile(f58_ary_toks),
        "Prose_All": morph_profile(all_prose_toks),
    }

    # --- 6D: Global Control ---
    # Part 1: Real short label lists (8 <= n <= 35 tokens) across the codex
    short_lists = [
        (fol, toks) for fol, toks in fol_label_tokens.items()
        if 8 <= len(toks) <= 35 and fol != "f66r"
    ]
    f58r_idf_sum = next(x["idf_sum"] for x in scores_6A if x["folio"] == "f58r")
    real_ctrl_same_quire = 0
    real_ctrl_ge_idf = 0
    real_ctrl_ary7 = 0
    real_ctrl_both_quire_ary7 = 0
    real_ctrl_examples = []
    for lfol, ltoks in short_lists:
        lset = set(ltoks)
        lq = headers.get(lfol, {}).get("Q", "?")
        best = None
        for cand in scores_6A:
            if cand["folio"] == lfol:
                continue
            ov = lset & fol_types[cand["folio"]]
            sc = sum(idf.get(w, math.log(N_fols)) for w in ov)
            if best is None or sc > best["idf_sum"]:
                best = {
                    "list_fol": lfol,
                    "list_Q": lq,
                    "list_n": len(ltoks),
                    "best_fol": cand["folio"],
                    "best_Q": cand["Q"],
                    "best_ary": cand["ary_aly_oly_pct"],
                    "idf_sum": round(sc, 3),
                    "shared_n": len(ov),
                }
        if best["best_Q"] == lq and lq != "?":
            real_ctrl_same_quire += 1
        if best["idf_sum"] >= f58r_idf_sum:
            real_ctrl_ge_idf += 1
        if best["best_ary"] >= 7.0:
            real_ctrl_ary7 += 1
        if best["best_Q"] == lq and lq != "?" and best["best_ary"] >= 7.0:
            real_ctrl_both_quire_ary7 += 1
        real_ctrl_examples.append(best)

    # Part 2: 500 random 15-word lists drawn from corpus label vocabulary
    all_lbl_vocab = [t for fol, toks in fol_label_tokens.items() for t in toks]
    rand_same_quire_H = 0
    rand_ary7 = 0
    rand_both_H_ary7 = 0
    rand_ge_idf = 0
    rand_all3 = 0
    n_rand = 500
    for _ in range(n_rand):
        rset = set(random.sample(all_lbl_vocab, 15))
        best_sc = -1.0
        best_cand = None
        for cand in scores_6A:
            if cand["folio"] == "f66r":
                continue
            ov = rset & fol_types[cand["folio"]]
            sc = sum(idf.get(w, math.log(N_fols)) for w in ov)
            if sc > best_sc:
                best_sc = sc
                best_cand = cand
        in_H = (best_cand["Q"] == "H")
        ary7 = (best_cand["ary_aly_oly_pct"] >= 7.0)
        ge_idf = (best_sc >= f58r_idf_sum)
        if in_H:
            rand_same_quire_H += 1
        if ary7:
            rand_ary7 += 1
        if in_H and ary7:
            rand_both_H_ary7 += 1
        if ge_idf:
            rand_ge_idf += 1
        if in_H and ary7 and ge_idf:
            rand_all3 += 1

    out = {
        "6A_top10_by_idf_sum": by_idf_sum[:10],
        "6A_top10_by_idf_norm": by_idf_norm[:10],
        "6A_top10_by_lev1_m15": by_lev1_m15[:10],
        "6A_f58r_ranks": {
            "total_folios_ge50": len(scores_6A),
            "rank_idf_sum": f58r_rank_idf,
            "rank_idf_norm": f58r_rank_norm,
            "rank_lev1_m15": f58r_rank_lev1,
        },
        "6B_neighborhood": {
            "f58r_lev1_unshared_hits": f58r_lev1_unshared,
            "f58v_lev1_unshared_hits": f58v_lev1_unshared,
            "comp_folios_n": len(comp_fols),
            "comp_lev1_unshared_mean": round(sum(comp_lev1_unshared) / len(comp_lev1_unshared), 2),
            "p_lev1_unshared_vs_comp": round(p_lev1_unshared_vs_comp, 4),
            "f58_lev1_details": f58_lev1_details,
            "syntagmatic_window_ary_pct": round(100 * win_ary / win_total, 2) if win_total else 0,
            "syntagmatic_bg_ary_pct": round(100 * bg_ary / bg_total, 2) if bg_total else 0,
            "syntagmatic_counts": {"win_ary": win_ary, "win_total": win_total, "bg_ary": bg_ary, "bg_total": bg_total},
        },
        "6C_morphological_profiles": profiles_6C,
        "6D_global_controls": {
            "real_short_lists_n": len(short_lists),
            "real_same_quire": real_ctrl_same_quire,
            "real_ge_f58r_idf": real_ctrl_ge_idf,
            "real_best_ary_ge7": real_ctrl_ary7,
            "real_same_quire_AND_ary_ge7": real_ctrl_both_quire_ary7,
            "random_15w_n": n_rand,
            "rand_best_in_Q_H": rand_same_quire_H,
            "rand_best_ary_ge7": rand_ary7,
            "rand_best_H_AND_ary_ge7": rand_both_H_ary7,
            "rand_best_ge_f58r_idf": rand_ge_idf,
            "rand_all3": rand_all3,
        },
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== 6A: IDF-WEIGHTED & MORPHOLOGICAL RANKING (N =", len(scores_6A), "folios >=50 tokens) ===")
    print("  f58r ranks: idf_sum =", f58r_rank_idf, "| idf_norm =", f58r_rank_norm, "| lev1_m15 =", f58r_rank_lev1)
    print("  Top 5 by idf_sum:")
    for r in by_idf_sum[:5]:
        print(f"    {r['folio']:6s} (Q={r['Q']} I={r['I']} H={r['H']} n={r['n_tokens']:3d}): idf_sum={r['idf_sum']:6.3f}, shared={r['shared_n']} {r['shared']}, lev1_m15={r['lev1_m15_hits']}, ary={r['ary_aly_oly_pct']}%")
    print("  Top 5 by idf_norm (length-normalized):")
    for r in by_idf_norm[:5]:
        print(f"    {r['folio']:6s} (Q={r['Q']} I={r['I']} H={r['H']} n={r['n_tokens']:3d}): idf_norm={r['idf_norm']:5.3f}, idf_sum={r['idf_sum']:6.3f}, shared={r['shared_n']}")

    print("\n=== 6B: NEIGHBORHOOD ===")
    print(f"  Unshared M15 words (10) with Lev-1 neighbors in f58r: {f58r_lev1_unshared}/10 (f58v: {f58v_lev1_unshared}/10)")
    print(f"  Comparable folios (250..500 tok, n={len(comp_fols)}): mean={out['6B_neighborhood']['comp_lev1_unshared_mean']}/10, p={p_lev1_unshared_vs_comp:.4f}")
    print(f"  Syntagmatic +-2 window in f58r/v: ary={out['6B_neighborhood']['syntagmatic_window_ary_pct']}% ({win_ary}/{win_total}) vs bg={out['6B_neighborhood']['syntagmatic_bg_ary_pct']}% ({bg_ary}/{bg_total})")

    print("\n=== 6C: MORPHOLOGY CONVERGENCE VS DIVERGENCE ===")
    for k, v in profiles_6C.items():
        print(f"  {k:18s}: {v}")

    print("\n=== 6D: GLOBAL CONTROLS ===")
    print(" ", out["6D_global_controls"])


if __name__ == "__main__":
    main()
