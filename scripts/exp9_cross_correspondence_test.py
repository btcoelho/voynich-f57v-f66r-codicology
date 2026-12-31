import json
import math
import random
import re
from collections import Counter

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/exp9_results.json"

M15_WORDS = [
    "rary", "rals", "qor", "dary", "ykeol",
    "saly", "salf", "fary", "qotesy", "ykaly",
    "doly", "saiin", "qokal", "qolsa", "raral"
]


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def lev1(a, b):
    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or a == b:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) == 1
    if la > lb:
        a, b = b, a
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
                headers[fol] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", hdr))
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

    fol_tokens = {}
    fol_label_tokens = {}
    for fol, lines in folios.items():
        toks = []
        ltoks = []
        for x in lines:
            if fol == "f66r" and 1 <= x["line"] <= 15:
                continue
            toks.extend(x["tokens"])
            if "L" in x["locus_type"]:
                ltoks.extend(x["tokens"])
        if toks:
            fol_tokens[fol] = toks
        if ltoks:
            fol_label_tokens[fol] = ltoks

    df = Counter()
    for fol, toks in fol_tokens.items():
        for w in set(toks):
            df[w] += 1
    N_fols = len(fol_tokens)
    idf = {w: math.log(N_fols / df[w]) for w in df}

    f57v_types = set(fol_tokens["f57v"])
    f58r_types = set(fol_tokens["f58r"])
    f58v_types = set(fol_tokens["f58v"])
    f58rv_types = f58r_types | f58v_types
    f66r_body_types = set(fol_tokens["f66r"])

    # --- Per-word cross-correspondence map for f66r.1-15 ---
    per_word = []
    for idx, w in enumerate(M15_WORDS, 1):
        in_57v = w in f57v_types
        lev1_57v = sorted([t for t in f57v_types if lev1(w, t)])
        in_58r = w in f58r_types
        in_58v = w in f58v_types
        lev1_58rv = sorted([t for t in f58rv_types if lev1(w, t)])
        in_66r_body = w in f66r_body_types
        per_word.append({
            "pos": idx,
            "word": w,
            "in_f57v": in_57v,
            "lev1_f57v": lev1_57v,
            "in_f58r": in_58r,
            "in_f58v": in_58v,
            "lev1_f58rv": lev1_58rv,
            "in_f66r_body": in_66r_body,
            "link_57v": in_57v or len(lev1_57v) > 0,
            "link_58rv": in_58r or in_58v,
        })

    def score_list_cross(words):
        wset = set(words)
        # f57v score: exact hits + Lev-1 hits
        exact_57v = len(wset & f57v_types)
        lev1_57v_cnt = sum(1 for w in wset if (w in f57v_types) or any(lev1(w, t) for t in f57v_types))
        # f58r/v score: IDF sum on f58r and f58rv
        idf_58r = sum(idf.get(w, 0.0) for w in (wset & f58r_types))
        idf_58rv = sum(idf.get(w, 0.0) for w in (wset & f58rv_types))
        exact_58r = len(wset & f58r_types)
        return {
            "exact_57v": exact_57v,
            "exact_or_lev1_57v": lev1_57v_cnt,
            "exact_58r": exact_58r,
            "idf_58r": round(idf_58r, 3),
            "idf_58rv": round(idf_58rv, 3),
        }

    m15_cross = score_list_cross(M15_WORDS)

    # --- Prediction 1: Control lists vs f66r.1-15 on joint f57v + f58r/v specificity ---
    # A: 36 real short label lists (8..35 tokens, sampled down to 15 if >15 or scored directly)
    short_lists = [
        (fol, toks) for fol, toks in fol_label_tokens.items()
        if 8 <= len(toks) <= 35 and fol != "f66r"
    ]
    real_lbl_ge_both = 0
    real_lbl_scores = []
    for fol, toks in short_lists:
        # Normalize to 15 words if >15 so length doesn't unfairly inflate control
        sub = toks[:15] if len(toks) > 15 else toks
        sc = score_list_cross(sub)
        sc["folio"] = fol
        real_lbl_scores.append(sc)
        if sc["exact_or_lev1_57v"] >= m15_cross["exact_or_lev1_57v"] and sc["idf_58r"] >= m15_cross["idf_58r"]:
            real_lbl_ge_both += 1

    # B: 250 real 15-word prose slices across Hands 1-5
    prose_slices = []
    for fol, lines in folios.items():
        if fol in ("f57v", "f58r", "f58v", "f66r"):
            continue
        toks = [t for x in lines if "P" in x["locus_type"] for t in x["tokens"]]
        for start in range(0, len(toks) - 14, 15):
            prose_slices.append((fol, toks[start:start + 15]))
    samp_prose = random.sample(prose_slices, min(500, len(prose_slices)))
    prose_ge_57v = 0
    prose_ge_58r = 0
    prose_ge_both = 0
    for fol, sl in samp_prose:
        sc = score_list_cross(sl)
        if sc["exact_or_lev1_57v"] >= m15_cross["exact_or_lev1_57v"]:
            prose_ge_57v += 1
        if sc["idf_58r"] >= m15_cross["idf_58r"]:
            prose_ge_58r += 1
        if sc["exact_or_lev1_57v"] >= m15_cross["exact_or_lev1_57v"] and sc["idf_58r"] >= m15_cross["idf_58r"]:
            prose_ge_both += 1

    # C: 500 random 15-word label vocabulary lists
    all_lbl_vocab = [t for fol, toks in fol_label_tokens.items() for t in toks]
    rand_ge_57v = 0
    rand_ge_58r = 0
    rand_ge_both = 0
    for _ in range(500):
        rl = random.sample(all_lbl_vocab, 15)
        sc = score_list_cross(rl)
        if sc["exact_or_lev1_57v"] >= m15_cross["exact_or_lev1_57v"]:
            rand_ge_57v += 1
        if sc["idf_58r"] >= m15_cross["idf_58r"]:
            rand_ge_58r += 1
        if sc["exact_or_lev1_57v"] >= m15_cross["exact_or_lev1_57v"] and sc["idf_58r"] >= m15_cross["idf_58r"]:
            rand_ge_both += 1

    # --- Prediction 2 & 3: Internal organization & Bimodal split vs Specialized Vocabulary ---
    # Check 2x2 contingency between link_57v (exact/Lev-1 in f57v) and link_58rv (exact in f58r/v)
    both_57v_58 = sum(1 for x in per_word if x["link_57v"] and x["link_58rv"])
    only_57v = sum(1 for x in per_word if x["link_57v"] and not x["link_58rv"])
    only_58rv = sum(1 for x in per_word if not x["link_57v"] and x["link_58rv"])
    neither = sum(1 for x in per_word if not x["link_57v"] and not x["link_58rv"])

    # Also check runs / clustering of link_57v, link_58rv, and neither along pos 1..15
    seq_labels = []
    for x in per_word:
        if x["link_57v"] and x["link_58rv"]:
            seq_labels.append("BOTH")
        elif x["link_57v"]:
            seq_labels.append("57v")
        elif x["link_58rv"]:
            seq_labels.append("58rv")
        else:
            seq_labels.append("NONE")

    # Compare M15 internal heterogeneity (std dev of word-level section preference or r-/q-/-ary disjointness)
    # Specifically, test if a single specialized vocabulary list (e.g. Zodiac Lz or Balneo Ln or Pharma Lf)
    # ever has BOTH >=3 r- words AND >=4 q- words AND >=6 -ary/-aly/-oly words in 15 tokens
    combo_hits_real_lbl = 0
    for fol, toks in short_lists:
        sub = toks[:15] if len(toks) > 15 else toks
        r_c = sum(1 for t in sub if t.startswith("r"))
        q_c = sum(1 for t in sub if t.startswith("q"))
        a_c = sum(1 for t in sub if t.endswith(("ary", "aly", "oly")))
        if r_c >= 3 and q_c >= 4 and a_c >= 6:
            combo_hits_real_lbl += 1

    out = {
        "m15_cross_scores": m15_cross,
        "per_word_map": per_word,
        "sequence_1_to_15": seq_labels,
        "prediction1_controls": {
            "real_short_label_lists_n": len(short_lists),
            "real_short_label_ge_both": real_lbl_ge_both,
            "prose_slices_n": len(samp_prose),
            "prose_ge_57v": prose_ge_57v,
            "prose_ge_58r_idf": prose_ge_58r,
            "prose_ge_both": prose_ge_both,
            "rand_label_15w_n": 500,
            "rand_ge_57v": rand_ge_57v,
            "rand_ge_58r_idf": rand_ge_58r,
            "rand_ge_both": rand_ge_both,
        },
        "prediction2_3_contingency_57v_vs_58rv": {
            "both_57v_and_58rv": both_57v_58,
            "only_57v": only_57v,
            "only_58rv": only_58rv,
            "neither": neither,
            "real_short_lists_with_r3_q4_ary6": combo_hits_real_lbl,
        },
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== M15 CROSS-CORRESPONDENCE SCORES ===")
    print(" ", m15_cross)
    print("\n=== PER-WORD MAP (1..15) ===")
    for x in per_word:
        print(f"  pos {x['pos']:2d} {x['word']:7s} | 57v={x['in_f57v']} lev1_57v={x['lev1_f57v']} | 58r={x['in_f58r']} 58v={x['in_f58v']} lev1_58={x['lev1_f58rv']} | 66r_body={x['in_f66r_body']}")
    print("  Sequence 1..15:", seq_labels)

    print("\n=== PREDICTION 1: CONTROLS ===")
    print(" ", out["prediction1_controls"])

    print("\n=== PREDICTION 2 & 3: 2x2 CONTINGENCY & BIMODALITY ===")
    print(" ", out["prediction2_3_contingency_57v_vs_58rv"])


if __name__ == "__main__":
    main()
