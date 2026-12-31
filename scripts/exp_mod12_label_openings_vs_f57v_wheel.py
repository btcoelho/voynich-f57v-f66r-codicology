import json
import math
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod12_label_openings_vs_f57v_wheel.json")


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    return w.replace("-", "").strip()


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
                headers[m_hdr.group(1)] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({"line": lnum, "lt": lt, "tokens": toks})
    return headers, folios


def opening_profile(toks):
    """Opening morphological profile WITHOUT -m."""
    n = len(toks)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "mean_len": round(sum(len(t) for t in toks) / n, 2),
        "no_q_pct": round(100 * sum(1 for t in toks if not t.startswith("q")) / n, 2),
        "no_chsh_pct": round(100 * sum(1 for t in toks if "ch" not in t and "sh" not in t) / n, 2),
        "init_o_pct": round(100 * sum(1 for t in toks if t.startswith("o")) / n, 2),
        "ok_pct": round(100 * sum(1 for t in toks if t.startswith("ok")) / n, 2),
        "ot_pct": round(100 * sum(1 for t in toks if t.startswith("ot")) / n, 2),
        "ol_pct": round(100 * sum(1 for t in toks if t.startswith("ol")) / n, 2),
        "o_other_pct": round(100 * sum(1 for t in toks if t.startswith("o") and not t.startswith(("ok", "ot", "ol"))) / n, 2),
        "init_d_pct": round(100 * sum(1 for t in toks if t.startswith("d")) / n, 2),
        "init_y_pct": round(100 * sum(1 for t in toks if t.startswith("y")) / n, 2),
        "init_s_pct": round(100 * sum(1 for t in toks if t.startswith("s")) / n, 2),
    }


def cosine_sim(c1, c2):
    keys = set(c1.keys()) | set(c2.keys())
    if not keys:
        return 0.0
    num = sum(c1.get(k, 0) * c2.get(k, 0) for k in keys)
    d1 = math.sqrt(sum(v * v for v in c1.values()))
    d2 = math.sqrt(sum(v * v for v in c2.values()))
    return round(num / (d1 * d2), 4) if d1 > 0 and d2 > 0 else 0.0


def match_by_len(pos_toks, neg_toks, ratio=5, seed=42):
    rng = random.Random(seed)
    by_l = defaultdict(list)
    for t in neg_toks:
        by_l[len(t)].append(t)
    for k in by_l:
        rng.shuffle(by_l[k])
    mp, mn = [], []
    used = set()
    for p in pos_toks:
        pool = [i for i, _ in enumerate(by_l.get(len(p), [])) if (len(p), i) not in used]
        if not pool:
            continue
        chosen = pool[:ratio]
        for idx in chosen:
            used.add((len(p), idx))
            mn.append(by_l[len(p)][idx])
        mp.append(p)
    return mp, mn


def perm_diff(a_vals, b_vals, n_perm=1000, seed=42):
    rng = random.Random(seed)
    pa = sum(a_vals) / len(a_vals)
    pb = sum(b_vals) / len(b_vals)
    diff = pa - pb
    comb = a_vals + b_vals
    na = len(a_vals)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(comb)
        d = (sum(comb[:na]) / na) - (sum(comb[na:]) / (len(comb) - na))
        if abs(d) >= abs(diff):
            ge += 1
    return round(100 * pa, 2), round(100 * pb, 2), round(100 * diff, 2), round((ge + 1) / (n_perm + 1), 4)


def main():
    headers, folios = parse_zl(ZL_PATH)

    # 1. Extract f57v elements (excluding -m-final tokens where relevant, and keeping track)
    f57v_rings = {}
    f57v_labels = []
    for ln in folios["f57v"]:
        if ln["lt"] == "Cc":
            f57v_rings[f"f57v.{ln['line']}"] = ln["tokens"]
        elif ln["lt"] in ("L0", "Ro"):
            f57v_labels.extend(ln["tokens"])

    f57v_all_ring_toks = [t for k in ("f57v.2", "f57v.3", "f57v.4", "f57v.5") for t in f57v_rings.get(k, [])]
    f57v_ring_ge2 = [t for t in f57v_all_ring_toks if len(t) >= 2 and not t.endswith("m")]
    f57v_ring_1ch_no_m = [t for t in f57v_all_ring_toks if len(t) == 1 and t != "m"]
    f57v_r2_no_m = [t for t in f57v_rings.get("f57v.3", []) if t != "m"]

    # 2. Extract other circular rings (Cc/Cr excluding f57v), label openings, solo labels, label sub, prose init
    other_rings_ge2 = []
    other_rings_1ch_no_m = []
    multi_init = []
    multi_sub = []
    solo_lbl = []
    prose_init = []

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h = hdr.get("Q", ""), hdr.get("H", "")
        if not q or h not in ("1", "2", "3", "4", "5"):
            continue
        for ln in lines:
            toks = ln["tokens"]
            nw = len(toks)
            if fol != "f57v" and ln["lt"] in ("Cc", "Cr"):
                for t in toks:
                    if len(t) >= 2 and not t.endswith("m"):
                        other_rings_ge2.append(t)
                    elif len(t) == 1 and t != "m":
                        other_rings_1ch_no_m.append(t)
            elif ln["lt"].startswith("L"):
                if nw == 1:
                    if not toks[0].endswith("m"):
                        solo_lbl.append(toks[0])
                else:
                    if not toks[0].endswith("m"):
                        multi_init.append(toks[0])
                    for t in toks[1:]:
                        if not t.endswith("m"):
                            multi_sub.append(t)
            elif ln["lt"].startswith("P") and nw >= 2:
                if not toks[0].endswith("m"):
                    prose_init.append(toks[0])

    # 3. Profiles (no -m tokens)
    profiles = {
        "f57v_ring_ge2_no_m": opening_profile(f57v_ring_ge2),
        "f57v_R1_f57v2_ge2_no_m": opening_profile([t for t in f57v_rings["f57v.2"] if len(t) >= 2 and not t.endswith("m")]),
        "f57v_R3_f57v4_ge2_no_m": opening_profile([t for t in f57v_rings["f57v.4"] if len(t) >= 2 and not t.endswith("m")]),
        "f57v_R4_f57v5_ge2_no_m": opening_profile([t for t in f57v_rings["f57v.5"] if len(t) >= 2 and not t.endswith("m")]),
        "other_rings_ge2_no_m": opening_profile(other_rings_ge2),
        "Multi_label_init_no_m": opening_profile(multi_init),
        "Solo_label_no_m": opening_profile(solo_lbl),
        "Multi_label_sub_no_m": opening_profile(multi_sub),
        "Prose_init_no_m": opening_profile(prose_init),
    }

    # 4. Length-matched comparison: f57v_ring_ge2 vs (a) Multi_label_init, (b) Solo_label, (c) Prose_init, (d) other_rings_ge2
    contrasts = {}
    for name, target in [
        ("f57v_ge2_vs_MultiInit", multi_init),
        ("f57v_ge2_vs_Solo", solo_lbl),
        ("f57v_ge2_vs_ProseInit", prose_init),
        ("f57v_ge2_vs_OtherRings", other_rings_ge2),
    ]:
        mp, mn = match_by_len(f57v_ring_ge2, target, ratio=4, seed=42)
        if not mp or not mn:
            continue
        c_res = {"n_f57v": len(mp), "n_target": len(mn)}
        for feat_name, fn in [
            ("no_q", lambda t: not t.startswith("q")),
            ("no_chsh", lambda t: "ch" not in t and "sh" not in t),
            ("init_o", lambda t: t.startswith("o")),
            ("ok", lambda t: t.startswith("ok")),
            ("ot", lambda t: t.startswith("ot")),
            ("ol", lambda t: t.startswith("ol")),
        ]:
            pa, pb, diff, pval = perm_diff([1.0 if fn(t) else 0.0 for t in mp], [1.0 if fn(t) else 0.0 for t in mn])
            c_res[feat_name] = {"f57v_pct": pa, "target_pct": pb, "diff_pp": diff, "perm_p": pval}
        contrasts[name] = c_res

    # 5. Exact lexical overlap with f57v_ring_ge2 (type & token hit rate, length-matched)
    f57v_vocab_ge2 = set(f57v_ring_ge2)
    other_vocab_ge2 = set(other_rings_ge2)
    overlap_tests = {}
    for label, pool in [
        ("Multi_label_init", multi_init),
        ("Solo_label", solo_lbl),
        ("Multi_label_sub", multi_sub),
        ("Prose_init", prose_init),
    ]:
        hits_f57v = [1.0 if t in f57v_vocab_ge2 else 0.0 for t in pool]
        hits_other = [1.0 if t in other_vocab_ge2 else 0.0 for t in pool]
        overlap_tests[label] = {
            "n": len(pool),
            "in_f57v_ge2_pct": round(100 * sum(hits_f57v) / len(pool), 2),
            "matched_tokens_in_f57v": sorted({t for t in pool if t in f57v_vocab_ge2}),
            "in_other_rings_pct": round(100 * sum(hits_other) / len(pool), 2),
        }

    # Length-matched lexical overlap test: Multi_label_init vs Prose_init & Solo vs Prose_init
    lex_contrasts = {}
    for name, pos_pool in [("MultiInit_vs_ProseInit", multi_init), ("Solo_vs_ProseInit", solo_lbl)]:
        mp, mn = match_by_len(pos_pool, prose_init, ratio=5, seed=42)
        pa, pb, diff, pval = perm_diff([1.0 if t in f57v_vocab_ge2 else 0.0 for t in mp],
                                       [1.0 if t in f57v_vocab_ge2 else 0.0 for t in mn])
        lex_contrasts[name] = {"n_pos": len(mp), "n_neg": len(mn), "pos_in_f57v_pct": pa, "prose_in_f57v_pct": pb, "diff_pp": diff, "perm_p": pval}

    # 6. Initial-character distribution vs f57v R2 (68-pos single-char ring, excluding 'm')
    c_r2 = Counter(f57v_r2_no_m)
    c_other_1ch = Counter(other_rings_1ch_no_m)
    init_char_cos = {}
    for label, pool in [
        ("Multi_label_init", multi_init),
        ("Solo_label", solo_lbl),
        ("Multi_label_sub", multi_sub),
        ("Prose_init", prose_init),
    ]:
        c_init = Counter(t[0] for t in pool)
        init_char_cos[label] = {
            "cos_with_f57v_R2": cosine_sim(c_init, c_r2),
            "cos_with_other_1ch_rings": cosine_sim(c_init, c_other_1ch),
            "top5_init_chars": c_init.most_common(5),
        }

    res = {
        "profiles_no_m": profiles,
        "len_matched_morph_contrasts": contrasts,
        "exact_lexical_overlap_with_f57v_rings": overlap_tests,
        "len_matched_lexical_overlap_contrasts": lex_contrasts,
        "f57v_R2_char_counts_no_m": c_r2.most_common(),
        "initial_char_cosine_with_f57v_R2": init_char_cos,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== PROFILES (NO -m) ===")
    print(json.dumps(profiles, indent=2))
    print("\n=== LEN-MATCHED MORPH CONTRASTS ===")
    print(json.dumps(contrasts, indent=2))
    print("\n=== EXACT LEXICAL OVERLAP ===")
    print(json.dumps(overlap_tests, indent=2))
    print("\n=== LEN-MATCHED LEXICAL OVERLAP CONTRASTS ===")
    print(json.dumps(lex_contrasts, indent=2))
    print("\n=== INITIAL CHAR COSINE WITH f57v R2 ===")
    print(json.dumps(init_char_cos, indent=2))


if __name__ == "__main__":
    main()
