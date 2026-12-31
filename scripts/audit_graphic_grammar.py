import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/audit_graphic_grammar_results.json"


def clean_word(w, mode="first"):
    if mode == "exclude_uncertain" and ("[" in w or "{" in w):
        return ""
    if mode == "second":
        w = re.sub(r"\[[^:\]]+:([^\]]*)\]", r"\1", w)
    else:
        w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path, mode="first"):
    headers = {}
    quire_order = []
    folio_groups = defaultdict(list)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                meta = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                headers[fol] = meta
                q = meta.get("Q", "?")
                if q != "?" and q not in quire_order:
                    quire_order.append(q)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                if lt.startswith("P"):
                    g = "P"
                elif lt.startswith("R"):
                    g = "R"
                elif lt.startswith("C"):
                    g = "C"
                elif lt.startswith("L"):
                    g = "L"
                else:
                    continue
                text_nc = re.sub(r"<!.*?>", "", text)
                raw_toks = [t for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [clean_word(t, mode=mode) for t in raw_toks]
                toks = [t for t in toks if t]
                if toks:
                    folio_groups[(fol, lt, g)].extend(toks)
    loci = []
    for (fol, lt, g), toks in folio_groups.items():
        meta = headers.get(fol, {})
        loci.append({
            "id": f"{fol}.{lt}",
            "folio": fol,
            "Q": meta.get("Q", "?"),
            "H": meta.get("H", "?"),
            "I": meta.get("I", "?"),
            "locus": lt,
            "geom": g,
            "tokens": toks,
        })
    return quire_order, loci


ALL_FEATS = [
    "len_1", "len_2_3", "len_4_5", "len_6p",
    "start_q", "start_o", "start_y", "start_d", "start_s", "start_c",
    "has_chsh",
    "end_y", "end_dy", "end_ary_aly_oly", "end_in", "end_ol_al", "end_or_ar",
]


def extract_features(w, feat_subset=None):
    full = {
        "len_1": len(w) == 1,
        "len_2_3": 2 <= len(w) <= 3,
        "len_4_5": 4 <= len(w) <= 5,
        "len_6p": len(w) >= 6,
        "start_q": w.startswith("q"),
        "start_o": w.startswith("o"),
        "start_y": w.startswith("y"),
        "start_d": w.startswith("d"),
        "start_s": w.startswith("s"),
        "start_c": w.startswith("c"),
        "has_chsh": ("ch" in w or "sh" in w),
        "end_y": w.endswith("y"),
        "end_dy": w.endswith("dy"),
        "end_ary_aly_oly": w.endswith(("ary", "aly", "oly")),
        "end_in": w.endswith("in"),
        "end_ol_al": w.endswith(("ol", "al")),
        "end_or_ar": w.endswith(("or", "ar")),
    }
    if feat_subset is None:
        return full
    return {k: full[k] for k in feat_subset}


def train_nb(train_loci, feat_subset=None, max_per_class=2000):
    by_c = defaultdict(list)
    for loc in train_loci:
        if loc["geom"] in ("P", "L"):
            by_c[loc["geom"]].extend(loc["tokens"])
    n_cap = min(max_per_class, len(by_c["P"]), len(by_c["L"]))
    items = []
    for c in ("P", "L"):
        toks = random.sample(by_c[c], n_cap) if len(by_c[c]) > n_cap else by_c[c]
        for t in toks:
            items.append((t, c))
    keys = feat_subset if feat_subset is not None else ALL_FEATS
    fc = {"P": Counter(), "L": Counter()}
    nc = {"P": 0, "L": 0}
    for w, c in items:
        nc[c] += 1
        feats = extract_features(w, keys)
        for fk, fv in feats.items():
            if fv:
                fc[c][fk] += 1
    model = {}
    for c in ("P", "L"):
        probs = {}
        for fk in keys:
            p = (fc[c][fk] + 1.0) / (nc[c] + 2.0)
            probs[fk] = (math.log(p), math.log(1.0 - p))
        model[c] = probs
    return model, keys


def score_token_pl(model, keys, w):
    feats = extract_features(w, keys)
    lp = 0.0
    ll = 0.0
    for fk, fv in feats.items():
        lp += model["P"][fk][0] if fv else model["P"][fk][1]
        ll += model["L"][fk][0] if fv else model["L"][fk][1]
    return ll - lp


def eval_5fold(loci, feat_subset=None, min_toks=5, unseen_types_only=False, seed=42):
    random.seed(seed)
    fols = sorted({x["folio"] for x in loci})
    random.shuffle(fols)
    folds = [set(fols[i::5]) for i in range(5)]

    loc_ok = loc_tot = 0
    tok_ok = tok_tot = 0
    seen_tok_overlap = 0
    total_test_toks = 0
    by_g = defaultdict(list)

    for fset in folds:
        tr = [x for x in loci if x["folio"] not in fset]
        te = [x for x in loci if x["folio"] in fset]
        # Verify zero leakage
        assert not ({x["folio"] for x in tr} & {x["folio"] for x in te})
        assert not ({x["id"] for x in tr} & {x["id"] for x in te})

        tr_vocab = {t for x in tr for t in x["tokens"]}
        model, keys = train_nb(tr, feat_subset=feat_subset)

        for loc in te:
            toks = loc["tokens"]
            if loc["geom"] in ("P", "L"):
                total_test_toks += len(toks)
                seen_tok_overlap += sum(1 for t in toks if t in tr_vocab)
            if unseen_types_only:
                toks = [t for t in toks if t not in tr_vocab]
            if len(toks) >= min_toks:
                sc = sum(score_token_pl(model, keys, t) for t in toks) / len(toks)
                by_g[loc["geom"]].append(sc)
                if loc["geom"] in ("P", "L"):
                    pred = "L" if sc > 0 else "P"
                    if pred == loc["geom"]:
                        loc_ok += 1
                    loc_tot += 1
            if loc["geom"] in ("P", "L"):
                for t in toks:
                    pred = "L" if score_token_pl(model, keys, t) > 0 else "P"
                    if pred == loc["geom"]:
                        tok_ok += 1
                    tok_tot += 1

    return {
        "locus_acc": round(loc_ok / loc_tot, 4) if loc_tot else 0.0,
        "locus_n": loc_tot,
        "token_acc": round(tok_ok / tok_tot, 4) if tok_tot else 0.0,
        "token_n": tok_tot,
        "vocab_overlap_pct": round(100 * seen_tok_overlap / total_test_toks, 2) if total_test_toks else 0.0,
        "continuum": {
            g: {
                "n": len(by_g[g]),
                "mean": round(sum(by_g[g]) / len(by_g[g]), 4) if by_g[g] else None,
            }
            for g in ("P", "C", "R", "L")
        },
    }


def main():
    quire_order, loci = parse_zl(ZL_PATH, mode="first")

    # --- Audit 1: Leakage & Type-Disjoint Control ---
    a1_standard = eval_5fold(loci, feat_subset=None, min_toks=5, unseen_types_only=False)
    a1_unseen_only = eval_5fold(loci, feat_subset=None, min_toks=5, unseen_types_only=True)

    # --- Audit 2: Elementary Classifiers Comparison ---
    a2_classifiers = {
        "1feat_has_chsh": eval_5fold(loci, feat_subset=["has_chsh"]),
        "1feat_start_q": eval_5fold(loci, feat_subset=["start_q"]),
        "1feat_end_ary_aly_oly": eval_5fold(loci, feat_subset=["end_ary_aly_oly"]),
        "1feat_len_1": eval_5fold(loci, feat_subset=["len_1"]),
        "2feat_q_plus_chsh": eval_5fold(loci, feat_subset=["start_q", "has_chsh"]),
        "4feat_elementary": eval_5fold(loci, feat_subset=["start_q", "has_chsh", "end_ary_aly_oly", "len_1"]),
        "17feat_full_NB": a1_standard,
    }

    # --- Audit 3: Stability across reading modes & locus criteria ---
    _, loci_second = parse_zl(ZL_PATH, mode="second")
    _, loci_no_uncert = parse_zl(ZL_PATH, mode="exclude_uncertain")

    # 1 locus per folio per geom (pick largest locus per folio/geom)
    best_per_fg = {}
    for x in loci:
        k = (x["folio"], x["geom"])
        if k not in best_per_fg or len(x["tokens"]) > len(best_per_fg[k]["tokens"]):
            best_per_fg[k] = x
    loci_1per_fol = list(best_per_fg.values())

    loci_no_L0 = [x for x in loci if x["locus"] not in ("L0", "Lx")]

    a3_stability = {
        "reading_first_min5": a1_standard,
        "reading_second_min5": eval_5fold(loci_second, min_toks=5),
        "reading_exclude_uncertain_min5": eval_5fold(loci_no_uncert, min_toks=5),
        "criteria_min10": eval_5fold(loci, min_toks=10),
        "criteria_min15": eval_5fold(loci, min_toks=15),
        "criteria_exclude_L0_Lx": eval_5fold(loci_no_L0, min_toks=5),
        "criteria_1_locus_per_folio": eval_5fold(loci_1per_fol, min_toks=5),
    }

    # --- Audit 4: Independent Validation of P-C-R-L Ordering ---
    def run_independent_split(train_loci, test_loci):
        random.seed(42)
        model, keys = train_nb(train_loci)
        by_g = defaultdict(list)
        loc_ok = loc_tot = 0
        for loc in test_loci:
            if len(loc["tokens"]) >= 5:
                sc = sum(score_token_pl(model, keys, t) for t in loc["tokens"]) / len(loc["tokens"])
                by_g[loc["geom"]].append(sc)
                if loc["geom"] in ("P", "L"):
                    if ("L" if sc > 0 else "P") == loc["geom"]:
                        loc_ok += 1
                    loc_tot += 1
        return {
            "P_vs_L_locus_acc": round(loc_ok / loc_tot, 4) if loc_tot else 0.0,
            "P_vs_L_n": loc_tot,
            "ordering": {
                g: {
                    "n": len(by_g[g]),
                    "mean": round(sum(by_g[g]) / len(by_g[g]), 4) if by_g[g] else None,
                    "pct_gt0": round(100 * sum(1 for v in by_g[g] if v > 0) / len(by_g[g]), 1) if by_g[g] else None,
                }
                for g in ("P", "C", "R", "L")
            },
        }

    even_q = {q for i, q in enumerate(quire_order) if i % 2 == 0}
    odd_q = {q for i, q in enumerate(quire_order) if i % 2 == 1}
    a4_validation = {
        "train_even_quires_test_odd": run_independent_split(
            [x for x in loci if x["Q"] in even_q],
            [x for x in loci if x["Q"] in odd_q],
        ),
        "train_odd_quires_test_even": run_independent_split(
            [x for x in loci if x["Q"] in odd_q],
            [x for x in loci if x["Q"] in even_q],
        ),
        "train_non_diagram_H_B_P_S_test_diagram_A_C_Z": run_independent_split(
            [x for x in loci if x["I"] in ("H", "B", "P", "S")],
            [x for x in loci if x["I"] in ("A", "C", "Z")],
        ),
    }

    out = {
        "audit1_leakage_and_type_disjoint": {
            "standard_5fold": a1_standard,
            "unseen_word_types_only": a1_unseen_only,
        },
        "audit2_elementary_classifiers": a2_classifiers,
        "audit3_stability": a3_stability,
        "audit4_independent_PCRL_validation": a4_validation,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== AUDIT 1: SEPARATION & TYPE-DISJOINT CONTROL ===")
    print(f"  Standard 5-fold (0 folio/locus overlap, vocab_overlap={a1_standard['vocab_overlap_pct']}%): locus_acc={a1_standard['locus_acc']} (n={a1_standard['locus_n']}), tok_acc={a1_standard['token_acc']}")
    print(f"  UNSEEN WORD TYPES ONLY (0% vocab overlap!): locus_acc={a1_unseen_only['locus_acc']} (n={a1_unseen_only['locus_n']}), tok_acc={a1_unseen_only['token_acc']}")
    print("    Unseen-only continuum:", a1_unseen_only["continuum"])

    print("\n=== AUDIT 2: ELEMENTARY VS FULL CLASSIFIER ===")
    for k, v in a2_classifiers.items():
        print(f"  {k:24s}: locus_acc={v['locus_acc']:.4f} (n={v['locus_n']}), tok_acc={v['token_acc']:.4f}")

    print("\n=== AUDIT 3: STABILITY (READINGS & LOCUS CRITERIA) ===")
    for k, v in a3_stability.items():
        c = v["continuum"]
        ord_str = f"P={c['P']['mean']} < C={c['C']['mean']} < R={c['R']['mean']} < L={c['L']['mean']}"
        print(f"  {k:32s}: locus_acc={v['locus_acc']:.4f} (n={v['locus_n']:3d}) | {ord_str}")

    print("\n=== AUDIT 4: INDEPENDENT P-C-R-L VALIDATION ===")
    for k, v in a4_validation.items():
        o = v["ordering"]
        print(f"  {k}: P_vs_L_acc={v['P_vs_L_locus_acc']} (n={v['P_vs_L_n']})")
        print(f"    P={o['P']} | C={o['C']} | R={o['R']} | L={o['L']}")


if __name__ == "__main__":
    main()
