#!/usr/bin/env python3
"""
EXPERIÊNCIA 3B: A combinação de características observada em f66r é estatisticamente
improvável (excecional) ou resulta da acumulação de traços que tendem a coocorrer
nas páginas de texto/aparato do próprio manuscrito?

Mede, para todos os fólios de ZL3b-n.txt:
  F1: Página de tipo Texto ($I=T)
  F2: Coluna marginal de signos isolados (L0 com >= 6 singles)
  F3: Coluna/grupo marginal de palavras (L0 com >= 6 palavras multi-char em páginas não-A/Z/C)
  F4: Bifólio físico ($Q, $B) partilhado por >= 2 mãos principais ($H in 1..5)
  F5: Signo raro (@NNN;) partilhado entre mãos diferentes no mesmo bifólio
  F6: Escrita espúria/latina ou desenho marginal extra em página de texto ($X=* ou Lx)
Calcula frequências marginais, matriz de coocorrência e probabilidades exatas de Fisher.
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
OUT_PATH = BASE / "exp3b_f66r_rarity.json"


def parse_meta(comment: str):
    d = {}
    for p in comment.split():
        if "=" in p:
            k, v = p.lstrip("$").split("=", 1)
            d[k] = v
    return d


def clean_tokens(text: str):
    clean = re.sub(r"<![^>]*>|<[^>]+>", "", text)
    clean = re.sub(r"\[[^\]]*\]", lambda x: x.group(0).split(":")[0].lstrip("["), clean)
    clean = clean.replace("{", "").replace("}", "")
    return [t for t in re.split(r"[.,\s]+", clean) if t and t not in {"-", "="}]


def fisher_exact_2x2(a, b, c, d):
    """P-valor exato unilateral (cauda superior: a >= observado) para tabela 2x2 [[a,b],[c,d]]."""
    n = a + b + c + d
    r1, c1 = a + b, a + c
    def comb(n_, k_):
        if k_ < 0 or k_ > n_:
            return 0
        return math.comb(n_, k_)
    denom = comb(n, c1)
    p = 0.0
    for x in range(a, min(r1, c1) + 1):
        p += comb(r1, x) * comb(n - r1, c1 - x) / denom
    return round(p, 6)


def main():
    folio_meta = {}
    bifolium_hands = defaultdict(set)
    l0_singles = Counter()
    l0_words = Counter()
    has_lx = set()
    sign_occs = defaultdict(list)

    meta_re = re.compile(r"^<([^>.]+)>\s*<!(.*?)>")
    line_re = re.compile(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$")

    for raw in ZL_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        m = meta_re.match(s)
        if m:
            fid = m.group(1)
            meta = parse_meta(m.group(2))
            folio_meta[fid] = meta
            h = meta.get("H", "?")
            if "Q" in meta and "B" in meta and h in {"1", "2", "3", "4", "5"}:
                bifolium_hands[(meta["Q"], meta["B"])].add(h)
            continue

        ml = line_re.match(s)
        if ml:
            fid, lno, loc, text = ml.group(1), int(ml.group(2)), ml.group(3), ml.group(4)
            meta = folio_meta.get(fid, {})
            toks = clean_tokens(text)
            if "Lx" in loc:
                has_lx.add(fid)
            if "L0" in loc:
                for t in toks:
                    if len(re.sub(r"@\d+;", "", t)) <= 1 or t.startswith("@"):
                        l0_singles[fid] += 1
                    else:
                        l0_words[fid] += 1
            for sp in re.findall(r"@\d+;", text):
                sign_occs[sp].append({
                    "folio": fid, "H": meta.get("H", "?"),
                    "Q": meta.get("Q", "?"), "B": meta.get("B", "?")
                })

    # Identificar fólios com ponte @NNN; cross-hand no mesmo bifólio
    f5_folios = set()
    for sp, occs in sign_occs.items():
        for i in range(len(occs)):
            for j in range(i + 1, len(occs)):
                o1, o2 = occs[i], occs[j]
                if o1["Q"] == o2["Q"] and o1["B"] == o2["B"] and o1["Q"] != "?" and o1["H"] != o2["H"]:
                    f5_folios.add(o1["folio"])
                    f5_folios.add(o2["folio"])

    all_folios = sorted(folio_meta.keys())
    n_total = len(all_folios)

    features = {}
    for fid in all_folios:
        m = folio_meta[fid]
        sec = m.get("I", "?")
        q, b = m.get("Q", "?"), m.get("B", "?")
        f1 = (sec == "T")
        f2 = (l0_singles[fid] >= 6)
        f3 = (l0_words[fid] >= 6 and sec not in {"A", "Z", "C"})
        f4 = (len(bifolium_hands.get((q, b), set())) >= 2)
        f5 = (fid in f5_folios)
        f6 = ("X" in m or fid in has_lx)
        features[fid] = {
            "F1_I_equals_T": f1,
            "F2_L0_sign_col_6plus": f2,
            "F3_L0_word_col_nonAZC": f3,
            "F4_multi_hand_bifolium": f4,
            "F5_cross_hand_rare_sign_in_bif": f5,
            "F6_extraneous_or_Lx": f6,
            "score": sum([f1, f2, f3, f4, f5, f6]),
        }

    # Contagens marginais
    f_names = [
        "F1_I_equals_T", "F2_L0_sign_col_6plus", "F3_L0_word_col_nonAZC",
        "F4_multi_hand_bifolium", "F5_cross_hand_rare_sign_in_bif", "F6_extraneous_or_Lx"
    ]
    counts = {fn: sum(1 for fid in all_folios if features[fid][fn]) for fn in f_names}
    probs = {fn: round(counts[fn] / n_total, 4) for fn in f_names}

    # Probabilidade sob independência de F1..F6 e de F1..F4
    p_indep_all6 = 1.0
    for fn in f_names:
        p_indep_all6 *= (counts[fn] / n_total)
    p_indep_f1_to_f4 = 1.0
    for fn in f_names[:4]:
        p_indep_f1_to_f4 *= (counts[fn] / n_total)

    # Coocorrências par-a-par (Fisher exact) entre F1, F2, F4, F6
    pairwise = {}
    pairs = [
        ("F1_I_equals_T", "F2_L0_sign_col_6plus"),
        ("F1_I_equals_T", "F4_multi_hand_bifolium"),
        ("F1_I_equals_T", "F6_extraneous_or_Lx"),
        ("F2_L0_sign_col_6plus", "F6_extraneous_or_Lx"),
        ("F2_L0_sign_col_6plus", "F4_multi_hand_bifolium"),
    ]
    for a_fn, b_fn in pairs:
        a = sum(1 for fid in all_folios if features[fid][a_fn] and features[fid][b_fn])
        b = sum(1 for fid in all_folios if features[fid][a_fn] and not features[fid][b_fn])
        c = sum(1 for fid in all_folios if not features[fid][a_fn] and features[fid][b_fn])
        d = sum(1 for fid in all_folios if not features[fid][a_fn] and not features[fid][b_fn])
        pairwise[f"{a_fn} x {b_fn}"] = {
            "both": a, "only_A": b, "only_B": c, "neither": d,
            "fisher_p_upper": fisher_exact_2x2(a, b, c, d),
        }

    # Top fólios por score acumulado
    ranked = sorted(
        [(fid, features[fid]["score"], [fn for fn in f_names if features[fid][fn]]) for fid in all_folios if features[fid]["score"] >= 2],
        key=lambda x: (-x[1], x[0])
    )

    out = {
        "n_folios_total": n_total,
        "feature_counts": counts,
        "feature_probs": probs,
        "expected_prob_if_independent_F1_to_F4": p_indep_f1_to_f4,
        "expected_count_if_independent_F1_to_F4_in_226": round(p_indep_f1_to_f4 * n_total, 6),
        "expected_prob_if_independent_all6": p_indep_all6,
        "pairwise_fisher_tests": pairwise,
        "folios_with_score_ge_2": [{"folio": f, "score": sc, "features": fl} for f, sc, fl in ranked],
    }

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Total folios: {n_total}")
    print("Feature counts:", counts)
    print(f"Expected count under independence (F1..F4): {out['expected_count_if_independent_F1_to_F4_in_226']} (observed = 1: f66r)")
    print("\nPairwise Fisher exact tests:")
    for k, v in pairwise.items():
        print(f"  {k}: both={v['both']}, only_A={v['only_A']}, only_B={v['only_B']} -> p={v['fisher_p_upper']}")
    print("\nFolios with score >= 2:")
    for f, sc, fl in ranked:
        print(f"  {f:6s} (score={sc}): {fl}")


if __name__ == "__main__":
    main()
