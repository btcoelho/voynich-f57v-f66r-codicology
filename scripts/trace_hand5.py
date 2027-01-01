#!/usr/bin/env python3
"""
Rastreio completo da Mão 5 ($H=5) em ZL3b-n.txt:
- Fólios, cadernos ($Q), bifólios ($B), secções ($I), linguagens ($L)
- Coabitação de mãos no mesmo bifólio ($Q + $B)
- Afinidade lexical e de bigramas de f66r (corpo e margem 1-15) com os demais fólios da Mão 5
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
OUT_PATH = BASE / "hand5_report.json"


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


def char_ngrams(words, n=2):
    c = Counter()
    for w in words:
        w2 = re.sub(r"@\d+;", "", w)
        if len(w2) >= n:
            for i in range(len(w2) - n + 1):
                c[w2[i : i + n]] += 1
    return c


def cosine(c1: Counter, c2: Counter):
    if not c1 or not c2:
        return 0.0
    common = set(c1) & set(c2)
    num = sum(c1[k] * c2[k] for k in common)
    den = math.sqrt(sum(v * v for v in c1.values())) * math.sqrt(sum(v * v for v in c2.values()))
    return num / den if den else 0.0


def main():
    folio_meta = {}
    folio_words = defaultdict(list)
    folio_lines = defaultdict(list)

    meta_re = re.compile(r"^<([^>]+)>\s*<!(.*?)>")
    line_re = re.compile(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$")

    for raw in ZL_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        m = meta_re.match(s)
        if m and "." not in m.group(1):
            folio_meta[m.group(1)] = parse_meta(m.group(2))
            continue
        ml = line_re.match(s)
        if ml:
            fid, lno, loc, text = ml.group(1), int(ml.group(2)), ml.group(3), ml.group(4)
            toks = clean_tokens(text)
            folio_lines[fid].append({"line": lno, "loc": loc, "tokens": toks})
            for t in toks:
                if len(re.sub(r"@\d+;", "", t)) > 1 and "@" not in t:
                    folio_words[fid].append(t)

    # 1. Todos os fólios de H=5 e distribuição por mão no corpus
    hand_counts = Counter(m.get("H", "?") for m in folio_meta.values())
    h5_folios = [fid for fid, m in folio_meta.items() if m.get("H") == "5"]

    # 2. Mapeamento de bifólios (Q, B) onde aparece H=5
    bifolium_hands = defaultdict(list)
    for fid, m in folio_meta.items():
        if "Q" in m and "B" in m:
            bifolium_hands[(m["Q"], m["B"])].append((fid, m.get("H", "?"), m.get("I", "?"), m.get("L", "?")))

    h5_bifolia = {}
    for q, b in sorted({(folio_meta[f].get("Q"), folio_meta[f].get("B")) for f in h5_folios}):
        if q and b:
            h5_bifolia[f"{q}_B{b}"] = [
                {"folio": f, "H": h, "I": i, "L": l}
                for f, h, i, l in bifolium_hands[(q, b)]
            ]

    # 3. F66r corpo (linhas >= 50) e margem (1..15)
    f66r_body = [t for l in folio_lines["f66r"] if l["line"] >= 50 for t in l["tokens"] if len(t) > 1]
    f66r_m15 = {l["tokens"][0] for l in folio_lines["f66r"] if 1 <= l["line"] <= 15 and l["tokens"]}
    f66r_ng2 = char_ngrams(f66r_body, 2)
    f66r_set = set(f66r_body)

    h5_details = []
    for fid in h5_folios:
        m = folio_meta[fid]
        ws = folio_words[fid]
        sim = cosine(f66r_ng2, char_ngrams(ws, 2)) if fid != "f66r" else 1.0
        shared_body = len(f66r_set & set(ws)) if fid != "f66r" else len(f66r_set)
        shared_m15 = sorted(f66r_m15 & set(ws))
        h5_details.append({
            "folio": fid,
            "Q": m.get("Q"),
            "B": m.get("B"),
            "I": m.get("I"),
            "L": m.get("L"),
            "n_words": len(ws),
            "bigram_cos_vs_f66r_body": round(sim, 4),
            "shared_words_with_f66r_body": shared_body,
            "m15_hits": shared_m15,
        })

    # Comparação: média de cosseno de f66r_body contra todos os H=5 (exceto f66r) vs outros H em L=B
    h5_sims = [x["bigram_cos_vs_f66r_body"] for x in h5_details if x["folio"] != "f66r"]
    other_b_sims = [
        cosine(f66r_ng2, char_ngrams(folio_words[fid], 2))
        for fid, m in folio_meta.items()
        if m.get("L") == "B" and m.get("H") != "5" and len(folio_words[fid]) >= 50
    ]

    out = {
        "hand_folio_counts": dict(hand_counts),
        "n_h5_folios": len(h5_folios),
        "h5_folios": h5_details,
        "h5_bifolia_cohabitation": h5_bifolia,
        "f66r_similarity_mean_within_H5": round(sum(h5_sims) / len(h5_sims), 4) if h5_sims else 0,
        "f66r_similarity_mean_other_LangB": round(sum(other_b_sims) / len(other_b_sims), 4) if other_b_sims else 0,
    }

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("HAND COUNTS:", hand_counts)
    print(f"H=5 folios ({len(h5_folios)}):")
    for x in h5_details:
        print(f"  {x['folio']:6s} Q={x['Q']} B={x['B']} I={x['I']} L={x['L']} n={x['n_words']:3d} cos_f66r={x['bigram_cos_vs_f66r_body']} shared={x['shared_words_with_f66r_body']} m15={x['m15_hits']}")
    print("BIFOLIA COHABITATION:")
    for k, v in h5_bifolia.items():
        hands = sorted(set(x["H"] for x in v))
        print(f"  {k}: hands={hands} -> {[(x['folio'], x['H'], x['I']) for x in v]}")
    print(f"Mean cos f66r vs H=5: {out['f66r_similarity_mean_within_H5']} | vs other L=B: {out['f66r_similarity_mean_other_LangB']}")


if __name__ == "__main__":
    main()
