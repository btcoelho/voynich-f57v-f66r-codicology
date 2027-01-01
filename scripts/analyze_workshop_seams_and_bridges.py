#!/usr/bin/env python3
"""
1. Mapeia todos os bifólios ($Q, $B) no manuscrito inteiro partilhados por >= 2 mãos ($H).
2. Mapeia o vocabulário-ponte entre especialistas:
   - Termos que ocorrem em rótulos de Farmacêutica/Herbal (Mão 1) ou Astronómica/Zodíaco (Mão 4)
     e reaparecem nas Receitas (Mão 3) e/ou Balneológica (Mão 2),
     identificando palavras-âncora específicas (ex.: ocorrem em rótulos de H1/H4 e em H3/H2, mas não são palavras funcionais ultra-comuns).
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
OUT_PATH = BASE / "workshop_seams_and_bridges.json"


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


def main():
    folio_meta = {}
    bifolia = defaultdict(list)

    # Contagens por palavra: por Mão e por (Mão, is_label)
    word_by_hand = defaultdict(Counter)
    word_labels_by_hand = defaultdict(Counter)
    word_total = Counter()
    word_label_examples = defaultdict(list)

    meta_re = re.compile(r"^<([^>.]+)>\s*<!(.*?)>")
    line_re = re.compile(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$")

    for raw in ZL_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        m = meta_re.match(s)
        if m:
            fid = m.group(1)
            meta = parse_meta(m.group(2))
            folio_meta[fid] = meta
            if "Q" in meta and "B" in meta:
                bifolia[(meta["Q"], meta["B"])].append({
                    "folio": fid,
                    "P": meta.get("P"),
                    "H": meta.get("H", "?"),
                    "I": meta.get("I", "?"),
                    "L": meta.get("L", "?"),
                })
            continue
        ml = line_re.match(s)
        if ml:
            fid, lno, loc, text = ml.group(1), int(ml.group(2)), ml.group(3), ml.group(4)
            h = folio_meta.get(fid, {}).get("H", "?")
            sec = folio_meta.get(fid, {}).get("I", "?")
            is_label = any(x in loc for x in ["L", "R", "C"])
            toks = clean_tokens(text)
            for t in toks:
                if len(re.sub(r"@\d+;", "", t)) <= 1 or "@" in t or "?" in t:
                    continue
                word_total[t] += 1
                word_by_hand[t][h] += 1
                if is_label:
                    word_labels_by_hand[t][h] += 1
                    if len(word_label_examples[t]) < 5:
                        word_label_examples[t].append(f"{fid}.{lno}({loc},H={h},I={sec})")

    # --- PARTE 1: Bifólios partilhados por >= 2 mãos ---
    shared_bifolia = []
    hand_pairs = Counter()
    for (q, b), pages in sorted(bifolia.items()):
        hands = sorted(set(p["H"] for p in pages if p["H"] != "?"))
        if len(hands) >= 2:
            shared_bifolia.append({
                "quire": q,
                "bifolium": b,
                "hands": hands,
                "pages": pages,
            })
            hand_pairs[tuple(hands)] += 1

    # --- PARTE 2: Vocabulário-ponte entre especialistas ---
    # Focar em palavras com freq total entre 3 e 40 (nem hapax nem palavras gramaticais como daiin/chol)
    # 2A. Ponte Farmácia/Herbal (rótulos de H=1) <-> Receitas (H=3) e/ou Banhos (H=2)
    h1_label_to_h3 = []
    # 2B. Ponte Astronómica/Zodíaco (rótulos de H=4) <-> Receitas (H=3) e/ou Banhos (H=2)
    h4_label_to_h3 = []
    # 2C. Ponte tripla: aparece em rótulos (H1 ou H4) E em H2 (Banhos) E em H3 (Receitas)
    triple_bridges = []

    for w, tot in word_total.items():
        if not (3 <= tot <= 40):
            continue
        bh = word_by_hand[w]
        lb = word_labels_by_hand[w]

        # H1 label -> H3
        if lb.get("1", 0) >= 1 and bh.get("3", 0) >= 2:
            h1_label_to_h3.append({
                "word": w,
                "total": tot,
                "h1_labels": lb["1"],
                "h1_total": bh["1"],
                "h2_total": bh["2"],
                "h3_total": bh["3"],
                "h4_total": bh["4"],
                "label_locs": [x for x in word_label_examples[w] if "H=1" in x],
            })

        # H4 label -> H3
        if lb.get("4", 0) >= 1 and bh.get("3", 0) >= 2:
            h4_label_to_h3.append({
                "word": w,
                "total": tot,
                "h4_labels": lb["4"],
                "h4_total": bh["4"],
                "h1_total": bh["1"],
                "h2_total": bh["2"],
                "h3_total": bh["3"],
                "label_locs": [x for x in word_label_examples[w] if "H=4" in x],
            })

        # Tripla: rótulo em H1 ou H4 + presença em H2 e H3
        if (lb.get("1", 0) >= 1 or lb.get("4", 0) >= 1) and bh.get("2", 0) >= 2 and bh.get("3", 0) >= 2:
            triple_bridges.append({
                "word": w,
                "total": tot,
                "by_hand": dict(bh),
                "labels_by_hand": dict(lb),
                "sample_labels": word_label_examples[w],
            })

    h1_label_to_h3.sort(key=lambda x: (-x["h1_labels"], -x["h3_total"]))
    h4_label_to_h3.sort(key=lambda x: (-x["h4_labels"], -x["h3_total"]))
    triple_bridges.sort(key=lambda x: -(x["labels_by_hand"].get("1", 0) + x["labels_by_hand"].get("4", 0)))

    out = {
        "part1_shared_bifolia": {
            "total_bifolia_with_2plus_hands": len(shared_bifolia),
            "hand_pair_counts": {str(k): v for k, v in hand_pairs.most_common()},
            "bifolia": shared_bifolia,
        },
        "part2_specialist_bridges": {
            "h1_label_to_h3_count": len(h1_label_to_h3),
            "h1_label_to_h3_top15": h1_label_to_h3[:15],
            "h4_label_to_h3_count": len(h4_label_to_h3),
            "h4_label_to_h3_top15": h4_label_to_h3[:15],
            "triple_bridges_count": len(triple_bridges),
            "triple_bridges_top15": triple_bridges[:15],
        },
    }

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== PARTE 1: BIFÓLIOS PARTILHADOS ===")
    print("Total:", len(shared_bifolia), "| Pares:", dict(hand_pairs))
    for sb in shared_bifolia:
        p_str = ", ".join(f"{p['folio']}(H{p['H']}/{p['I']})" for p in sb["pages"])
        print(f"  {sb['quire']} B{sb['bifolium']} {sb['hands']}: {p_str}")

    print("\n=== PARTE 2: PONTES ENTRE ESPECIALISTAS (freq 3..40) ===")
    print(f"H1(rótulos)->H3(receitas): {len(h1_label_to_h3)} termos | Top 8:", [(x["word"], x["h1_labels"], x["h3_total"], x["label_locs"][:2]) for x in h1_label_to_h3[:8]])
    print(f"H4(rótulos)->H3(receitas): {len(h4_label_to_h3)} termos | Top 8:", [(x["word"], x["h4_labels"], x["h3_total"], x["label_locs"][:2]) for x in h4_label_to_h3[:8]])
    print(f"Pontes triplas (H1/H4 rótulo + H2 + H3): {len(triple_bridges)} termos | Top 8:", [(x["word"], x["by_hand"], x["sample_labels"][:2]) for x in triple_bridges[:8]])


if __name__ == "__main__":
    main()
