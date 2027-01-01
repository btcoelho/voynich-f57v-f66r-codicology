#!/usr/bin/env python3
"""
EXPERIÊNCIA 3: Discriminação entre H2 (contágio visual / prática de oficina)
e H3 (combinação excecional / aparato estilizado).

Linha 1 (Controlo Interno):
  - Mapeia TODOS os signos raros (@NNN;) de ZL3b-n.txt por mão ($H), secção ($I),
    tipo de locus (P vs L/R/C) e distância codicológica (mesmo bifólio, mesmo caderno,
    mãos diferentes vs mesma mão).
  - Verifica se o padrão "signo raro partilhado entre mãos diferentes no mesmo bifólio"
    ocorre noutros sítios (favorece H2) ou é único de f57v <-> f66r (favorece H3).

Linha 2 (Controlo Gráfico):
  - Inventaria TODAS as páginas do códice com colunas/sequências verticais de signos
    isolados ou palavras marginais (loci L0 / Ln / etc. em sequência >= 4 linhas),
    comparando mão ($H), secção ($I), presença de diagrama no mesmo bifólio ($Q+$B),
    e métricas estruturais (N, V, TTR, H_norm).
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
OUT_PATH = BASE / "exp3_h2_vs_h3_results.json"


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


def shannon_norm(seq):
    n = len(seq)
    if n <= 1:
        return 0.0
    c = Counter(seq)
    h = -sum((v / n) * math.log2(v / n) for v in c.values())
    return round(h / math.log2(n), 4)


def main():
    folio_meta = {}
    bifolium_folios = defaultdict(set)
    quire_folios = defaultdict(set)

    # Todos os @NNN; e onde ocorrem
    sign_occs = defaultdict(list)
    # Linhas L0 / marginais por fólio
    l0_lines_by_folio = defaultdict(list)
    all_lines_by_folio = defaultdict(list)

    meta_re = re.compile(r"^<([^>.]+)>\s*<!(.*?)>")
    line_re = re.compile(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$")

    for raw in ZL_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        m = meta_re.match(s)
        if m:
            fid = m.group(1)
            meta = parse_meta(m.group(2))
            folio_meta[fid] = meta
            if "Q" in meta:
                quire_folios[meta["Q"]].add(fid)
                if "B" in meta:
                    bifolium_folios[(meta["Q"], meta["B"])].add(fid)
            continue

        ml = line_re.match(s)
        if ml:
            fid, lno, loc, text = ml.group(1), int(ml.group(2)), ml.group(3), ml.group(4)
            meta = folio_meta.get(fid, {})
            h = meta.get("H", "?")
            sec = meta.get("I", "?")
            q = meta.get("Q", "?")
            b = meta.get("B", "?")
            toks = clean_tokens(text)
            all_lines_by_folio[fid].append({"line": lno, "loc": loc, "tokens": toks})

            if "L0" in loc:
                l0_lines_by_folio[fid].append({"line": lno, "loc": loc, "tokens": toks})

            # Extrair todos os @NNN;
            for sp in re.findall(r"@\d+;", text):
                ltype = "P" if "P" in loc else ("C/R" if ("C" in loc or "R" in loc) else "L")
                sign_occs[sp].append({
                    "folio": fid, "line": lno, "loc": loc, "ltype": ltype,
                    "H": h, "I": sec, "Q": q, "B": b
                })

    # =========================================================================
    # LINHA 1: Controlo interno de TODOS os @NNN; do manuscrito
    # =========================================================================
    cross_folio_signs = {}
    same_bifolium_cross_hand = []
    same_quire_cross_hand = []
    single_folio_signs = []
    target_signs_detail = {}

    for sp, occs in sorted(sign_occs.items()):
        folios = sorted(set(o["folio"] for o in occs))
        hands = sorted(set(o["H"] for o in occs))
        secs = sorted(set(o["I"] for o in occs))
        ltypes = Counter(o["ltype"] for o in occs)
        bifolia = sorted(set((o["Q"], o["B"]) for o in occs))
        quires = sorted(set(o["Q"] for o in occs))

        if sp in {"@169;", "@170;", "@171;", "@172;", "@195;"}:
            target_signs_detail[sp] = {
                "count": len(occs),
                "folios": folios,
                "hands": hands,
                "sections": secs,
                "locus_types": dict(ltypes),
                "occurrences": occs,
            }

        if len(folios) == 1:
            single_folio_signs.append({"sign": sp, "folio": folios[0], "count": len(occs), "H": hands[0], "I": secs[0]})
        else:
            cross_folio_signs[sp] = {
                "count": len(occs),
                "n_folios": len(folios),
                "hands": hands,
                "sections": secs,
                "locus_types": dict(ltypes),
            }
            # Verificar se há par de ocorrências no mesmo bifólio com mãos diferentes
            for i in range(len(occs)):
                for j in range(i + 1, len(occs)):
                    o1, o2 = occs[i], occs[j]
                    if o1["Q"] == o2["Q"] and o1["Q"] != "?":
                        if o1["B"] == o2["B"] and o1["H"] != o2["H"]:
                            same_bifolium_cross_hand.append((sp, o1["folio"], o1["H"], o2["folio"], o2["H"], o1["Q"], o1["B"]))
                        elif o1["H"] != o2["H"]:
                            same_quire_cross_hand.append((sp, o1["folio"], o1["H"], o2["folio"], o2["H"], o1["Q"]))

    # Resumir distribuição de todos os @NNN; por mão e por tipo de locus
    global_by_hand = Counter(o["H"] for occs in sign_occs.values() for o in occs)
    global_by_ltype = Counter(o["ltype"] for occs in sign_occs.values() for o in occs)

    # =========================================================================
    # LINHA 2: Controlo gráfico — todas as páginas com colunas/grupos L0 (>= 4 linhas)
    # =========================================================================
    l0_pages = []
    for fid, lines in sorted(l0_lines_by_folio.items()):
        if len(lines) < 4:
            continue
        meta = folio_meta.get(fid, {})
        q, b = meta.get("Q", "?"), meta.get("B", "?")
        # Ver que outros fólios estão no mesmo bifólio e se algum é diagrama (I in {A, Z, C})
        sibs = sorted(bifolium_folios.get((q, b), set()))
        diag_in_bif = [s for s in sibs if folio_meta.get(s, {}).get("I") in {"A", "Z", "C"}]
        hands_in_bif = sorted(set(folio_meta.get(s, {}).get("H", "?") for s in sibs))

        all_toks = [t for l in lines for t in l["tokens"]]
        singles = [t for t in all_toks if len(re.sub(r"@\d+;", "", t)) <= 1 or t.startswith("@")]
        words = [t for t in all_toks if t not in singles]

        l0_pages.append({
            "folio": fid,
            "H": meta.get("H", "?"),
            "I": meta.get("I", "?"),
            "L": meta.get("L", "?"),
            "Q_B": f"{q}_B{b}",
            "n_L0_lines": len(lines),
            "n_single_tokens": len(singles),
            "n_multi_words": len(words),
            "single_TTR": round(len(set(singles)) / len(singles), 4) if singles else None,
            "single_H_norm": shannon_norm(singles) if singles else None,
            "diagram_in_same_bifolium": diag_in_bif,
            "hands_in_same_bifolium": hands_in_bif,
            "sample_tokens": all_toks[:10],
        })

    out = {
        "line1_internal_control_rare_signs": {
            "total_distinct_rare_signs_atNNN": len(sign_occs),
            "single_folio_only_count": len(single_folio_signs),
            "cross_folio_count": len(cross_folio_signs),
            "global_occurrences_by_hand": dict(global_by_hand),
            "global_occurrences_by_locus_type": dict(global_by_ltype),
            "same_bifolium_cross_hand_bridges": sorted(set(same_bifolium_cross_hand)),
            "same_quire_cross_hand_bridges": sorted(set(same_quire_cross_hand)),
            "target_f57v_f66r_signs": target_signs_detail,
        },
        "line2_graphic_control_L0_pages": {
            "n_folios_with_4plus_L0_lines": len(l0_pages),
            "pages": l0_pages,
        },
    }

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== LINHA 1: CONTROLO INTERNO (@NNN;) ===")
    print("Total signos distintos @NNN;:", len(sign_occs), "| 1 fólio:", len(single_folio_signs), "| >=2 fólios:", len(cross_folio_signs))
    print("Por mão:", dict(global_by_hand), "| Por locus:", dict(global_by_ltype))
    print("Pontes mesmo bifólio + mãos diferentes:", sorted(set(same_bifolium_cross_hand)))
    print("Pontes mesmo caderno + mãos diferentes:", sorted(set(same_quire_cross_hand)))
    print("\n=== LINHA 2: CONTROLO GRÁFICO (L0 >= 4 linhas) ===")
    for p in l0_pages:
        print(f"  {p['folio']:6s} H={p['H']} I={p['I']} {p['Q_B']:6s} L0={p['n_L0_lines']:2d} (singles={p['n_single_tokens']:2d}, words={p['n_multi_words']:2d}) TTR={p['single_TTR']} Hn={p['single_H_norm']} diag_bif={p['diagram_in_same_bifolium']} hands_bif={p['hands_in_same_bifolium']}")


if __name__ == "__main__":
    main()
