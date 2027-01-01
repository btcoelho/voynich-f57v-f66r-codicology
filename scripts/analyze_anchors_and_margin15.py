#!/usr/bin/env python3
"""
Ponto 1: Mapeamento completo do contexto (secções, tipos de locus, rótulos vs prosa)
das 15 palavras marginais de f66r.1-15 em ZL3b-n.txt.
Ponto 2: Inspeção detalhada das pontes com âncoras visuais:
  - f49v <-> f72r3 (Zodíaco) / f67r2 / f1r / f18v (@192;, @164;, @140;)
  - f68r1/r2 (Astronómica) <-> Herbal A / Farmacêutica (@133;, @167;, @196;)
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
OUT_PATH = BASE / "anchors_and_margin15.json"

MARGIN15 = [
    "rary", "rals", "qor", "dary", "ykeol",
    "saly", "salf", "fary", "qotesy", "ykaly",
    "doly", "saiin", "qokal", "qolsa", "raral",
]

BRIDGE_SIGNS = ["@192;", "@164;", "@140;", "@133;", "@167;", "@196;"]


def parse_meta_fields(comment: str):
    fields = {}
    for part in comment.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            fields[k.strip()] = v.strip()
    return fields


def clean_tokens(text: str):
    clean = re.sub(r"<![^>]*>", "", text)
    clean = re.sub(r"<[^>]+>", "", clean)
    clean = re.sub(r"\[[^\]]*\]", lambda x: x.group(0).split(":")[0].lstrip("["), clean)
    clean = clean.replace("{", "").replace("}", "")
    return [t for t in re.split(r"[.,\s]+", clean) if t and t not in {"-", "="}]


def locus_category(loc: str):
    """Classifica locus ZL em Prose (P), Label/Caption (L/R/C), Title/Other."""
    # Exemplos: +P0, *P0, +L0, @Ls, &Lz, *Cc, +Lx
    m = re.search(r"([A-Za-z]+)", loc)
    code = m.group(1) if m else loc
    if code.startswith("P"):
        return "Prose"
    if code.startswith(("L", "R", "C")):
        return f"Label({code})"
    return f"Other({code})"


def main():
    folio_meta = {}
    word_occurrences = defaultdict(list)
    sign_occurrences = defaultdict(list)
    total_tokens_by_cat = Counter()
    folio_lines = defaultdict(list)

    meta_re = re.compile(r"^<([^>]+)>\s*(?:<!(.*?)>)?")
    line_re = re.compile(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$")

    for raw in ZL_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        raw_s = raw.strip()
        if not raw_s or raw_s.startswith("#"):
            continue
        m_meta = meta_re.match(raw_s)
        if m_meta and "." not in m_meta.group(1):
            fid = m_meta.group(1)
            folio_meta[fid] = parse_meta_fields(m_meta.group(2) or "")
            continue
        m = line_re.match(raw_s)
        if not m:
            continue
        fid, lno, loc, text = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        tokens = clean_tokens(text)
        sec = folio_meta.get(fid, {}).get("I", "?")
        lang = folio_meta.get(fid, {}).get("L", "?")
        lcat = locus_category(loc)
        is_label = lcat.startswith("Label(")

        folio_lines[fid].append({
            "line": lno, "loc": loc, "lcat": lcat,
            "tokens": tokens, "raw": text
        })

        for idx, tok in enumerate(tokens):
            total_tokens_by_cat["Label" if is_label else "Prose"] += 1
            if tok in MARGIN15:
                word_occurrences[tok].append({
                    "folio": fid,
                    "line": lno,
                    "loc": loc,
                    "lcat": lcat,
                    "section": sec,
                    "lang": lang,
                    "pos_in_line": f"{idx+1}/{len(tokens)}",
                    "line_tokens": tokens,
                })
            for bs in BRIDGE_SIGNS:
                if bs in tok:
                    sign_occurrences[bs].append({
                        "folio": fid,
                        "line": lno,
                        "loc": loc,
                        "lcat": lcat,
                        "section": sec,
                        "lang": lang,
                        "token": tok,
                        "line_tokens": tokens,
                    })

    total_all = total_tokens_by_cat["Label"] + total_tokens_by_cat["Prose"]
    baseline_label_rate = round(total_tokens_by_cat["Label"] / total_all, 4)

    # Resumo Ponto 1
    margin15_summary = []
    # Excluir f66r.1-15 da contagem externa
    rare9_label_count = 0
    rare9_total_ext = 0
    for w in MARGIN15:
        occs = word_occurrences[w]
        ext = [o for o in occs if not (o["folio"] == "f66r" and o["line"] <= 15)]
        by_sec = Counter(o["section"] for o in ext)
        by_lcat = Counter(o["lcat"] for o in ext)
        label_hits = [o for o in ext if o["lcat"].startswith("Label(")]
        if len(ext) > 0 and w not in {"saiin", "qokal"}:
            rare9_label_count += len(label_hits)
            rare9_total_ext += len(ext)
        margin15_summary.append({
            "word": w,
            "external_total": len(ext),
            "by_section": dict(by_sec),
            "by_locus_type": dict(by_lcat),
            "label_rate": round(len(label_hits) / len(ext), 4) if ext else None,
            "label_examples": [
                f"{o['folio']}.{o['line']}({o['loc']}, I={o['section']}): {' '.join(o['line_tokens'])}"
                for o in label_hits[:6]
            ],
            "sample_prose": [
                f"{o['folio']}.{o['line']}({o['loc']}, I={o['section']}): {' '.join(o['line_tokens'][:6])}"
                for o in ext if not o["lcat"].startswith("Label(")
            ][:3],
        })

    # Resumo Ponto 2: verificar também se os dois lados das pontes partilham palavras
    bridges_detail = {}
    for bs in BRIDGE_SIGNS:
        occs = sign_occurrences[bs]
        folios_involved = sorted(set(o["folio"] for o in occs))
        # Palavras multi-caractere (sem o signo) nas linhas onde o signo aparece
        words_by_folio = {}
        for fid in folios_involved:
            wset = set()
            for o in occs:
                if o["folio"] == fid:
                    for t in o["line_tokens"]:
                        tc = re.sub(r"@\d+;", "", t)
                        if len(tc) > 1:
                            wset.add(tc)
            words_by_folio[fid] = sorted(wset)
        bridges_detail[bs] = {
            "total_occurrences": len(occs),
            "folios": folios_involved,
            "occurrences": [
                {
                    "folio": o["folio"],
                    "line": o["line"],
                    "loc": o["loc"],
                    "section": o["section"],
                    "lang": o["lang"],
                    "token": o["token"],
                    "context": " ".join(o["line_tokens"][:12]),
                }
                for o in occs
            ],
            "words_in_bridge_lines_by_folio": words_by_folio,
        }

    out = {
        "corpus_baseline": {
            "total_tokens": total_all,
            "label_tokens": total_tokens_by_cat["Label"],
            "prose_tokens": total_tokens_by_cat["Prose"],
            "baseline_label_rate": baseline_label_rate,
        },
        "point1_margin15_external_context": {
            "non_common_7words_label_rate": round(rare9_label_count / rare9_total_ext, 4) if rare9_total_ext else 0,
            "non_common_7words_label_hits": rare9_label_count,
            "non_common_7words_total_ext": rare9_total_ext,
            "words": margin15_summary,
        },
        "point2_visual_anchor_bridges": bridges_detail,
    }

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False)[:12000])


if __name__ == "__main__":
    main()
