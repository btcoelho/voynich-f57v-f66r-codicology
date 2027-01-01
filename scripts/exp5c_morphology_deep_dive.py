#!/usr/bin/env python3
"""
EXPERIÊNCIA 5C (5C.1 a 5C.4):
  5C.1 — Distribuição de -ary, -aly, -oly, r-, s-, q-, ausência de ch/sh por classe.
  5C.2 — Posição de palavras -ary/-aly/-oly dentro de rótulos multi-palavra vs isolados.
  5C.3 — Vizinhos morfológicos (Levenshtein=1 ou mesmo prefixo/sufixo) das 15 palavras de f66r.1-15.
  5C.4 — Controlo contra listas curtas reais por fólio (páginas com 8..30 rótulos ou tokens Cc/L0).
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
OUT_PATH = BASE / "exp5c_results.json"

M15 = [
    "rary", "rals", "qor", "dary", "ykeol",
    "saly", "salf", "fary", "qotesy", "ykaly",
    "doly", "saiin", "qokal", "qolsa", "raral",
]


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


def lev1(a, b):
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, l = (a, b) if len(a) < len(b) else (b, a)
    i = j = diffs = 0
    while i < len(s) and j < len(l):
        if s[i] == l[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def main():
    folio_meta = {}
    pools = defaultdict(list)
    # Guardar linhas de rótulos para 5C.2 e listas por fólio para 5C.4
    label_lines = []
    short_lists_by_folio = defaultdict(list)
    vocab_classes = defaultdict(Counter)

    meta_re = re.compile(r"^<([^>.]+)>\s*<!(.*?)>")
    line_re = re.compile(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$")

    for raw in ZL_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        m = meta_re.match(s)
        if m:
            folio_meta[m.group(1)] = parse_meta(m.group(2))
            continue
        ml = line_re.match(s)
        if ml:
            fid, lno, loc, text = ml.group(1), int(ml.group(2)), ml.group(3), ml.group(4)
            meta = folio_meta.get(fid, {})
            h = meta.get("H", "?")
            sec = meta.get("I", "?")
            toks = [t for t in clean_tokens(text) if len(re.sub(r"@\d+;", "", t)) > 1 and "@" not in t and "?" not in t]
            if not toks:
                continue

            if fid == "f66r" and 1 <= lno <= 15:
                pools["f66r_m15"].extend(toks)
                continue

            cls = None
            if "Lf" in loc:
                cls = "Labels_Pharma_Lf"
            elif "Lz" in loc:
                cls = "Labels_Zodiac_Lz"
            elif "Ls" in loc or (("Ri" in loc or "Ro" in loc) and sec in {"A", "C"}):
                cls = "Labels_Astro_Ls_R"
            elif "Ln" in loc:
                cls = "Labels_Balneo_Ln"
            elif "P" in loc:
                cls = "Prose_Hand5" if h == "5" else "Prose_All"

            if cls:
                pools[cls].extend(toks)
                if cls == "Prose_Hand5":
                    pools["Prose_All"].extend(toks)
                for t in toks:
                    vocab_classes[t][cls] += 1

            if any(x in loc for x in ["Lf", "Lz", "Ls", "Ln", "Ri", "Ro"]):
                label_lines.append({"folio": fid, "line": lno, "loc": loc, "cls": cls, "tokens": toks})
                short_lists_by_folio[(fid, cls)].extend(toks)

    # =========================================================================
    # 5C.1 — Distribuição detalhada de sufixos e prefixos
    # =========================================================================
    dist_table = {}
    for pname, ws in pools.items():
        n = len(ws)
        dist_table[pname] = {
            "n": n,
            "ary_pct": round(100 * sum(w.endswith("ary") for w in ws) / n, 2),
            "aly_pct": round(100 * sum(w.endswith("aly") for w in ws) / n, 2),
            "oly_pct": round(100 * sum(w.endswith("oly") for w in ws) / n, 2),
            "any_ary_aly_oly_pct": round(100 * sum(w.endswith(("ary", "aly", "oly")) for w in ws) / n, 2),
            "prefix_r_pct": round(100 * sum(w.startswith("r") for w in ws) / n, 2),
            "prefix_s_pct": round(100 * sum(w.startswith("s") for w in ws) / n, 2),
            "prefix_q_pct": round(100 * sum(w.startswith("q") for w in ws) / n, 2),
            "no_ch_sh_pct": round(100 * sum(("ch" not in w and "sh" not in w) for w in ws) / n, 2),
        }

    # =========================================================================
    # 5C.2 — Contexto posicional dentro dos rótulos
    # =========================================================================
    pos_stats = {"target_suffix": Counter(), "other_label_words": Counter()}
    for ll in label_lines:
        toks = ll["tokens"]
        n = len(toks)
        for idx, t in enumerate(toks):
            bucket = "target_suffix" if t.endswith(("ary", "aly", "oly")) else "other_label_words"
            if n == 1:
                pos_stats[bucket]["solo_1word"] += 1
            elif idx == 0:
                pos_stats[bucket]["multi_first"] += 1
            elif idx == n - 1:
                pos_stats[bucket]["multi_last"] += 1
            else:
                pos_stats[bucket]["multi_mid"] += 1

    # =========================================================================
    # 5C.3 — Famílias lexicais / vizinhos morfológicos (Levenshtein = 1) de M15
    # =========================================================================
    all_vocab = set(vocab_classes.keys())
    families = {}
    for w in M15:
        nbrs = sorted([v for v in all_vocab if lev1(w, v)], key=lambda x: -sum(vocab_classes[x].values()))
        families[w] = [
            {
                "neighbor": v,
                "total": sum(vocab_classes[v].values()),
                "in_labels": sum(cnt for c, cnt in vocab_classes[v].items() if c.startswith("Labels_")),
                "top_classes": vocab_classes[v].most_common(3),
            }
            for v in nbrs[:5]
        ]

    # =========================================================================
    # 5C.4 — Controlo contra listas curtas reais por fólio (8 <= n <= 35 tokens)
    # =========================================================================
    short_lists = []
    for (fid, cls), toks in sorted(short_lists_by_folio.items()):
        n = len(toks)
        if 8 <= n <= 35:
            no_chsh = sum(("ch" not in w and "sh" not in w) for w in toks) / n
            ary_aly_oly = sum(w.endswith(("ary", "aly", "oly")) for w in toks) / n
            short_lists.append({
                "folio": fid,
                "class": cls,
                "n": n,
                "no_ch_sh_pct": round(100 * no_chsh, 1),
                "ary_aly_oly_pct": round(100 * ary_aly_oly, 1),
            })
    short_lists.sort(key=lambda x: (-x["ary_aly_oly_pct"], -x["no_ch_sh_pct"]))

    out = {
        "5C1_distribution": dist_table,
        "5C2_label_position": {k: dict(v) for k, v in pos_stats.items()},
        "5C3_morphological_neighbors": families,
        "5C4_short_lists_control_top12": short_lists[:12],
        "5C4_total_short_lists_compared": len(short_lists),
    }

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== 5C.1 DISTRIBUIÇÃO ===")
    for k, v in dist_table.items():
        print(f"  {k:18s} (n={v['n']:5d}): -ary={v['ary_pct']:5.2f}% -aly={v['aly_pct']:5.2f}% -oly={v['oly_pct']:5.2f}% | sum={v['any_ary_aly_oly_pct']:5.2f}% | r-={v['prefix_r_pct']:5.2f}% s-={v['prefix_s_pct']:5.2f}% q-={v['prefix_q_pct']:5.2f}% | no_chsh={v['no_ch_sh_pct']:5.2f}%")
    print("\n=== 5C.2 POSIÇÃO NOS RÓTULOS ===")
    print(json.dumps(out["5C2_label_position"], indent=2))
    print(f"\n=== 5C.4 TOP 10 LISTAS CURTAS REAIS (total={len(short_lists)}) ===")
    for sl in short_lists[:10]:
        print(" ", sl)


if __name__ == "__main__":
    main()
