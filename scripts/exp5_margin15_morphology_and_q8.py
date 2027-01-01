#!/usr/bin/env python3
"""
EXPERIÊNCIA 5 (5A + 5B): Análise linguística/morfológica de f66r.1-15
comparada com todas as classes de rótulos e prosa do manuscrito + contexto de f58-f65 (Q=H).
"""
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
OUT_PATH = BASE / "exp5_margin15_results.json"

random.seed(42)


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


def morph_profile(words):
    n = len(words)
    if n == 0:
        return {}
    has_ch_sh = sum(1 for w in words if "ch" in w or "sh" in w) / n
    ends_y = sum(1 for w in words if w.endswith("y")) / n
    ends_ary_aly_oly = sum(1 for w in words if w.endswith(("ary", "aly", "oly"))) / n
    starts_q = sum(1 for w in words if w.startswith("q")) / n
    starts_rs = sum(1 for w in words if w.startswith(("r", "s"))) / n
    mean_len = sum(len(w) for w in words) / n
    return {
        "n": n,
        "has_ch_sh_rate": round(has_ch_sh, 4),
        "ends_y_rate": round(ends_y, 4),
        "ends_ary_aly_oly_rate": round(ends_ary_aly_oly, 4),
        "starts_q_rate": round(starts_q, 4),
        "starts_rs_rate": round(starts_rs, 4),
        "mean_len": round(mean_len, 3),
    }


def main():
    folio_meta = {}
    pools = defaultdict(list)
    f66r_m15 = []
    q8_context = defaultdict(list)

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

            if fid == "f66r" and 1 <= lno <= 15:
                f66r_m15.extend(toks)
                continue

            if fid in {"f58r", "f58v", "f65r", "f65v"}:
                q8_context[fid].append({"line": lno, "loc": loc, "tokens": toks})

            # Classificar pools
            if "Lf" in loc:
                pools["Labels_Pharma_Lf"].extend(toks)
            elif "Lz" in loc:
                pools["Labels_Zodiac_Lz"].extend(toks)
            elif "Ls" in loc or (("Ri" in loc or "Ro" in loc) and sec in {"A", "C"}):
                pools["Labels_Astro_Ls_R"].extend(toks)
            elif "Ln" in loc:
                pools["Labels_Balneo_Ln"].extend(toks)
            elif "P" in loc:
                if h == "5":
                    pools["Prose_Hand5"].extend(toks)
                elif h == "1":
                    pools["Prose_Hand1"].extend(toks)
                elif h == "3":
                    pools["Prose_Hand3"].extend(toks)
                elif h == "2":
                    pools["Prose_Hand2"].extend(toks)

    target_prof = morph_profile(f66r_m15)

    # Comparar perfis e correr Monte Carlo (10 000 amostras de 15 palavras de cada pool):
    # Com que frequência 15 palavras aleatórias de cada pool têm has_ch_sh == 0 AND ends_ary_aly_oly >= 0.33 (5/15)?
    comparisons = {}
    n_perm = 10000
    for pname, words in sorted(pools.items()):
        prof = morph_profile(words)
        # Distância normalizada simples (sem mean_len, usando as 5 proporções)
        keys = ["has_ch_sh_rate", "ends_y_rate", "ends_ary_aly_oly_rate", "starts_q_rate", "starts_rs_rate"]
        dist = math.sqrt(sum((target_prof[k] - prof[k]) ** 2 for k in keys))

        mc_zero_chsh = 0
        mc_both = 0
        if len(words) >= 15:
            for _ in range(n_perm):
                samp = random.sample(words, 15)
                z_chsh = sum(1 for w in samp if "ch" in w or "sh" in w) == 0
                ary_n = sum(1 for w in samp if w.endswith(("ary", "aly", "oly")))
                if z_chsh:
                    mc_zero_chsh += 1
                    if ary_n >= 5:
                        mc_both += 1

        comparisons[pname] = {
            "profile": prof,
            "dist_to_f66r_m15": round(dist, 4),
            "p_15words_zero_ch_sh": round(mc_zero_chsh / n_perm, 4),
            "p_15words_zero_ch_sh_AND_5plus_ary_aly_oly": round(mc_both / n_perm, 4),
        }

    # 5B: Resumo de f58r, f58v, f65r, f65v (Quire 8 Bifolium 2, que envolve f59-f64)
    q8_summary = {}
    for fid in ["f58r", "f58v", "f65r", "f65v"]:
        lines = q8_context[fid]
        toks = [t for l in lines for t in l["tokens"]]
        q8_summary[fid] = {
            "meta": folio_meta.get(fid, {}),
            "n_lines": len(lines),
            "n_words": len(toks),
            "first_line": " ".join(lines[0]["tokens"]) if lines else "",
            "last_line": " ".join(lines[-1]["tokens"]) if lines else "",
        }

    out = {
        "f66r_m15_words": f66r_m15,
        "f66r_m15_profile": target_prof,
        "comparisons_vs_labels_and_prose": comparisons,
        "q8_bifolium2_surrounding_f59_f64": q8_summary,
    }

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("f66r.1-15 profile:", target_prof)
    print("\n=== COMPARAÇÕES MORFOLÓGICAS (ordenado por distância) ===")
    for pname, data in sorted(comparisons.items(), key=lambda x: x[1]["dist_to_f66r_m15"]):
        p = data["profile"]
        print(f"  {pname:20s} (n={p['n']:5d}): dist={data['dist_to_f66r_m15']:.4f} | ch/sh={p['has_ch_sh_rate']:.3f} | -y={p['ends_y_rate']:.3f} | -ary/aly/oly={p['ends_ary_aly_oly_rate']:.3f} | p(0 ch/sh)={data['p_15words_zero_ch_sh']:.4f} | p(both)={data['p_15words_zero_ch_sh_AND_5plus_ary_aly_oly']:.4f}")
    print("\n=== CADERNO 8 BIFÓLIO 2 (f58 + f65, em volta de f59-f64) ===")
    for fid, info in q8_summary.items():
        print(f"  {fid}: {info['meta']} | lines={info['n_lines']}, words={info['n_words']} | first='{info['first_line'][:60]}'")


if __name__ == "__main__":
    main()
