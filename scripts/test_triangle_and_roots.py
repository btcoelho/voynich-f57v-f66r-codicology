#!/usr/bin/env python3
"""
Teste 1: Enriquecimento estatístico (normalizado pelo tamanho do fólio + Monte Carlo)
de palavras raras (freq <= 15 fora de f57v/f66r.1-15) de f57v + f66r.1-15
nos fólios de Receitas (f103r-f116r) e no Caderno 8 (f58r/v, f66r/v).

Teste 2: Proximidade morfológica (Levenshtein <= 1 e prefixo/sufixo) dos hapax
de f57v + f66r.1-15 face ao sub-grafo alvo (f58r, f58v, f66r, f105v, f107r, f108v, f111r)
vs. controlo aleatório de Linguagem B com vocabulário de tamanho equivalente.
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
F57V_PATH = BASE / "f57v_all_rings.json"
OUT_PATH = BASE / "triangle_and_roots_results.json"

random.seed(42)


def clean_tokens(text: str):
    clean = re.sub(r"<![^>]*>", "", text)
    clean = re.sub(r"<[^>]+>", "", clean)
    clean = re.sub(r"\[[^\]]*\]", lambda x: x.group(0).split(":")[0].lstrip("["), clean)
    clean = clean.replace("{", "").replace("}", "")
    return [t for t in re.split(r"[.,\s]+", clean) if t and t not in {"-", "="}]


def levenshtein_1(a: str, b: str) -> bool:
    """Retorna True se a distância de Levenshtein entre a e b for exatamente 1."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) == 1
    # Garantir len(short) + 1 == len(long)
    short, long_ = (a, b) if la < lb else (b, a)
    i = j = diffs = 0
    while i < len(short) and j < len(long_):
        if short[i] == long_[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def edit_relation(hapax: str, neighbor: str) -> str:
    if len(neighbor) == len(hapax) + 1:
        if neighbor.endswith(hapax):
            return f"prefix:+{neighbor[0]}"
        if neighbor.startswith(hapax):
            return f"suffix:+{neighbor[-1]}"
        return "insert_mid"
    if len(hapax) == len(neighbor) + 1:
        if hapax.endswith(neighbor):
            return f"drop_prefix:-{hapax[0]}"
        if hapax.startswith(neighbor):
            return f"drop_suffix:-{hapax[-1]}"
        return "delete_mid"
    # substituição
    for idx, (c1, c2) in enumerate(zip(hapax, neighbor)):
        if c1 != c2:
            pos = "init" if idx == 0 else ("final" if idx == len(hapax) - 1 else "mid")
            return f"sub_{pos}:{c1}->{c2}"
    return "other"


def main():
    folio_lines = defaultdict(list)
    folio_meta = {}
    meta_re = re.compile(r"^<([^>]+)>\s*(?:<!(.*?)>)?")
    line_re = re.compile(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$")

    for raw in ZL_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        raw_s = raw.strip()
        if not raw_s or raw_s.startswith("#"):
            continue
        m_meta = meta_re.match(raw_s)
        if m_meta and "." not in m_meta.group(1):
            folio_meta[m_meta.group(1)] = m_meta.group(2) or ""
            continue
        m = line_re.match(raw_s)
        if not m:
            continue
        fid, lno, loc, text = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        folio_lines[fid].append({"line": lno, "loc": loc, "tokens": clean_tokens(text), "raw": text})

    # --- Conjuntos de consulta: f57v (todas as camadas) e f66r.1-15 ---
    f57v_rings = json.loads(F57V_PATH.read_text(encoding="utf-8"))
    f57v_center = [t for l in folio_lines["f57v"] if l["line"] >= 6 for t in l["tokens"]]
    f57v_words = set(
        t for r in f57v_rings for t in r["tokens"]
        if len(re.sub(r"@\d+;", "", t)) > 1 and "@" not in t and "?" not in t
    ) | set(
        t for t in f57v_center
        if len(re.sub(r"@\d+;", "", t)) > 1 and "@" not in t and "?" not in t
    )
    f66r_m15 = set(
        l["tokens"][0] for l in folio_lines["f66r"]
        if 1 <= l["line"] <= 15 and l["tokens"]
    )
    query_words = f57v_words | f66r_m15

    # Frequência externa global (excluindo f57v e f66r.1-15)
    ext_freq = Counter()
    folio_words = {}
    for fid, lines in folio_lines.items():
        ws = []
        for l in lines:
            if fid == "f57v":
                continue
            if fid == "f66r" and l["line"] <= 49:
                continue
            for t in l["tokens"]:
                if len(re.sub(r"@\d+;", "", t)) > 1 and "@" not in t and "?" not in t:
                    ws.append(t)
                    ext_freq[t] += 1
        folio_words[fid] = ws

    rare_query = {w for w in query_words if 1 <= ext_freq[w] <= 15}
    hapax_query = sorted(w for w in query_words if ext_freq[w] == 0)

    # ==========================================================
    # TESTE 1: Enriquecimento nos 23 fólios de Receitas (f103r-f116r)
    # ==========================================================
    recipe_folios = [
        fid for fid, meta in folio_meta.items()
        if "$I=S" in meta and fid in folio_words and len(folio_words[fid]) > 0
    ]
    # Pool de tokens das Receitas para permutação (controlo exato de tamanho do fólio)
    recipe_pool = []
    recipe_sizes = {}
    for fid in sorted(recipe_folios):
        ws = folio_words[fid]
        recipe_sizes[fid] = len(ws)
        recipe_pool.extend(ws)

    # Contagem observada de hits de rare_query por fólio de Receitas
    obs_hits = {}
    obs_unique = {}
    for fid in sorted(recipe_folios):
        ws = folio_words[fid]
        matched = [w for w in ws if w in rare_query]
        obs_hits[fid] = len(matched)
        obs_unique[fid] = sorted(set(matched))

    # Permutação Monte Carlo (10 000 iterações) mantendo tamanhos dos fólios
    n_perm = 10000
    is_rare_flags = [1 if w in rare_query else 0 for w in recipe_pool]
    total_rare_in_recipes = sum(is_rare_flags)
    ge_counts = Counter()
    sorted_r_fids = sorted(recipe_folios)
    sizes_list = [recipe_sizes[fid] for fid in sorted_r_fids]

    for _ in range(n_perm):
        random.shuffle(is_rare_flags)
        idx = 0
        for fid, sz in zip(sorted_r_fids, sizes_list):
            c = sum(is_rare_flags[idx : idx + sz])
            if c >= obs_hits[fid]:
                ge_counts[fid] += 1
            idx += sz

    recipe_table = []
    for fid in sorted_r_fids:
        sz = recipe_sizes[fid]
        hits = obs_hits[fid]
        rate100 = (hits / sz) * 100 if sz else 0.0
        recipe_table.append({
            "folio": fid,
            "n_words": sz,
            "rare_hits": hits,
            "rate_per_100": round(rate100, 3),
            "p_value": round(ge_counts[fid] / n_perm, 4),
            "matched_words": obs_unique[fid],
        })
    recipe_table.sort(key=lambda x: (x["p_value"], -x["rate_per_100"]))

    # Também avaliar o Caderno 8 (f58r, f58v, f66r, f66v) face a todos os fólios de Linguagem B
    lang_b_folios = [
        fid for fid, meta in folio_meta.items()
        if "$L=B" in meta and fid != "f57v" and len(folio_words.get(fid, [])) >= 50
    ]
    lang_b_rates = []
    for fid in sorted(lang_b_folios):
        ws = folio_words[fid]
        matched = [w for w in ws if w in rare_query]
        lang_b_rates.append({
            "folio": fid,
            "n_words": len(ws),
            "rare_hits": len(matched),
            "rate_per_100": round((len(matched) / len(ws)) * 100, 3),
            "matched_words": sorted(set(matched)),
        })
    lang_b_rates.sort(key=lambda x: -x["rate_per_100"])

    # Contexto exato das ocorrências raras em f107r, f105v e f58r/v
    target_contexts = {}
    for fid in ["f107r", "f105v", "f58r", "f58v"]:
        hits_ctx = []
        for l in folio_lines[fid]:
            found = [w for w in l["tokens"] if w in rare_query]
            if found:
                hits_ctx.append({
                    "line": l["line"],
                    "loc": l["loc"],
                    "matched": found,
                    "text": " ".join(l["tokens"]),
                })
        target_contexts[fid] = hits_ctx

    # ==========================================================
    # TESTE 2: Hapax de f57v + f66r.1-15 -> vizinhos a Levenshtein = 1
    # ==========================================================
    all_ext_vocab = set(ext_freq.keys())
    subgraph_folios = ["f58r", "f58v", "f66r", "f105v", "f107r", "f108v", "f111r"]
    subgraph_vocab = set(w for fid in subgraph_folios for w in folio_words.get(fid, []))

    hapax_neighbors_global = {}
    hapax_neighbors_sub = {}
    relation_counts_global = Counter()
    relation_counts_sub = Counter()

    for h in hapax_query:
        g_nbrs = [w for w in all_ext_vocab if levenshtein_1(h, w)]
        s_nbrs = [w for w in subgraph_vocab if levenshtein_1(h, w)]
        if g_nbrs:
            g_nbrs.sort(key=lambda w: -ext_freq[w])
            hapax_neighbors_global[h] = [
                {"word": w, "freq": ext_freq[w], "rel": edit_relation(h, w)}
                for w in g_nbrs[:6]
            ]
            for w in g_nbrs:
                relation_counts_global[edit_relation(h, w).split(":")[0]] += 1
        if s_nbrs:
            s_nbrs.sort(key=lambda w: -ext_freq[w])
            hapax_neighbors_sub[h] = [
                {"word": w, "freq": ext_freq[w], "rel": edit_relation(h, w)}
                for w in s_nbrs[:6]
            ]
            for w in s_nbrs:
                relation_counts_sub[edit_relation(h, w).split(":")[0]] += 1

    obs_hapax_with_sub_nbr = len(hapax_neighbors_sub)

    # Controlo Monte Carlo para Teste 2: 2 000 subconjuntos aleatórios de 7 fólios de Linguagem B
    # (excluindo o sub-grafo) com tamanho de vocabulário comparável
    other_b_folios = [fid for fid in lang_b_folios if fid not in subgraph_folios]
    # Pré-computar para cada hapax quais fólios de other_b_folios contêm um vizinho a distância 1
    folio_to_vocab = {fid: set(folio_words[fid]) for fid in other_b_folios}
    hapax_to_other_folios = {}
    for h in hapax_query:
        g_set = {w for w in all_ext_vocab if levenshtein_1(h, w)}
        hapax_to_other_folios[h] = {fid for fid in other_b_folios if folio_to_vocab[fid] & g_set}

    n_ctrl = 2000
    ctrl_counts = []
    ctrl_ge = 0
    for _ in range(n_ctrl):
        samp_fids = set(random.sample(other_b_folios, len(subgraph_folios)))
        c = sum(1 for h in hapax_query if hapax_to_other_folios[h] & samp_fids)
        ctrl_counts.append(c)
        if c >= obs_hapax_with_sub_nbr:
            ctrl_ge += 1

    out = {
        "summary_counts": {
            "total_query_words_f57v_plus_f66r_m15": len(query_words),
            "rare_query_words_1_to_15": sorted(rare_query),
            "n_rare_query": len(rare_query),
            "hapax_query_words": hapax_query,
            "n_hapax_query": len(hapax_query),
        },
        "test1_recipes_enrichment": {
            "n_recipe_folios": len(recipe_folios),
            "total_rare_hits_in_recipes": total_rare_in_recipes,
            "top10_recipes_by_pvalue": recipe_table[:10],
            "top12_langB_folios_by_rate": lang_b_rates[:12],
            "target_contexts": target_contexts,
        },
        "test2_hapax_morphological_neighbors": {
            "subgraph_folios": subgraph_folios,
            "subgraph_vocab_size": len(subgraph_vocab),
            "hapax_with_global_lev1_neighbor": len(hapax_neighbors_global),
            "hapax_with_subgraph_lev1_neighbor": obs_hapax_with_sub_nbr,
            "ctrl_random7_langB_mean": round(sum(ctrl_counts) / len(ctrl_counts), 2),
            "ctrl_random7_langB_p_value": round(ctrl_ge / n_ctrl, 4),
            "relation_types_global": relation_counts_global.most_common(),
            "relation_types_subgraph": relation_counts_sub.most_common(),
            "hapax_neighbors_subgraph": hapax_neighbors_sub,
            "hapax_neighbors_global_sample": hapax_neighbors_global,
        },
    }

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("TOP 8 RECIPES:", json.dumps(recipe_table[:8], indent=2))
    print("TOP 10 LANG-B:", json.dumps(lang_b_rates[:10], indent=2))
    print("TEST 2 SUMMARY:", json.dumps({
        k: out["test2_hapax_morphological_neighbors"][k]
        for k in [
            "n_hapax_query", "hapax_with_global_lev1_neighbor",
            "hapax_with_subgraph_lev1_neighbor", "ctrl_random7_langB_mean",
            "ctrl_random7_langB_p_value", "relation_types_subgraph"
        ] if k in out["test2_hapax_morphological_neighbors"]
    }, indent=2))


if __name__ == "__main__":
    main()
