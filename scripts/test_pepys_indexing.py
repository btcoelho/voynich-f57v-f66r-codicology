#!/usr/bin/env python3
"""
Teste quantitativo da hipótese de indexação `volvelle -> blocos de texto`
(modelo MS Pepys 911) aplicada ao eixo Voynich `f57v <-> f66r`.
"""
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
F57V_PATH = BASE / "f57v_all_rings.json"
OUT_PATH = BASE / "pepys_indexing_test.json"

random.seed(42)


def parse_zl(path: Path):
    """Extrai linhas por fólio e metadados básicos de ZL3b-n.txt."""
    folio_lines = defaultdict(list)
    folio_meta = {}
    all_b_words = []

    meta_re = re.compile(r"^<([^>]+)>\s*(?:<!(.*?)>)?")
    line_re = re.compile(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$")

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        m_meta = meta_re.match(raw)
        if m_meta and "." not in m_meta.group(1):
            fid = m_meta.group(1)
            comment = m_meta.group(2) or ""
            folio_meta[fid] = comment
            continue
        m = line_re.match(raw)
        if not m:
            continue
        fid, lno, loc, text = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        # Limpar anotações inline <!...> e marcadores <->, <$>, etc.
        clean = re.sub(r"<![^>]*>", "", text)
        clean = re.sub(r"<[^>]+>", "", clean)
        clean = re.sub(r"\[[^\]]*\]", lambda x: x.group(0).split(":")[0].lstrip("["), clean)
        clean = clean.replace("{", "").replace("}", "")
        tokens = [t for t in re.split(r"[.,\s]+", clean) if t and t not in {"-", "="}]
        folio_lines[fid].append({"line": lno, "loc": loc, "tokens": tokens, "raw": text})

        if "L=B" in folio_meta.get(fid, "") and "P" in loc:
            all_b_words.extend(tokens)

    return folio_lines, folio_meta, all_b_words


def circular_autocorr(seq):
    n = len(seq)
    res = {}
    for lag in range(1, n // 2 + 1):
        matches = sum(1 for i in range(n) if seq[i] == seq[(i + lag) % n])
        res[lag] = matches / n
    best_lag = max(res, key=res.get)
    return best_lag, res[best_lag], res


def bigrams_of_seq(seq):
    return Counter((seq[i], seq[i + 1]) for i in range(len(seq) - 1))


def char_ngrams(words, n=2):
    c = Counter()
    for w in words:
        w_clean = re.sub(r"@\d+;", "", w)
        if len(w_clean) >= n:
            for i in range(len(w_clean) - n + 1):
                c[w_clean[i : i + n]] += 1
    return c


def cosine_sim(c1: Counter, c2: Counter):
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    num = sum(c1[k] * c2[k] for k in common)
    den = math.sqrt(sum(v * v for v in c1.values())) * math.sqrt(sum(v * v for v in c2.values()))
    return num / den if den > 0 else 0.0


def main():
    folio_lines, folio_meta, all_b_words = parse_zl(ZL_PATH)
    f57v_rings = json.loads(F57V_PATH.read_text(encoding="utf-8"))

    # --- Dados de f66r ---
    f66r = folio_lines["f66r"]
    margin_words = [l["tokens"][0] for l in f66r if 1 <= l["line"] <= 15 and l["tokens"]]
    margin_chars = [l["tokens"][0] for l in f66r if 16 <= l["line"] <= 49 and l["tokens"]]
    body_lines = [l for l in f66r if 50 <= l["line"] <= 81]
    body_words = [t for l in body_lines for t in l["tokens"]]

    # Parágrafos P1..P5
    paragraphs = []
    cur = []
    for l in body_lines:
        if l["loc"].startswith("+P") or l["loc"].startswith("*P") or l["line"] == 50:
            if cur:
                paragraphs.append(cur)
            cur = [l]
        else:
            cur.append(l)
    if cur:
        paragraphs.append(cur)

    # --- Dados de f57v ---
    ring1 = f57v_rings[0]["tokens"]
    ring2 = f57v_rings[1]["tokens"]  # 68 tokens
    ring3 = f57v_rings[2]["tokens"]
    ring4 = f57v_rings[3]["tokens"]
    # Rótulos centrais de f57v
    f57v_center = [t for l in folio_lines["f57v"] if l["line"] >= 6 for t in l["tokens"]]
    f57v_all_words = [t for t in (ring1 + ring3 + ring4 + f57v_center) if len(re.sub(r"@\d+;", "", t)) > 1]

    # ==========================================================
    # TESTE 1: Estrutura de f66r.16-49 (34 = 2x17) vs f57v Anel 2 (68 = 4x17)
    # ==========================================================
    # Normalizar @169;v -> @169; para comparar signos individuais
    r2_norm = ["@169;" if t == "@169;v" else t for t in ring2]
    m_norm = ["@169;" if t == "@169;v" else t for t in margin_chars]

    best_lag_m, best_ac_m, ac_all_m = circular_autocorr(m_norm)
    ac_lag17_m = ac_all_m.get(17, 0.0)

    # Sobreposição de alfabeto, bigramas diretos e alinhamento em janelas de 34 do Anel 2
    r2_set = set(r2_norm)
    m_set = set(m_norm)
    overlap_alpha = sorted(r2_set & m_set)

    # Melhor alinhamento circular entre m_norm (34) e qualquer fatia contígua de 34 de r2_norm (circular)
    r2_double = r2_norm + r2_norm
    best_win_matches = -1
    best_win_offset = -1
    for off in range(len(r2_norm)):
        win = r2_double[off : off + len(m_norm)]
        matches = sum(1 for a, b in zip(m_norm, win) if a == b)
        if matches > best_win_matches:
            best_win_matches = matches
            best_win_offset = off

    # Bigramas adjacentes em comum
    bg_r2 = bigrams_of_seq(r2_norm)
    bg_m = bigrams_of_seq(m_norm)
    bg_overlap = sum(min(bg_r2[k], bg_m[k]) for k in set(bg_r2) & set(bg_m))

    # Controlo Monte Carlo (10 000 permutações de m_norm)
    n_perm = 10000
    perm_win_ge = 0
    perm_bg_ge = 0
    perm_ac17_ge = 0
    m_copy = list(m_norm)
    for _ in range(n_perm):
        random.shuffle(m_copy)
        # janela
        bw = max(sum(1 for a, b in zip(m_copy, r2_double[off : off + len(m_copy)]) if a == b) for off in range(len(r2_norm)))
        if bw >= best_win_matches:
            perm_win_ge += 1
        # bigramas
        bg_p = bigrams_of_seq(m_copy)
        bgo = sum(min(bg_r2[k], bg_p[k]) for k in set(bg_r2) & set(bg_p))
        if bgo >= bg_overlap:
            perm_bg_ge += 1
        # lag 17
        ac17 = sum(1 for i in range(len(m_copy)) if m_copy[i] == m_copy[(i + 17) % len(m_copy)]) / len(m_copy)
        if ac17 >= ac_lag17_m:
            perm_ac17_ge += 1

    # Posições dos signos especiais em f66r.16-49
    special_positions = [
        {"line": l["line"], "idx_0": i, "idx_1": i + 1, "sign": l["tokens"][0]}
        for i, l in enumerate([x for x in f66r if 16 <= x["line"] <= 49])
        if "@" in l["tokens"][0]
    ]

    # ==========================================================
    # TESTE 2: Afinidade lexical e de n-gramas:
    # f66r.1-15 (15 palavras marginais) vs f57v vs f66r.50-81 vs Ling. B
    # ==========================================================
    cos_m15_f57v = cosine_sim(char_ngrams(margin_words, 2), char_ngrams(f57v_all_words, 2))
    cos_m15_f66r_body = cosine_sim(char_ngrams(margin_words, 2), char_ngrams(body_words, 2))
    cos_f57v_f66r_body = cosine_sim(char_ngrams(f57v_all_words, 2), char_ngrams(body_words, 2))

    # Exact word overlap
    exact_m15_f57v = sorted(set(margin_words) & set(f57v_all_words))
    exact_m15_f66r = sorted(set(margin_words) & set(body_words))

    # Monte Carlo: 10 000 amostras de 15 palavras aleatórias de Linguagem B vs f57v
    perm_cos_ge = 0
    f57v_ng2 = char_ngrams(f57v_all_words, 2)
    for _ in range(n_perm):
        samp = random.sample(all_b_words, 15)
        if cosine_sim(char_ngrams(samp, 2), f57v_ng2) >= cos_m15_f57v:
            perm_cos_ge += 1

    # ==========================================================
    # TESTE 3: Afinidade de f57v com todos os fólios do Caderno 8 (Q=H: f57r-f66v)
    # ==========================================================
    q8_folios = [fid for fid, meta in folio_meta.items() if "Q=H" in meta]
    q8_scores = []
    for fid in sorted(q8_folios):
        lines = folio_lines[fid]
        words = [t for l in lines for t in l["tokens"] if len(re.sub(r"@\d+;", "", t)) > 1]
        if fid == "f57v" or not words:
            continue
        sim = cosine_sim(f57v_ng2, char_ngrams(words, 2))
        exact = len(set(f57v_all_words) & set(words))
        q8_scores.append({"folio": fid, "n_words": len(words), "bigram_cosine_vs_f57v": round(sim, 4), "exact_shared_words": exact})
    q8_scores.sort(key=lambda x: x["bigram_cosine_vs_f57v"], reverse=True)

    # ==========================================================
    # TESTE 4: Mapeamento posicional em f66r (parágrafos P1-P5 e iniciais)
    # ==========================================================
    para_info = []
    for idx, p in enumerate(paragraphs, 1):
        p_words = [t for l in p for t in l["tokens"]]
        first_chars = Counter(w[0] for w in p_words if w)
        para_info.append({
            "paragraph": f"P{idx}",
            "lines": f"{p[0]['line']}-{p[-1]['line']}",
            "n_lines": len(p),
            "n_words": len(p_words),
            "first_word": p_words[0] if p_words else "",
            "top3_initials": first_chars.most_common(3),
        })

    # Verificar se os 34 signos de f66r.16-49 coincidem com iniciais mais comuns ou palavras-chave
    results = {
        "test1_ring2_vs_f66r_margin_chars": {
            "ring2_len": len(r2_norm),
            "margin_chars_len": len(m_norm),
            "margin_chars_seq": m_norm,
            "margin_best_autocorr": {"lag": best_lag_m, "score": round(best_ac_m, 4)},
            "margin_autocorr_lag17": round(ac_lag17_m, 4),
            "p_value_lag17": round(perm_ac17_ge / n_perm, 4),
            "shared_alphabet": overlap_alpha,
            "shared_alphabet_count": len(overlap_alpha),
            "best_window_alignment_matches": best_win_matches,
            "best_window_offset_in_ring2": best_win_offset,
            "p_value_window_alignment": round(perm_win_ge / n_perm, 4),
            "adjacent_bigram_overlap": bg_overlap,
            "p_value_bigram_overlap": round(perm_bg_ge / n_perm, 4),
            "special_signs_positions_in_16_49": special_positions,
        },
        "test2_f66r_margin15_vs_f57v_and_body": {
            "margin15_words": margin_words,
            "cosine_bigram_margin15_vs_f57v": round(cos_m15_f57v, 4),
            "p_value_margin15_vs_f57v_vs_randomB": round(perm_cos_ge / n_perm, 4),
            "cosine_bigram_margin15_vs_f66r_body": round(cos_m15_f66r_body, 4),
            "cosine_bigram_f57v_vs_f66r_body": round(cos_f57v_f66r_body, 4),
            "exact_shared_margin15_f57v": exact_m15_f57v,
            "exact_shared_margin15_f66r_body": exact_m15_f66r,
        },
        "test3_quire8_affinity_vs_f57v": q8_scores,
        "test4_f66r_paragraphs": para_info,
    }

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
