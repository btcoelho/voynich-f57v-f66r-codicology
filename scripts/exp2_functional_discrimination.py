#!/usr/bin/env python3
"""
EXPERIÊNCIA 2: Teste funcional discriminante entre H1 (sistema acoplado),
H2 (contágio visual pela Mão 5) e H3 (aparato estilizado) em f57v <-> f66r.

Testes independentes com controlos de Monte Carlo (10 000 permutações):
  2A. Partição do corpo de f66r (linhas 50-81) pelas posições de @169; (#9 -> L58)
      e @172; (#23 -> L72): contraste lexical (distância de cosseno entre blocos)
      vs. 10 000 cortes aleatórios de tamanhos (8, 14, 10) e vs. fronteiras de parágrafos.
  2B. Alinhamento 1:2 entre as 15 palavras marginais (f66r.1-15) e os 34 signos (f66r.16-49)
      + linhas do corpo ao lado: partilha de glifos/bigramas vs. 10 000 permutações.
  2C. Assinatura distribucional de f66r.16-49 (34 signos):
      O perfil de frequências dos signos de f66r.16-49 aproxima-se mais do Anel 2 de f57v
      (H1) ou da distribuição de caracteres iniciais/totais da Mão 5 (H2)?
"""
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
F57V_PATH = BASE / "f57v_all_rings.json"
OUT_PATH = BASE / "exp2_discrimination_results.json"

random.seed(42)


def clean_tokens(text: str):
    clean = re.sub(r"<![^>]*>|<[^>]+>", "", text)
    clean = re.sub(r"\[[^\]]*\]", lambda x: x.group(0).split(":")[0].lstrip("["), clean)
    clean = clean.replace("{", "").replace("}", "")
    return [t for t in re.split(r"[.,\s]+", clean) if t and t not in {"-", "="}]


def cosine(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1) & set(c2)
    num = sum(c1[k] * c2[k] for k in common)
    den = math.sqrt(sum(v * v for v in c1.values())) * math.sqrt(sum(v * v for v in c2.values()))
    return num / den if den else 0.0


def main():
    lines_by_folio = {}
    h5_folios = ["f41r", "f41v", "f48r", "f48v", "f57r", "f66r", "f66v"]

    line_re = re.compile(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$")
    for raw in ZL_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        m = line_re.match(raw.strip())
        if not m:
            continue
        fid, lno, loc, text = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        lines_by_folio.setdefault(fid, []).append({
            "line": lno, "loc": loc, "tokens": clean_tokens(text), "raw": text
        })

    f66r = lines_by_folio["f66r"]
    m15 = [l["tokens"][0] for l in f66r if 1 <= l["line"] <= 15]
    m34 = [l["tokens"][0] for l in f66r if 16 <= l["line"] <= 49]
    body = [l for l in f66r if 50 <= l["line"] <= 81]  # 32 linhas

    # =========================================================================
    # TESTE 2A: Partição do corpo (32 linhas) por @169; (#9->idx 8) e @172; (#23->idx 22)
    # Blocos: B1 = linhas[0:8] (L50-57), B2 = linhas[8:22] (L58-71), B3 = linhas[22:32] (L72-81)
    # Medida: média da similaridade de cosseno (palavras) entre os 3 blocos (quanto MENOR, mais distintos os blocos)
    # =========================================================================
    def block_mean_sim(line_groups):
        counters = [Counter(t for l in g for t in l["tokens"]) for g in line_groups]
        s12 = cosine(counters[0], counters[1])
        s13 = cosine(counters[0], counters[2])
        s23 = cosine(counters[1], counters[2])
        return (s12 + s13 + s23) / 3.0

    obs_sim_2a = block_mean_sim([body[0:8], body[8:22], body[22:32]])

    # Comparar contra 10 000 permutações da ordem das 32 linhas (mantendo tamanhos 8, 14, 10)
    n_perm = 10000
    body_idx = list(range(32))
    le_2a = 0
    perm_sims = []
    for _ in range(n_perm):
        random.shuffle(body_idx)
        g1 = [body[i] for i in body_idx[0:8]]
        g2 = [body[i] for i in body_idx[8:22]]
        g3 = [body[i] for i in body_idx[22:32]]
        s = block_mean_sim([g1, g2, g3])
        perm_sims.append(s)
        if s <= obs_sim_2a:
            le_2a += 1

    # Comparar também com todos os cortes contíguos possíveis de 3 blocos (c1, c2) com tamanho >= 3
    all_contig_sims = []
    for c1 in range(3, 26):
        for c2 in range(c1 + 3, 30):
            all_contig_sims.append(block_mean_sim([body[0:c1], body[c1:c2], body[c2:32]]))
    rank_contig = sum(1 for s in all_contig_sims if s <= obs_sim_2a)

    # =========================================================================
    # TESTE 2B: Alinhamento 1:2 (palavra_i <-> signos (2i, 2i+1) e linhas corpo (2i, 2i+1))
    # =========================================================================
    # 1) Partilha de caracteres entre m15[i] e o par de signos m34[2i], m34[2i+1]
    def char_pair_score(words15, signs34):
        hits = 0
        for i, w in enumerate(words15):
            pair = {signs34[2 * i], signs34[2 * i + 1]}
            if any(s in w for s in pair if "@" not in s):
                hits += 1
        return hits

    obs_m15_m34 = char_pair_score(m15, m34)
    ge_m15_m34 = 0
    m15_copy = list(m15)
    for _ in range(n_perm):
        random.shuffle(m15_copy)
        if char_pair_score(m15_copy, m34) >= obs_m15_m34:
            ge_m15_m34 += 1

    # 2) Partilha de bigrams de caracteres entre m15[i] e as 2 linhas do corpo ao lado (body[2i], body[2i+1])
    def body_pair_bigram_score(words15, body_lines):
        tot = 0.0
        for i, w in enumerate(words15):
            c_w = Counter(w[j : j + 2] for j in range(len(w) - 1))
            b_toks = body_lines[2 * i]["tokens"] + body_lines[2 * i + 1]["tokens"]
            c_b = Counter(t[j : j + 2] for t in b_toks for j in range(len(t) - 1))
            tot += cosine(c_w, c_b)
        return tot / len(words15)

    obs_m15_body = body_pair_bigram_score(m15, body)
    ge_m15_body = 0
    for _ in range(n_perm):
        random.shuffle(m15_copy)
        if body_pair_bigram_score(m15_copy, body) >= obs_m15_body:
            ge_m15_body += 1

    # =========================================================================
    # TESTE 2C: Assinatura distribucional de m34 (f66r.16-49)
    # m34 aproxima-se mais de f57v Ring 2 (H1) ou de caracteres iniciais/totais da Mão 5 (H2)?
    # =========================================================================
    f57v_rings = json.loads(F57V_PATH.read_text(encoding="utf-8"))
    ring2 = ["@169;" if t == "@169;v" else t for t in f57v_rings[1]["tokens"]]
    c_ring2 = Counter(ring2)
    c_m34 = Counter(m34)

    # Caracteres iniciais e todos os caracteres da Mão 5 (excluindo f66r.1-49)
    h5_init = Counter()
    h5_all_chars = Counter()
    for fid in h5_folios:
        for l in lines_by_folio[fid]:
            if fid == "f66r" and l["line"] <= 49:
                continue
            for t in l["tokens"]:
                if "@" in t:
                    continue
                if t:
                    h5_init[t[0]] += 1
                    for ch in t:
                        h5_all_chars[ch] += 1

    # Calcular cosseno sobre TODOS os símbolos de m34 e também apenas sobre símbolos básicos EVA (sem @)
    m34_no_at = Counter({k: v for k, v in c_m34.items() if "@" not in k})
    ring2_no_at = Counter({k: v for k, v in c_ring2.items() if "@" not in k})

    res = {
        "test_2A_partition_by_169_172": {
            "blocks_lines": ["50-57 (8L)", "58-71 (14L)", "72-81 (10L)"],
            "observed_mean_cosine_between_blocks": round(obs_sim_2a, 4),
            "random_perm_mean": round(sum(perm_sims) / len(perm_sims), 4),
            "p_value_lower_similarity_vs_random_lines": round(le_2a / n_perm, 4),
            "contiguous_cuts_more_distinct": f"{rank_contig}/{len(all_contig_sims)} ({round(rank_contig/len(all_contig_sims), 4)})",
        },
        "test_2B_1to2_alignment_m15": {
            "m15_vs_m34_pair_char_hits": obs_m15_m34,
            "p_value_m15_vs_m34": round(ge_m15_m34 / n_perm, 4),
            "m15_vs_body_pair_bigram_cosine": round(obs_m15_body, 4),
            "p_value_m15_vs_body_pair": round(ge_m15_body / n_perm, 4),
        },
        "test_2C_m34_signature_H1_vs_H2": {
            "cosine_m34_vs_f57v_Ring2_all": round(cosine(c_m34, c_ring2), 4),
            "cosine_m34_vs_f57v_Ring2_basicEVA": round(cosine(m34_no_at, ring2_no_at), 4),
            "cosine_m34_vs_Hand5_initial_chars": round(cosine(m34_no_at, h5_init), 4),
            "cosine_m34_vs_Hand5_all_chars": round(cosine(m34_no_at, h5_all_chars), 4),
            "m34_top8": c_m34.most_common(8),
            "ring2_top8": c_ring2.most_common(8),
            "h5_init_top8": h5_init.most_common(8),
        },
    }

    OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
