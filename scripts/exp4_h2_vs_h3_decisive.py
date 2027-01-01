#!/usr/bin/env python3
"""
EXPERIÊNCIA 4 (Teste Decisivo H2 vs. H3):
- 4 Grupos de Controlo pré-definidos (A: f66r; B: f49v, f76r; C: restantes $I=T; D: diagramáticos/multi-mão)
- 5 Propriedades objetivas pré-definidas (P1 Inventário E1..E4, P2 Posição, P3 Relação Espacial,
  P4 Integração Estrutural, P5 Dependência Contextual)
- Simulação Monte Carlo (100 000 páginas virtuais) do Modelo de Convenções H2 condicionado
  por ($I=T, bifólio multi-mão, $X/Lx) vs. composição integrada observada em f66r (H3).
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
OUT_PATH = BASE / "exp4_decisive_results.json"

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


def main():
    folio_meta = {}
    bifolium_hands = defaultdict(set)
    folio_lines = defaultdict(list)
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
            folio_lines[fid].append({"line": lno, "loc": loc, "tokens": toks, "raw": text})
            for sp in re.findall(r"@\d+;", text):
                sign_occs[sp].append({
                    "folio": fid, "H": meta.get("H", "?"),
                    "Q": meta.get("Q", "?"), "B": meta.get("B", "?"), "loc": loc
                })

    # Identificar E3: ponte @NNN; entre mãos diferentes no mesmo bifólio
    e3_folios = set()
    for sp, occs in sign_occs.items():
        for i in range(len(occs)):
            for j in range(i + 1, len(occs)):
                o1, o2 = occs[i], occs[j]
                if o1["Q"] == o2["Q"] and o1["B"] == o2["B"] and o1["Q"] != "?" and o1["H"] != o2["H"]:
                    e3_folios.add(o1["folio"])
                    e3_folios.add(o2["folio"])

    all_folios = sorted(folio_meta.keys())

    # Medir P1..P5 para cada fólio do manuscrito
    folio_records = {}
    for fid in all_folios:
        meta = folio_meta[fid]
        sec = meta.get("I", "?")
        hand = meta.get("H", "?")
        q, b = meta.get("Q", "?"), meta.get("B", "?")
        is_multi_bif = len(bifolium_hands.get((q, b), set())) >= 2
        lines = folio_lines[fid]

        l0_lines = [l for l in lines if "L0" in l["loc"]]
        p_lines = [l for l in lines if "P" in l["loc"]]
        lx_lines = [l for l in lines if "Lx" in l["loc"]]

        l0_singles = [t for l in l0_lines for t in l["tokens"] if len(re.sub(r"@\d+;", "", t)) <= 1 or t.startswith("@")]
        l0_words = [t for l in l0_lines for t in l["tokens"] if t not in l0_singles]

        # E1..E4 (critérios pré-definidos)
        e1 = len(l0_singles) >= 6
        e2 = (len(l0_words) >= 6 and sec not in {"A", "Z", "C"})
        e3 = fid in e3_folios
        e4 = ("X" in meta or len(lx_lines) > 0)

        # P3 (Relação espacial): razão singles / linhas_P e words_L0 / singles
        ratio_s_p = round(len(l0_singles) / len(p_lines), 3) if (p_lines and l0_singles) else None
        ratio_w_s = round(len(l0_words) / len(l0_singles), 3) if (l0_singles and l0_words) else None

        # P4 (Integração):
        # - E3 ocorre DENTRO de E1 (ou seja, dentro de L0 singles) e não apenas em prosa?
        e3_inside_e1 = any(
            o["folio"] == fid and "L0" in o["loc"]
            for sp, occs in sign_occs.items()
            for o in occs
            if sp in {"@169;", "@172;"}
        ) if (e1 and e3) else False
        # - Co-alinhamento espacial 1:1 (ratio_s_p entre 0.8 e 1.2) e 1:2 (ratio_w_s entre 0.4 e 0.6)
        spatial_coalignment = (
            ratio_s_p is not None and 0.8 <= ratio_s_p <= 1.2
            and ratio_w_s is not None and 0.4 <= ratio_w_s <= 0.6
        )

        folio_records[fid] = {
            "folio": fid,
            "H": hand,
            "I": sec,
            "Q_B": f"{q}_B{b}",
            "is_multi_hand_bif": is_multi_bif,
            "P1_inventory": {"E1_sign_col": e1, "E2_word_col": e2, "E3_cross_hand_bridge": e3, "E4_extra_draw_Lx": e4},
            "P1_count": sum([e1, e2, e3, e4]),
            "P2_counts": {"L0_singles": len(l0_singles), "L0_words": len(l0_words), "P_lines": len(p_lines), "Lx_lines": len(lx_lines)},
            "P3_spatial_ratios": {"singles_per_P_line": ratio_s_p, "L0_words_per_single": ratio_w_s},
            "P4_integration": {"e3_inside_L0": e3_inside_e1, "spatial_1to1_and_1to2": spatial_coalignment},
        }

    # --- Os 4 Grupos Pré-Definidos ---
    group_A = ["f66r"]
    group_B = ["f49v", "f76r"]
    group_C = [fid for fid in all_folios if folio_meta[fid].get("I") == "T" and fid not in group_A + group_B]
    group_D = [
        fid for fid in all_folios
        if (folio_meta[fid].get("I") in {"A", "Z", "C"} or folio_records[fid]["is_multi_hand_bif"])
        and fid not in group_A + group_B + group_C
    ]

    groups_summary = {
        "Group_A_target": [folio_records[f] for f in group_A],
        "Group_B_marginal_controls": [folio_records[f] for f in group_B],
        "Group_C_other_I_equals_T": [folio_records[f] for f in sorted(group_C)],
        "Group_D_diagram_or_multihand": {
            "n_folios": len(group_D),
            "folios_with_any_E": [folio_records[f] for f in sorted(group_D) if folio_records[f]["P1_count"] >= 1],
        },
    }

    # --- Modelo Estatístico Decisivo: Simulação do Modelo de Convenções H2 (100 000 páginas virtuais) ---
    # Condicionamento empírico: dentro do estrato de páginas mais favorável a estes traços:
    # Estrato = páginas em bifólio multi-mão OU $I=T (N_stratum folios)
    stratum = [fid for fid in all_folios if folio_records[fid]["is_multi_hand_bif"] or folio_meta[fid].get("I") == "T"]
    n_strat = len(stratum)

    # Probabilidades condicionais empíricas no estrato (com suavização de Laplace +0.5 / (N+1) para não zerar)
    def strat_prob(key):
        k = sum(1 for f in stratum if folio_records[f]["P1_inventory"][key])
        return k / n_strat, (k + 0.5) / (n_strat + 1.0)

    p_e1_raw, p_e1_lap = strat_prob("E1_sign_col")
    p_e2_raw, p_e2_lap = strat_prob("E2_word_col")
    p_e3_raw, p_e3_lap = strat_prob("E3_cross_hand_bridge")
    p_e4_raw, p_e4_lap = strat_prob("E4_extra_draw_Lx")

    # Mesmo no estrato favorável (N=14 páginas: 7 I=T + 7 outras em bifólios multi-mão),
    # simular 100 000 páginas virtuais sob H2 (ocorrência condicionada ao estrato, sem integração adicional)
    n_sim = 100000
    sim_all4_lap = 0
    sim_3plus_lap = 0
    # Probabilidade de alinhamento espacial + E3 dentro de L0 sob colocação aleatória (conservadora: 0.25 * 0.25)
    sim_integrated = 0
    for _ in range(n_sim):
        b1 = random.random() < p_e1_lap
        b2 = random.random() < p_e2_lap
        b3 = random.random() < p_e3_lap
        b4 = random.random() < p_e4_lap
        cnt = b1 + b2 + b3 + b4
        if cnt >= 3:
            sim_3plus_lap += 1
        if cnt == 4:
            sim_all4_lap += 1
            # Sob H2, mesmo quando os 4 coexistem, qual a chance de E1~1:1 corpo, E2~1:2 E1, e E3 dentro de E1?
            # Medida conservadora: E3 cair em L0 (34/313 tokens ≈ 0.109) * alinhamento 1:1 & 1:2 (conservador 0.20)
            if random.random() < 0.109 and random.random() < 0.20:
                sim_integrated += 1

    # Também simular em todo o códice (227 páginas por simulação, 5 000 códices completos)
    # para responder: "em quantos códices de 227 páginas (ou 14 páginas de estrato) surge 1 página >= f66r?"
    n_codices = 10000
    codices_with_all4_in_stratum = 0
    codices_with_integrated_in_stratum = 0
    for _ in range(n_codices):
        found_all4 = False
        found_int = False
        for _ in range(n_strat):
            b1 = random.random() < p_e1_lap
            b2 = random.random() < p_e2_lap
            b3 = random.random() < p_e3_lap
            b4 = random.random() < p_e4_lap
            if b1 and b2 and b3 and b4:
                found_all4 = True
                if random.random() < 0.109 and random.random() < 0.20:
                    found_int = True
        if found_all4:
            codices_with_all4_in_stratum += 1
        if found_int:
            codices_with_integrated_in_stratum += 1

    out = {
        "groups": groups_summary,
        "stratum_I_T_or_multi_hand": {
            "n_stratum_folios": n_strat,
            "stratum_folios": sorted(stratum),
            "empirical_rates_in_stratum": {
                "E1_sign_col": {"raw": round(p_e1_raw, 4), "laplace": round(p_e1_lap, 4)},
                "E2_word_col": {"raw": round(p_e2_raw, 4), "laplace": round(p_e2_lap, 4)},
                "E3_cross_hand_bridge": {"raw": round(p_e3_raw, 4), "laplace": round(p_e3_lap, 4)},
                "E4_extra_draw_Lx": {"raw": round(p_e4_raw, 4), "laplace": round(p_e4_lap, 4)},
            },
        },
        "decisive_simulation_H2_convention_model": {
            "n_virtual_pages": n_sim,
            "p_page_has_3plus_elements": round(sim_3plus_lap / n_sim, 5),
            "p_page_has_all4_elements": round(sim_all4_lap / n_sim, 5),
            "p_page_has_all4_AND_spatial_integration": round(sim_integrated / n_sim, 6),
            "n_virtual_codices_14_stratum_pages": n_codices,
            "prob_codex_produces_all4_page_by_H2": round(codices_with_all4_in_stratum / n_codices, 4),
            "prob_codex_produces_integrated_f66r_by_H2": round(codices_with_integrated_in_stratum / n_codices, 5),
        },
    }

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== STRATUM ($I=T or multi-hand bifolium) ===")
    print("N =", n_strat, sorted(stratum))
    print("Rates:", out["stratum_I_T_or_multi_hand"]["empirical_rates_in_stratum"])
    print("\n=== DECISIVE SIMULATION (H2 Convention Model) ===")
    print(json.dumps(out["decisive_simulation_H2_convention_model"], indent=2))
    print("\n=== GROUP A, B, C SUMMARY ===")
    for gname in ["Group_A_target", "Group_B_marginal_controls", "Group_C_other_I_equals_T"]:
        for r in groups_summary[gname]:
            print(f"  [{gname}] {r['folio']:6s} H={r['H']} I={r['I']} P1={r['P1_count']}/4 {r['P3_spatial_ratios']} P4={r['P4_integration']}")


if __name__ == "__main__":
    main()
