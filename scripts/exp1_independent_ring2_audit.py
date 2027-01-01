#!/usr/bin/env python3
"""
EXPERIÊNCIA 1: Reconstrução e auditoria independente do Anel 2 de f57v (68 posições).
Compara 4 transcrições históricas independentes:
  - ZL3b (Zandbergen-Landini)
  - H (Takeshi Takahashi)
  - V (John Grove, ed. Stolfi)
  - U (Jorge Stolfi, negativo Beinecke z3610554.jpg)
Sem assumir previamente que a estrutura é 4x17, mede:
  1. Comprimento total N e divisão por quadrantes (Q1..Q4).
  2. Autocorrelação circular (MaxAC e melhor Lag) e periodicidade em lag=17.
  3. Consenso posição-a-posição entre as 4 leituras independentes.
  4. Estabilidade da mutação f/p na posição #9 e das restantes variações entre quadrantes.
"""
import json
import re
from collections import Counter
from pathlib import Path

BASE = Path(__file__).parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
STOLFI_PATH = BASE / "stolfi_f57v_R2.txt"
OUT_PATH = BASE / "exp1_ring2_audit.json"


def parse_zl_f57v_r2():
    for line in ZL_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("<f57v.3,"):
            raw = line.split(">", 1)[1].strip()
            raw = re.sub(r"<![^>]*>", "", raw)
            # preservar [d:j] -> d (ou marcar como incerto)
            toks = [t for t in raw.split(".") if t]
            return toks
    return []


def parse_stolfi_r2():
    readings = {}
    for line in STOLFI_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^<f57v\.R2\.1;([HVU])>\s+(.*)$", line.strip())
        if m:
            code, raw = m.group(1), m.group(2).strip()
            # Remover marcadores de fronteira de período {|} e pontos vazios
            raw = raw.replace("{|}", "")
            toks = [t for t in raw.split(".") if t]
            readings[code] = toks
    return readings


def normalize_tok(t: str) -> str:
    """Normaliza apenas notação de formato (ex: *{&169} -> @169;, !!!! -> ''), mantendo a leitura."""
    t = t.replace("*", "").replace("{&", "@").replace("}", ";")
    t = t.replace("!", "")
    # Em ZL: [d:j] -> d/j
    m = re.match(r"^\[([^:\]]+):([^\]]+)\]$", t)
    if m:
        t = m.group(1)
    return t


def circular_ac(seq):
    n = len(seq)
    scores = {}
    for lag in range(1, n // 2 + 1):
        scores[lag] = sum(1 for i in range(n) if seq[i] == seq[(i + lag) % n]) / n
    best_lag = max(scores, key=scores.get)
    return best_lag, round(scores[best_lag], 4), round(scores.get(17, 0.0), 4)


def main():
    zl_raw = parse_zl_f57v_r2()
    stolfi_raw = parse_stolfi_r2()

    all_readings = {"ZL3b": zl_raw, **stolfi_raw}
    norm_readings = {k: [normalize_tok(t) for t in v] for k, v in all_readings.items()}

    metrics = {}
    for name, seq in norm_readings.items():
        best_lag, max_ac, ac17 = circular_ac(seq)
        # Verificar slot #9 (0-indexed: 8, 25, 42, 59) se N == 68
        slot9 = [seq[8 + 17 * q] for q in range(4)] if len(seq) == 68 else []
        # Verificar todas as diferenças entre os 4 quadrantes (se N == 68)
        q_diffs = {}
        if len(seq) == 68:
            for pos in range(17):
                vals = [seq[pos + 17 * q] for q in range(4)]
                if len(set(vals)) > 1:
                    q_diffs[pos + 1] = vals
        metrics[name] = {
            "N": len(seq),
            "V": len(set(seq)),
            "best_lag": best_lag,
            "MaxAC": max_ac,
            "AC_lag17": ac17,
            "slot9_across_Q1_Q4": slot9,
            "positions_with_inter_quadrant_variation": q_diffs,
        }

    # Consenso posição a posição (para N=68)
    consensus = []
    unanimous_count = 0
    majority_3plus = 0
    if all(len(s) == 68 for s in norm_readings.values()):
        keys = ["ZL3b", "H", "V", "U"]
        for i in range(68):
            vals = {k: norm_readings[k][i] for k in keys}
            cnt = Counter(vals.values())
            top_val, top_n = cnt.most_common(1)[0]
            if top_n == 4:
                unanimous_count += 1
            if top_n >= 3:
                majority_3plus += 1
            if top_n < 4:
                consensus.append({
                    "pos_1idx": i + 1,
                    "quadrant": i // 17 + 1,
                    "slot_in_q": (i % 17) + 1,
                    "readings": vals,
                })

    out = {
        "transcriptions_tested": list(norm_readings.keys()),
        "metrics_by_transcription": metrics,
        "inter_transcription_agreement": {
            "total_positions": 68,
            "unanimous_4_of_4": unanimous_count,
            "majority_3_plus_of_4": majority_3plus,
            "disagreements": consensus,
        },
    }

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
