import json
import math
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "reference_rings.json"
OUT_JSON = BASE_DIR / "metrics_report.json"


def expand_voynich_f57v(ring: dict) -> list[str]:
    base = ring["base_17_pattern"]
    seq = []
    for q in range(4):
        for idx, tok in enumerate(base):
            if tok == "[f/p]":
                seq.append("f" if q < 2 else "p")
            else:
                seq.append(tok)
    return seq


def shannon_entropy(seq: list[str]) -> float:
    n = len(seq)
    if n <= 1:
        return 0.0
    counts = Counter(seq)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def circular_autocorrelation(seq: list[str]) -> tuple[float, int | None]:
    n = len(seq)
    if n < 2:
        return 0.0, None
    best_score = -1.0
    best_lag = None
    for lag in range(1, n // 2 + 1):
        matches = sum(1 for i in range(n) if seq[i] == seq[(i + lag) % n])
        score = matches / n
        if score > best_score:
            best_score = score
            best_lag = lag
    return best_score, best_lag


def compute_metrics(seq: list[str]) -> dict:
    n = len(seq)
    v = len(set(seq))
    ttr = v / n if n else 0.0
    h = shannon_entropy(seq)
    h_max = math.log2(n) if n > 1 else 1.0
    h_norm = h / h_max if h_max > 0 else 0.0
    max_ac, best_lag = circular_autocorrelation(seq)
    return {
        "n_cells": n,
        "v_unique": v,
        "ttr": round(ttr, 4),
        "entropy_bits": round(h, 4),
        "entropy_norm": round(h_norm, 4),
        "max_circular_autocorr": round(max_ac, 4),
        "best_period_lag": best_lag,
    }


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    rows = []

    for spec in data["specimens"]:
        for ring in spec["rings"]:
            if "sequence" in ring:
                seq = ring["sequence"]
            elif "base_17_pattern" in ring:
                seq = expand_voynich_f57v(ring)
            else:
                continue  # skip unexpanded summary rings (e.g. 360-tick border)

            m = compute_metrics(seq)
            rows.append({
                "specimen_id": spec["id"],
                "category": spec["category"],
                "title": spec["title"],
                "ring_name": ring["name"],
                **m,
            })

    target = next(r for r in rows if r["specimen_id"] == "voynich_f57v_ring2_reva")
    t_vec = (target["ttr"], target["entropy_norm"], target["max_circular_autocorr"])

    for r in rows:
        vec = (r["ttr"], r["entropy_norm"], r["max_circular_autocorr"])
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(vec, t_vec)))
        r["euclidean_dist_to_f57v"] = round(dist, 4)

    rows_sorted = sorted(rows, key=lambda x: x["euclidean_dist_to_f57v"])

    OUT_JSON.write_text(json.dumps(rows_sorted, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'Category':<24} | {'Ring':<42} | {'N':>3} | {'V':>2} | {'TTR':>6} | {'H_norm':>6} | {'MaxAC':>6} | {'Lag':>3} | {'Dist':>6}")
    print("-" * 120)
    for r in rows_sorted:
        lag_str = str(r["best_period_lag"]) if r["best_period_lag"] is not None else "-"
        label = f"{r['specimen_id'][:14]}:{r['ring_name'][:26]}"
        print(f"{r['category']:<24} | {label:<42} | {r['n_cells']:>3} | {r['v_unique']:>2} | {r['ttr']:>6.4f} | {r['entropy_norm']:>6.4f} | {r['max_circular_autocorr']:>6.4f} | {lag_str:>3} | {r['euclidean_dist_to_f57v']:>6.4f}")


if __name__ == "__main__":
    main()
