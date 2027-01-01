#!/usr/bin/env python3
"""Corrected M23B matched-null audit for rare Voynich ring/label inventories.

The null sampler draws WITHOUT replacement within exact (global prose-frequency,
token-length) strata and excludes the observed inventory from its candidate pool.
Both enrichment and depletion tails are reported. This script deliberately does
not encode a historical interpretation; that belongs in a separately reviewed
discussion after the corrected statistics are available.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def clean_word(word: str) -> str:
    word = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", word)
    word = re.sub(r"\{[^}]*\}", "", word)
    word = re.sub(r"[@<>!$%*,?;'\"]", "", word)
    return word.replace("-", "").strip()


def parse_zl(path: Path):
    headers = {}
    folios = defaultdict(list)
    folio_order = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for raw in stream:
            line = raw.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            header = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if header:
                folio = header.group(1)
                headers[folio] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", header.group(2)))
                if folio not in folio_order:
                    folio_order.append(folio)
                continue
            loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if not loc:
                continue
            folio, line_no, line_type, raw_text = loc.group(1), int(loc.group(2)), loc.group(3), loc.group(4)
            para_start = line_type.startswith("@") or "<%>" in raw_text
            line_type = re.sub(r"^[@+*=#~]", "", line_type)
            text = re.sub(r"<!.*?>", "", raw_text)
            tokens = [clean_word(token) for token in re.split(r"[.\s,]+", text) if token]
            tokens = [token for token in tokens if token]
            if tokens:
                folios[folio].append({
                    "line": line_no, "lt": line_type,
                    "is_para_start": para_start, "tokens": tokens,
                })
    return headers, folios, folio_order


def frequency_bin(count: int) -> str:
    if count == 1:
        return "f1"
    if count <= 5:
        return "f2_5"
    return "f6_15"


def length_bin(token: str) -> str:
    if len(token) <= 4:
        return "s"
    if len(token) <= 6:
        return "m"
    return "l"


def benjamini_hochberg(values):
    """Return BH-adjusted q-values in original order; None values stay None."""
    indexed = [(i, p) for i, p in enumerate(values) if p is not None]
    indexed.sort(key=lambda item: item[1])
    q = [None] * len(values)
    running = 1.0
    m = len(indexed)
    for rank in range(m, 0, -1):
        idx, p = indexed[rank - 1]
        running = min(running, p * m / rank)
        q[idx] = min(1.0, running)
    return q


def matched_null_test(inventory, target_paragraphs, global_counts, pool_by_stratum,
                      permutations=10000, seed=20270101):
    """Matched Monte Carlo test preserving inventory size in every stratum."""
    inventory = set(inventory)
    if len(inventory) < 5:
        return {"status": "not_tested", "reason": "inventory_has_fewer_than_5_distinct_tokens"}
    if not target_paragraphs:
        return {"status": "not_tested", "reason": "target_section_has_no_paragraphs"}

    strata = Counter((frequency_bin(global_counts[token]), length_bin(token)) for token in inventory)
    candidates = {}
    for stratum, needed in strata.items():
        available = [token for token in pool_by_stratum.get(stratum, ()) if token not in inventory]
        if len(available) < needed:
            return {
                "status": "not_tested",
                "reason": "insufficient_without_replacement_candidates",
                "stratum": list(stratum), "needed": needed, "available": len(available),
            }
        candidates[stratum] = available

    token_hits = Counter()
    for paragraph in target_paragraphs:
        for token in paragraph["vocab"]:
            token_hits[token] += 1
    observed = sum(token_hits[token] for token in inventory)

    rng = random.Random(seed)
    null_stats = []
    strata_items = list(strata.items())
    for _ in range(permutations):
        sampled = []
        for stratum, needed in strata_items:
            sampled.extend(rng.sample(candidates[stratum], needed))
        null_stats.append(sum(token_hits[token] for token in sampled))

    mean = sum(null_stats) / permutations
    variance = sum((value - mean) ** 2 for value in null_stats) / permutations
    sd = math.sqrt(variance)
    upper = (sum(value >= observed for value in null_stats) + 1) / (permutations + 1)
    lower = (sum(value <= observed for value in null_stats) + 1) / (permutations + 1)
    two_sided = min(1.0, 2.0 * min(upper, lower))
    return {
        "status": "ok",
        "n_inventory_tokens": len(inventory),
        "n_target_paragraphs": len(target_paragraphs),
        "observed_hits": observed,
        "null_mean": mean,
        "null_sd": sd,
        "oe": observed / mean if mean else None,
        "z": (observed - mean) / sd if sd else None,
        "p_enrichment": upper,
        "p_depletion": lower,
        "p_two_sided": two_sided,
        "permutations": permutations,
        "sampling": "without_replacement_within_frequency_length_strata_excluding_observed_inventory",
    }


def build_dataset(input_path: Path):
    headers, folios, folio_order = parse_zl(input_path)
    prose, rings, labels = [], [], []
    for folio in folio_order:
        if folio not in folios:
            continue
        header = headers.get(folio, {})
        quire, hand, section = header.get("Q", ""), header.get("H", ""), header.get("I", "")
        if not quire or not section or hand not in ("1", "2", "3", "4", "5"):
            continue
        current = None
        for line in folios[folio]:
            tokens = line["tokens"]
            if line["lt"].startswith("P"):
                if line["is_para_start"] or current is None:
                    if current is not None:
                        prose.append(current)
                    current = {"folio": folio, "Q": quire, "H": hand, "I": section, "tokens": list(tokens)}
                else:
                    current["tokens"].extend(tokens)
            else:
                if current is not None:
                    prose.append(current)
                    current = None
                if line["lt"].startswith("L"):
                    labels.append({"folio": folio, "Q": quire, "H": hand, "I": section, "tokens": tokens})
                elif line["lt"] in ("Cc", "Cr"):
                    rings.append({"folio": folio, "Q": quire, "H": hand, "I": section, "tokens": tokens})
        if current is not None:
            prose.append(current)

    counts = Counter(token for paragraph in prose for token in paragraph["tokens"])
    prose_by_section = defaultdict(list)
    for paragraph in prose:
        prose_by_section[paragraph["I"]].append({
            "folio": paragraph["folio"], "Q": paragraph["Q"],
            "vocab": set(paragraph["tokens"]),
        })
    pool = defaultdict(list)
    for token, count in counts.items():
        if 1 <= count <= 15:
            pool[(frequency_bin(count), length_bin(token))].append(token)
    return prose, rings, labels, counts, prose_by_section, pool


def run(input_path: Path, output_path: Path, permutations=10000, seed=20270101):
    prose, rings, labels, counts, prose_by_section, pool = build_dataset(input_path)
    ring_sections = ("Z", "C", "A")
    label_sections = ("Z", "C", "A", "H", "P", "T")
    targets = ("S", "P", "H", "T", "B")
    inventories = {}
    ring_folios = {}
    for section in ring_sections:
        subset = [ring for ring in rings if ring["I"] == section]
        inventories[f"Rings_{section}"] = {
            token for ring in subset for token in ring["tokens"] if 1 <= counts.get(token, 0) <= 15
        }
        ring_folios[section] = subset
    for section in label_sections:
        subset = [label for label in labels if label["I"] == section]
        inventory = {token for label in subset for token in label["tokens"] if 1 <= counts.get(token, 0) <= 15}
        if len(inventory) >= 5:
            inventories[f"Labels_{section}"] = inventory

    matrix = {}
    matrix_keys = []
    upper_ps, lower_ps = [], []
    for inventory_name, inventory in inventories.items():
        matrix[inventory_name] = {"n_rare": len(inventory), "targets": {}}
        for target in targets:
            key_seed = seed + sum(ord(ch) for ch in f"{inventory_name}:{target}")
            result = matched_null_test(
                inventory, prose_by_section[target], counts, pool,
                permutations=permutations, seed=key_seed,
            )
            matrix[inventory_name]["targets"][target] = result
            matrix_keys.append((inventory_name, target))
            upper_ps.append(result.get("p_enrichment") if result.get("status") == "ok" else None)
            lower_ps.append(result.get("p_depletion") if result.get("status") == "ok" else None)
    upper_q = benjamini_hochberg(upper_ps)
    lower_q = benjamini_hochberg(lower_ps)
    for index, (inventory_name, target) in enumerate(matrix_keys):
        result = matrix[inventory_name]["targets"][target]
        if result.get("status") == "ok":
            result["q_enrichment_bh_45_tests"] = upper_q[index]
            result["q_depletion_bh_45_tests"] = lower_q[index]

    # Pre-specified sensitivity family from Q10.1; all tests use the corrected sampler.
    sensitivity_pairs = (("Z", "S"), ("Z", "P"), ("Z", "B"), ("C", "S"), ("C", "B"), ("A", "P"))
    sensitivity = {}
    for ring_section, target in sensitivity_pairs:
        inv = inventories[f"Rings_{ring_section}"]
        target_paragraphs = prose_by_section[target]
        base = matched_null_test(inv, target_paragraphs, counts, pool, permutations, seed + 1000)
        # Top ten by target paragraph incidence; ties are broken lexically for reproducibility.
        hits = Counter(token for paragraph in target_paragraphs for token in paragraph["vocab"])
        top10 = {token for token, _ in sorted(((token, hits[token]) for token in inv), key=lambda x: (-x[1], x[0]))[:10]}
        no_top10 = matched_null_test(inv - top10, target_paragraphs, counts, pool, permutations, seed + 2000)
        sections_by_token = defaultdict(set)
        for paragraph in prose:
            for token in paragraph["vocab"]:
                sections_by_token[token].add(paragraph["I"])
        non_poly = {token for token in inv if len(sections_by_token[token]) < 3}
        no_poly = matched_null_test(non_poly, target_paragraphs, counts, pool, permutations, seed + 3000)

        lofo = []
        for index, folio in enumerate(sorted({ring["folio"] for ring in ring_folios[ring_section]})):
            reduced = {
                token for ring in ring_folios[ring_section] if ring["folio"] != folio
                for token in ring["tokens"] if 1 <= counts.get(token, 0) <= 15
            }
            result = matched_null_test(reduced, target_paragraphs, counts, pool, permutations, seed + 4000 + index)
            if result.get("status") == "ok":
                lofo.append({"excluded_folio": folio, "z": result["z"], "p_enrichment": result["p_enrichment"], "p_depletion": result["p_depletion"]})

        loqo = []
        for index, quire in enumerate(sorted({paragraph["Q"] for paragraph in target_paragraphs})):
            reduced_target = [paragraph for paragraph in target_paragraphs if paragraph["Q"] != quire]
            result = matched_null_test(inv, reduced_target, counts, pool, permutations, seed + 5000 + index)
            if result.get("status") == "ok":
                loqo.append({"excluded_quire": quire, "z": result["z"], "p_enrichment": result["p_enrichment"], "p_depletion": result["p_depletion"]})
        sensitivity[f"Rings_{ring_section}->{target}"] = {
            "baseline": base, "without_top10_influential": no_top10,
            "without_polyvalent_ge3_sections": no_poly,
            "LOFO_ring_folio": lofo, "LOQO_target_quire": loqo,
        }

    output = {
        "experiment": "M23B_Q10_corrected_matched_null_audit",
        "status": "computed_from_supplied_transcription",
        "input_file": str(input_path),
        "parameters": {
            "rare_token_global_prose_frequency": "1..15",
            "frequency_strata": ["1", "2..5", "6..15"],
            "length_strata": ["1..4", "5..6", "7+"],
            "permutations": permutations,
            "seed": seed,
            "sampling": "without replacement; observed inventory excluded from each matched candidate stratum",
            "multiple_testing": "Benjamini-Hochberg separately for enrichment and depletion across all valid inventory-target cells (maximum 45)",
            "bootstrap": "not used for direct A/C/Z contrasts in this audit; cluster bootstrap requires ring-folio and target-quire resampling in a separately specified design",
        },
        "Q10_1_sensitivity": sensitivity,
        "Q10_3_inventory_target_matrix": matrix,
        "Q10_2_note": "No claim of A/C/Z equivalence. Pairwise contrasts are not tested here; prior token-level bootstrap intervals crossing zero are treated as inconclusive, not proof of equality.",
        "Q10_4_historical_note": "No automated historical ranking is performed. Any manuscript analogy is qualitative and must be discussed separately from the statistical results.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to ZL3b-n.txt (not bundled in this repository)")
    parser.add_argument("--output", type=Path, default=Path("results/m23b_q10_corrected_matched_null_audit.json"))
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20270101)
    args = parser.parse_args()
    if args.permutations < 999:
        parser.error("--permutations must be >= 999")
    run(args.input, args.output, args.permutations, args.seed)


if __name__ == "__main__":
    main()
