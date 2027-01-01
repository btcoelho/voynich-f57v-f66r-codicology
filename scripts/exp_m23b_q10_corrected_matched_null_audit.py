import argparse
import json
import math
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ZL = os.path.join(ROOT, "data", "ZL3b-n.txt")
DEFAULT_OUT = os.path.join(ROOT, "results", "m23b_q10_corrected_matched_null_audit.json")


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    return w.replace("-", "").strip()


def parse_zl(path):
    headers = {}
    folios = defaultdict(list)
    folio_order = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                headers[fol] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                if fol not in folio_order:
                    folio_order.append(fol)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                is_para_start = ltype.startswith("@") or "<%>" in text
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({"line": lnum, "lt": lt, "is_para_start": is_para_start, "tokens": toks})
    return headers, folios, folio_order


def fbin(c):
    return "f1" if c == 1 else "f2_5" if c <= 5 else "f6_15"


def lbin(t):
    return "s" if len(t) <= 4 else "m" if len(t) <= 6 else "l"


def bh_fdr(pvals):
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    qvals = [0.0] * m
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank]
        q = min(prev, p * m / (rank + 1))
        qvals[orig_idx] = round(q, 4)
        prev = q
    return qvals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_ZL)
    ap.add_argument("--output", default=DEFAULT_OUT)
    ap.add_argument("--permutations", type=int, default=10000)
    args = ap.parse_args()

    n_perm = args.permutations
    headers, folios, folio_order = parse_zl(args.input)

    all_prose, all_labels, all_rings = [], [], []
    for fol in folio_order:
        if fol not in folios:
            continue
        hdr = headers.get(fol, {})
        q, h, sec, lang = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", ""), hdr.get("L", "?")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        cur_para = None
        for ln in folios[fol]:
            toks = ln["tokens"]
            if ln["lt"].startswith("P"):
                if ln["is_para_start"] or cur_para is None:
                    if cur_para is not None:
                        all_prose.append(cur_para)
                    cur_para = {"folio": fol, "Q": q, "H": h, "I": sec, "L": lang, "tokens": list(toks)}
                else:
                    cur_para["tokens"].extend(toks)
            else:
                if cur_para is not None:
                    all_prose.append(cur_para)
                    cur_para = None
                if ln["lt"].startswith("L"):
                    all_labels.append({"folio": fol, "Q": q, "H": h, "I": sec, "L": lang, "tokens": toks})
                elif ln["lt"] in ("Cc", "Cr"):
                    all_rings.append({"folio": fol, "Q": q, "H": h, "I": sec, "L": lang, "tokens": toks})
        if cur_para is not None:
            all_prose.append(cur_para)

    prose_tok_counts = Counter(t for p in all_prose for t in p["tokens"])
    prose_tok_secs = defaultdict(set)
    for p in all_prose:
        for t in p["tokens"]:
            prose_tok_secs[t].add(p["I"])

    # Precompute paragraph-hit count per (token, prose_sec) and per (token, prose_sec, excl_quire)
    prose_by_sec = defaultdict(list)
    for p in all_prose:
        prose_by_sec[p["I"]].append({"folio": p["folio"], "Q": p["Q"], "vocab": set(p["tokens"])})

    prose_secs = ["S", "P", "H", "T", "B"]
    rare_universe = [w for w, c in prose_tok_counts.items() if 1 <= c <= 15]
    tok_sec_hits = {s: Counter() for s in prose_secs}
    for s in prose_secs:
        for p in prose_by_sec[s]:
            for t in p["vocab"]:
                if 1 <= prose_tok_counts[t] <= 15:
                    tok_sec_hits[s][t] += 1

    # Stratum pools: (freq_bin, len_bin) -> list of rare tokens
    pool_fl = defaultdict(list)
    for w in rare_universe:
        pool_fl[(fbin(prose_tok_counts[w]), lbin(w))].append(w)

    rng = random.Random(42)

    def run_corrected_null(inv_rare_set, target_sec, perms, excl_prose_quire=None):
        if len(inv_rare_set) < 5:
            return None
        # Compute hit map for target_sec (optionally excluding one prose quire)
        if excl_prose_quire is None:
            hmap = tok_sec_hits[target_sec]
        else:
            hmap = Counter()
            for p in prose_by_sec[target_sec]:
                if p["Q"] != excl_prose_quire:
                    for t in p["vocab"]:
                        if 1 <= prose_tok_counts[t] <= 15:
                            hmap[t] += 1

        obs = sum(hmap[t] for t in inv_rare_set)
        need_by_stratum = Counter((fbin(prose_tok_counts[t]), lbin(t)) for t in inv_rare_set)

        # Build candidate pools excluding inv_rare_set (sampling WITHOUT replacement)
        avail_hits_by_stratum = {}
        stratum_shortfalls = []
        for b, need in sorted(need_by_stratum.items()):
            cands = [w for w in pool_fl[b] if w not in inv_rare_set]
            if len(cands) < need:
                stratum_shortfalls.append({"stratum": str(b), "needed": need, "available": len(cands)})
            avail_hits_by_stratum[b] = ([hmap[w] for w in cands], need)

        if stratum_shortfalls:
            return {
                "status": "INSUFFICIENT_CANDIDATES_WITHOUT_REPLACEMENT",
                "shortfalls": stratum_shortfalls,
                "n_rare": len(inv_rare_set),
                "obs": obs,
            }

        # Fast exact sampling without replacement using rng.sample on precomputed hit lists
        p_tot = []
        strata_items = list(avail_hits_by_stratum.values())
        for _ in range(perms):
            tot = 0
            for hit_list, k in strata_items:
                tot += sum(rng.sample(hit_list, k))
            p_tot.append(tot)

        mt = sum(p_tot) / perms
        var = sum((x - mt) ** 2 for x in p_tot) / perms
        st = math.sqrt(var) if var > 1e-12 else 1.0
        p_enrich = (sum(1 for x in p_tot if x >= obs) + 1) / (perms + 1)
        p_depl = (sum(1 for x in p_tot if x <= obs) + 1) / (perms + 1)
        return {
            "status": "OK",
            "n_rare": len(inv_rare_set),
            "obs": obs,
            "exp": round(mt, 2),
            "oe": round(obs / mt, 3) if mt > 0 else None,
            "z": round((obs - mt) / st, 2),
            "p_enrich": round(p_enrich, 5),
            "p_depl": round(p_depl, 5),
        }

    # 1. Full 9 x 5 Inventory x Section Matrix
    inventories = {}
    for sec in ("Z", "C", "A"):
        inventories[f"Rings_{sec}"] = {t for r in all_rings if r["I"] == sec for t in r["tokens"] if 1 <= prose_tok_counts.get(t, 0) <= 15}
    for sec in ("Z", "C", "A", "H", "P", "T"):
        s = {t for l in all_labels if l["I"] == sec for t in l["tokens"] if 1 <= prose_tok_counts.get(t, 0) <= 15}
        if len(s) >= 5:
            inventories[f"Labels_{sec}"] = s

    matrix = {}
    flat_cells = []
    for inv_name, inv_set in inventories.items():
        matrix[inv_name] = {"n_rare": len(inv_set), "targets": {}}
        for psec in prose_secs:
            res = run_corrected_null(inv_set, psec, n_perm)
            matrix[inv_name]["targets"][psec] = res
            if res and res["status"] == "OK":
                flat_cells.append((inv_name, psec, res))

    # Apply BH FDR across all 45 matrix cells
    q_enr = bh_fdr([c[2]["p_enrich"] for c in flat_cells])
    q_dep = bh_fdr([c[2]["p_depl"] for c in flat_cells])
    for (inv_name, psec, res), qe, qd in zip(flat_cells, q_enr, q_dep):
        res["q_enrich"] = qe
        res["q_depl"] = qd

    # 2. Sensitivity & Ablations on Key Pairs (matching M23 Q10.1)
    key_pairs = [("Z", "S"), ("Z", "P"), ("Z", "B"), ("C", "S"), ("C", "B"), ("A", "P")]
    sensitivity = {}
    sens_flat = []
    for rsec, psec in key_pairs:
        rings_sub = [r for r in all_rings if r["I"] == rsec]
        inv_rare = {t for r in rings_sub for t in r["tokens"] if 1 <= prose_tok_counts.get(t, 0) <= 15}

        base = run_corrected_null(inv_rare, psec, n_perm)

        # Top-10 most influential in target_sec
        tok_hits = sorted([(tok_sec_hits[psec][t], t) for t in inv_rare], reverse=True)
        top10 = {t for _, t in tok_hits[:10]}
        excl_top10 = run_corrected_null(inv_rare - top10, psec, n_perm)

        # Polyvalent (>= 3 prose sections)
        restricted = {t for t in inv_rare if len(prose_tok_secs[t]) <= 2}
        excl_poly = run_corrected_null(restricted, psec, n_perm)

        # LOFO over ring folios (2000 perms per fold for fast exactness)
        ring_fols = sorted({r["folio"] for r in rings_sub})
        lofo_zs = []
        for rf in ring_fols:
            sub_rare = {t for r in rings_sub if r["folio"] != rf for t in r["tokens"] if 1 <= prose_tok_counts.get(t, 0) <= 15}
            res = run_corrected_null(sub_rare, psec, min(2000, n_perm))
            if res and res["status"] == "OK":
                lofo_zs.append((res["z"], rf))
        lofo_zs.sort()

        # LOQO over target prose quires
        target_qs = sorted({p["Q"] for p in prose_by_sec[psec]})
        loqo_zs = []
        for tq in target_qs:
            res = run_corrected_null(inv_rare, psec, min(2000, n_perm), excl_prose_quire=tq)
            if res and res["status"] == "OK":
                loqo_zs.append((res["z"], tq))
        loqo_zs.sort()

        sensitivity[f"Rings_{rsec}->{psec}"] = {
            "baseline": base,
            "excl_top10_influential": excl_top10,
            "top10_removed": [t for _, t in tok_hits[:10]],
            "excl_polyvalent_ge3_secs": excl_poly,
            "LOFO_ring_folios": {
                "n_folds": len(lofo_zs),
                "min_z": lofo_zs[0][0] if lofo_zs else None,
                "min_folio": lofo_zs[0][1] if lofo_zs else None,
                "median_z": lofo_zs[len(lofo_zs) // 2][0] if lofo_zs else None,
                "max_z": lofo_zs[-1][0] if lofo_zs else None,
            },
            "LOQO_target_quires": {
                "n_folds": len(loqo_zs),
                "min_z": loqo_zs[0][0] if loqo_zs else None,
                "min_quire": loqo_zs[0][1] if loqo_zs else None,
                "median_z": loqo_zs[len(loqo_zs) // 2][0] if loqo_zs else None,
                "max_z": loqo_zs[-1][0] if loqo_zs else None,
            },
        }
        for tag, res in [("base", base), ("excl_top10", excl_top10), ("excl_poly", excl_poly)]:
            if res and res["status"] == "OK":
                sens_flat.append((f"Rings_{rsec}->{psec}:{tag}", res))

    q_s_enr = bh_fdr([x[1]["p_enrich"] for x in sens_flat])
    q_s_dep = bh_fdr([x[1]["p_depl"] for x in sens_flat])
    for (_, res), qe, qd in zip(sens_flat, q_s_enr, q_s_dep):
        res["q_enrich_sens"] = qe
        res["q_depl_sens"] = qd

    out = {
        "experiment": "M23B_Q10_Corrected_Matched_Null_Audit",
        "parameters": {
            "input": args.input,
            "permutations": n_perm,
            "sampling": "without_replacement_excluding_observed_inventory",
            "strata": "(freq_bin_1_to_15, len_bin_s_m_l)",
            "fdr_method": "Benjamini-Hochberg",
        },
        "matrix_9x5": matrix,
        "sensitivity_and_ablations": sensitivity,
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {args.output} ({n_perm} permutations)")
    print("Matrix 9x5 (z | q_enrich | q_depl):")
    for inv_name, d in matrix.items():
        cells = []
        for ps in prose_secs:
            td = d["targets"][ps]
            if td and td["status"] == "OK":
                cells.append(f"{ps}:{td['z']:+.2f}(qe={td['q_enrich']},qd={td['q_depl']})")
            else:
                cells.append(f"{ps}:ERR")
        print(f"  {inv_name:10s} (n={d['n_rare']:3d}): " + " | ".join(cells))
    print("Sensitivity key pairs:")
    for k, sd in sensitivity.items():
        b, t10, pl = sd["baseline"], sd["excl_top10_influential"], sd["excl_polyvalent_ge3_secs"]
        print(f"  {k:12s}: base z={b['z']} (qe={b.get('q_enrich_sens')}, qd={b.get('q_depl_sens')}) | excl_top10 z={t10['z']} | excl_poly z={pl['z']} | LOFO={sd['LOFO_ring_folios']['min_z']}..{sd['LOFO_ring_folios']['max_z']} | LOQO={sd['LOQO_target_quires']['min_z']}..{sd['LOQO_target_quires']['max_z']}")


if __name__ == "__main__":
    main()
