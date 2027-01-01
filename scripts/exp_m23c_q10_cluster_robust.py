import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ZL = os.path.join(ROOT, "data", "ZL3b-n.txt")
DEFAULT_OUT = os.path.join(ROOT, "results", "m23c_q10_cluster_robust.json")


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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_null_test(inv_set, hmap, pool_by_stratum, stratum_fn, rng, perms=10000, exclude_inv=True):
    if len(inv_set) < 5:
        return None
    obs = sum(hmap[t] for t in inv_set)
    need = Counter(stratum_fn(t) for t in inv_set)
    strata_items = []
    shortfalls = []
    for b, k in sorted(need.items()):
        cands = [w for w in pool_by_stratum[b] if (w not in inv_set if exclude_inv else True)]
        if len(cands) < k:
            shortfalls.append({"stratum": str(b), "needed": k, "available": len(cands)})
        strata_items.append(([hmap[w] for w in cands], k))
    if shortfalls:
        return {
            "status": "INSUFFICIENT_CANDIDATES",
            "shortfalls": shortfalls,
            "n_rare": len(inv_set),
            "obs": obs,
        }
    p_tot = []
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
        "n_rare": len(inv_set),
        "obs": obs,
        "exp": round(mt, 2),
        "oe": round(obs / mt, 3) if mt > 0 else None,
        "z": round((obs - mt) / st, 2),
        "p_enrich": round(p_enrich, 5),
        "p_depl": round(p_depl, 5),
    }


def main():
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_ZL)
    ap.add_argument("--output", default=DEFAULT_OUT)
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    n_perm = args.permutations
    rng = random.Random(args.seed)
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
                    all_labels.append({"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks})
                elif ln["lt"] in ("Cc", "Cr"):
                    all_rings.append({"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks})
        if cur_para is not None:
            all_prose.append(cur_para)

    prose_tok_counts = Counter(t for p in all_prose for t in p["tokens"])
    prose_tok_secs = defaultdict(set)
    for p in all_prose:
        for t in p["tokens"]:
            prose_tok_secs[t].add(p["I"])

    rare_universe = [w for w, c in prose_tok_counts.items() if 1 <= c <= 15]
    rare_set = set(rare_universe)

    # Hit maps by prose section:
    # 1) paragraph-type hits (M23B unit)
    # 2) folio-type hits (distinct folios in target section containing token)
    # 3) raw token occurrences in target section
    prose_secs = ["S", "P", "H", "T", "B"]
    para_hits = {s: Counter() for s in prose_secs}
    folio_hits = {s: Counter() for s in prose_secs}
    occ_hits = {s: Counter() for s in prose_secs}
    sec_folio_vocabs = {s: defaultdict(set) for s in prose_secs}
    sec_paras = {s: [] for s in prose_secs}

    for p in all_prose:
        s = p["I"]
        if s not in para_hits:
            continue
        vocab = set(p["tokens"]) & rare_set
        sec_paras[s].append({"folio": p["folio"], "Q": p["Q"], "vocab": vocab})
        sec_folio_vocabs[s][p["folio"]].update(vocab)
        for t in vocab:
            para_hits[s][t] += 1
        for t in p["tokens"]:
            if t in rare_set:
                occ_hits[s][t] += 1

    for s in prose_secs:
        for fol, fvoc in sec_folio_vocabs[s].items():
            for t in fvoc:
                folio_hits[s][t] += 1

    # Stratum pools
    pool_coarse = defaultdict(list)
    pool_exact_freq = defaultdict(list)
    for w in rare_universe:
        c = prose_tok_counts[w]
        pool_coarse[(fbin(c), lbin(w))].append(w)
        pool_exact_freq[(c, lbin(w))].append(w)

    def stratum_coarse(t):
        return (fbin(prose_tok_counts[t]), lbin(t))

    def stratum_exact(t):
        return (prose_tok_counts[t], lbin(t))

    # Build inventories
    rings_z_all = {t for r in all_rings if r["I"] == "Z" for t in r["tokens"] if t in rare_set}
    rings_z_clean = {t for t in rings_z_all if len(prose_tok_secs[t]) <= 2}
    rings_c_all = {t for r in all_rings if r["I"] == "C" for t in r["tokens"] if t in rare_set}
    rings_c_clean = {t for t in rings_c_all if len(prose_tok_secs[t]) <= 2}
    rings_a_all = {t for r in all_rings if r["I"] == "A" for t in r["tokens"] if t in rare_set}
    rings_a_clean = {t for t in rings_a_all if len(prose_tok_secs[t]) <= 2}

    # 1.2 Null Model Comparison (4 variants across key pairs & clean vs full)
    null_variants = {}
    for label, inv, psec in [
        ("Rings_Z_all->S", rings_z_all, "S"),
        ("Rings_Z_clean->S", rings_z_clean, "S"),
        ("Rings_C_all->S", rings_c_all, "S"),
        ("Rings_C_clean->S", rings_c_clean, "S"),
        ("Rings_A_all->P", rings_a_all, "P"),
        ("Rings_Z_all->P", rings_z_all, "P"),
    ]:
        null_variants[label] = {
            "coarse_bin_excl_inv_para": run_null_test(inv, para_hits[psec], pool_coarse, stratum_coarse, rng, n_perm, exclude_inv=True),
            "exact_freq_excl_inv_para": run_null_test(inv, para_hits[psec], pool_exact_freq, stratum_exact, rng, n_perm, exclude_inv=True),
            "coarse_bin_incl_inv_para": run_null_test(inv, para_hits[psec], pool_coarse, stratum_coarse, rng, n_perm, exclude_inv=False),
            "exact_freq_excl_inv_folio": run_null_test(inv, folio_hits[psec], pool_exact_freq, stratum_exact, rng, n_perm, exclude_inv=True),
            "exact_freq_excl_inv_occ": run_null_test(inv, occ_hits[psec], pool_exact_freq, stratum_exact, rng, n_perm, exclude_inv=True),
        }

    # 1.3 Top-15 dominant token profile & progressive exploratory ablations (0, 1, 2, 5, 10, 15)
    z_ring_fols_map = defaultdict(set)
    for r in all_rings:
        if r["I"] == "Z":
            for t in r["tokens"]:
                if t in rare_set:
                    z_ring_fols_map[t].add(r["folio"])

    s_tok_folios = defaultdict(set)
    s_tok_quires = defaultdict(Counter)
    for p in sec_paras["S"]:
        for t in p["vocab"]:
            s_tok_folios[t].add(p["folio"])
            s_tok_quires[t][p["Q"]] += 1

    def top_tokens_profile(inv, k=15):
        ranked = sorted([(para_hits["S"][t], occ_hits["S"][t], t) for t in inv], reverse=True)
        prof = []
        for rank, (ph, oh, t) in enumerate(ranked[:k], 1):
            prof.append({
                "rank": rank,
                "token": t,
                "global_prose_freq": prose_tok_counts[t],
                "len": len(t),
                "n_prose_secs": len(prose_tok_secs[t]),
                "prose_secs": sorted(prose_tok_secs[t]),
                "in_clean_le2": len(prose_tok_secs[t]) <= 2,
                "s_para_hits": ph,
                "s_occ": oh,
                "s_folios_n": len(s_tok_folios[t]),
                "s_quires": dict(s_tok_quires[t]),
                "z_ring_folios": sorted(z_ring_fols_map[t]),
            })
        return prof, [t for _, _, t in ranked]

    prof_all, ranked_all = top_tokens_profile(rings_z_all, 15)
    prof_clean, ranked_clean = top_tokens_profile(rings_z_clean, 15)

    def progressive_ablations(inv, ranked_list):
        steps = [0, 1, 2, 5, 10, 15]
        out_steps = []
        for k in steps:
            sub = inv - set(ranked_list[:k])
            res_c = run_null_test(sub, para_hits["S"], pool_coarse, stratum_coarse, rng, n_perm, exclude_inv=True)
            res_e = run_null_test(sub, para_hits["S"], pool_exact_freq, stratum_exact, rng, n_perm, exclude_inv=True)
            out_steps.append({
                "removed_k": k,
                "removed_tokens": ranked_list[:k],
                "coarse_bin": res_c,
                "exact_freq": res_e,
            })
        q_c = bh_fdr([x["coarse_bin"]["p_enrich"] for x in out_steps])
        q_e = bh_fdr([x["exact_freq"]["p_enrich"] for x in out_steps])
        for x, qc, qe in zip(out_steps, q_c, q_e):
            x["coarse_bin"]["q_bh_exploratory"] = qc
            x["exact_freq"]["q_bh_exploratory"] = qe
        return out_steps

    ablations_exploratory = {
        "note": "EXPLORATORY: progressive removal of top-K influential tokens in S",
        "Rings_Z_all_204": progressive_ablations(rings_z_all, ranked_all),
        "Rings_Z_clean_127": progressive_ablations(rings_z_clean, ranked_clean),
    }

    # Comparability check: frequency & length distribution of Rings_Z vs rare universe
    non_z_rare = rare_set - rings_z_all
    freq_z = [prose_tok_counts[t] for t in rings_z_all]
    freq_nz = [prose_tok_counts[t] for t in non_z_rare]
    len_z = [len(t) for t in rings_z_all]
    len_nz = [len(t) for t in non_z_rare]
    comparability = {
        "Rings_Z_mean_prose_freq": round(sum(freq_z) / len(freq_z), 3),
        "Non_Z_rare_mean_prose_freq": round(sum(freq_nz) / len(freq_nz), 3),
        "Rings_Z_mean_len": round(sum(len_z) / len(len_z), 3),
        "Non_Z_rare_mean_len": round(sum(len_nz) / len(len_nz), 3),
        "Rings_Z_f6_15_mean_prose_freq": round(sum(c for c in freq_z if c >= 6) / max(1, sum(1 for c in freq_z if c >= 6)), 3),
        "Non_Z_f6_15_mean_prose_freq": round(sum(c for c in freq_nz if c >= 6) / max(1, sum(1 for c in freq_nz if c >= 6)), 3),
    }

    # 1.4 Cluster-robust inference by S-folio (24 S folios) and S-folio LOFO
    s_folios = sorted(sec_folio_vocabs["S"].keys())
    # Precompute expected hits per S folio under exact_freq matched null
    # For each S folio f, compute hits of Rings_Z_all and average hits of 2000 exact-freq matched null draws
    folio_para_list = {f: [p for p in sec_paras["S"] if p["folio"] == f] for f in s_folios}

    def folio_cluster_bootstrap(inv, n_null_draws=1000, n_boot=2000):
        need = Counter(stratum_exact(t) for t in inv)
        cands_by_b = {b: [w for w in pool_exact_freq[b] if w not in inv] for b in need}
        # Precompute token -> hits per S folio
        obs_by_fol = []
        for f in s_folios:
            obs_by_fol.append(sum(len(p["vocab"] & inv) for p in folio_para_list[f]))
        # Draw n_null_draws inventories once, compute per-folio null mean
        null_fol_sums = [0.0] * len(s_folios)
        for _ in range(n_null_draws):
            nset = set()
            for b, k in need.items():
                nset.update(rng.sample(cands_by_b[b], k))
            for fi, f in enumerate(s_folios):
                null_fol_sums[fi] += sum(len(p["vocab"] & nset) for p in folio_para_list[f])
        exp_by_fol = [s / n_null_draws for s in null_fol_sums]
        diffs_by_fol = [o - e for o, e in zip(obs_by_fol, exp_by_fol)]

        # Cluster bootstrap over the 24 S folios
        n_f = len(s_folios)
        boot_oe = []
        boot_diff = []
        for _ in range(n_boot):
            idxs = [rng.randrange(n_f) for _ in range(n_f)]
            so = sum(obs_by_fol[i] for i in idxs)
            se = sum(exp_by_fol[i] for i in idxs)
            boot_diff.append(so - se)
            if se > 0:
                boot_oe.append(so / se)
        boot_oe.sort()
        boot_diff.sort()

        # LOFO over S folios (exact z without each S folio)
        lofo_s = []
        for fi, f in enumerate(s_folios):
            hmap_sub = Counter()
            for p in sec_paras["S"]:
                if p["folio"] != f:
                    for t in p["vocab"]:
                        hmap_sub[t] += 1
            res = run_null_test(inv, hmap_sub, pool_exact_freq, stratum_exact, rng, perms=1000, exclude_inv=True)
            lofo_s.append({"excl_folio": f, "z": res["z"], "oe": res["oe"], "obs": res["obs"]})
        lofo_s.sort(key=lambda x: x["z"])

        return {
            "n_S_folios": n_f,
            "obs_total": sum(obs_by_fol),
            "exp_exact_freq_total": round(sum(exp_by_fol), 2),
            "mean_folio_diff": round(sum(diffs_by_fol) / n_f, 3),
            "cluster_boot_diff_ci95": [round(boot_diff[int(0.025 * n_boot)], 2), round(boot_diff[int(0.975 * n_boot)], 2)],
            "cluster_boot_oe_ci95": [round(boot_oe[int(0.025 * n_boot)], 3), round(boot_oe[int(0.975 * n_boot)], 3)],
            "cluster_boot_p_diff_le_0": round((sum(1 for d in boot_diff if d <= 0) + 1) / (n_boot + 1), 5),
            "LOFO_S_folios_min": lofo_s[0],
            "LOFO_S_folios_max": lofo_s[-1],
        }

    cluster_S_all = folio_cluster_bootstrap(rings_z_all)
    cluster_S_clean = folio_cluster_bootstrap(rings_z_clean)

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "experiment": "M23C_Q10_Cluster_Robust_Second_Audit",
        "metadata": {
            "input": args.input,
            "input_sha256": sha256_file(args.input),
            "permutations": n_perm,
            "seed": args.seed,
            "elapsed_sec": elapsed,
        },
        "inventory_counts": {
            "Rings_Z_all_1_15": len(rings_z_all),
            "Rings_Z_clean_le2secs": len(rings_z_clean),
            "Rings_C_all_1_15": len(rings_c_all),
            "Rings_C_clean_le2secs": len(rings_c_clean),
            "Rings_A_all_1_15": len(rings_a_all),
            "Rings_A_clean_le2secs": len(rings_a_clean),
        },
        "section_1_2_null_model_comparison": null_variants,
        "section_1_3_comparability": comparability,
        "section_1_3_top15_Rings_Z_all": prof_all,
        "section_1_3_top15_Rings_Z_clean": prof_clean,
        "section_1_3_progressive_ablations_exploratory": ablations_exploratory,
        "section_1_4_cluster_robust_S_folios": {
            "Rings_Z_all_204": cluster_S_all,
            "Rings_Z_clean_127": cluster_S_clean,
        },
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {args.output} in {elapsed}s")


if __name__ == "__main__":
    main()
