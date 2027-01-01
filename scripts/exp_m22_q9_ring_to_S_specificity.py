import json
import math
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "m22_q9_ring_to_S_specificity.json")

random.seed(42)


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
                    folios[fol].append({
                        "line": lnum,
                        "lt": lt,
                        "is_para_start": is_para_start,
                        "tokens": toks,
                    })
    return headers, folios, folio_order


def kendall_tau(x, y):
    n = len(x)
    if n < 2:
        return None
    conc, disc = 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx * dy > 0:
                conc += 1
            elif dx * dy < 0:
                disc += 1
    tot = conc + disc
    return (conc - disc) / tot if tot > 0 else 0.0


def main():
    headers, folios, folio_order = parse_zl(ZL_PATH)

    all_prose, all_rings = [], []
    for fol in folio_order:
        if fol not in folios:
            continue
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        cur_para = None
        for ln in folios[fol]:
            toks = ln["tokens"]
            if ln["lt"].startswith("P"):
                if ln["is_para_start"] or cur_para is None:
                    if cur_para is not None:
                        all_prose.append(cur_para)
                    cur_para = {"folio": fol, "Q": q, "H": h, "I": sec, "tokens": list(toks)}
                else:
                    cur_para["tokens"].extend(toks)
            else:
                if cur_para is not None:
                    all_prose.append(cur_para)
                    cur_para = None
                if ln["lt"] in ("Cc", "Cr"):
                    all_rings.append({"folio": fol, "Q": q, "H": h, "I": sec, "lt": ln["lt"], "tokens": toks})
        if cur_para is not None:
            all_prose.append(cur_para)

    prose_tok_counts = Counter(t for p in all_prose for t in p["tokens"])
    freq_bins = defaultdict(list)
    for w, c in prose_tok_counts.items():
        b = "f1" if c == 1 else "f2_5" if c <= 5 else "f6_15" if c <= 15 else "f16_50" if c <= 50 else "fgt50"
        freq_bins[b].append(w)

    def freq_bin(w):
        c = prose_tok_counts.get(w, 0)
        if c == 0:
            return None
        return "f1" if c == 1 else "f2_5" if c <= 5 else "f6_15" if c <= 15 else "f16_50" if c <= 50 else "fgt50"

    prose_by_sec = defaultdict(list)
    for idx, p in enumerate(all_prose):
        first_pos = {}
        for ti, t in enumerate(p["tokens"]):
            if t not in first_pos:
                first_pos[t] = ti
        prose_by_sec[p["I"]].append({
            "idx": idx,
            "folio": p["folio"],
            "n_tokens": len(p["tokens"]),
            "vocab": set(p["tokens"]),
            "first_pos": first_pos,
        })

    rng = random.Random(42)

    # ---------------------------------------------------------
    # Q9.1: Per-Ring Local Concentration in S vs Control Sections (H, B)
    # ---------------------------------------------------------
    target_rings = [r for r in all_rings if r["I"] in ("C", "Z") and len(r["tokens"]) >= 6]
    per_ring_results = []
    for r_idx, r in enumerate(target_rings):
        rare_toks = sorted({t for t in r["tokens"] if 1 <= prose_tok_counts.get(t, 0) <= 15})
        if len(rare_toks) < 5:
            continue
        rare_set = set(rare_toks)
        bins = [freq_bin(t) for t in rare_toks]

        sec_stats = {}
        for tsec in ("S", "H", "B"):
            paras = prose_by_sec[tsec]
            hc = [len(p["vocab"] & rare_set) for p in paras]
            obs_max = max(hc)
            obs_ge2 = sum(1 for c in hc if c >= 2)
            obs_tot = sum(hc)

            p_max, p_ge2, p_tot = [], [], []
            for _ in range(500):
                nset = {rng.choice(freq_bins[b]) for b in bins}
                nhc = [len(p["vocab"] & nset) for p in paras]
                p_max.append(max(nhc))
                p_ge2.append(sum(1 for c in nhc if c >= 2))
                p_tot.append(sum(nhc))

            mean_max = sum(p_max) / 500
            mean_ge2 = sum(p_ge2) / 500
            mean_tot = sum(p_tot) / 500
            sec_stats[tsec] = {
                "obs_max": obs_max,
                "exp_max": round(mean_max, 2),
                "p_max": round((sum(1 for x in p_max if x >= obs_max) + 1) / 501, 4),
                "obs_ge2": obs_ge2,
                "exp_ge2": round(mean_ge2, 2),
                "p_ge2": round((sum(1 for x in p_ge2 if x >= obs_ge2) + 1) / 501, 4),
                "obs_tot": obs_tot,
                "exp_tot": round(mean_tot, 2),
                "p_tot": round((sum(1 for x in p_tot if x >= obs_tot) + 1) / 501, 4),
            }

        per_ring_results.append({
            "folio": r["folio"],
            "ring_sec": r["I"],
            "n_tokens": len(r["tokens"]),
            "n_rare_1_15": len(rare_toks),
            "S": sec_stats["S"],
            "H": sec_stats["H"],
            "B": sec_stats["B"],
        })

    def summarize_q9_1(sub):
        if not sub:
            return None
        n = len(sub)
        return {
            "n_rings": n,
            "S_p_max_lt005_count": sum(1 for x in sub if x["S"]["p_max"] < 0.05),
            "S_p_tot_lt005_count": sum(1 for x in sub if x["S"]["p_tot"] < 0.05),
            "S_p_ge2_lt005_count": sum(1 for x in sub if x["S"]["p_ge2"] < 0.05),
            "S_mean_obs_over_exp_tot": round(sum(x["S"]["obs_tot"] for x in sub) / sum(x["S"]["exp_tot"] for x in sub), 3),
            "S_mean_obs_over_exp_ge2": round(sum(x["S"]["obs_ge2"] for x in sub) / max(0.01, sum(x["S"]["exp_ge2"] for x in sub)), 3),
            "H_p_tot_lt005_count": sum(1 for x in sub if x["H"]["p_tot"] < 0.05),
            "H_mean_obs_over_exp_tot": round(sum(x["H"]["obs_tot"] for x in sub) / sum(x["H"]["exp_tot"] for x in sub), 3),
            "B_p_tot_lt005_count": sum(1 for x in sub if x["B"]["p_tot"] < 0.05),
            "B_mean_obs_over_exp_tot": round(sum(x["B"]["obs_tot"] for x in sub) / sum(x["B"]["exp_tot"] for x in sub), 3),
        }

    top_s_rings = sorted(per_ring_results, key=lambda x: x["S"]["p_ge2"])[:8]

    # ---------------------------------------------------------
    # Q9.2: Structural Order Correspondence (Ring Order vs S Paragraph Order)
    # ---------------------------------------------------------
    # Test pairs (ring r in C/Z, para p in S) sharing >= 3 distinct rare tokens (freq <= 30)
    eligible_pairs = []
    for r in target_rings:
        r_first = {}
        for ri, t in enumerate(r["tokens"]):
            if 1 <= prose_tok_counts.get(t, 0) <= 30 and t not in r_first:
                r_first[t] = ri
        if len(r_first) < 3:
            continue
        r_set = set(r_first.keys())
        for p in prose_by_sec["S"]:
            shared = sorted(r_set & p["vocab"])
            if len(shared) >= 3:
                rx = [r_first[t] for t in shared]
                py = [p["first_pos"][t] for t in shared]
                tau = kendall_tau(rx, py)
                if tau is not None:
                    eligible_pairs.append({
                        "ring_folio": r["folio"],
                        "ring_sec": r["I"],
                        "para_folio": p["folio"],
                        "n_shared": len(shared),
                        "shared_tokens": shared,
                        "tau": tau,
                        "rx": rx,
                        "py": py,
                    })

    obs_mean_tau = sum(x["tau"] for x in eligible_pairs) / len(eligible_pairs) if eligible_pairs else None
    perm_taus = []
    if eligible_pairs:
        for _ in range(1000):
            ts = []
            for x in eligible_pairs:
                py_shuf = list(x["py"])
                rng.shuffle(py_shuf)
                ts.append(kendall_tau(x["rx"], py_shuf))
            perm_taus.append(sum(ts) / len(ts))
        tau_p = round(min(1.0, 2 * min(
            sum(1 for t in perm_taus if t >= obs_mean_tau) + 1,
            sum(1 for t in perm_taus if t <= obs_mean_tau) + 1,
        ) / 1001), 4)
    else:
        tau_p = None

    q9_2 = {
        "n_eligible_ring_para_pairs_ge3_shared": len(eligible_pairs),
        "n_pairs_C": sum(1 for x in eligible_pairs if x["ring_sec"] == "C"),
        "n_pairs_Z": sum(1 for x in eligible_pairs if x["ring_sec"] == "Z"),
        "obs_mean_kendall_tau": round(obs_mean_tau, 4) if obs_mean_tau is not None else None,
        "perm_mean_kendall_tau": round(sum(perm_taus) / len(perm_taus), 4) if perm_taus else None,
        "perm_p_two_sided": tau_p,
        "pct_positive_tau": round(100 * sum(1 for x in eligible_pairs if x["tau"] > 0) / len(eligible_pairs), 1) if eligible_pairs else None,
        "sample_top_shared_pairs": [
            {k: x[k] for k in ("ring_folio", "ring_sec", "para_folio", "n_shared", "tau", "shared_tokens")}
            for x in sorted(eligible_pairs, key=lambda d: -d["n_shared"])[:6]
        ],
    }

    # ---------------------------------------------------------
    # Q9.3: Specificity Matrix (Rings Z, C, A x Prose S, H, B, T, P)
    # ---------------------------------------------------------
    ring_secs = ["Z", "C", "A"]
    prose_secs = ["S", "H", "B", "T", "P"]
    specificity_matrix = {}

    for rsec in ring_secs:
        rtoks = [t for r in all_rings if r["I"] == rsec for t in r["tokens"]]
        inv_rare = sorted({t for t in rtoks if 1 <= prose_tok_counts.get(t, 0) <= 15})
        inv_set = set(inv_rare)
        bins = [freq_bin(t) for t in inv_rare]
        specificity_matrix[rsec] = {"n_rare_1_15": len(inv_rare), "targets": {}}

        # Generate 500 null token sets once per ring_sec for paired comparison across target prose sections!
        null_sets = [{rng.choice(freq_bins[b]) for b in bins} for _ in range(500)]

        for psec in prose_secs:
            paras = prose_by_sec[psec]
            hc = [len(p["vocab"] & inv_set) for p in paras]
            obs_tot = sum(hc)
            obs_ge2 = sum(1 for c in hc if c >= 2)

            p_tot, p_ge2 = [], []
            for nset in null_sets:
                nhc = [len(p["vocab"] & nset) for p in paras]
                p_tot.append(sum(nhc))
                p_ge2.append(sum(1 for c in nhc if c >= 2))

            mt = sum(p_tot) / 500
            st = math.sqrt(sum((x - mt) ** 2 for x in p_tot) / 500) or 1.0
            mg = sum(p_ge2) / 500
            sg = math.sqrt(sum((x - mg) ** 2 for x in p_ge2) / 500) or 1.0

            specificity_matrix[rsec]["targets"][psec] = {
                "obs_tot": obs_tot,
                "exp_tot": round(mt, 1),
                "oe_tot": round(obs_tot / mt, 3) if mt > 0 else None,
                "z_tot": round((obs_tot - mt) / st, 2),
                "p_tot": round((sum(1 for x in p_tot if x >= obs_tot) + 1) / 501, 4),
                "obs_ge2": obs_ge2,
                "exp_ge2": round(mg, 1),
                "z_ge2": round((obs_ge2 - mg) / sg, 2),
                "p_ge2": round((sum(1 for x in p_ge2 if x >= obs_ge2) + 1) / 501, 4),
            }

    out = {
        "experiment": "M22_Q9_Ring_To_S_Specificity",
        "Q9_1_per_ring_local_correspondence": {
            "summary_all_CZ": summarize_q9_1(per_ring_results),
            "summary_Z_only": summarize_q9_1([x for x in per_ring_results if x["ring_sec"] == "Z"]),
            "summary_C_only": summarize_q9_1([x for x in per_ring_results if x["ring_sec"] == "C"]),
            "top_concentrated_rings_in_S": top_s_rings,
        },
        "Q9_2_order_correspondence": q9_2,
        "Q9_3_specificity_matrix": specificity_matrix,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {OUT_JSON}")
    print("Q9.1 Summary:", json.dumps(out["Q9_1_per_ring_local_correspondence"], indent=2))
    print("Q9.2 Order:", json.dumps(q9_2, indent=2))
    print("Q9.3 Specificity Matrix (z_tot / p_tot / z_ge2):")
    for rsec, d in specificity_matrix.items():
        print(f"  Rings_{rsec} (n={d['n_rare_1_15']}):")
        for psec, td in d["targets"].items():
            print(f"    -> {psec}: obs={td['obs_tot']}/{td['exp_tot']} (O/E={td['oe_tot']}, z={td['z_tot']}, p={td['p_tot']}) | ge2={td['obs_ge2']}/{td['exp_ge2']} (z={td['z_ge2']}, p={td['p_ge2']})")


if __name__ == "__main__":
    main()
