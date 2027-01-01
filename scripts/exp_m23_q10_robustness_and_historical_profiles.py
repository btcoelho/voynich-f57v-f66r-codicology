import csv
import json
import math
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "m23_q10_robustness_and_historical_profiles.json")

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
                    folios[fol].append({"line": lnum, "lt": lt, "is_para_start": is_para_start, "tokens": toks})
    return headers, folios, folio_order


def main():
    headers, folios, folio_order = parse_zl(ZL_PATH)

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

    # Stratified pool by (freq_bin, tlen_bin) AND (freq_bin, tlen_bin, prose_lang)
    def fbin(c):
        return "f1" if c == 1 else "f2_5" if c <= 5 else "f6_15"

    def lbin(t):
        return "s" if len(t) <= 4 else "m" if len(t) <= 6 else "l"

    pool_fl = defaultdict(list)
    for w, c in prose_tok_counts.items():
        if 1 <= c <= 15:
            pool_fl[(fbin(c), lbin(w))].append(w)

    prose_by_sec = defaultdict(list)
    for p in all_prose:
        prose_by_sec[p["I"]].append({"folio": p["folio"], "Q": p["Q"], "vocab": set(p["tokens"])})

    rng = random.Random(42)

    def calc_z(inv_rare_set, target_sec, n_perm=300, excl_prose_quire=None):
        if len(inv_rare_set) < 5:
            return None
        paras = [p for p in prose_by_sec[target_sec] if p["Q"] != excl_prose_quire]
        if not paras:
            return None
        obs = sum(len(p["vocab"] & inv_rare_set) for p in paras)
        bins = [(fbin(prose_tok_counts[t]), lbin(t)) for t in inv_rare_set]
        p_tot = []
        for _ in range(n_perm):
            nset = {rng.choice(pool_fl[b]) for b in bins}
            p_tot.append(sum(len(p["vocab"] & nset) for p in paras))
        mt = sum(p_tot) / n_perm
        st = math.sqrt(sum((x - mt) ** 2 for x in p_tot) / n_perm) or 1.0
        return {
            "n_rare": len(inv_rare_set),
            "obs": obs,
            "exp": round(mt, 1),
            "oe": round(obs / mt, 3) if mt > 0 else None,
            "z": round((obs - mt) / st, 2),
            "p": round((sum(1 for x in p_tot if x >= obs) + 1) / (n_perm + 1), 4),
        }

    # ---------------------------------------------------------
    # Q10.1: Sensitivity / Jackknife for Key Pairs
    # ---------------------------------------------------------
    key_pairs = [
        ("Z", "S"),
        ("Z", "P"),
        ("Z", "B"),
        ("C", "S"),
        ("C", "B"),
        ("A", "P"),
    ]
    q10_1 = {}
    for rsec, psec in key_pairs:
        rings_sub = [r for r in all_rings if r["I"] == rsec]
        inv_rare = {t for r in rings_sub for t in r["tokens"] if 1 <= prose_tok_counts.get(t, 0) <= 15}
        base = calc_z(inv_rare, psec, n_perm=300)

        # 1. Remove top-10 most influential tokens (highest hits in target_sec)
        paras = prose_by_sec[psec]
        tok_hits = [(sum(1 for p in paras if t in p["vocab"]), t) for t in inv_rare]
        tok_hits.sort(reverse=True)
        top10_toks = {t for _, t in tok_hits[:10]}
        excl_top10 = calc_z(inv_rare - top10_toks, psec, n_perm=300)

        # 2. Remove polyvalent tokens appearing in >= 3 prose sections
        restricted_set = {t for t in inv_rare if len(prose_tok_secs[t]) <= 2}
        excl_poly = calc_z(restricted_set, psec, n_perm=300)

        # 3. Leave-One-Ring-Folio-Out
        ring_fols = sorted({r["folio"] for r in rings_sub})
        lofo_zs = []
        for rf in ring_fols:
            sub_rare = {t for r in rings_sub if r["folio"] != rf for t in r["tokens"] if 1 <= prose_tok_counts.get(t, 0) <= 15}
            res = calc_z(sub_rare, psec, n_perm=200)
            if res:
                lofo_zs.append((res["z"], rf))
        lofo_zs.sort()

        # 4. Leave-One-Target-Prose-Quire-Out
        target_qs = sorted({p["Q"] for p in paras})
        loqo_zs = []
        for tq in target_qs:
            res = calc_z(inv_rare, psec, n_perm=200, excl_prose_quire=tq)
            if res:
                loqo_zs.append((res["z"], tq))
        loqo_zs.sort()

        q10_1[f"Rings_{rsec}->{psec}"] = {
            "baseline_matched_freq_len": base,
            "excl_top10_influential": excl_top10,
            "excl_polyvalent_ge3_secs": excl_poly,
            "LOFO_ring_folios_z_range": {
                "min_z": lofo_zs[0][0] if lofo_zs else None,
                "min_folio": lofo_zs[0][1] if lofo_zs else None,
                "median_z": lofo_zs[len(lofo_zs) // 2][0] if lofo_zs else None,
                "max_z": lofo_zs[-1][0] if lofo_zs else None,
            },
            "LOQO_target_quires_z_range": {
                "min_z": loqo_zs[0][0] if loqo_zs else None,
                "min_quire": loqo_zs[0][1] if loqo_zs else None,
                "median_z": loqo_zs[len(loqo_zs) // 2][0] if loqo_zs else None,
                "max_z": loqo_zs[-1][0] if loqo_zs else None,
            },
        }

    # ---------------------------------------------------------
    # Q10.2 & Q10.3: All 9 Referential Inventories (Rings + Labels) vs (S, P, H, T, B)
    # Matched on (freq_bin, tlen_bin)
    # ---------------------------------------------------------
    inventories = {}
    for sec in ("Z", "C", "A"):
        inventories[f"Rings_{sec}"] = {t for r in all_rings if r["I"] == sec for t in r["tokens"] if 1 <= prose_tok_counts.get(t, 0) <= 15}
    for sec in ("Z", "C", "A", "H", "P", "T"):
        s = {t for l in all_labels if l["I"] == sec for t in l["tokens"] if 1 <= prose_tok_counts.get(t, 0) <= 15}
        if len(s) >= 5:
            inventories[f"Labels_{sec}"] = s

    prose_secs = ["S", "P", "H", "T", "B"]
    q10_3_matrix = {}
    for inv_name, inv_set in inventories.items():
        q10_3_matrix[inv_name] = {"n_rare": len(inv_set), "targets": {}}
        for psec in prose_secs:
            q10_3_matrix[inv_name]["targets"][psec] = calc_z(inv_set, psec, n_perm=300)

    # Pairwise ring repertoire differentiation (Z vs A on S, Z vs C on P, Z vs C on S)
    # Bootstrap 300x over ring tokens to test if Z-A and Z-C differences are robust
    def diff_z_boot(sec1, sec2, target_sec, n_boot=300):
        r1 = sorted(inventories[f"Rings_{sec1}"])
        r2 = sorted(inventories[f"Rings_{sec2}"])
        paras = prose_by_sec[target_sec]
        # Compare mean hits per rare token
        h1 = [sum(1 for p in paras if t in p["vocab"]) for t in r1]
        h2 = [sum(1 for p in paras if t in p["vocab"]) for t in r2]
        obs_diff = (sum(h1) / len(h1)) - (sum(h2) / len(h2))
        diffs = []
        for _ in range(n_boot):
            b1 = [rng.choice(h1) for _ in h1]
            b2 = [rng.choice(h2) for _ in h2]
            diffs.append((sum(b1) / len(b1)) - (sum(b2) / len(b2)))
        diffs.sort()
        return {
            "mean_hits_per_tok_1": round(sum(h1) / len(h1), 3),
            "mean_hits_per_tok_2": round(sum(h2) / len(h2), 3),
            "diff": round(obs_diff, 3),
            "ci95": [round(diffs[int(0.025 * n_boot)], 3), round(diffs[int(0.975 * n_boot)], 3)],
        }

    q10_2_diffs = {
        "Z_vs_A_on_S": diff_z_boot("Z", "A", "S"),
        "Z_vs_C_on_P": diff_z_boot("Z", "C", "P"),
        "Z_vs_C_on_S": diff_z_boot("Z", "C", "S"),
        "A_vs_C_on_P": diff_z_boot("A", "C", "P"),
    }

    # ---------------------------------------------------------
    # Q10.4: Historical-Structural Comparison (Voynich A/C/Z vs Audited Medieval Traditions)
    # ---------------------------------------------------------
    q10_4_historical = {
        "Voynich_Z": {
            "geometry": "circular_non_periodic_rings",
            "prose_links": "S (z=+4.52) + P (z=+3.74); avoids B (z=-2.54)",
            "closest_medieval_architecture": "BAV_PAL_LAT_1452 (Astronomical/Zodiacal calendars & rotae coupled directly with medical/phlebotomy/regimen tracts, separate from botanical herbals)",
        },
        "Voynich_C": {
            "geometry": "circular_non_periodic_rings + 1 periodic (f57v R2)",
            "prose_links": "S (z=+1.99); neutral on P; avoids B (z=-2.35)",
            "closest_medieval_architecture": "OXF_ST_JOHNS_17 (Cosmological rotae embedded with computus prose + medical recipes at end)",
        },
        "Voynich_A": {
            "geometry": "circular_non_periodic_rings",
            "prose_links": "P (z=+2.00); zero on S (z=-0.03); avoids B (z=-1.97)",
            "closest_medieval_architecture": "Astronomical/lunar-temporal apparatus linked to pharmaceutical preparation (P), distinct from continuous balneological treatise (B)",
        },
    }

    out = {
        "experiment": "M23_Q10_Robustness_and_Historical_Profiles",
        "Q10_1_sensitivity_jackknife": q10_1,
        "Q10_2_repertoire_differentiation": q10_2_diffs,
        "Q10_3_all_9_referential_inventories_matrix": q10_3_matrix,
        "Q10_4_historical_structural_mapping": q10_4_historical,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {OUT_JSON}")
    print("Q10.1 Sensitivity:", json.dumps(q10_1, indent=2))
    print("Q10.2 Diffs:", json.dumps(q10_2_diffs, indent=2))
    print("Q10.3 Matrix (z_tot):")
    for k, d in q10_3_matrix.items():
        print(f"  {k:12s} (n={d['n_rare']:3d}): " + " | ".join(f"{ps}:{d['targets'][ps]['z']:+.2f}({d['targets'][ps]['p']})" for ps in prose_secs))


if __name__ == "__main__":
    main()
