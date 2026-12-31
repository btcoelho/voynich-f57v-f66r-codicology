import json
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod10b_within_folio_identification.json")


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    return w.replace("-", "").strip()


def parse_zl(path):
    headers = {}
    folios = defaultdict(list)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                headers[m_hdr.group(1)] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({"line": lnum, "lt": lt, "tokens": toks})
    return headers, folios


def run_within_folio_subset(fol_subset, pos_prose="any", pos_label="any", n_perm=1000, n_boot=1000, seed=42):
    """
    For a given set of mixed folios:
      - Matches tokens within each (folio, exact_token_length) stratum under position filters
      - Computes folio-level weighted delta (Label - Prose) for q, no_chsh, and 2-feature score (no_chsh - q)
      - Runs within-(folio, length) stratum permutation test (exact conditional null)
      - Runs quire-cluster bootstrap AND folio-cluster bootstrap
      - Reports within-folio identification rate (% of folios where Label > Prose on q_drop, no_chsh_rise, and combined score)
    """
    rng = random.Random(seed)
    strata_by_fol = {}  # fol -> list of (L, p_list, l_list)
    fol_deltas = {}

    for fol, data in sorted(fol_subset.items()):
        p_toks = [
            x for x in data["prose"]
            if (pos_prose == "any"
                or (pos_prose == "init" and x["is_init"])
                or (pos_prose == "final" and x["is_final"]))
        ]
        l_toks = [
            x for x in data["labels"]
            if (pos_label == "any"
                or (pos_label == "init" and x["is_init"])
                or (pos_label == "final" and x["is_final"])
                or (pos_label == "solo" and x["is_solo"]))
        ]
        by_lp = defaultdict(list)
        by_ll = defaultdict(list)
        for x in p_toks:
            by_lp[x["len"]].append(x)
        for x in l_toks:
            by_ll[x["len"]].append(x)
        common = sorted(set(by_lp) & set(by_ll))
        if not common:
            continue

        strata = []
        d_q = d_nc = d_sc = w_tot = 0.0
        for L in common:
            ps, ls = by_lp[L], by_ll[L]
            w = (len(ps) * len(ls)) / (len(ps) + len(ls))
            mq_p = sum(x["q"] for x in ps) / len(ps)
            mq_l = sum(x["q"] for x in ls) / len(ls)
            mnc_p = sum(x["no_chsh"] for x in ps) / len(ps)
            mnc_l = sum(x["no_chsh"] for x in ls) / len(ls)
            d_q += w * (mq_l - mq_p)
            d_nc += w * (mnc_l - mnc_p)
            d_sc += w * ((mnc_l - mq_l) - (mnc_p - mq_p))
            w_tot += w
            strata.append((w, ps, ls))
        if w_tot > 0:
            strata_by_fol[fol] = strata
            fol_deltas[fol] = {
                "Q": data["Q"], "H": data["H"],
                "q": 100.0 * d_q / w_tot,
                "no_chsh": 100.0 * d_nc / w_tot,
                "score": 100.0 * d_sc / w_tot,
            }

    fols = sorted(fol_deltas.keys())
    if not fols:
        return {"n_folios": 0}

    obs_q = sum(fol_deltas[f]["q"] for f in fols) / len(fols)
    obs_nc = sum(fol_deltas[f]["no_chsh"] for f in fols) / len(fols)
    obs_sc = sum(fol_deltas[f]["score"] for f in fols) / len(fols)

    # Within-(folio, length) permutation test
    ge_abs_q = ge_abs_nc = ge_abs_sc = 0
    for _ in range(n_perm):
        pq_sum = pnc_sum = psc_sum = 0.0
        for fol in fols:
            dq = dnc = dsc = wt = 0.0
            for w, ps, ls in strata_by_fol[fol]:
                pool = ps + ls
                nl = len(ls)
                rng.shuffle(pool)
                ls_p, ps_p = pool[:nl], pool[nl:]
                mq_p = sum(x["q"] for x in ps_p) / len(ps_p)
                mq_l = sum(x["q"] for x in ls_p) / len(ls_p)
                mnc_p = sum(x["no_chsh"] for x in ps_p) / len(ps_p)
                mnc_l = sum(x["no_chsh"] for x in ls_p) / len(ls_p)
                dq += w * (mq_l - mq_p)
                dnc += w * (mnc_l - mnc_p)
                dsc += w * ((mnc_l - mq_l) - (mnc_p - mq_p))
                wt += w
            pq_sum += 100.0 * dq / wt
            pnc_sum += 100.0 * dnc / wt
            psc_sum += 100.0 * dsc / wt
        if abs(pq_sum / len(fols)) >= abs(obs_q):
            ge_abs_q += 1
        if abs(pnc_sum / len(fols)) >= abs(obs_nc):
            ge_abs_nc += 1
        if abs(psc_sum / len(fols)) >= abs(obs_sc):
            ge_abs_sc += 1

    # Folio-cluster bootstrap & Quire-cluster bootstrap
    by_q = defaultdict(list)
    for f in fols:
        by_q[fol_deltas[f]["Q"]].append(fol_deltas[f])
    q_keys = sorted(by_q.keys())

    def boot_ci(metric, by_quire=False):
        vals_bs = []
        for _ in range(n_boot):
            if by_quire:
                samp = [d for _ in range(len(q_keys)) for d in by_q[rng.choice(q_keys)]]
                vals_bs.append(sum(d[metric] for d in samp) / len(samp))
            else:
                samp = [fol_deltas[rng.choice(fols)][metric] for _ in range(len(fols))]
                vals_bs.append(sum(samp) / len(samp))
        vals_bs.sort()
        return [round(vals_bs[int(0.025 * n_boot)], 2), round(vals_bs[int(0.975 * n_boot)], 2)]

    # Within-folio identification accuracy (excluding exact ties)
    id_q = sum(1 for f in fols if fol_deltas[f]["q"] < 0)
    id_nc = sum(1 for f in fols if fol_deltas[f]["no_chsh"] > 0)
    id_sc = sum(1 for f in fols if fol_deltas[f]["score"] > 0)
    nz_q = sum(1 for f in fols if fol_deltas[f]["q"] != 0)
    nz_nc = sum(1 for f in fols if fol_deltas[f]["no_chsh"] != 0)
    nz_sc = sum(1 for f in fols if fol_deltas[f]["score"] != 0)

    return {
        "n_folios": len(fols),
        "n_quires": len(q_keys),
        "hands": sorted({fol_deltas[f]["H"] for f in fols}),
        "q": {
            "mean_diff_pp": round(obs_q, 2),
            "folio_ci95": boot_ci("q", False),
            "quire_ci95": boot_ci("q", True),
            "p_perm_within_stratum": round(ge_abs_q / n_perm, 4),
            "folio_correct_direction": f"{id_q}/{len(fols)} (non-tie {id_q}/{nz_q})",
        },
        "no_chsh": {
            "mean_diff_pp": round(obs_nc, 2),
            "folio_ci95": boot_ci("no_chsh", False),
            "quire_ci95": boot_ci("no_chsh", True),
            "p_perm_within_stratum": round(ge_abs_nc / n_perm, 4),
            "folio_correct_direction": f"{id_nc}/{len(fols)} (non-tie {id_nc}/{nz_nc})",
        },
        "combined_score_no_chsh_minus_q": {
            "mean_diff_pp": round(obs_sc, 2),
            "folio_ci95": boot_ci("score", False),
            "quire_ci95": boot_ci("score", True),
            "p_perm_within_stratum": round(ge_abs_sc / n_perm, 4),
            "folio_identification_acc": f"{id_sc}/{len(fols)} ({round(100*id_sc/len(fols),1)}%, non-tie {id_sc}/{nz_sc})",
        },
    }


def main():
    headers, folios = parse_zl(ZL_PATH)
    mixed = {}
    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        h, q, sec = hdr.get("H", ""), hdr.get("Q", ""), hdr.get("I", "")
        if h not in ("1", "2", "3", "4", "5"):
            continue
        p_toks, l_toks = [], []
        for ln in lines:
            nw = len(ln["tokens"])
            if ln["lt"].startswith("P"):
                for pos, t in enumerate(ln["tokens"]):
                    p_toks.append({"len": len(t), "is_init": pos == 0, "is_final": pos == nw - 1, "is_solo": nw == 1,
                                   "q": 1.0 if t.startswith("q") else 0.0, "no_chsh": 1.0 if ("ch" not in t and "sh" not in t) else 0.0})
            elif ln["lt"].startswith("L"):
                for pos, t in enumerate(ln["tokens"]):
                    l_toks.append({"len": len(t), "is_init": pos == 0, "is_final": pos == nw - 1, "is_solo": nw == 1,
                                   "q": 1.0 if t.startswith("q") else 0.0, "no_chsh": 1.0 if ("ch" not in t and "sh" not in t) else 0.0})
        if p_toks and l_toks:
            lbl_frac = len(l_toks) / (len(p_toks) + len(l_toks))
            mixed[fol] = {"H": h, "Q": q, "I": sec, "lbl_frac": lbl_frac, "prose": p_toks, "labels": l_toks}

    # 1. Progressive exclusion of label-heavy folios (any_pos AND position-matched init/final)
    prog = {}
    for max_lf in (1.0, 0.50, 0.30, 0.15):
        sub = {f: d for f, d in mixed.items() if d["lbl_frac"] <= max_lf}
        prog[f"lbl_frac_le_{max_lf:.2f}"] = {
            "any_pos": run_within_folio_subset(sub, "any", "any"),
            "line_initial": run_within_folio_subset(sub, "init", "init"),
            "line_final": run_within_folio_subset(sub, "final", "final"),
        }

    # 2. Stability by Hand (H1, H2, H4)
    by_hand = {}
    for h in ("1", "2", "4"):
        sub = {f: d for f, d in mixed.items() if d["H"] == h}
        by_hand[f"H{h}"] = {
            "any_pos": run_within_folio_subset(sub, "any", "any"),
            "line_initial": run_within_folio_subset(sub, "init", "init"),
            "line_final": run_within_folio_subset(sub, "final", "final"),
        }

    # 3. Stability by Quire (for quires with >= 3 mixed folios)
    by_quire = {}
    for q in sorted({d["Q"] for d in mixed.values()}):
        sub = {f: d for f, d in mixed.items() if d["Q"] == q}
        if len(sub) >= 3:
            by_quire[f"Q_{q}"] = run_within_folio_subset(sub, "any", "any", n_perm=500, n_boot=500)

    out = {
        "n_mixed_folios_total": len(mixed),
        "1_progressive_exclusion_of_label_heavy_folios": prog,
        "2_stability_by_hand": by_hand,
        "3_stability_by_quire_ge3_folios": by_quire,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== 1. PROGRESSIVE EXCLUSION OF LABEL-HEAVY FOLIOS ===")
    for k, v in prog.items():
        ap = v["any_pos"]
        ini = v["line_initial"]
        fin = v["line_final"]
        print(f"\n[{k}] any_pos n={ap['n_folios']} (Q={ap['n_quires']}):")
        print(f"  any_pos: q={ap['q']['mean_diff_pp']} (Q-CI {ap['q']['quire_ci95']}, p={ap['q']['p_perm_within_stratum']}) | no_chsh={ap['no_chsh']['mean_diff_pp']} (Q-CI {ap['no_chsh']['quire_ci95']}, p={ap['no_chsh']['p_perm_within_stratum']}) | ID={ap['combined_score_no_chsh_minus_q']['folio_identification_acc']}")
        print(f"  init:    q={ini['q']['mean_diff_pp']} (p={ini['q']['p_perm_within_stratum']}) | no_chsh={ini['no_chsh']['mean_diff_pp']} (p={ini['no_chsh']['p_perm_within_stratum']}) | ID={ini['combined_score_no_chsh_minus_q']['folio_identification_acc']}")
        print(f"  final:   q={fin['q']['mean_diff_pp']} (p={fin['q']['p_perm_within_stratum']}) | no_chsh={fin['no_chsh']['mean_diff_pp']} (p={fin['no_chsh']['p_perm_within_stratum']}) | ID={fin['combined_score_no_chsh_minus_q']['folio_identification_acc']}")

    print("\n=== 2. STABILITY BY HAND ===")
    for hk, v in by_hand.items():
        ap = v["any_pos"]
        print(f"  {hk} (n={ap['n_folios']}, Q={ap['n_quires']}): q={ap['q']['mean_diff_pp']} (p={ap['q']['p_perm_within_stratum']}), no_chsh={ap['no_chsh']['mean_diff_pp']} (p={ap['no_chsh']['p_perm_within_stratum']}), ID={ap['combined_score_no_chsh_minus_q']['folio_identification_acc']}")

    print("\n=== 3. STABILITY BY QUIRE (n>=3) ===")
    for qk, ap in by_quire.items():
        print(f"  {qk} (n={ap['n_folios']}, H={ap['hands']}): q={ap['q']['mean_diff_pp']} (p={ap['q']['p_perm_within_stratum']}), no_chsh={ap['no_chsh']['mean_diff_pp']} (p={ap['no_chsh']['p_perm_within_stratum']}), ID={ap['combined_score_no_chsh_minus_q']['folio_identification_acc']}")


if __name__ == "__main__":
    main()
