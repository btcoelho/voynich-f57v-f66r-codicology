import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
M3D_PATH = "/home/antigravity/btcoelho/voynich-f57v-f66r-codicology/results/mod3d_final_audit.json"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod6d_robustness_checks.json"


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path):
    headers = {}
    folios = defaultdict(list)
    rare_signs = defaultdict(int)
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
                folio_order.append(fol)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                rare_signs[fol] += len(re.findall(r"@\d+;", text_nc))
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                folios[fol].append({"line": lnum, "lt": lt, "tokens": toks})
    return folio_order, headers, folios, rare_signs


def cosine(c1, c2):
    keys = set(c1) | set(c2)
    num = sum(c1.get(k, 0) * c2.get(k, 0) for k in keys)
    d1 = math.sqrt(sum(v * v for v in c1.values()))
    d2 = math.sqrt(sum(v * v for v in c2.values()))
    return round(num / (d1 * d2), 4) if d1 and d2 else 0.0


def main():
    random.seed(42)
    folio_order, headers, folios, rare_signs = parse_zl(ZL_PATH)
    m3d = json.load(open(M3D_PATH))
    m3d_by_fol = {x["folio"]: x for x in m3d["task4_whole_folio_audit"]["all_224_folio_predictions"]}

    def get_nonp_tokens(fol):
        return [t for x in folios[fol] if not x["lt"].startswith("P") for t in x["tokens"]]

    def get_nonp_12(fol):
        return [t for t in get_nonp_tokens(fol) if len(t) <= 2]

    def get_l0_12(fol):
        return [x["tokens"][0] for x in folios[fol] if x["lt"] == "L0" and len(x["tokens"]) == 1 and len(x["tokens"][0]) <= 2]

    ext_prose = ["f49v", "f76r", "f66r"]
    diag_low = [
        f for f in folio_order
        if f not in ext_prose and sum(1 for x in folios[f] if x["lt"].startswith("P")) < 15 and len(get_nonp_12(f)) >= 5
    ]

    # =========================================================================
    # 1. CONTROL GLOBAL GLYPH FREQUENCY (IDF) & REPERTOIRE LENGTH
    # =========================================================================
    # 1A: Downsample every folio's 1-2 char repertoire to N=9 (min of ext_prose) across 500 draws
    n_draws = 500
    within_ext_ds = []
    within_diag_ds = []
    between_ds = []
    diag_ge9 = [f for f in diag_low if len(get_nonp_12(f)) >= 9]

    for _ in range(n_draws):
        ext_samps = {f: Counter(random.sample(get_l0_12(f), 9)) for f in ext_prose}
        diag_samps = {f: Counter(random.sample(get_nonp_12(f), 9)) for f in diag_ge9}
        for i in range(len(ext_prose)):
            for j in range(i + 1, len(ext_prose)):
                within_ext_ds.append(cosine(ext_samps[ext_prose[i]], ext_samps[ext_prose[j]]))
        for i in range(len(diag_ge9)):
            for j in range(i + 1, len(diag_ge9)):
                within_diag_ds.append(cosine(diag_samps[diag_ge9[i]], diag_samps[diag_ge9[j]]))
        for f1 in ext_prose:
            for f2 in diag_ge9:
                between_ds.append(cosine(ext_samps[f1], diag_samps[f2]))

    # 1B: IDF-weighted cosine controlling global frequency across all 27 folios (3 ext + 24 diag)
    all_27 = ext_prose + diag_low
    df_counts = Counter()
    for f in all_27:
        toks = set(get_l0_12(f) if f in ext_prose else get_nonp_12(f))
        for t in toks:
            df_counts[t] += 1
    idf = {t: math.log((len(all_27) + 1) / (df + 1)) + 1.0 for t, df in df_counts.items()}

    def idf_vec(tok_list):
        c = Counter(tok_list)
        tot = sum(c.values())
        return {k: (v / tot) * idf.get(k, 1.0) for k, v in c.items()} if tot else {}

    ext_idf = {f: idf_vec(get_l0_12(f)) for f in ext_prose}
    diag_idf = {f: idf_vec(get_nonp_12(f)) for f in diag_low}
    w_ext_idf = [cosine(ext_idf[ext_prose[i]], ext_idf[ext_prose[j]]) for i in range(3) for j in range(i + 1, 3)]
    w_diag_idf = [cosine(diag_idf[diag_low[i]], diag_idf[diag_low[j]]) for i in range(len(diag_low)) for j in range(i + 1, len(diag_low))]
    btw_idf = [cosine(ext_idf[f1], diag_idf[f2]) for f1 in ext_prose for f2 in diag_low]

    # =========================================================================
    # 2. MATCHED COMPARISONS BY HAND, SECTION, AND REPERTOIRE SIZE
    # =========================================================================
    def pct_1char_of_12(fol, use_l0=False):
        toks = get_l0_12(fol) if use_l0 else get_nonp_12(fol)
        return round(100 * sum(1 for t in toks if len(t) == 1) / len(toks), 1) if toks else None

    matched_2 = {}
    # f49v (H=1, size=20) vs H=1 diagrams/nonp>=5 (e.g. f57v) and size-matched diag (15..25)
    h1_diags = [f for f in diag_low if headers.get(f, {}).get("H") == "1"]
    h2_diags = [f for f in diag_low if headers.get(f, {}).get("H") == "2"]
    size_matched_diags = [f for f in diag_low if 9 <= len(get_nonp_12(f)) <= 30]
    matched_2 = {
        "ext_prose_pct_1char": {f: pct_1char_of_12(f, True) for f in ext_prose},
        "H1_diag_nonp5": [(f, headers[f].get("I"), len(get_nonp_12(f)), pct_1char_of_12(f)) for f in h1_diags],
        "H2_diag_nonp5": [(f, headers[f].get("I"), len(get_nonp_12(f)), pct_1char_of_12(f)) for f in h2_diags],
        "size_matched_9_to_30_diags_n": len(size_matched_diags),
        "size_matched_mean_pct_1char": round(sum(pct_1char_of_12(f) for f in size_matched_diags) / len(size_matched_diags), 1),
        "size_matched_cos_to_ext_prose": round(sum(cosine(idf_vec(get_l0_12(f1)), idf_vec(get_nonp_12(f2))) for f1 in ext_prose for f2 in size_matched_diags) / (3 * len(size_matched_diags)), 4),
    }

    # =========================================================================
    # 3. OUT-OF-SAMPLE TEST OF 1-CHAR VS 2-CHAR DISTINCTION ON HELD-OUT FOLIOS
    # Held-out = ALL folios NOT in {f49v, f76r, f66r} and NOT in diag_low (n=24)
    # =========================================================================
    used_in_discovery = set(ext_prose) | set(diag_low)
    held_out = [f for f in folio_order if f not in used_in_discovery and len(get_nonp_12(f)) >= 1]
    held_out_prose_ge15 = [f for f in held_out if sum(1 for x in folios[f] if x["lt"].startswith("P")) >= 15]
    held_out_prose_lt15 = [f for f in held_out if sum(1 for x in folios[f] if x["lt"].startswith("P")) < 15]

    def group_1char_stats(flist):
        vals = [pct_1char_of_12(f) for f in flist if pct_1char_of_12(f) is not None]
        tot_1 = sum(1 for f in flist for t in get_nonp_12(f) if len(t) == 1)
        tot_12 = sum(len(get_nonp_12(f)) for f in flist)
        return {
            "n_folios": len(flist),
            "total_12_tokens": tot_12,
            "pooled_pct_1char": round(100 * tot_1 / tot_12, 1) if tot_12 else None,
            "folio_mean_pct_1char": round(sum(vals) / len(vals), 1) if vals else None,
            "folios": [(f, headers[f].get("I"), headers[f].get("H"), len(get_nonp_12(f)), pct_1char_of_12(f)) for f in flist],
        }

    # Permutation test on held_out_prose_ge15 vs held_out_prose_lt15 (folio-level pct_1char)
    v_ge15 = [pct_1char_of_12(f) for f in held_out_prose_ge15]
    v_lt15 = [pct_1char_of_12(f) for f in held_out_prose_lt15]
    obs_ho_diff = (sum(v_ge15) / len(v_ge15)) - (sum(v_lt15) / len(v_lt15)) if v_ge15 and v_lt15 else 0.0
    pool_ho = v_ge15 + v_lt15
    ge_ho = 0
    for _ in range(5000):
        random.shuffle(pool_ho)
        d = sum(pool_ho[:len(v_ge15)]) / len(v_ge15) - sum(pool_ho[len(v_ge15):]) / len(v_lt15)
        if d >= obs_ho_diff:
            ge_ho += 1

    # =========================================================================
    # 4. STATUS OF f75v AND f76r: SAME REGIME AS f49v/f66r OR THIRD CONFIGURATION?
    # =========================================================================
    def full_regime_profile(fol):
        hdr = headers.get(fol, {})
        lines = folios[fol]
        p_lines = [x for x in lines if x["lt"].startswith("P")]
        p_toks = [t for x in p_lines for t in x["tokens"]]
        l0_12 = get_l0_12(fol)
        other_l = Counter(x["lt"] for x in lines if x["lt"].startswith("L") and x["lt"] != "L0")
        gallows_in_l0 = sum(1 for t in l0_12 if t in ("k", "t", "p", "f"))
        core_dors_in_l0 = sum(1 for t in l0_12 if t in ("d", "o", "r", "s"))
        return {
            "folio": fol,
            "Q": hdr.get("Q"), "H": hdr.get("H"), "I": hdr.get("I"), "X": hdr.get("X", ""),
            "rare_signs_n": rare_signs.get(fol, 0),
            "n_prose_lines": len(p_lines),
            "mean_wpl": round(len(p_toks) / len(p_lines), 2) if p_lines else 0.0,
            "pred_ord": round(m3d_by_fol[fol]["pred_ord_score"], 4) if fol in m3d_by_fol else None,
            "n_L0_single": len(l0_12),
            "pct_1char_L0": pct_1char_of_12(fol, True),
            "pct_core_dors_in_L0": round(100 * core_dors_in_l0 / len(l0_12), 1) if l0_12 else 0.0,
            "pct_gallows_ktpf_in_L0": round(100 * gallows_in_l0 / len(l0_12), 1) if l0_12 else 0.0,
            "other_L_loci": dict(other_l),
            "L0_glyphs": dict(Counter(l0_12)),
        }

    profiles_4 = {f: full_regime_profile(f) for f in ["f49v", "f66r", "f76r", "f75v"]}

    out = {
        "check1_length_and_global_freq_controls": {
            "downsampled_N9_500draws": {
                "n_diag_ge9": len(diag_ge9),
                "within_ext_prose_mean_cos": round(sum(within_ext_ds) / len(within_ext_ds), 4),
                "within_diag_mean_cos": round(sum(within_diag_ds) / len(within_diag_ds), 4),
                "between_groups_mean_cos": round(sum(between_ds) / len(between_ds), 4),
            },
            "idf_weighted_all27": {
                "within_ext_prose_idf_cos": round(sum(w_ext_idf) / len(w_ext_idf), 4),
                "within_diag_idf_cos": round(sum(w_diag_idf) / len(w_diag_idf), 4),
                "between_groups_idf_cos": round(sum(btw_idf) / len(btw_idf), 4),
            },
        },
        "check2_matched_by_hand_section_size": matched_2,
        "check3_held_out_1char_vs_2char": {
            "held_out_prose_ge15": group_1char_stats(held_out_prose_ge15),
            "held_out_prose_lt15": group_1char_stats(held_out_prose_lt15),
            "obs_diff_folio_mean_pct_1char": round(obs_ho_diff, 1),
            "p_perm_one_sided_ge": round(ge_ho / 5000, 4),
        },
        "check4_f75v_f76r_regime_comparison": profiles_4,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== CHECK 1: LENGTH (N=9) & IDF CONTROLS ===")
    print("Downsampled N=9:", out["check1_length_and_global_freq_controls"]["downsampled_N9_500draws"])
    print("IDF-weighted:", out["check1_length_and_global_freq_controls"]["idf_weighted_all27"])

    print("\n=== CHECK 2: MATCHED BY HAND, SECTION, SIZE ===")
    print(matched_2)

    print("\n=== CHECK 3: HELD-OUT 1-CHAR VS 2-CHAR ===")
    print(f"Held-out prose>=15 (n={len(held_out_prose_ge15)}): folio_mean={out['check3_held_out_1char_vs_2char']['held_out_prose_ge15']['folio_mean_pct_1char']}% (pooled={out['check3_held_out_1char_vs_2char']['held_out_prose_ge15']['pooled_pct_1char']}%)")
    print(f"Held-out prose<15  (n={len(held_out_prose_lt15)}): folio_mean={out['check3_held_out_1char_vs_2char']['held_out_prose_lt15']['folio_mean_pct_1char']}% (pooled={out['check3_held_out_1char_vs_2char']['held_out_prose_lt15']['pooled_pct_1char']}%)")
    print(f"Diff = {out['check3_held_out_1char_vs_2char']['obs_diff_folio_mean_pct_1char']} pp | p_perm = {out['check3_held_out_1char_vs_2char']['p_perm_one_sided_ge']}")

    print("\n=== CHECK 4: f49v, f66r, f76r, f75v REGIMES ===")
    for fol, p in profiles_4.items():
        print(f"  {fol}: Q={p['Q']} H={p['H']} I={p['I']} X={p['X']} rare={p['rare_signs_n']} prose={p['n_prose_lines']} wpl={p['mean_wpl']} pred={p['pred_ord']} L0={p['n_L0_single']} 1ch={p['pct_1char_L0']}% dors={p['pct_core_dors_in_L0']}% ktpf={p['pct_gallows_ktpf_in_L0']}% other_L={p['other_L_loci']}")


if __name__ == "__main__":
    main()
