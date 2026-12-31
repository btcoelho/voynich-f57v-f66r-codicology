import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
CAT_PATH = "/home/antigravity/btcoelho/voynich-f57v-f66r-codicology/results/codex_structural_catalog.json"
DIAG_PATH = "/home/antigravity/btcoelho/voynich-f57v-f66r-codicology/results/diagram_catalog.json"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod6c_repertoire_and_context.json"


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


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
                folio_order.append(fol)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                is_p_start = "<%>" in text
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                folios[fol].append({
                    "line": lnum,
                    "lt": lt,
                    "is_para_start": is_p_start,
                    "tokens": toks,
                })
    return folio_order, headers, folios


def cosine(c1, c2):
    keys = set(c1) | set(c2)
    num = sum(c1[k] * c2[k] for k in keys)
    d1 = math.sqrt(sum(v * v for v in c1.values()))
    d2 = math.sqrt(sum(v * v for v in c2.values()))
    return round(num / (d1 * d2), 4) if d1 and d2 else 0.0


def main():
    random.seed(42)
    folio_order, headers, folios = parse_zl(ZL_PATH)
    cat = json.load(open(CAT_PATH))
    diag = json.load(open(DIAG_PATH))
    diag_fols = sorted({x["folio"] for x in diag["diagram_folios"]})

    # Helper to get non-prose 1-2 char isolated signs and L0_single signs
    def get_nonp_single(fol):
        c = Counter()
        for x in folios[fol]:
            if not x["lt"].startswith("P"):
                for t in x["tokens"]:
                    if len(t) <= 2:
                        c[t] += 1
        return c

    def get_l0_single(fol):
        c = Counter()
        for x in folios[fol]:
            if x["lt"] == "L0" and len(x["tokens"]) == 1 and len(x["tokens"][0]) <= 2:
                c[x["tokens"][0]] += 1
        return c

    # =========================================================================
    # Q1: f75v-f76r — Do L0 signs have lexical/structural association with prose?
    # =========================================================================
    q1_line_tests = {}
    for fol in ["f75v", "f76r"]:
        lines = folios[fol]
        l0_by_line = {
            x["line"]: x["tokens"][0]
            for x in lines
            if x["lt"] == "L0" and len(x["tokens"]) == 1 and len(x["tokens"][0]) <= 2
        }
        p_lines = [x for x in lines if x["lt"].startswith("P") and x["tokens"]]
        p_by_line = {x["line"]: x for x in p_lines}

        # Match each L0 line to nearest prose line (within +-1 line)
        matched_pairs = []
        for lnum, glyph in sorted(l0_by_line.items()):
            cand = None
            for d in (0, 1, -1, 2, -2):
                if (lnum + d) in p_by_line:
                    cand = p_by_line[lnum + d]
                    break
            if cand:
                matched_pairs.append((lnum, glyph, cand))

        # Test A: Does L0 glyph match the initial char of the nearest prose line, or appear in it?
        init_hits = sum(1 for _, g, p in matched_pairs if p["tokens"][0].startswith(g))
        para_hits = sum(1 for _, g, p in matched_pairs if p["is_para_start"])
        contains_hits = sum(1 for _, g, p in matched_pairs if any(g in t for t in p["tokens"]))

        # Permutation baseline: shuffle L0 glyphs across all prose lines on the same folio
        l0_glyphs = [g for _, g, _ in matched_pairs]
        n_perm = 5000
        ge_init = ge_para = ge_cont = 0
        for _ in range(n_perm):
            samp_p = random.sample(p_lines, len(matched_pairs))
            if sum(1 for g, p in zip(l0_glyphs, samp_p) if p["tokens"][0].startswith(g)) >= init_hits:
                ge_init += 1
            if sum(1 for p in samp_p if p["is_para_start"]) >= para_hits:
                ge_para += 1
            if sum(1 for g, p in zip(l0_glyphs, samp_p) if any(g in t for t in p["tokens"])) >= contains_hits:
                ge_cont += 1

        q1_line_tests[fol] = {
            "n_L0_single": len(l0_by_line),
            "n_matched_prose_lines": len(matched_pairs),
            "line_initial_match": f"{init_hits}/{len(matched_pairs)}",
            "p_line_initial_ge": round(ge_init / n_perm, 4),
            "para_start_coincidence": f"{para_hits}/{len(matched_pairs)}",
            "p_para_start_ge": round(ge_para / n_perm, 4),
            "glyph_contained_in_line": f"{contains_hits}/{len(matched_pairs)}",
            "p_contained_ge": round(ge_cont / n_perm, 4),
        }

    # Test B: Shared L0 glyphs {'o', 'r', 's'} vs prose character/initial rates in f75v-f76r vs Q=M H=2 controls
    shared_75_76 = sorted(set(get_l0_single("f75v")) & set(get_l0_single("f76r")))
    def prose_glyph_rates(fol, glyphs):
        toks = [t for x in folios[fol] if x["lt"].startswith("P") for t in x["tokens"]]
        n = len(toks)
        all_chars = "".join(toks)
        nc = len(all_chars)
        return {
            "n_tokens": n,
            "init_rate_shared": round(100 * sum(1 for t in toks if any(t.startswith(g) for g in glyphs)) / n, 2) if n else 0.0,
            "char_rate_shared": round(100 * sum(all_chars.count(g) for g in glyphs) / nc, 2) if nc else 0.0,
        }

    qm_h2_ctrl_fols = [
        f for f in folio_order
        if headers.get(f, {}).get("Q") == "M" and headers.get(f, {}).get("H") == "2" and f not in ("f75v", "f76r")
    ]
    ctrl_rates = [prose_glyph_rates(f, shared_75_76) for f in qm_h2_ctrl_fols]
    q1_prose_rates = {
        "shared_L0_glyphs_f75v_f76r": shared_75_76,
        "f75v": prose_glyph_rates("f75v", shared_75_76),
        "f76r": prose_glyph_rates("f76r", shared_75_76),
        "Q_M_H2_controls_n": len(ctrl_rates),
        "Q_M_H2_controls_mean_init_rate": round(sum(r["init_rate_shared"] for r in ctrl_rates) / len(ctrl_rates), 2),
        "Q_M_H2_controls_mean_char_rate": round(sum(r["char_rate_shared"] for r in ctrl_rates) / len(ctrl_rates), 2),
    }

    # =========================================================================
    # Q2: f57v-f66r — Is shared repertoire common in other diagrams of same family?
    # =========================================================================
    f66r_l0 = get_l0_single("f66r")
    f49v_l0 = get_l0_single("f49v")
    f76r_l0 = get_l0_single("f76r")

    diag_vs_marginal = []
    for df in diag_fols:
        c = get_nonp_single(df)
        if sum(c.values()) == 0:
            continue
        hdr = headers.get(df, {})
        diag_vs_marginal.append({
            "folio": df,
            "Q": hdr.get("Q", ""),
            "H": hdr.get("H", ""),
            "I": hdr.get("I", ""),
            "n_nonp_single": sum(c.values()),
            "cos_to_f66r": cosine(c, f66r_l0),
            "cos_to_f49v": cosine(c, f49v_l0),
            "cos_to_f76r": cosine(c, f76r_l0),
        })
    diag_vs_marginal.sort(key=lambda x: -x["cos_to_f66r"])

    # Also group by Section I (C, A, Z)
    by_sec = {}
    for sec in ("C", "A", "Z"):
        sub = [x for x in diag_vs_marginal if x["I"] == sec]
        if sub:
            by_sec[sec] = {
                "n_diagrams": len(sub),
                "mean_cos_to_f66r": round(sum(x["cos_to_f66r"] for x in sub) / len(sub), 4),
                "max_cos_to_f66r": max(x["cos_to_f66r"] for x in sub),
                "top_folio": max(sub, key=lambda x: x["cos_to_f66r"])["folio"],
            }

    # Rank of f57v among all diagram folios
    f57v_rank = next((i + 1 for i, x in enumerate(diag_vs_marginal) if x["folio"] == "f57v"), None)

    # =========================================================================
    # Q3: f49v, f76r, f66r — Core sign set next to extensive prose vs. diagram/low-prose
    # Unit: FOLIO (equal weight per folio via normalized proportions)
    # =========================================================================
    ext_prose_group = ["f49v", "f76r", "f66r"]
    # Diagram/low-prose group: folios with n_prose_lines < 15 and nonp_single >= 5
    diag_low_prose_group = [
        f for f in folio_order
        if f not in ext_prose_group
        and sum(1 for x in folios[f] if x["lt"].startswith("P")) < 15
        and sum(get_nonp_single(f).values()) >= 5
    ]

    def norm_props(c):
        tot = sum(c.values())
        return {k: v / tot for k, v in c.items()} if tot else {}

    ext_props = {f: norm_props(get_l0_single(f)) for f in ext_prose_group}
    diag_props = {f: norm_props(get_nonp_single(f)) for f in diag_low_prose_group}

    # Pairwise cosines within ext_prose_group vs within diag_low_prose_group and between groups
    ext_pairs = [
        cosine(get_l0_single(ext_prose_group[i]), get_l0_single(ext_prose_group[j]))
        for i in range(3) for j in range(i + 1, 3)
    ]
    diag_pairs = [
        cosine(get_nonp_single(diag_low_prose_group[i]), get_nonp_single(diag_low_prose_group[j]))
        for i in range(len(diag_low_prose_group)) for j in range(i + 1, len(diag_low_prose_group))
    ]
    between_pairs = [
        cosine(get_l0_single(f1), get_nonp_single(f2))
        for f1 in ext_prose_group for f2 in diag_low_prose_group
    ]

    # Per-glyph folio-mean comparison (for glyphs present in >=2 of {f49v, f76r, f66r} or >=10% in diag)
    all_glyphs = sorted({g for p in list(ext_props.values()) + list(diag_props.values()) for g in p})
    glyph_comparison = []
    for g in all_glyphs:
        ext_vals = [ext_props[f].get(g, 0.0) for f in ext_prose_group]
        diag_vals = [diag_props[f].get(g, 0.0) for f in diag_low_prose_group]
        ext_mean = sum(ext_vals) / len(ext_vals)
        diag_mean = sum(diag_vals) / len(diag_vals)
        if ext_mean >= 0.03 or diag_mean >= 0.03:
            # Folio-level permutation test on difference (ext_mean - diag_mean)
            obs_diff = ext_mean - diag_mean
            pool = ext_vals + diag_vals
            ge_abs = 0
            for _ in range(2000):
                random.shuffle(pool)
                d = sum(pool[:3]) / 3 - sum(pool[3:]) / len(diag_vals)
                if abs(d) >= abs(obs_diff):
                    ge_abs += 1
            glyph_comparison.append({
                "glyph": g,
                "n_ext_folios_present": sum(1 for v in ext_vals if v > 0),
                "ext_prose_mean_pct": round(100 * ext_mean, 2),
                "diag_low_prose_mean_pct": round(100 * diag_mean, 2),
                "diff_pct": round(100 * obs_diff, 2),
                "p_perm_two_sided": round(ge_abs / 2000, 4),
            })
    glyph_comparison.sort(key=lambda x: -x["diff_pct"])

    out = {
        "q1_f75v_f76r_L0_vs_prose": {
            "line_level_association": q1_line_tests,
            "prose_glyph_rates_vs_Q_M_H2_controls": q1_prose_rates,
        },
        "q2_f57v_f66r_vs_diagram_families": {
            "n_diagram_folios_with_nonp_single": len(diag_vs_marginal),
            "f57v_rank_by_cos_to_f66r": f57v_rank,
            "by_diagram_section": by_sec,
            "top10_diagrams_by_cos_to_f66r": diag_vs_marginal[:10],
        },
        "q3_core_signs_extensive_prose_vs_diagrams": {
            "ext_prose_folios": ext_prose_group,
            "diag_low_prose_n": len(diag_low_prose_group),
            "diag_low_prose_folios": diag_low_prose_group,
            "mean_cosine_within_ext_prose": round(sum(ext_pairs) / len(ext_pairs), 4),
            "mean_cosine_within_diag_low_prose": round(sum(diag_pairs) / len(diag_pairs), 4),
            "mean_cosine_between_groups": round(sum(between_pairs) / len(between_pairs), 4),
            "glyph_comparison_folio_level": glyph_comparison,
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== Q1: f75v-f76r L0 vs PROSE ===")
    print("Line tests:", q1_line_tests)
    print("Prose rates:", q1_prose_rates)

    print("\n=== Q2: f57v-f66r VS DIAGRAM FAMILIES ===")
    print("f57v rank among", len(diag_vs_marginal), "diagram folios:", f57v_rank)
    print("By section:", by_sec)
    for x in diag_vs_marginal[:8]:
        print(" ", x)

    print("\n=== Q3: CORE SIGNS IN EXTENSIVE PROSE (f49v, f76r, f66r) VS DIAGRAMS ===")
    print(f"Within ext_prose cos={out['q3_core_signs_extensive_prose_vs_diagrams']['mean_cosine_within_ext_prose']} | within diag={out['q3_core_signs_extensive_prose_vs_diagrams']['mean_cosine_within_diag_low_prose']} | between={out['q3_core_signs_extensive_prose_vs_diagrams']['mean_cosine_between_groups']}")
    for g in glyph_comparison:
        print(" ", g)


if __name__ == "__main__":
    main()
