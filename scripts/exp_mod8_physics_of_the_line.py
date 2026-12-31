import gzip
import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
COMP_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3f1_data/mod3f1_components.jsonl.gz"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod8_physics_of_the_line.json"


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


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
                is_p_start = "<%>" in text
                is_p_end = "<$>" in text
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                folios[fol].append({
                    "line": lnum,
                    "lt": lt,
                    "is_para_start": is_p_start,
                    "is_para_end": is_p_end,
                    "tokens": toks,
                })
    return headers, folios


def panel_matched_gap(lines_by_folio):
    """
    Compute Round 7 style panel-matched weighted difference (in percentage points):
    For each folio with >=1 continuing line and >=1 para-end line, compute
    (rate_cont - rate_end) weighted by harmonic weight (n_c * n_e) / (n_c + n_e).
    """
    num = 0.0
    den = 0.0
    n_c_tot = n_e_tot = c_hit_tot = e_hit_tot = 0
    pos_folios = 0
    comp_folios = 0
    for fol, items in lines_by_folio.items():
        c = [x for x in items if not x["is_end"]]
        e = [x for x in items if x["is_end"]]
        if not c or not e:
            continue
        comp_folios += 1
        rc = sum(x["is_mg"] for x in c) / len(c)
        re_ = sum(x["is_mg"] for x in e) / len(e)
        w = (len(c) * len(e)) / (len(c) + len(e))
        num += w * (rc - re_)
        den += w
        if rc > re_:
            pos_folios += 1
        n_c_tot += len(c)
        n_e_tot += len(e)
        c_hit_tot += sum(x["is_mg"] for x in c)
        e_hit_tot += sum(x["is_mg"] for x in e)
    gap = round(100.0 * num / den, 2) if den > 0 else None
    return {
        "n_folios": comp_folios,
        "pos_folios": pos_folios,
        "n_cont": n_c_tot,
        "n_end": n_e_tot,
        "raw_cont_pct": round(100.0 * c_hit_tot / n_c_tot, 2) if n_c_tot else None,
        "raw_end_pct": round(100.0 * e_hit_tot / n_e_tot, 2) if n_e_tot else None,
        "matched_gap_pp": gap,
    }


def run_synthetic_gate(voynich_geom):
    """
    Phase 1: Synthetic calibration gate BEFORE scoring the Voynich.
    Tests 400 simulated manuscripts (100 each of S0, S1, S2, S3) using the exact
    folio/hand/line-count geometry of the Voynich, plus synthetic visual line-end widths.
    Scenarios:
      S0: No adaptation (p_mg = 0.12 everywhere; visual end delta = 0.0)
      S1: Uniform global line-space adaptation (+15 pp cont vs end in all hands & functions; visual end delta = -0.8 px)
      S2: Hand-dependent adaptation (H1: +2 pp, H2: +16 pp, H3: +26 pp, others: +5 pp; same across functions)
      S3: Function-dependent adaptation (Prose cont: +18 pp over para-end, Labels: +1 pp vs Prose para-end, uniform across hands)
    """
    rng = random.Random(2026)
    scenarios = ["S0_none", "S1_global_space", "S2_hand_dependent", "S3_function_dependent"]
    conf_matrix = {s: Counter() for s in scenarios}
    diag_stats = {s: defaultdict(list) for s in scenarios}

    for sc in scenarios:
        for _ in range(100):
            by_fol_all = defaultdict(list)
            by_hand_fol = defaultdict(lambda: defaultdict(list))
            label_hits = 0
            label_n = 0
            para_end_hits = 0
            para_end_n = 0
            vis_deltas = []

            for fol, g in voynich_geom.items():
                h = g["H"]
                n_c = g["n_cont"]
                n_e = g["n_end"]
                n_l = g["n_labels"]

                if sc == "S0_none":
                    p_c, p_e, p_l = 0.12, 0.12, 0.12
                    v_shift = 0.0
                elif sc == "S1_global_space":
                    p_c, p_e, p_l = 0.25, 0.10, 0.25  # space/line-type only, labels behave like non-para-end
                    v_shift = -0.8
                elif sc == "S2_hand_dependent":
                    hand_gaps = {"1": 0.02, "2": 0.16, "3": 0.26, "4": 0.04, "5": 0.08}
                    gap = hand_gaps.get(h, 0.05)
                    p_e = 0.10
                    p_c = p_e + gap
                    p_l = p_e + gap
                    v_shift = -0.1 if h == "1" else -0.9
                else:  # S3_function_dependent
                    p_c, p_e, p_l = 0.26, 0.08, 0.09  # strong gap in prose, absent in labels; uniform across hands
                    v_shift = -0.8

                for _ in range(n_c):
                    hit = 1 if rng.random() < p_c else 0
                    rec = {"is_end": False, "is_mg": hit}
                    by_fol_all[fol].append(rec)
                    by_hand_fol[h][fol].append(rec)
                for _ in range(n_e):
                    hit = 1 if rng.random() < p_e else 0
                    rec = {"is_end": True, "is_mg": hit}
                    by_fol_all[fol].append(rec)
                    by_hand_fol[h][fol].append(rec)
                    para_end_hits += hit
                    para_end_n += 1
                for _ in range(n_l):
                    hit = 1 if rng.random() < p_l else 0
                    label_hits += hit
                    label_n += 1

                # Visual line-end shift per folio (noise sd=1.5 px across 15 lines -> folio sd ~0.39)
                if n_c >= 5:
                    vis_deltas.append(v_shift + rng.gauss(0, 0.4))

            g_all = panel_matched_gap(by_fol_all)["matched_gap_pp"] or 0.0
            g_h1 = panel_matched_gap(by_hand_fol["1"])["matched_gap_pp"] or 0.0
            g_h2 = panel_matched_gap(by_hand_fol["2"])["matched_gap_pp"] or 0.0
            g_h3 = panel_matched_gap(by_hand_fol["3"])["matched_gap_pp"] or 0.0
            hand_range = max(g_h1, g_h2, g_h3) - min(g_h1, g_h2, g_h3)
            label_minus_end = 100.0 * (label_hits / label_n - para_end_hits / para_end_n) if label_n and para_end_n else 0.0
            mean_vis = sum(vis_deltas) / len(vis_deltas) if vis_deltas else 0.0

            diag_stats[sc]["g_all"].append(g_all)
            diag_stats[sc]["hand_range"].append(hand_range)
            diag_stats[sc]["label_minus_end"].append(label_minus_end)
            diag_stats[sc]["mean_vis"].append(mean_vis)

            # Fixed pre-registered decision tree (no fitting on Voynich):
            if g_all < 5.0:
                pred = "S0_none"
            elif hand_range >= 12.0:
                pred = "S2_hand_dependent"
            elif label_minus_end < 7.0:
                pred = "S3_function_dependent"
            else:
                pred = "S1_global_space"
            conf_matrix[sc][pred] += 1

    per_sc_acc = {sc: conf_matrix[sc][sc] / 100.0 for sc in scenarios}
    gate_passed = all(acc >= 0.90 for acc in per_sc_acc.values())
    summary = {
        "gate_passed": gate_passed,
        "min_required_accuracy": 0.90,
        "per_scenario_accuracy": per_sc_acc,
        "confusion_matrix": {sc: dict(c) for sc, c in conf_matrix.items()},
        "diagnostic_means": {
            sc: {k: round(sum(v) / len(v), 2) for k, v in d.items()}
            for sc, d in diag_stats.items()
        },
    }
    return summary


def main():
    random.seed(42)
    headers, folios = parse_zl(ZL_PATH)

    # Extract prose lines (continuing vs paragraph-end) and non-prose loci
    # Note: In ZL3b, <$> marks paragraph end; also if next prose line has <%> or is last prose line of folio
    prose_by_fol = defaultdict(list)
    voynich_geom = {}
    func_records = []  # (fol, Q, H, I, L, func_class, last_char, is_mg)

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec, lang = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", ""), hdr.get("L", "")
        p_lines = [x for x in lines if x["lt"].startswith("P") and x["tokens"]]
        l_lines = [x for x in lines if x["lt"].startswith("L") and x["tokens"]]
        c_lines = [x for x in lines if x["lt"].startswith("C") and x["tokens"]]
        r_lines = [x for x in lines if x["lt"].startswith("R") and x["tokens"]]

        n_c = n_e = 0
        for i, pl in enumerate(p_lines):
            # Paragraph end if explicit <$> OR next prose line starts new paragraph OR last prose line on folio
            is_end = pl["is_para_end"] or (i == len(p_lines) - 1) or p_lines[i + 1]["is_para_start"]
            last_tok = pl["tokens"][-1]
            last_ch = last_tok[-1]
            is_mg = 1 if last_ch in ("m", "g") else 0
            rec = {
                "folio": fol, "Q": q, "H": h, "I": sec, "L": lang,
                "is_end": is_end, "is_para_start": pl["is_para_start"],
                "last_ch": last_ch, "is_mg": is_mg, "n_toks": len(pl["tokens"]),
            }
            prose_by_fol[fol].append(rec)
            func_records.append((fol, q, h, sec, lang, "P_end" if is_end else "P_cont", last_ch, is_mg))
            if is_end:
                n_e += 1
            else:
                n_c += 1

        for ll in l_lines:
            last_ch = ll["tokens"][-1][-1]
            func_records.append((fol, q, h, sec, lang, "L_label", last_ch, 1 if last_ch in ("m", "g") else 0))
        for cl in c_lines:
            last_ch = cl["tokens"][-1][-1]
            func_records.append((fol, q, h, sec, lang, "C_ring", last_ch, 1 if last_ch in ("m", "g") else 0))
        for rl in r_lines:
            last_ch = rl["tokens"][-1][-1]
            func_records.append((fol, q, h, sec, lang, "R_radial", last_ch, 1 if last_ch in ("m", "g") else 0))

        voynich_geom[fol] = {"Q": q, "H": h, "I": sec, "L": lang, "n_cont": n_c, "n_end": n_e, "n_labels": len(l_lines)}

    # =========================================================================
    # PHASE 1: SYNTHETIC CALIBRATION GATE
    # =========================================================================
    gate = run_synthetic_gate(voynich_geom)
    print("=== PHASE 1: SYNTHETIC CALIBRATION GATE (400 BOOKS) ===")
    print("Gate passed:", gate["gate_passed"], "| Per-scenario acc:", gate["per_scenario_accuracy"])
    print("Diagnostic means:", gate["diagnostic_means"])
    if not gate["gate_passed"]:
        print("STOP RULE TRIGGERED: Synthetic gate failed! Aborting Voynich scoring.")
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump({"phase1_synthetic_gate": gate, "stopped": True}, f, indent=2)
        return

    # =========================================================================
    # PHASE 2, Q1: GENERALIZATION (CURRIER B, CURRIER A, HANDS, QUIRES, SECTIONS)
    # =========================================================================
    currier_b_fols = {f: items for f, items in prose_by_fol.items() if headers.get(f, {}).get("L") == "B"}
    currier_a_fols = {f: items for f, items in prose_by_fol.items() if headers.get(f, {}).get("L") == "A"}

    q1_global = {
        "All_prose": panel_matched_gap(prose_by_fol),
        "Currier_B": panel_matched_gap(currier_b_fols),
        "Currier_A": panel_matched_gap(currier_a_fols),
    }

    # By Hand, Leave-One-Hand-Out, Leave-One-Quire-Out, Leave-One-Section-Out
    by_hand = {}
    loho = {}
    for h in ("1", "2", "3", "4", "5"):
        sub = {f: items for f, items in prose_by_fol.items() if headers.get(f, {}).get("H") == h}
        excl = {f: items for f, items in prose_by_fol.items() if headers.get(f, {}).get("H") != h}
        by_hand[f"H{h}"] = panel_matched_gap(sub)
        loho[f"drop_H{h}"] = panel_matched_gap(excl)

    by_sec = {}
    loso = {}
    for sec in ("H", "B", "P", "S", "T", "C", "A"):
        sub = {f: items for f, items in prose_by_fol.items() if headers.get(f, {}).get("I") == sec}
        excl = {f: items for f, items in prose_by_fol.items() if headers.get(f, {}).get("I") != sec}
        by_sec[f"I_{sec}"] = panel_matched_gap(sub)
        loso[f"drop_I_{sec}"] = panel_matched_gap(excl)

    loqo = {}
    all_qs = sorted({headers.get(f, {}).get("Q", "") for f in prose_by_fol if headers.get(f, {}).get("Q", "")})
    for q in all_qs:
        excl = {f: items for f, items in prose_by_fol.items() if headers.get(f, {}).get("Q") != q}
        loqo[f"drop_Q_{q}"] = panel_matched_gap(excl)["matched_gap_pp"]

    # Quire-cluster bootstrap (1,000 resamples) for Hand differences (H3-H1, H2-H1, H3-H2)
    folios_by_q = defaultdict(list)
    for f in prose_by_fol:
        q = headers.get(f, {}).get("Q", "")
        if q:
            folios_by_q[q].append(f)
    q_list = sorted(folios_by_q.keys())

    boot_diffs = defaultdict(list)
    for _ in range(1000):
        samp_qs = [random.choice(q_list) for _ in range(len(q_list))]
        # Build resampled hand dicts with unique folio keys per draw
        h_maps = defaultdict(dict)
        for idx, q in enumerate(samp_qs):
            for f in folios_by_q[q]:
                h = headers.get(f, {}).get("H", "")
                h_maps[h][f"{idx}_{f}"] = prose_by_fol[f]
        g1 = panel_matched_gap(h_maps["1"])["matched_gap_pp"]
        g2 = panel_matched_gap(h_maps["2"])["matched_gap_pp"]
        g3 = panel_matched_gap(h_maps["3"])["matched_gap_pp"]
        if g1 is not None and g2 is not None:
            boot_diffs["H2_minus_H1"].append(g2 - g1)
        if g1 is not None and g3 is not None:
            boot_diffs["H3_minus_H1"].append(g3 - g1)
        if g2 is not None and g3 is not None:
            boot_diffs["H3_minus_H2"].append(g3 - g2)

    hand_boot_ci = {}
    for k, vals in boot_diffs.items():
        vals.sort()
        lo = vals[int(0.025 * len(vals))]
        hi = vals[int(0.975 * len(vals))]
        p_le0 = sum(1 for v in vals if v <= 0) / len(vals)
        hand_boot_ci[k] = {
            "mean_diff_pp": round(sum(vals) / len(vals), 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "p_le_0": round(p_le0, 4),
        }

    # =========================================================================
    # PHASE 2, Q2: FUNCTIONAL INTERACTION (P_cont, P_end, C_ring, R_radial, L_label)
    # =========================================================================
    q2_global = {}
    q2_by_hand = {}
    for fc in ("P_cont", "P_end", "C_ring", "R_radial", "L_label"):
        sub = [x for x in func_records if x[5] == fc]
        q2_global[fc] = {
            "n_lines": len(sub),
            "mg_pct": round(100.0 * sum(x[7] for x in sub) / len(sub), 2) if sub else None,
            "top5_final_chars": Counter(x[6] for x in sub).most_common(5),
        }
    for h in ("1", "2", "3", "4", "5"):
        q2_by_hand[f"H{h}"] = {}
        for fc in ("P_cont", "P_end", "C_ring", "R_radial", "L_label"):
            sub = [x for x in func_records if x[2] == h and x[5] == fc]
            if sub:
                q2_by_hand[f"H{h}"][fc] = {
                    "n": len(sub),
                    "mg_pct": round(100.0 * sum(x[7] for x in sub) / len(sub), 2),
                }

    # =========================================================================
    # PHASE 2, Q3: PHYSICAL REALIZATION ON 0% EVA VISUAL COMPONENTS (mod3f1)
    # Step 3A: Validate component-to-EVA-char ratio per folio (segmentation audit)
    # Step 3B: Paired within-line comparison (line-end rightmost 2 comps vs interior)
    # Step 3C: Physical full-width lines (x_max >= 0.85 * x95) vs short lines (x_max < 0.70 * x95)
    # =========================================================================
    comps_by_fol_line = defaultdict(lambda: defaultdict(list))
    fol_x_right = defaultdict(list)
    fol_meta = {}
    with gzip.open(COMP_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["true_class"] != 0:  # pure prose folios only for clean line physics
                continue
            if c["seg_conf"] < 0.75:
                continue
            fol = c["folio"]
            fol_meta[fol] = {"Q": c["Q"], "H": c["H"], "I": c["I"]}
            comps_by_fol_line[fol][c["line_id"]].append(c)
            fol_x_right[fol].append(c["bbox"][3])

    # Validation: compare visual component count per folio to ZL3b EVA char count in prose
    ratio_list = []
    aligned_folios = set()
    for fol, line_map in comps_by_fol_line.items():
        n_vis_comp = sum(len(v) for v in line_map.values())
        eva_chars = sum(len(t) for x in folios.get(fol, []) if x["lt"].startswith("P") for t in x["tokens"])
        if eva_chars >= 100:
            ratio = n_vis_comp / eva_chars
            ratio_list.append(ratio)
            if 0.55 <= ratio <= 1.45:
                aligned_folios.add(fol)

    ratio_list.sort()
    seg_validation = {
        "n_pure_prose_folios_in_mod3f1": len(comps_by_fol_line),
        "n_well_aligned_folios_0.55_to_1.45": len(aligned_folios),
        "comp_to_eva_char_ratio_median": round(ratio_list[len(ratio_list) // 2], 3) if ratio_list else None,
        "comp_to_eva_char_ratio_iqr": [
            round(ratio_list[int(0.25 * len(ratio_list))], 3),
            round(ratio_list[int(0.75 * len(ratio_list))], 3),
        ] if ratio_list else None,
    }

    # Within-line paired deltas (end rightmost 2 comps vs interior [2:-2]) for lines with >= 12 comps
    # Stratified by Full-width line (x_max >= 0.85 * x95) vs Short line (x_max < 0.70 * x95)
    folio_vis_full = defaultdict(lambda: defaultdict(list))
    folio_vis_short = defaultdict(lambda: defaultdict(list))
    n_full_lines = n_short_lines = 0

    for fol in sorted(aligned_folios):
        xs = sorted(fol_x_right[fol])
        x95 = xs[int(0.95 * len(xs))]
        x05 = xs[int(0.05 * len(xs))]
        span = max(1, x95 - x05)

        for lid, comps in comps_by_fol_line[fol].items():
            if len(comps) < 12:
                continue
            comps.sort(key=lambda c: c["bbox"][2])  # sort left-to-right by x0
            xmax = comps[-1]["bbox"][3]
            rel_reach = (xmax - x05) / span

            interior = comps[2:-2]
            end_2 = comps[-2:]
            # Gaps
            int_gaps = [max(0, comps[i + 1]["bbox"][2] - comps[i]["bbox"][3]) for i in range(2, len(comps) - 3)]
            end_gaps = [max(0, comps[i + 1]["bbox"][2] - comps[i]["bbox"][3]) for i in range(len(comps) - 3, len(comps) - 1)]

            d_bw = (sum(c["bw"] for c in end_2) / 2.0) - (sum(c["bw"] for c in interior) / len(interior))
            d_bh = (sum(c["bh"] for c in end_2) / 2.0) - (sum(c["bh"] for c in interior) / len(interior))
            d_asp = (sum(c["aspect"] for c in end_2) / 2.0) - (sum(c["aspect"] for c in interior) / len(interior))
            d_sol = (sum(c["solidity"] for c in end_2) / 2.0) - (sum(c["solidity"] for c in interior) / len(interior))
            d_gap = (sum(end_gaps) / len(end_gaps)) - (sum(int_gaps) / len(int_gaps)) if int_gaps and end_gaps else 0.0

            target = None
            if rel_reach >= 0.85:
                target = folio_vis_full[fol]
                n_full_lines += 1
            elif rel_reach < 0.70:
                target = folio_vis_short[fol]
                n_short_lines += 1
            if target is not None:
                target["d_bw"].append(d_bw)
                target["d_bh"].append(d_bh)
                target["d_aspect"].append(d_asp)
                target["d_solidity"].append(d_sol)
                target["d_gap"].append(d_gap)

    def agg_folio_means(fdict, hand_filter=None):
        fols = [f for f in fdict if (hand_filter is None or fol_meta[f]["H"] == hand_filter)]
        if not fols:
            return {"n_folios": 0}
        res = {"n_folios": len(fols)}
        for m in ("d_bw", "d_bh", "d_aspect", "d_solidity", "d_gap"):
            fmeans = [sum(fdict[f][m]) / len(fdict[f][m]) for f in fols]
            mean_v = sum(fmeans) / len(fmeans)
            # Folio-level bootstrap CI (1,000 draws)
            bs = sorted(sum(random.choice(fmeans) for _ in range(len(fmeans))) / len(fmeans) for _ in range(1000))
            res[m] = {
                "mean": round(mean_v, 3),
                "ci95": [round(bs[25], 3), round(bs[975], 3)],
            }
        return res

    # Paired folio-level difference: Full-width line-end shift MINUS Short-line end shift
    paired_fols = sorted(set(folio_vis_full) & set(folio_vis_short))
    full_minus_short = {"n_paired_folios": len(paired_fols)}
    for m in ("d_bw", "d_bh", "d_aspect", "d_solidity", "d_gap"):
        diffs = [
            (sum(folio_vis_full[f][m]) / len(folio_vis_full[f][m])) - (sum(folio_vis_short[f][m]) / len(folio_vis_short[f][m]))
            for f in paired_fols
        ]
        mean_d = sum(diffs) / len(diffs)
        bs = sorted(sum(random.choice(diffs) for _ in range(len(diffs))) / len(diffs) for _ in range(1000))
        p_two = 2 * min(sum(1 for x in bs if x <= 0) / 1000.0, sum(1 for x in bs if x >= 0) / 1000.0)
        full_minus_short[m] = {
            "mean_diff": round(mean_d, 3),
            "ci95": [round(bs[25], 3), round(bs[975], 3)],
            "p_boot_two_sided": round(min(1.0, p_two), 4),
        }

    q3_visual = {
        "segmentation_validation": seg_validation,
        "n_full_width_lines_ge85pct": n_full_lines,
        "n_short_lines_lt70pct": n_short_lines,
        "full_width_end_minus_interior": agg_folio_means(folio_vis_full),
        "short_line_end_minus_interior": agg_folio_means(folio_vis_short),
        "paired_full_minus_short_contrast": full_minus_short,
        "full_width_by_hand": {
            f"H{h}": agg_folio_means(folio_vis_full, hand_filter=h)
            for h in ("1", "2", "3")
        },
    }

    out = {
        "phase1_synthetic_gate": gate,
        "phase2_q1_generalization": {
            "global_and_currier": q1_global,
            "by_hand": by_hand,
            "leave_one_hand_out": loho,
            "by_section": by_sec,
            "leave_one_section_out": loso,
            "leave_one_quire_out_gaps": loqo,
            "quire_bootstrap_hand_differences": hand_boot_ci,
        },
        "phase2_q2_functional_interaction": {
            "global_by_function": q2_global,
            "within_hand_by_function": q2_by_hand,
        },
        "phase2_q3_physical_visual_realization": q3_visual,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("\n=== Q1: GENERALIZATION (m/g FINAL SIGN GAP, PP) ===")
    print("Global / Currier:", q1_global)
    print("By Hand:", {k: (v["n_folios"], v["matched_gap_pp"], v["raw_cont_pct"], v["raw_end_pct"]) for k, v in by_hand.items()})
    print("Leave-One-Hand-Out:", {k: v["matched_gap_pp"] for k, v in loho.items()})
    print("By Section:", {k: (v["n_folios"], v["matched_gap_pp"]) for k, v in by_sec.items()})
    print("LOQO range:", min(loqo.values()), "to", max(loqo.values()), "| drop_Q_T:", loqo.get("drop_Q_T"))
    print("Quire-boot Hand diffs:", hand_boot_ci)

    print("\n=== Q2: FUNCTIONAL INTERACTION (m/g %) ===")
    print("Global:", {k: (v["n_lines"], v["mg_pct"]) for k, v in q2_global.items()})
    print("Within Hand:", q2_by_hand)

    print("\n=== Q3: PHYSICAL REALIZATION (0% EVA VISUAL COMPONENTS) ===")
    print("Seg validation:", seg_validation)
    print(f"Lines: full_width={n_full_lines}, short={n_short_lines}")
    print("Full-width (end - interior):", q3_visual["full_width_end_minus_interior"])
    print("Short-line (end - interior):", q3_visual["short_line_end_minus_interior"])
    print("Paired (Full - Short):", full_minus_short)


if __name__ == "__main__":
    main()
