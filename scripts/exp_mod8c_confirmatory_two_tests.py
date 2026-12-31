import gzip
import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
COMP_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3f1_data/mod3f1_components.jsonl.gz"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod8c_confirmatory_two_tests.json"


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


def median(xs):
    s = sorted(xs)
    n = len(s)
    if not n:
        return None
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def pearson(xs, ys):
    if len(xs) < 3:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return round(num / (dx * dy), 3) if dx and dy else 0.0


def panel_matched_gap(lines_by_folio):
    num = den = 0.0
    n_c = n_e = c_hit = e_hit = pos_f = comp_f = 0
    for fol, items in lines_by_folio.items():
        c = [x for x in items if not x["is_end"]]
        e = [x for x in items if x["is_end"]]
        if not c or not e:
            continue
        comp_f += 1
        rc = sum(x["is_mg"] for x in c) / len(c)
        re_ = sum(x["is_mg"] for x in e) / len(e)
        w = (len(c) * len(e)) / (len(c) + len(e))
        num += w * (rc - re_)
        den += w
        if rc > re_:
            pos_f += 1
        n_c += len(c)
        n_e += len(e)
        c_hit += sum(x["is_mg"] for x in c)
        e_hit += sum(x["is_mg"] for x in e)
    return {
        "n_folios": comp_f,
        "pos_folios": pos_f,
        "n_cont": n_c,
        "n_end": n_e,
        "raw_cont_pct": round(100 * c_hit / n_c, 2) if n_c else None,
        "raw_end_pct": round(100 * e_hit / n_e, 2) if n_e else None,
        "matched_gap_pp": round(100 * num / den, 2) if den > 0 else None,
    }


def main():
    random.seed(42)
    headers, folios = parse_zl(ZL_PATH)

    # =========================================================================
    # TEST 1: H2 VISUAL Full-Short HEIGHT JUMP WITH vs WITHOUT m/g
    # =========================================================================
    # Load all mod3f1 pure-prose components (seg_conf >= 0.75, matching M8/M8B)
    comps_by_fol_line = defaultdict(lambda: defaultdict(list))
    fol_x_right = defaultdict(list)
    fol_meta = {}
    with gzip.open(COMP_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["true_class"] == 0 and c["seg_conf"] >= 0.75:
                fol = c["folio"]
                fol_meta[fol] = {"Q": c["Q"], "H": c["H"], "I": c["I"]}
                comps_by_fol_line[fol][c["line_id"]].append(c)
                fol_x_right[fol].append(c["bbox"][3])

    # 1A: Median vs Mean d_bh on the 14 paired H2 folios (if driven by 16% m/g, median won't jump!)
    h2_full_lines = defaultdict(list)
    h2_short_lines = defaultdict(list)
    for fol, lmap in sorted(comps_by_fol_line.items()):
        if fol_meta[fol]["H"] != "2":
            continue
        xs = sorted(fol_x_right[fol])
        x05, x95 = xs[int(0.05 * len(xs))], xs[int(0.95 * len(xs))]
        span = max(1, x95 - x05)
        for lid, comps in lmap.items():
            if len(comps) < 12:
                continue
            comps.sort(key=lambda c: c["bbox"][2])
            rel = (comps[-1]["bbox"][3] - x05) / span
            intr, end2 = comps[2:-2], comps[-2:]
            dbh = sum(c["bh"] for c in end2) / 2.0 - sum(c["bh"] for c in intr) / len(intr)
            y_mid = sum(0.5 * (c["bbox"][0] + c["bbox"][1]) for c in comps) / len(comps)
            item = {"lid": lid, "y_mid": y_mid, "n_comps": len(comps), "dbh": dbh, "rel": rel}
            if rel >= 0.85:
                h2_full_lines[fol].append(item)
            elif rel < 0.70:
                h2_short_lines[fol].append(item)

    h2_paired = sorted(set(h2_full_lines) & set(h2_short_lines))
    mean_diffs = []
    med_diffs = []
    mg_rates = []
    for fol in h2_paired:
        f_vals = [x["dbh"] for x in h2_full_lines[fol]]
        s_vals = [x["dbh"] for x in h2_short_lines[fol]]
        mean_diffs.append(sum(f_vals) / len(f_vals) - sum(s_vals) / len(s_vals))
        med_diffs.append(median(f_vals) - median(s_vals))
        p_lines = [x for x in folios[fol] if x["lt"].startswith("P") and x["tokens"]]
        mg_rates.append(sum(1 for x in p_lines if x["tokens"][-1][-1] in ("m", "g")) / len(p_lines))

    def boot_ci(vals, n_boot=1000):
        obs = sum(vals) / len(vals)
        bs = sorted(sum(random.choice(vals) for _ in vals) / len(vals) for _ in range(n_boot))
        p_two = 2 * min(sum(1 for x in bs if x <= 0) / n_boot, sum(1 for x in bs if x >= 0) / n_boot)
        return {"mean": round(obs, 3), "ci95": [round(bs[25], 3), round(bs[975], 3)], "p_two": round(min(1.0, p_two), 4)}

    # 1B: Direct ZL-to-mod3f1 line matching on H2 Herbal folios where line counts are close (|n_m3 - n_ZL| <= 2)
    # Build all-seg_conf line_id list per H2 folio to get exact top-to-bottom y-order
    all_m3_lines = defaultdict(lambda: defaultdict(list))
    with gzip.open(COMP_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["true_class"] == 0 and c["H"] == "2":
                all_m3_lines[c["folio"]][c["line_id"]].append(c)

    matched_h2_fols = []
    non_mg_full_dbh = []
    mg_full_dbh = []
    non_mg_short_dbh = []
    mg_short_dbh = []
    folio_nonmg_fs_diffs = []

    for fol in sorted(all_m3_lines):
        zl_p = [x for x in folios[fol] if x["lt"].startswith("P") and x["tokens"]]
        m3_lids = sorted(
            all_m3_lines[fol].keys(),
            key=lambda lid: sum(0.5 * (c["bbox"][0] + c["bbox"][1]) for c in all_m3_lines[fol][lid]) / len(all_m3_lines[fol][lid])
        )
        if abs(len(m3_lids) - len(zl_p)) > 2:
            continue
        # Align by normalized index and check correlation between n_comps and n_eva_chars
        n_m = len(m3_lids)
        n_z = len(zl_p)
        pairs = []
        for idx, lid in enumerate(m3_lids):
            z_idx = min(n_z - 1, round(idx * (n_z - 1) / max(1, n_m - 1)))
            comps = all_m3_lines[fol][lid]
            eva_chars = sum(len(t) for t in zl_p[z_idx]["tokens"])
            pairs.append((lid, comps, zl_p[z_idx], eva_chars))
        r_align = pearson([len(p[1]) for p in pairs], [p[3] for p in pairs])
        if r_align is None or r_align < 0.50:
            continue
        matched_h2_fols.append((fol, n_m, n_z, r_align))

        # Now compute Full vs Short split by m/g vs non-m/g on seg_conf >= 0.75 lines
        xs = sorted(fol_x_right[fol])
        x05, x95 = xs[int(0.05 * len(xs))], xs[int(0.95 * len(xs))]
        span = max(1, x95 - x05)
        f_nonmg = []
        s_nonmg = []
        for lid, comps, zl_line, _ in pairs:
            hi_comps = [c for c in comps if c["seg_conf"] >= 0.75]
            if len(hi_comps) < 12:
                continue
            hi_comps.sort(key=lambda c: c["bbox"][2])
            rel = (hi_comps[-1]["bbox"][3] - x05) / span
            intr, end2 = hi_comps[2:-2], hi_comps[-2:]
            dbh = sum(c["bh"] for c in end2) / 2.0 - sum(c["bh"] for c in intr) / len(intr)
            is_mg = zl_line["tokens"][-1][-1] in ("m", "g")
            if rel >= 0.85:
                if is_mg:
                    mg_full_dbh.append(dbh)
                else:
                    non_mg_full_dbh.append(dbh)
                    f_nonmg.append(dbh)
            elif rel < 0.70:
                if is_mg:
                    mg_short_dbh.append(dbh)
                else:
                    non_mg_short_dbh.append(dbh)
                    s_nonmg.append(dbh)
        if f_nonmg and s_nonmg:
            folio_nonmg_fs_diffs.append(sum(f_nonmg) / len(f_nonmg) - sum(s_nonmg) / len(s_nonmg))

    test1 = {
        "n_paired_H2_folios": len(h2_paired),
        "all_lines_mean_Full_minus_Short_bh": boot_ci(mean_diffs),
        "all_lines_median_Full_minus_Short_bh": boot_ci(med_diffs),
        "corr_folio_dbh_vs_mg_rate": pearson(mean_diffs, mg_rates),
        "line_matched_H2_folios": matched_h2_fols,
        "line_matched_counts": {
            "non_mg_full_n": len(non_mg_full_dbh),
            "non_mg_full_mean_dbh": round(sum(non_mg_full_dbh) / len(non_mg_full_dbh), 3) if non_mg_full_dbh else None,
            "mg_full_n": len(mg_full_dbh),
            "mg_full_mean_dbh": round(sum(mg_full_dbh) / len(mg_full_dbh), 3) if mg_full_dbh else None,
            "non_mg_short_n": len(non_mg_short_dbh),
            "non_mg_short_mean_dbh": round(sum(non_mg_short_dbh) / len(non_mg_short_dbh), 3) if non_mg_short_dbh else None,
            "mg_short_n": len(mg_short_dbh),
            "n_folios_paired_non_mg": len(folio_nonmg_fs_diffs),
            "folio_paired_non_mg_Full_minus_Short_dbh": boot_ci(folio_nonmg_fs_diffs) if folio_nonmg_fs_diffs else None,
        },
    }

    # =========================================================================
    # TEST 2: H3 OUTSIDE Q=T (m/g GAP + STUDY 146 OVERHEAD-SPACE PROXY)
    # =========================================================================
    h3_in_qt = defaultdict(list)
    h3_out_qt = defaultdict(list)
    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        if hdr.get("H") != "3":
            continue
        p_lines = [x for x in lines if x["lt"].startswith("P") and x["tokens"]]
        tgt = h3_in_qt if hdr.get("Q") == "T" else h3_out_qt
        for i, pl in enumerate(p_lines):
            is_end = pl["is_para_end"] or (i == len(p_lines) - 1) or p_lines[i + 1]["is_para_start"]
            is_mg = 1 if pl["tokens"][-1][-1] in ("m", "g") else 0
            tgt[fol].append({"is_end": is_end, "is_mg": is_mg})

    # 2B: Study 146 overhead-space proxy across H1, H2, H3_in_QT, H3_out_QT
    # On paragraph-start lines (<%>), when previous prose line has <=4 tokens (open space above)
    # vs >= 7 tokens (covered above), measure p/f share among {k, t, p, f} gallows (excluding first token of line)
    s146_proxy = {}
    for label, cond in [
        ("H1", lambda h, q: h == "1"),
        ("H2", lambda h, q: h == "2"),
        ("H3_in_QT", lambda h, q: h == "3" and q == "T"),
        ("H3_out_QT", lambda h, q: h == "3" and q != "T"),
    ]:
        open_pf = open_kt = cov_pf = cov_kt = 0
        n_open_lines = n_cov_lines = 0
        for fol, lines in sorted(folios.items()):
            hdr = headers.get(fol, {})
            if not cond(hdr.get("H", ""), hdr.get("Q", "")):
                continue
            p_lines = [x for x in lines if x["lt"].startswith("P") and x["tokens"]]
            for i in range(1, len(p_lines)):
                if not p_lines[i]["is_para_start"]:
                    continue
                prev_len = len(p_lines[i - 1]["tokens"])
                # Exclude first token of the line (matching Study 146 protocol)
                gallows = [ch for tok in p_lines[i]["tokens"][1:] for ch in tok if ch in ("k", "t", "p", "f")]
                pf = sum(1 for g in gallows if g in ("p", "f"))
                kt = sum(1 for g in gallows if g in ("k", "t"))
                if prev_len <= 4:
                    n_open_lines += 1
                    open_pf += pf
                    open_kt += kt
                elif prev_len >= 7:
                    n_cov_lines += 1
                    cov_pf += pf
                    cov_kt += kt
        r_open = round(100 * open_pf / (open_pf + open_kt), 1) if (open_pf + open_kt) else None
        r_cov = round(100 * cov_pf / (cov_pf + cov_kt), 1) if (cov_pf + cov_kt) else None
        s146_proxy[label] = {
            "open_prev_le4_lines": n_open_lines,
            "open_pf_n": open_pf, "open_ktpf_n": open_pf + open_kt, "open_pf_pct": r_open,
            "cov_prev_ge7_lines": n_cov_lines,
            "cov_pf_n": cov_pf, "cov_ktpf_n": cov_pf + cov_kt, "cov_pf_pct": r_cov,
            "diff_open_minus_cov_pp": round(r_open - r_cov, 1) if (r_open is not None and r_cov is not None) else None,
        }

    test2 = {
        "H3_in_QT_mg_gap": panel_matched_gap(h3_in_qt),
        "H3_out_QT_mg_gap": panel_matched_gap(h3_out_qt),
        "H3_out_QT_per_folio": {
            f: {"Q": headers[f].get("Q"), "I": headers[f].get("I"),
                "n_cont": sum(1 for x in items if not x["is_end"]),
                "n_end": sum(1 for x in items if x["is_end"]),
                "cont_mg": sum(x["is_mg"] for x in items if not x["is_end"]),
                "end_mg": sum(x["is_mg"] for x in items if x["is_end"])}
            for f, items in sorted(h3_out_qt.items())
        },
        "study146_overhead_space_proxy_by_hand": s146_proxy,
    }

    out = {"test1_H2_without_mg": test1, "test2_H3_outside_QT_and_S146_proxy": test2}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== TEST 1: H2 VISUAL Full-Short WITH vs WITHOUT m/g ===")
    print("All 14 H2 paired folios (mean):", test1["all_lines_mean_Full_minus_Short_bh"])
    print("All 14 H2 paired folios (MEDIAN):", test1["all_lines_median_Full_minus_Short_bh"])
    print("Corr(folio d_bh, folio m/g rate):", test1["corr_folio_dbh_vs_mg_rate"])
    print("Line-matched H2:", test1["line_matched_counts"])

    print("\n=== TEST 2: H3 OUTSIDE Q=T & STUDY 146 PROXY ===")
    print("H3 in Q=T m/g gap:", test2["H3_in_QT_mg_gap"])
    print("H3 outside Q=T m/g gap:", test2["H3_out_QT_mg_gap"])
    print("Study 146 overhead-space proxy (p/f % when prev_line<=4 vs >=7):")
    for k, v in s146_proxy.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
