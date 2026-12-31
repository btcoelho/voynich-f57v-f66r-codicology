import gzip
import json
import math
import random
import re
from collections import defaultdict

import numpy as np

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
COMP_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3f1_data/mod3f1_components.jsonl.gz"
INDEX_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/folio_index.json"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod8e_direct_physical_checks.json"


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
    return headers, folios


def pearson(xs, ys):
    if len(xs) < 4:
        return 0.0
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx and dy else 0.0


def segment_components_by_peaks(comps):
    if len(comps) < 10:
        return []
    max_y = max(c["bbox"][1] for c in comps) + 5
    y_hist = np.zeros(max_y + 1, dtype=np.float32)
    for c in comps:
        yc = int(0.5 * (c["bbox"][0] + c["bbox"][1]))
        y0 = max(0, yc - 3)
        y1 = min(max_y, yc + 3)
        y_hist[y0:y1 + 1] += c["bw"]
    sm = np.convolve(y_hist, np.ones(5, dtype=np.float32) / 5.0, mode="same")

    # Find peaks separated by >= 14 px with height >= 30 px of total component width
    peaks = []
    min_sep = 14
    for y in range(4, max_y - 4):
        if sm[y] >= 25.0 and sm[y] == np.max(sm[max(0, y - 6):min(max_y + 1, y + 7)]):
            if not peaks or y - peaks[-1] >= min_sep:
                peaks.append(y)
            elif sm[y] > sm[peaks[-1]]:
                peaks[-1] = y

    if len(peaks) < 4:
        return []

    # Assign each component to nearest peak within 16 px
    bins = [[] for _ in peaks]
    for c in comps:
        yc = 0.5 * (c["bbox"][0] + c["bbox"][1])
        best_i = min(range(len(peaks)), key=lambda i: abs(yc - peaks[i]))
        if abs(yc - peaks[best_i]) <= 18:
            bins[best_i].append(c)

    bands = []
    for b_comps in bins:
        if len(b_comps) >= 4:
            b_comps.sort(key=lambda c: c["bbox"][2])
            x_s = b_comps[0]["bbox"][2]
            x_e = max(c["bbox"][3] for c in b_comps)
            bands.append({"x_start": x_s, "x_end": x_e, "width": x_e - x_s, "comps": b_comps})
    return bands


def align_bands_dp(bands, p_lines):
    nb, nz = len(bands), len(p_lines)
    if abs(nb - nz) > 3 or nb < 5 or nz < 5:
        return None
    if nb == nz:
        pairs = list(zip(bands, p_lines))
    else:
        max_b = max(b["width"] for b in bands) or 1
        zl_lens = [sum(len(t) for t in pl["tokens"]) for pl in p_lines]
        max_z = max(zl_lens) or 1
        INF = 1e9
        dp = [[INF] * (nz + 1) for _ in range(nb + 1)]
        bt = [[None] * (nz + 1) for _ in range(nb + 1)]
        dp[0][0] = 0.0
        for i in range(nb + 1):
            for j in range(nz + 1):
                if i < nb and j < nz:
                    c = dp[i][j] + abs(bands[i]["width"] / max_b - zl_lens[j] / max_z)
                    if c < dp[i + 1][j + 1]:
                        dp[i + 1][j + 1] = c
                        bt[i + 1][j + 1] = (i, j, "M")
                if i < nb and dp[i][j] + 0.35 < dp[i + 1][j]:
                    dp[i + 1][j] = dp[i][j] + 0.35
                    bt[i + 1][j] = (i, j, "SB")
                if j < nz and dp[i][j] + 0.35 < dp[i][j + 1]:
                    dp[i][j + 1] = dp[i][j] + 0.35
                    bt[i][j + 1] = (i, j, "SZ")
        pairs = []
        ci, cj = nb, nz
        while ci > 0 or cj > 0:
            pi, pj, op = bt[ci][cj]
            if op == "M":
                pairs.append((bands[pi], p_lines[pj]))
            ci, cj = pi, pj
        pairs.reverse()
    if len(pairs) < 5:
        return None
    r = pearson([b["width"] for b, _ in pairs], [sum(len(t) for t in p["tokens"]) for _, p in pairs])
    if r < 0.65:
        return None
    return pairs, round(r, 3)


def main():
    random.seed(42)
    headers, folios = parse_zl(ZL_PATH)
    idx = json.load(open(INDEX_PATH))["folios"]

    comps_by_fol = defaultdict(list)
    with gzip.open(COMP_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["true_class"] == 0 and c["seg_conf"] >= 0.75 and c["H"] in ("1", "2", "3"):
                comps_by_fol[c["folio"]].append(c)

    aligned_by_hand = defaultdict(list)
    h2_nonmg_full = []
    h2_nonmg_short = []
    h2_mg_full = []
    h2_mg_short = []
    h2_folio_paired_nonmg = []

    s146_counts = {
        "H1": {"open_pf": 0, "open_kt": 0, "cov_pf": 0, "cov_kt": 0, "n_lines": 0},
        "H2": {"open_pf": 0, "open_kt": 0, "cov_pf": 0, "cov_kt": 0, "n_lines": 0},
        "H3_in_QT": {"open_pf": 0, "open_kt": 0, "cov_pf": 0, "cov_kt": 0, "n_lines": 0},
        "H3_out_QT": {"open_pf": 0, "open_kt": 0, "cov_pf": 0, "cov_kt": 0, "n_lines": 0},
    }

    for fol, comps in sorted(comps_by_fol.items()):
        hdr = headers.get(fol, {})
        h = hdr.get("H", "")
        q = hdr.get("Q", "")
        p_lines = [x for x in folios[fol] if x["lt"].startswith("P") and x["tokens"]]
        bands = segment_components_by_peaks(comps)
        res = align_bands_dp(bands, p_lines)
        if res is None:
            continue
        pairs, r_align = res

        # mod3f1 images were rendered at pdf2_size (~1500 px height; exact scale from folio_index)
        info = idx.get(fol, {})
        pgs = info.get("pdf_pages", [])
        H_img = pgs[0]["pdf2_size"][1] if (pgs and "pdf2_size" in pgs[0]) else 1500.0
        scale_2000 = 2000.0 / H_img
        key = "H3_in_QT" if (h == "3" and q == "T") else ("H3_out_QT" if h == "3" else f"H{h}")
        aligned_by_hand[key].append((fol, len(pairs), r_align))

        # --- Verification A: H2 without m/g ---
        if h == "2":
            x05 = min(b["x_start"] for b, _ in pairs)
            x95 = max(b["x_end"] for b, _ in pairs)
            span = max(1, x95 - x05)
            f_nonmg = []
            s_nonmg = []
            for bnd, pl in pairs:
                bcomps = bnd["comps"]
                if len(bcomps) < 8:
                    continue
                rel = (bnd["x_end"] - x05) / span
                intr = bcomps[2:-2]
                end2 = bcomps[-2:]
                dbh = (sum(c["bh"] for c in end2) / 2.0 - sum(c["bh"] for c in intr) / len(intr))
                is_mg = pl["tokens"][-1][-1] in ("m", "g")
                if rel >= 0.85:
                    if is_mg:
                        h2_mg_full.append(dbh)
                    else:
                        h2_nonmg_full.append(dbh)
                        f_nonmg.append(dbh)
                elif rel < 0.70:
                    if is_mg:
                        h2_mg_short.append(dbh)
                    else:
                        h2_nonmg_short.append(dbh)
                        s_nonmg.append(dbh)
            if f_nonmg and s_nonmg:
                h2_folio_paired_nonmg.append((fol, round(sum(f_nonmg) / len(f_nonmg) - sum(s_nonmg) / len(s_nonmg), 3)))

        # --- Verification B: Study 146 actual physical overhead space ---
        for i in range(1, len(pairs)):
            bnd_prev, _ = pairs[i - 1]
            bnd_cur, pl_cur = pairs[i]
            if not pl_cur["is_para_start"]:
                continue
            overhead_x_end = bnd_prev["x_end"]
            x_s = bnd_cur["x_start"]
            x_e = bnd_cur["x_end"]
            line_w = max(1, x_e - x_s)
            toks = pl_cur["tokens"]
            total_chars = sum(len(t) for t in toks) + max(0, len(toks) - 1)
            if total_chars == 0:
                continue
            s146_counts[key]["n_lines"] += 1
            char_pos = len(toks[0]) + 1
            for tok in toks[1:]:
                gallows_in_tok = [ch for ch in tok if ch in ("k", "t", "p", "f")]
                if len(gallows_in_tok) == 1:
                    g_ch = gallows_in_tok[0]
                    g_idx = tok.index(g_ch)
                    rel_x = (char_pos + g_idx + 0.5) / total_chars
                    x_gal = x_s + rel_x * line_w
                    delta_2000 = (x_gal - overhead_x_end) * scale_2000
                    if delta_2000 <= -60.0:
                        if g_ch in ("p", "f"):
                            s146_counts[key]["cov_pf"] += 1
                        else:
                            s146_counts[key]["cov_kt"] += 1
                    elif delta_2000 >= 60.0:
                        if g_ch in ("p", "f"):
                            s146_counts[key]["open_pf"] += 1
                        else:
                            s146_counts[key]["open_kt"] += 1
                char_pos += len(tok) + 1

    def mean_se(xs):
        if not xs:
            return None
        m = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) if len(xs) > 1 else 0.0
        return {"n": len(xs), "mean_px": round(m, 3), "se": round(sd / math.sqrt(len(xs)), 3)}

    paired_diffs = [x[1] for x in h2_folio_paired_nonmg]
    paired_boot = None
    if paired_diffs:
        bs = sorted(sum(random.choice(paired_diffs) for _ in paired_diffs) / len(paired_diffs) for _ in range(1000))
        p_two = 2 * min(sum(1 for x in bs if x <= 0) / 1000.0, sum(1 for x in bs if x >= 0) / 1000.0)
        paired_boot = {
            "n_folios": len(paired_diffs),
            "folios": h2_folio_paired_nonmg,
            "mean_diff_px": round(sum(paired_diffs) / len(paired_diffs), 3),
            "ci95": [round(bs[25], 3), round(bs[975], 3)],
            "p_boot_two_sided": round(min(1.0, p_two), 4),
        }

    s146_summary = {}
    for k, d in s146_counts.items():
        op_tot = d["open_pf"] + d["open_kt"]
        cv_tot = d["cov_pf"] + d["cov_kt"]
        op_pct = round(100.0 * d["open_pf"] / op_tot, 1) if op_tot else None
        cv_pct = round(100.0 * d["cov_pf"] / cv_tot, 1) if cv_tot else None
        s146_summary[k] = {
            "n_aligned_folios": len(aligned_by_hand[k]),
            "n_para_start_lines": d["n_lines"],
            "under_line_le_minus60px": f"{d['cov_pf']}/{cv_tot} ({cv_pct}%)" if cv_tot else "0/0",
            "open_space_ge_plus60px": f"{d['open_pf']}/{op_tot} ({op_pct}%)" if op_tot else "0/0",
            "gap_open_minus_under_pp": round(op_pct - cv_pct, 1) if (op_pct is not None and cv_pct is not None) else None,
        }

    out = {
        "aligned_folios_r_ge_0.65": {k: len(v) for k, v in aligned_by_hand.items()},
        "aligned_folio_list": {k: v for k, v in aligned_by_hand.items()},
        "verification_A_H2_without_mg_direct": {
            "non_mg_full": mean_se(h2_nonmg_full),
            "non_mg_short": mean_se(h2_nonmg_short),
            "mg_full": mean_se(h2_mg_full),
            "mg_short": mean_se(h2_mg_short),
            "folio_paired_non_mg_Full_minus_Short": paired_boot,
        },
        "verification_B_study146_actual_physical_overhead_space": s146_summary,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("Aligned folios (r>=0.65):", out["aligned_folios_r_ge_0.65"])
    print("\n=== VERIFICATION A: H2 WITHOUT m/g (DIRECT PHYSICAL LINES) ===")
    print("non_mg_full:", out["verification_A_H2_without_mg_direct"]["non_mg_full"])
    print("non_mg_short:", out["verification_A_H2_without_mg_direct"]["non_mg_short"])
    print("mg_full:", out["verification_A_H2_without_mg_direct"]["mg_full"])
    print("mg_short:", out["verification_A_H2_without_mg_direct"]["mg_short"])
    print("Folio-paired non-m/g Full - Short:", paired_boot)

    print("\n=== VERIFICATION B: STUDY 146 ACTUAL PHYSICAL OVERHEAD SPACE (+-60 px @ 2000px) ===")
    for k, v in s146_summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
