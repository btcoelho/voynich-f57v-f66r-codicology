import json
import math
import os
import random
import re
from collections import Counter, defaultdict, deque

import numpy as np
import pymupdf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
PDF_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/voynich-yale-beinecke-2026-highres-214p.pdf"
INDEX_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/folio_index.json"
OUT_DB = os.path.join(ROOT, "results", "m12b_visual_units_db.json")
OUT_RES = os.path.join(ROOT, "results", "m12b_targeted_visual_units.json")


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    return w.replace("-", "").strip()


def parse_zl_labels(path):
    headers = {}
    fol_labels = defaultdict(list)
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
                if not lt.startswith("L"):
                    continue
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    fol_labels[fol].append({"line": lnum, "locus_type": lt, "tokens": toks})
    return headers, fol_labels


def cc_extract(mask, min_area=15):
    H, W = mask.shape
    visited = np.zeros((H, W), dtype=np.uint8)
    ys, xs = np.nonzero(mask)
    comps = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        q = deque([(y0, x0)])
        visited[y0, x0] = 1
        ymin = ymax = y0
        xmin = xmax = x0
        pts = []
        while q:
            cy, cx = q.popleft()
            pts.append((cy, cx))
            if cy < ymin: ymin = cy
            if cy > ymax: ymax = cy
            if cx < xmin: xmin = cx
            if cx > xmax: xmax = cx
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < H and 0 <= nx < W and not visited[ny, nx] and mask[ny, nx]:
                    visited[ny, nx] = 1
                    q.append((ny, nx))
        area = len(pts)
        if area >= min_area:
            comps.append({
                "bbox": [xmin, ymin, xmax + 1, ymax + 1],
                "area": area,
                "bw": xmax - xmin + 1,
                "bh": ymax - ymin + 1,
                "xc": 0.5 * (xmin + xmax + 1),
                "yc": 0.5 * (ymin + ymax + 1),
                "pts": pts,
            })
    return comps


def dilate_bool(mask, rx, ry):
    arr = mask.astype(np.uint8)
    if rx > 0:
        out = np.zeros_like(arr)
        for dx in range(-rx, rx + 1):
            if dx == 0: out = np.maximum(out, arr)
            elif dx > 0: out[:, dx:] = np.maximum(out[:, dx:], arr[:, :-dx])
            else: out[:, :dx] = np.maximum(out[:, :dx], arr[:, -dx:])
        arr = out
    if ry > 0:
        out = np.zeros_like(arr)
        for dy in range(-ry, ry + 1):
            if dy == 0: out = np.maximum(out, arr)
            elif dy > 0: out[dy:, :] = np.maximum(out[dy:, :], arr[:-dy, :])
            else: out[:dy, :] = np.maximum(out[:dy, :], arr[-dy:, :])
        arr = out
    return arr > 0


def segment_discrete_units_and_labels(doc, page_num_1idx, target_h=750):
    """
    BLIND PHASE 1:
    - Delimit discrete visual units from pigment regions + large ink-only drawing frames (no dilation of ink into text).
    - Detect short isolated text clusters outside drawing pixels.
    """
    page = doc[page_num_1idx - 1]
    zoom = target_h / page.rect.height
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    H, W, _ = img.shape

    r, g, b = img[:, :, 0].astype(np.int16), img[:, :, 1].astype(np.int16), img[:, :, 2].astype(np.int16)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    border = np.zeros((H, W), dtype=bool)
    by, bx = int(0.02 * H), int(0.02 * W)
    border[by:H - by, bx:W - bx] = True

    vellum_med = float(np.median(gray[border]))
    ink_mask = border & (gray < max(55.0, vellum_med - 40.0))
    pigment_mask = border & (sat >= 20) & (gray < vellum_med - 10.0)

    # 1. Discrete painted units (pigment dilated by 1px) + large unpigmented ink-only drawings (area >= 450 without dilation)
    pig_units = cc_extract(dilate_bool(pigment_mask, rx=1, ry=1), min_area=80)
    draw_pixel_mask = np.zeros((H, W), dtype=bool)
    units = []
    for c in pig_units:
        x0, y0, x1, y1 = c["bbox"]
        area_norm = c["area"] / (H * W)
        utype = "discrete_unit" if area_norm < 0.04 else "large_body"
        units.append({
            "unit_id": len(units),
            "bbox_norm": [round(x0 / W, 4), round(y0 / H, 4), round(x1 / W, 4), round(y1 / H, 4)],
            "xc": round(c["xc"] / W, 4),
            "yc": round(c["yc"] / H, 4),
            "area_norm": round(area_norm, 6),
            "type": utype,
            "is_pigmented": True,
        })
        for py, px in c["pts"]:
            draw_pixel_mask[py, px] = True

    # Add unpigmented large ink-only drawings (e.g. rings/circles/outlines)
    ink_only = ink_mask & (~dilate_bool(draw_pixel_mask, rx=2, ry=2))
    ink_large = cc_extract(ink_only, min_area=450)
    for c in ink_large:
        if c["bh"] > 40 or c["area"] >= 900:
            x0, y0, x1, y1 = c["bbox"]
            area_norm = c["area"] / (H * W)
            units.append({
                "unit_id": len(units),
                "bbox_norm": [round(x0 / W, 4), round(y0 / H, 4), round(x1 / W, 4), round(y1 / H, 4)],
                "xc": round(c["xc"] / W, 4),
                "yc": round(c["yc"] / H, 4),
                "area_norm": round(area_norm, 6),
                "type": "discrete_unit" if area_norm < 0.04 else "large_body",
                "is_pigmented": False,
            })
            for py, px in c["pts"]:
                draw_pixel_mask[py, px] = True

    # 2. Isolated text clusters from remaining ink
    rem_ink = ink_mask & (~draw_pixel_mask)
    merged = dilate_bool(rem_ink, rx=9, ry=1)
    t_comps = cc_extract(merged, min_area=14)
    text_clusters = [c for c in t_comps if 3 <= c["bh"] <= 36 and 4 <= c["bw"] <= int(0.85 * W)]

    wide = [c for c in text_clusters if c["bw"] >= 0.28 * W]
    label_cands = []
    for c in text_clusters:
        if c["bw"] >= 0.28 * W:
            continue
        near_wide = sum(
            1 for w in wide
            if abs(c["yc"] - w["yc"]) <= 24 and not (c["bbox"][2] < w["bbox"][0] or c["bbox"][0] > w["bbox"][2])
        )
        if near_wide >= 2:
            continue
        x0, y0, x1, y1 = c["bbox"]
        label_cands.append({
            "bbox_norm": [round(x0 / W, 4), round(y0 / H, 4), round(x1 / W, 4), round(y1 / H, 4)],
            "xc": round(c["xc"] / W, 4),
            "yc": round(c["yc"] / H, 4),
        })

    label_cands.sort(key=lambda z: (z["yc"], z["xc"]))
    return units, label_cands


def bbox_dist_and_relpos(lb, gb):
    lx0, ly0, lx1, ly1 = lb
    gx0, gy0, gx1, gy1 = gb
    dx = max(gx0 - lx1, lx0 - gx1, 0.0)
    dy = max(gy0 - ly1, ly0 - ly1, 0.0)
    dist = math.sqrt(dx * dx + dy * dy)
    lxc, lyc = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
    gxc, gyc = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
    vx, vy = lxc - gxc, lyc - gyc
    if dist <= 0.015:
        rel = "direct_contact"
    elif abs(vy) >= abs(vx):
        rel = "above" if vy < 0 else "below"
    else:
        rel = "left" if vx < 0 else "right"
    return round(dist, 4), rel


def dp_align_y(n_lbl, cands):
    m = len(cands)
    if m < n_lbl or n_lbl == 0:
        return None
    INF = 1e9
    dp = [[INF] * m for _ in range(n_lbl)]
    back = [[-1] * m for _ in range(n_lbl)]
    for j in range(m):
        dp[0][j] = (0.0 - j / max(1, m - 1)) ** 2
    for i in range(1, n_lbl):
        r_l = i / max(1, n_lbl - 1)
        best_prev = INF
        best_k = -1
        for j in range(i, m):
            if dp[i - 1][j - 1] < best_prev:
                best_prev = dp[i - 1][j - 1]
                best_k = j - 1
            dp[i][j] = best_prev + (r_l - j / max(1, m - 1)) ** 2
            back[i][j] = best_k
    last_j = min(range(n_lbl - 1, m), key=lambda j: dp[n_lbl - 1][j])
    idxs = [0] * n_lbl
    cur = last_j
    for i in range(n_lbl - 1, -1, -1):
        idxs[i] = cur
        cur = back[i][cur]
    return idxs


def classify_opening(tok):
    if tok.startswith("ot"): return "ot"
    if tok.startswith("ok"): return "ok"
    if tok.startswith("ol"): return "ol"
    if tok.startswith("o"): return "o_other"
    return "non_o"


def perm_diff(a_vals, b_vals, n_perm=1000, seed=42):
    if not a_vals or not b_vals:
        return None
    rng = random.Random(seed)
    ma, mb = sum(a_vals) / len(a_vals), sum(b_vals) / len(b_vals)
    diff = ma - mb
    comb = a_vals + b_vals
    na = len(a_vals)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(comb)
        if abs((sum(comb[:na]) / na) - (sum(comb[na:]) / (len(comb) - na))) >= abs(diff):
            ge += 1
    return {"n_a": len(a_vals), "n_b": len(b_vals), "a_mean": round(ma, 4), "b_mean": round(mb, 4), "diff": round(diff, 4), "perm_p": round((ge + 1) / (n_perm + 1), 4)}


def main():
    headers, fol_labels = parse_zl_labels(ZL_PATH)
    with open(INDEX_PATH) as f:
        idx_folios = json.load(f)["folios"]

    doc = pymupdf.open(PDF_PATH)
    page_cache = {}
    db = []

    for fol, lbls in sorted(fol_labels.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        finfo = idx_folios.get(fol, {})
        pdf_pages = finfo.get("pdf_pages", [])
        is_single = bool(pdf_pages) and len(pdf_pages[0].get("folios", [])) == 1

        aligned_cands = None
        units = []
        if is_single:
            pnum = pdf_pages[0]["pdf1_page"]
            if pnum not in page_cache:
                page_cache[pnum] = segment_discrete_units_and_labels(doc, pnum)
            units, cands = page_cache[pnum]
            n_l = len(lbls)
            if units and n_l <= len(cands) <= max(n_l + 15, int(4.0 * n_l)):
                idxs = dp_align_y(n_l, cands)
                if idxs is not None:
                    aligned_cands = [cands[j] for j in idxs]

        # Track how many labels map to each unit_id (blind 1-to-1 vs many-to-1)
        unit_hit_counts = Counter()
        temp_matches = []
        if aligned_cands is not None:
            for c in aligned_cands:
                best_d, best_rel, best_u = 999.0, None, None
                for u in units:
                    d, rel = bbox_dist_and_relpos(c["bbox_norm"], u["bbox_norm"])
                    if d < best_d:
                        best_d, best_rel, best_u = d, rel, u
                unit_hit_counts[best_u["unit_id"]] += 1
                temp_matches.append((c, best_d, best_rel, best_u))

        for i, lb in enumerate(lbls):
            first_tok = lb["tokens"][0]
            rec = {
                "folio": fol, "line": lb["line"], "Q": q, "H": h, "I": sec,
                "locus_type": lb["locus_type"], "is_marginal_L0": lb["locus_type"] == "L0",
                "first_tok": first_tok, "opening_family": classify_opening(first_tok),
                "is_o_ot_ok": first_tok.startswith(("o",)),  # any o- (with ot/ok tracked separately)
                "is_ot_or_ok": first_tok.startswith(("ot", "ok")),
                "aligned": aligned_cands is not None,
                "dist_nearest_unit": None,
                "unit_type": None,
                "is_1to1_unit": None,
                "rel_pos": None,
                "unit_hit_count": None,
            }
            if aligned_cands is not None:
                c, best_d, best_rel, best_u = temp_matches[i]
                cnt = unit_hit_counts[best_u["unit_id"]]
                rec["dist_nearest_unit"] = best_d
                rec["unit_type"] = best_u["type"]
                rec["is_1to1_unit"] = (cnt == 1)
                rec["unit_hit_count"] = cnt
                rec["rel_pos"] = best_rel
            db.append(rec)

    with open(OUT_DB, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)

    # PHASE 2: UNMASK OPENING FAMILIES (o-, ot-/ok-, non_o) + L0 MARGINAL CONTROL
    al = [r for r in db if r["aligned"]]
    al_non_marg = [r for r in al if not r["is_marginal_L0"]]
    o_grp = [r for r in al_non_marg if r["is_o_ot_ok"]]
    otok_grp = [r for r in al_non_marg if r["is_ot_or_ok"]]
    nono_grp = [r for r in al_non_marg if not r["is_o_ot_ok"]]
    marg_grp = [r for r in al if r["is_marginal_L0"]]

    # Systematicity within folio: fraction of labels on folio sharing the modal rel_pos
    fol_sys_o, fol_sys_nono = [], []
    by_fol = defaultdict(list)
    for r in al_non_marg:
        by_fol[r["folio"]].append(r)
    for fol, rs in by_fol.items():
        ro = [r["rel_pos"] for r in rs if r["is_o_ot_ok"]]
        rn = [r["rel_pos"] for r in rs if not r["is_o_ot_ok"]]
        if len(ro) >= 2:
            fol_sys_o.append(Counter(ro).most_common(1)[0][1] / len(ro))
        if len(rn) >= 2:
            fol_sys_nono.append(Counter(rn).most_common(1)[0][1] / len(rn))

    res = {
        "coverage": {
            "total_labels": len(db),
            "aligned_labels": len(al),
            "aligned_folios": len({r["folio"] for r in al}),
            "aligned_non_marginal": len(al_non_marg),
            "aligned_L0_marginal": len(marg_grp),
            "aligned_o": len(o_grp),
            "aligned_ot_or_ok": len(otok_grp),
            "aligned_non_o": len(nono_grp),
        },
        "o_vs_non_o_on_aligned_non_marginal": {
            "dist_nearest_unit": perm_diff([r["dist_nearest_unit"] for r in o_grp], [r["dist_nearest_unit"] for r in nono_grp]),
            "direct_contact_pct": perm_diff([100.0 if r["rel_pos"] == "direct_contact" else 0.0 for r in o_grp], [100.0 if r["rel_pos"] == "direct_contact" else 0.0 for r in nono_grp]),
            "discrete_unit_pct": perm_diff([100.0 if r["unit_type"] == "discrete_unit" else 0.0 for r in o_grp], [100.0 if r["unit_type"] == "discrete_unit" else 0.0 for r in nono_grp]),
            "is_1to1_unit_pct": perm_diff([100.0 if r["is_1to1_unit"] else 0.0 for r in o_grp], [100.0 if r["is_1to1_unit"] else 0.0 for r in nono_grp]),
            "above_pct": perm_diff([100.0 if r["rel_pos"] == "above" else 0.0 for r in o_grp], [100.0 if r["rel_pos"] == "above" else 0.0 for r in nono_grp]),
            "within_folio_pos_consistency": perm_diff(fol_sys_o, fol_sys_nono),
        },
        "ot_ok_vs_non_o_on_aligned_non_marginal": {
            "dist_nearest_unit": perm_diff([r["dist_nearest_unit"] for r in otok_grp], [r["dist_nearest_unit"] for r in nono_grp]),
            "direct_contact_pct": perm_diff([100.0 if r["rel_pos"] == "direct_contact" else 0.0 for r in otok_grp], [100.0 if r["rel_pos"] == "direct_contact" else 0.0 for r in nono_grp]),
            "discrete_unit_pct": perm_diff([100.0 if r["unit_type"] == "discrete_unit" else 0.0 for r in otok_grp], [100.0 if r["unit_type"] == "discrete_unit" else 0.0 for r in nono_grp]),
            "is_1to1_unit_pct": perm_diff([100.0 if r["is_1to1_unit"] else 0.0 for r in otok_grp], [100.0 if r["is_1to1_unit"] else 0.0 for r in nono_grp]),
        },
        "L0_marginal_negative_control": {
            "n_aligned": len(marg_grp),
            "mean_dist": round(sum(r["dist_nearest_unit"] for r in marg_grp) / len(marg_grp), 4) if marg_grp else None,
            "direct_contact_pct": round(100 * sum(1 for r in marg_grp if r["rel_pos"] == "direct_contact") / len(marg_grp), 1) if marg_grp else None,
            "discrete_unit_pct": round(100 * sum(1 for r in marg_grp if r["unit_type"] == "discrete_unit") / len(marg_grp), 1) if marg_grp else None,
            "o_pct_in_all_L0": round(100 * sum(1 for r in db if r["is_marginal_L0"] and r["is_o_ot_ok"]) / sum(1 for r in db if r["is_marginal_L0"]), 1),
        },
    }
    with open(OUT_RES, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
