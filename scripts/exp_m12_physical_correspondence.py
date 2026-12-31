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
OUT_DB = os.path.join(ROOT, "results", "m12_label_spatial_db.json")
OUT_RES = os.path.join(ROOT, "results", "m12_physical_correspondence.json")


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
                    fol_labels[fol].append({
                        "line": lnum,
                        "locus_type": lt,
                        "tokens": toks,
                    })
    return headers, fol_labels


def cc_bboxes(mask, min_area=15):
    """Fast pure-Python BFS connected components on boolean 2D numpy array."""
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
        area = 0
        while q:
            cy, cx = q.popleft()
            area += 1
            if cy < ymin: ymin = cy
            if cy > ymax: ymax = cy
            if cx < xmin: xmin = cx
            if cx > xmax: xmax = cx
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < H and 0 <= nx < W and not visited[ny, nx] and mask[ny, nx]:
                    visited[ny, nx] = 1
                    q.append((ny, nx))
        if area >= min_area:
            comps.append({
                "bbox": [xmin, ymin, xmax + 1, ymax + 1],
                "area": area,
                "bw": xmax - xmin + 1,
                "bh": ymax - ymin + 1,
                "xc": 0.5 * (xmin + xmax + 1),
                "yc": 0.5 * (ymin + ymax + 1),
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


def segment_page_blind(doc, page_num_1idx, target_h=700):
    """
    PHASE 1 (BLIND): Segment graphic elements and isolated short text clusters
    using purely visual/geometric criteria (no EVA or o- information).
    """
    page = doc[page_num_1idx - 1]
    zoom = target_h / page.rect.height
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    H, W, _ = img.shape

    r, g, b = img[:, :, 0].astype(np.int16), img[:, :, 1].astype(np.int16), img[:, :, 2].astype(np.int16)
    gray = (0.299 * r + 0.587 * g + 0.114 * b)
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    # Ignore outer 2% scan border
    border = np.zeros((H, W), dtype=bool)
    by, bx = int(0.02 * H), int(0.02 * W)
    border[by:H - by, bx:W - bx] = True

    vellum_med = float(np.median(gray[border]))
    ink_mask = border & (gray < max(60.0, vellum_med - 38.0))
    pigment_mask = border & (sat >= 22) & (gray < vellum_med - 12.0)

    # 1. Graphic elements: pigmented regions OR large connected ink/drawing structures
    raw_draw = dilate_bool(pigment_mask | ink_mask, rx=2, ry=2)
    # Build pixel-exact exclusion mask (not rectangular bbox!) so labels in gaps/interiors are preserved
    H_d, W_d = raw_draw.shape
    visited_d = np.zeros((H_d, W_d), dtype=np.uint8)
    ys_d, xs_d = np.nonzero(raw_draw)
    graphics = []
    draw_exclusion = np.zeros((H, W), dtype=bool)
    for y0, x0 in zip(ys_d.tolist(), xs_d.tolist()):
        if visited_d[y0, x0]:
            continue
        q = deque([(y0, x0)])
        visited_d[y0, x0] = 1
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
                if 0 <= ny < H_d and 0 <= nx < W_d and not visited_d[ny, nx] and raw_draw[ny, nx]:
                    visited_d[ny, nx] = 1
                    q.append((ny, nx))
        area = len(pts)
        if area < 120:
            continue
        bw, bh = xmax - xmin + 1, ymax - ymin + 1
        pig_frac = float(np.mean(pigment_mask[ymin:ymax + 1, xmin:xmax + 1]))
        is_large = area >= 2000 or max(bw, bh) >= 110
        is_med = (350 <= area < 2000) and (pig_frac >= 0.08 or bh >= 30)
        is_small_pig = (120 <= area < 350) and (pig_frac >= 0.15)
        if is_large or is_med or is_small_pig:
            gtype = "large_drawing" if is_large else ("medium_graphic" if is_med else "small_graphic")
            graphics.append({
                "bbox_norm": [round(xmin / W, 4), round(ymin / H, 4), round((xmax + 1) / W, 4), round((ymax + 1) / H, 4)],
                "xc": (xmin + xmax + 1) / (2.0 * W),
                "yc": (ymin + ymax + 1) / (2.0 * H),
                "area_norm": round(area / (H * W), 6),
                "type": gtype,
                "is_pigmented": pig_frac >= 0.10,
            })
            for py, px in pts:
                draw_exclusion[py, px] = True

    # 2. Text clusters: ink outside graphic bounding boxes, merged horizontally
    text_ink = ink_mask & (~draw_exclusion)
    merged_text = dilate_bool(text_ink, rx=7, ry=1)
    t_comps = cc_bboxes(merged_text, min_area=14)
    text_clusters = []
    for c in t_comps:
        if 3 <= c["bh"] <= 36 and 4 <= c["bw"] <= int(0.85 * W):
            text_clusters.append(c)

    # Separate wide prose lines vs short isolated label candidates
    # Wide line: bw >= 0.28 * W; any short line vertically within 15 px of >=2 wide lines with overlapping x is prose tail
    wide = [c for c in text_clusters if c["bw"] >= 0.28 * W]
    label_cands = []
    for c in text_clusters:
        if c["bw"] >= 0.28 * W:
            continue
        # Check if part of a prose block (x overlaps wide line and y within 22 px of >=2 wide lines)
        near_wide = 0
        for w in wide:
            if abs(c["yc"] - w["yc"]) <= 22 and not (c["bbox"][2] < w["bbox"][0] or c["bbox"][0] > w["bbox"][2]):
                near_wide += 1
        if near_wide >= 2:
            continue
        x0, y0, x1, y1 = c["bbox"]
        label_cands.append({
            "bbox_norm": [round(x0 / W, 4), round(y0 / H, 4), round(x1 / W, 4), round(y1 / H, 4)],
            "xc": round(c["xc"] / W, 4),
            "yc": round(c["yc"] / H, 4),
            "w_norm": round(c["bw"] / W, 4),
            "h_norm": round(c["bh"] / H, 4),
        })

    label_cands.sort(key=lambda z: (z["yc"], z["xc"]))
    return graphics, label_cands


def bbox_dist_and_relpos(lb, gb):
    lx0, ly0, lx1, ly1 = lb
    gx0, gy0, gx1, gy1 = gb
    dx = max(gx0 - lx1, lx0 - gx1, 0.0)
    dy = max(gy0 - ly1, ly0 - ly1, 0.0)
    dist = math.sqrt(dx * dx + dy * dy)

    lxc, lyc = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
    gxc, gyc = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
    vx, vy = lxc - gxc, lyc - gyc
    if dist == 0.0:
        rel = "inside_or_adjacent"
    elif abs(vy) >= abs(vx):
        rel = "above" if vy < 0 else "below"
    else:
        rel = "left" if vx < 0 else "right"
    return round(dist, 4), rel


def dp_align_y(n_lbl, cands):
    """Monotonic 1D DP alignment of n_lbl ordered labels to len(cands) ordered spatial clusters."""
    m = len(cands)
    if m < n_lbl or n_lbl == 0:
        return None
    # Cost: squared difference in normalized rank
    INF = 1e9
    dp = [[INF] * m for _ in range(n_lbl)]
    back = [[-1] * m for _ in range(n_lbl)]
    for j in range(m):
        r_l = 0.0 if n_lbl == 1 else 0.0
        r_c = j / max(1, m - 1)
        dp[0][j] = (r_l - r_c) ** 2
    for i in range(1, n_lbl):
        r_l = i / max(1, n_lbl - 1)
        best_prev = INF
        best_k = -1
        for j in range(i, m):
            if dp[i - 1][j - 1] < best_prev:
                best_prev = dp[i - 1][j - 1]
                best_k = j - 1
            r_c = j / max(1, m - 1)
            dp[i][j] = best_prev + (r_l - r_c) ** 2
            back[i][j] = best_k
    last_j = min(range(n_lbl - 1, m), key=lambda j: dp[n_lbl - 1][j])
    idxs = [0] * n_lbl
    cur = last_j
    for i in range(n_lbl - 1, -1, -1):
        idxs[i] = cur
        cur = back[i][cur]
    return idxs


def classify_opening_family(tok):
    if tok.startswith("ot"): return "ot"
    if tok.startswith("ok"): return "ok"
    if tok.startswith("ol"): return "ol"
    if tok.startswith("o"): return "o_other"
    return "non_o"


def perm_test_diff(a_vals, b_vals, n_perm=1000, seed=42):
    rng = random.Random(seed)
    ma, mb = sum(a_vals) / len(a_vals), sum(b_vals) / len(b_vals)
    diff = ma - mb
    comb = a_vals + b_vals
    na = len(a_vals)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(comb)
        d = (sum(comb[:na]) / na) - (sum(comb[na:]) / (len(comb) - na))
        if abs(d) >= abs(diff):
            ge += 1
    return round(ma, 4), round(mb, 4), round(diff, 4), round((ge + 1) / (n_perm + 1), 4)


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
        is_single_folio_page = bool(pdf_pages) and len(pdf_pages[0].get("folios", [])) == 1

        aligned_cands = None
        graphics = []
        align_status = "unaligned_foldout_or_missing"

        if is_single_folio_page:
            pnum = pdf_pages[0]["pdf1_page"]
            if pnum not in page_cache:
                page_cache[pnum] = segment_page_blind(doc, pnum)
            graphics, cands = page_cache[pnum]
            n_l = len(lbls)
            if len(cands) >= n_l and len(cands) <= max(n_l + 6, int(2.5 * n_l)) and graphics:
                idxs = dp_align_y(n_l, cands)
                if idxs is not None:
                    aligned_cands = [cands[j] for j in idxs]
                    align_status = "exact_count" if len(cands) == n_l else "dp_aligned"

        for i, lb in enumerate(lbls):
            toks = lb["tokens"]
            first_tok = toks[0]
            rec = {
                "folio": fol,
                "line": lb["line"],
                "Q": q,
                "H": h,
                "I": sec,
                "locus_type": lb["locus_type"],
                "seq_len": len(toks),
                "is_multiword": len(toks) >= 2,
                "first_tok": first_tok,
                "tlen_first": len(first_tok),
                "opening_family": classify_opening_family(first_tok),
                "is_init_o": first_tok.startswith("o"),
                "align_status": align_status,
                "coords_norm": None,
                "dist_nearest_graphic": None,
                "nearest_graphic_type": None,
                "nearest_graphic_pigmented": None,
                "rel_pos": None,
            }
            if aligned_cands is not None:
                c = aligned_cands[i]
                best_d, best_rel, best_g = 999.0, None, None
                for g in graphics:
                    d, rel = bbox_dist_and_relpos(c["bbox_norm"], g["bbox_norm"])
                    if d < best_d:
                        best_d, best_rel, best_g = d, rel, g
                if best_g is not None:
                    rec["coords_norm"] = c["bbox_norm"]
                    rec["dist_nearest_graphic"] = best_d
                    rec["nearest_graphic_type"] = best_g["type"]
                    rec["nearest_graphic_pigmented"] = best_g["is_pigmented"]
                    rec["rel_pos"] = best_rel
            db.append(rec)

    with open(OUT_DB, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)

    # PHASE 2: BLIND UNMASKING — Do opening families (o- vs non-o-, ot-/ok-) predict spatial/physical associations?
    aligned = [r for r in db if r["dist_nearest_graphic"] is not None]
    o_al = [r for r in aligned if r["is_init_o"]]
    no_al = [r for r in aligned if not r["is_init_o"]]

    img_tests = {
        "n_total_db": len(db),
        "n_aligned_image": len(aligned),
        "n_aligned_folios": len({r["folio"] for r in aligned}),
        "n_o_aligned": len(o_al),
        "n_non_o_aligned": len(no_al),
        "dist_nearest_graphic": perm_test_diff(
            [r["dist_nearest_graphic"] for r in o_al],
            [r["dist_nearest_graphic"] for r in no_al],
        ) if o_al and no_al else None,
        "large_drawing_pct": perm_test_diff(
            [100.0 if r["nearest_graphic_type"] == "large_drawing" else 0.0 for r in o_al],
            [100.0 if r["nearest_graphic_type"] == "large_drawing" else 0.0 for r in no_al],
        ) if o_al and no_al else None,
        "pigmented_graphic_pct": perm_test_diff(
            [100.0 if r["nearest_graphic_pigmented"] else 0.0 for r in o_al],
            [100.0 if r["nearest_graphic_pigmented"] else 0.0 for r in no_al],
        ) if o_al and no_al else None,
        "rel_pos_rates": {
            pos: perm_test_diff(
                [100.0 if r["rel_pos"] == pos else 0.0 for r in o_al],
                [100.0 if r["rel_pos"] == pos else 0.0 for r in no_al],
            )
            for pos in ("above", "below", "left", "right", "inside_or_adjacent")
        },
        "by_opening_family_aligned": {
            fam: {
                "n": len([r for r in aligned if r["opening_family"] == fam]),
                "mean_dist": round(sum(r["dist_nearest_graphic"] for r in aligned if r["opening_family"] == fam) / max(1, len([r for r in aligned if r["opening_family"] == fam])), 4),
                "large_drawing_pct": round(100 * sum(1 for r in aligned if r["opening_family"] == fam and r["nearest_graphic_type"] == "large_drawing") / max(1, len([r for r in aligned if r["opening_family"] == fam])), 1),
                "pigmented_pct": round(100 * sum(1 for r in aligned if r["opening_family"] == fam and r["nearest_graphic_pigmented"]) / max(1, len([r for r in aligned if r["opening_family"] == fam])), 1),
            }
            for fam in ("ot", "ok", "o_other", "ol", "non_o")
        },
    }

    # Test 2: ZL codicological locus-type across ALL 567 entries
    by_locus = {}
    for lt in sorted({r["locus_type"] for r in db}):
        sub = [r for r in db if r["locus_type"] == lt]
        by_locus[lt] = {
            "n": len(sub),
            "init_o_pct": round(100 * sum(1 for r in sub if r["is_init_o"]) / len(sub), 1),
            "ot_pct": round(100 * sum(1 for r in sub if r["opening_family"] == "ot") / len(sub), 1),
            "ok_pct": round(100 * sum(1 for r in sub if r["opening_family"] == "ok") / len(sub), 1),
            "multiword_pct": round(100 * sum(1 for r in sub if r["is_multiword"]) / len(sub), 1),
        }

    # Compare figure-attached (Lf, Ln, Ls, Lz) vs text/marginal (Lt, L0) across all entries & within hands
    fig_attached = [r for r in db if r["locus_type"] in ("Lf", "Ln", "Ls", "Lz")]
    txt_marginal = [r for r in db if r["locus_type"] in ("Lt", "L0")]
    locus_contrast = {
        "fig_vs_text_marginal_init_o": perm_test_diff(
            [100.0 if r["is_init_o"] else 0.0 for r in fig_attached],
            [100.0 if r["is_init_o"] else 0.0 for r in txt_marginal],
        ),
        "fig_vs_text_marginal_ot": perm_test_diff(
            [100.0 if r["opening_family"] == "ot" else 0.0 for r in fig_attached],
            [100.0 if r["opening_family"] == "ot" else 0.0 for r in txt_marginal],
        ),
        "fig_vs_text_marginal_ok": perm_test_diff(
            [100.0 if r["opening_family"] == "ok" else 0.0 for r in fig_attached],
            [100.0 if r["opening_family"] == "ok" else 0.0 for r in txt_marginal],
        ),
        "within_hand_fig_vs_text_marginal_o": {
            f"H{h}": perm_test_diff(
                [100.0 if r["is_init_o"] else 0.0 for r in fig_attached if r["H"] == h],
                [100.0 if r["is_init_o"] else 0.0 for r in txt_marginal if r["H"] == h],
            )
            for h in ("1", "2", "4")
            if any(r["H"] == h for r in fig_attached) and any(r["H"] == h for r in txt_marginal)
        },
    }

    res = {
        "image_spatial_tests": img_tests,
        "zl_locus_type_breakdown": by_locus,
        "zl_fig_vs_text_marginal_contrast": locus_contrast,
    }
    with open(OUT_RES, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== IMAGE SPATIAL TESTS (BLIND SEGMENTATION) ===")
    print(json.dumps(img_tests, indent=2))
    print("\n=== ZL LOCUS TYPE BREAKDOWN (ALL 567) ===")
    print(json.dumps(by_locus, indent=2))
    print("\n=== ZL FIGURE-ATTACHED vs TEXT/MARGINAL CONTRAST ===")
    print(json.dumps(locus_contrast, indent=2))


if __name__ == "__main__":
    main()
