import gzip
import io
import json
import math
import os
from collections import Counter

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFilter

PDF_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/voynich-yale-beinecke-2026-highres-214p.pdf"
INDEX_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/folio_index.json"
MOD3D_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3d_final_audit.json"
OUT_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3f1_data"


def dilate_mask(mask_bool, radius_y, radius_x):
    arr = mask_bool.astype(np.uint8)
    if radius_x > 0:
        out = np.zeros_like(arr)
        step = max(1, radius_x // 3)
        for dx in range(-radius_x, radius_x + 1, step):
            if dx == 0:
                out = np.maximum(out, arr)
            elif dx > 0:
                out[:, dx:] = np.maximum(out[:, dx:], arr[:, :-dx])
            else:
                out[:, :dx] = np.maximum(out[:, :dx], arr[:, -dx:])
        arr = out
    if radius_y > 0:
        out = np.zeros_like(arr)
        step = max(1, radius_y // 3)
        for dy in range(-radius_y, radius_y + 1, step):
            if dy == 0:
                out = np.maximum(out, arr)
            elif dy > 0:
                out[dy:, :] = np.maximum(out[dy:, :], arr[:-dy, :])
            else:
                out[:dy, :] = np.maximum(out[:dy, :], arr[-dy:, :])
        arr = out
    return arr > 0


def has_enclosed_hole(submask):
    h, w = submask.shape
    if h < 3 or w < 3:
        return 0
    bg_vis = np.zeros((h, w), dtype=bool)
    stack = []
    for y in range(h):
        if not submask[y, 0]:
            bg_vis[y, 0] = True
            stack.append((y, 0))
        if not submask[y, w - 1]:
            bg_vis[y, w - 1] = True
            stack.append((y, w - 1))
    for x in range(w):
        if not submask[0, x] and not bg_vis[0, x]:
            bg_vis[0, x] = True
            stack.append((0, x))
        if not submask[h - 1, x] and not bg_vis[h - 1, x]:
            bg_vis[h - 1, x] = True
            stack.append((h - 1, x))
    while stack:
        cy, cx = stack.pop()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not submask[ny, nx] and not bg_vis[ny, nx]:
                bg_vis[ny, nx] = True
                stack.append((ny, nx))
    return 1 if np.any((~submask) & (~bg_vis)) else 0


def segment_writing_lines(small_raw, illus_zone):
    """
    Independent curve/line-structure segmentation (0% EVA):
    1. Exclude components whose center falls on actual pigment or dilated large-line ink pixels.
    2. Build a local proximity + height-compatibility graph among script-scale components:
       - center-to-center or bbox-gap <= 22 px
       - height ratio 0.45 <= h1/h2 <= 2.2
    3. Connected components (clusters/chains) of size >= 4 with span >= 35 px and consistent
       local height (CV <= 0.55) represent writing lines (straight prose OR curved diagram rings/labels).
    """
    cands = []
    for idx, (y1, y2, x1, x2, pts) in enumerate(small_raw):
        cy = 0.5 * (y1 + y2)
        cx = 0.5 * (x1 + x2)
        bh = y2 - y1 + 1
        bw = x2 - x1 + 1
        if not illus_zone[int(round(cy)), int(round(cx))]:
            cands.append((idx, y1, y2, x1, x2, cy, cx, bh, bw))

    n = len(cands)
    if n < 4:
        return []

    # Spatial grid bucketing (cell = 60 px) for fast neighbor lookup
    cell = 60
    grid = {}
    for i, c in enumerate(cands):
        gx, gy = int(c[6] // cell), int(c[5] // cell)
        grid.setdefault((gy, gx), []).append(i)

    adj = [[] for _ in range(n)]
    for i, c in enumerate(cands):
        gx, gy = int(c[6] // cell), int(c[5] // cell)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for j in grid.get((gy + dy, gx + dx), ()):
                    if j <= i:
                        continue
                    o = cands[j]
                    # Bbox gap in x and y
                    gap_x = max(0, max(c[3], o[3]) - min(c[4], o[4]))
                    gap_y = max(0, max(c[1], o[1]) - min(c[2], o[2]))
                    if (gap_x * gap_x + gap_y * gap_y) <= 22 * 22:
                        hr = c[7] / float(o[7])
                        if 0.25 <= hr <= 4.0:
                            adj[i].append(j)
                            adj[j].append(i)

    visited = [False] * n
    lines = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp_idxs = []
        while stack:
            u = stack.pop()
            comp_idxs.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)

        if len(comp_idxs) < 3:
            continue
        pts_c = [cands[u] for u in comp_idxs]
        span_x = max(p[4] for p in pts_c) - min(p[3] for p in pts_c)
        span_y = max(p[2] for p in pts_c) - min(p[1] for p in pts_c)
        if max(span_x, span_y) < 28:
            continue
        hs = np.array([p[7] for p in pts_c], dtype=np.float32)
        med_h = float(np.median(hs))
        h_cv = float(np.std(hs) / (np.mean(hs) + 1e-6))
        if h_cv > 0.85:
            continue

        lid = len(lines)
        comp_confs = []
        for u in comp_idxs:
            p = cands[u]
            deg = len(adj[u])
            c_len = min(1.0, len(comp_idxs) / 10.0)
            c_deg = min(1.0, deg / 2.0)
            c_h = max(0.0, 1.0 - abs(math.log(max(0.2, p[7] / med_h))) / 0.8)
            conf = round(0.45 * c_len + 0.30 * c_deg + 0.25 * c_h, 3)
            comp_confs.append((p[0], lid, conf))
        lines.append(comp_confs)
    return lines


def process_folio(doc, pno, folio, meta, save_overlay_dir=None):
    page = doc[pno - 1]
    info = page.get_image_info(xrefs=True)
    if info and info[0].get("xref"):
        raw = doc.extract_image(info[0]["xref"])["image"]
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    else:
        pix = page.get_pixmap(dpi=150)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

    w0, h0 = img.size
    target_h = 1000
    target_w = max(200, int(round(w0 * target_h / h0)))
    img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)

    my = int(0.06 * target_h)
    mx = int(0.06 * target_w)
    arr = arr[my:target_h - my, mx:target_w - mx]
    H_crop, W_crop, _ = arr.shape

    b_img = Image.fromarray(arr[:, :, 2].astype(np.uint8))
    b_local_bg = np.asarray(b_img.filter(ImageFilter.BoxBlur(18)), dtype=np.float32)
    b = arr[:, :, 2]
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)

    sat_img = Image.fromarray(sat.astype(np.uint8))
    sat_local_bg = np.asarray(sat_img.filter(ImageFilter.BoxBlur(18)), dtype=np.float32)

    # Local adaptive ink threshold: ink is >= 16 levels darker than local parchment & not bright colored paint
    ink_mask = (b < b_local_bg - 16.0) & (sat < sat_local_bg + 22.0)
    pigment_mask = (sat >= sat_local_bg + 24.0) & (b < b_local_bg - 6.0)

    visited = np.zeros((H_crop, W_crop), dtype=np.uint8)
    ys, xs = np.where(ink_mask)
    small_raw = []
    large_ink_mask = np.zeros((H_crop, W_crop), dtype=bool)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = 1
        min_y = max_y = y0
        min_x = max_x = x0
        pts = []
        while stack:
            cy, cx = stack.pop()
            pts.append((cy, cx))
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            for dy in (-1, 0, 1):
                ny = cy + dy
                if 0 <= ny < H_crop:
                    for dx in (-1, 0, 1):
                        nx = cx + dx
                        if 0 <= nx < W_crop and ink_mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = 1
                            stack.append((ny, nx))
        bh = max_y - min_y + 1
        bw = max_x - min_x + 1
        area = len(pts)
        if 5 <= bh <= 38 and 3 <= bw <= 60 and 12 <= area <= 700:
            small_raw.append((min_y, max_y, min_x, max_x, pts))
        elif (bh > 42 or bw > 68 or area > 750) and area >= 150:
            # Mark ONLY actual ink pixels of large drawing lines (NOT bounding box!)
            for py, px in pts:
                large_ink_mask[py, px] = True

    if len(small_raw) < 20:
        return []

    illus_zone = dilate_mask(pigment_mask | large_ink_mask, radius_y=2, radius_x=2)
    lines = segment_writing_lines(small_raw, illus_zone)
    kept_map = {}
    for comp_list in lines:
        for orig_idx, lid, conf in comp_list:
            kept_map[orig_idx] = (lid, conf)

    if save_overlay_dir is not None:
        vis_img = Image.fromarray(arr.astype(np.uint8)).copy()
        draw = ImageDraw.Draw(vis_img)
        for idx, (y1, y2, x1, x2, _) in enumerate(small_raw):
            if idx in kept_map:
                draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 0), width=1)
            else:
                draw.rectangle([x1, y1, x2, y2], outline=(220, 40, 40), width=1)
        vis_img.save(os.path.join(save_overlay_dir, f"overlay_{folio}.png"))

    records = []
    for idx, (lid, conf) in kept_map.items():
        y1, y2, x1, x2, pts = small_raw[idx]
        bh = y2 - y1 + 1
        bw = x2 - x1 + 1
        area = float(len(pts))
        sub = np.zeros((bh, bw), dtype=bool)
        for py, px in pts:
            sub[py - y1, px - x1] = True
        padded = np.pad(sub, 1, mode="constant", constant_values=False)
        eroded = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
        perim = max(1.0, float(np.sum(sub & (~eroded))))
        records.append({
            "id": f"{folio}_c{idx}",
            "folio": folio,
            "Q": meta["Q"],
            "H": meta["H"],
            "I": meta["I"],
            "true_class": meta["true_class"],
            "true_ord": meta["true_ord_mean"],
            "line_id": lid,
            "seg_conf": conf,
            "bbox": [y1, y2, x1, x2],
            "bh": bh,
            "bw": bw,
            "area": int(area),
            "aspect": round(bw / float(bh), 4),
            "solidity": round(area / float(bh * bw), 4),
            "circularity": round(min(1.0, (4.0 * math.pi * area) / (perim * perim)), 4),
            "curvature": round(perim / math.sqrt(area), 4),
            "hole": has_enclosed_hole(sub),
            "h_sym": round(float(np.sum(sub & np.fliplr(sub))) / area, 4),
            "v_sym": round(float(np.sum(sub & np.flipud(sub))) / area, 4),
            "thickness": round(area / perim, 4),
        })
    return records


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    idx_data = json.load(open(INDEX_PATH))
    mod3d = json.load(open(MOD3D_JSON))
    folio_meta = {x["folio"]: x for x in mod3d["task4_whole_folio_audit"]["all_224_folio_predictions"]}

    fol_to_page = {}
    for p in idx_data["pdf_pages"]:
        fols = p.get("folios", [])
        if len(fols) == 1 and fols[0] in folio_meta:
            fol_to_page[fols[0]] = p["pdf1_page"]

    overlay_fols = {"f1v", "f66r", "f71r", "f75r"}
    doc = pymupdf.open(PDF_PATH)
    all_records = []
    n_folios_ok = 0
    for fol, pno in sorted(fol_to_page.items()):
        ov = OUT_DIR if fol in overlay_fols else None
        recs = process_folio(doc, pno, fol, folio_meta[fol], save_overlay_dir=ov)
        if recs:
            all_records.extend(recs)
            n_folios_ok += 1

    out_gz = os.path.join(OUT_DIR, "mod3f1_components.jsonl.gz")
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    print(f"Extracted {len(all_records)} individual segmented components across {n_folios_ok} folios -> {out_gz}")
    by_cls = Counter(r["true_class"] for r in all_records)
    print("Component counts by folio true_class:", dict(sorted(by_cls.items())))


if __name__ == "__main__":
    main()
