import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
PDF_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/voynich-yale-beinecke-2026-highres-214p.pdf"
INDEX_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/folio_index.json"
OUT_DB = os.path.join(ROOT, "results", "m13d_clean_pigment_db.json")
AUDIT_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/m13d_audit"

import sys
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from exp_m12b_targeted_visual_units import (
    bbox_dist_and_relpos,
    cc_extract,
    classify_opening,
    dilate_bool,
    dp_align_y,
    parse_zl_labels,
)
from exp_m14_clean_vellum_segmentation import compute_strict_vellum_mask


def segment_pigment_only_vellum(doc, page_num_1idx, target_h=750):
    page = doc[page_num_1idx - 1]
    zoom = target_h / page.rect.height
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    H, W, _ = img.shape

    vellum_mask, gray, r, g, b = compute_strict_vellum_mask(img, margin_erode=16)
    if np.sum(vellum_mask) < 1000:
        return [], [], img

    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    vellum_med = float(np.median(gray[vellum_mask]))

    ink_mask = vellum_mask & (gray < max(55.0, vellum_med - 40.0))
    pigment_mask = vellum_mask & (sat >= 22) & (gray < vellum_med - 10.0)

    # STRICTLY PIGMENT-ONLY visual units (no unpigmented ink_large so prose blocks are NEVER included!)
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
        })
        for py, px in c["pts"]:
            draw_pixel_mask[py, px] = True

    rem_ink = ink_mask & (~draw_pixel_mask)
    merged = dilate_bool(rem_ink, rx=9, ry=1)
    t_comps = cc_extract(merged, min_area=14)
    text_clusters = [c for c in t_comps if 3 <= c["bh"] <= 34 and 4 <= c["bw"] <= int(0.85 * W)]

    wide = [c for c in text_clusters if c["bw"] >= 0.25 * W]
    label_cands = []
    for c in text_clusters:
        if c["bw"] >= 0.25 * W:
            continue
        near_wide = sum(
            1 for w in wide
            if abs(c["yc"] - w["yc"]) <= 28 and not (c["bbox"][2] < w["bbox"][0] or c["bbox"][0] > w["bbox"][2])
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
    return units, label_cands, img


def main():
    os.makedirs(AUDIT_DIR, exist_ok=True)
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
                page_cache[pnum] = segment_pigment_only_vellum(doc, pnum)
            units, cands, _ = page_cache[pnum]
            n_l = len(lbls)
            if units and n_l <= len(cands) <= max(n_l + 15, int(4.0 * n_l)):
                idxs = dp_align_y(n_l, cands)
                if idxs is not None:
                    aligned_cands = [cands[j] for j in idxs]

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
                "first_tok": first_tok, "tlen": len(first_tok),
                "opening_family": classify_opening(first_tok),
                "is_o_ot_ok": first_tok.startswith("o"),
                "is_ot_or_ok": first_tok.startswith(("ot", "ok")),
                "aligned": aligned_cands is not None,
                "dist_nearest_unit": None, "unit_type": None,
                "is_1to1_unit": None, "rel_pos": None,
                "coords_norm": None, "unit_bbox_norm": None,
            }
            if aligned_cands is not None:
                c, best_d, best_rel, best_u = temp_matches[i]
                cnt = unit_hit_counts[best_u["unit_id"]]
                rec["dist_nearest_unit"] = best_d
                rec["unit_type"] = best_u["type"]
                rec["is_1to1_unit"] = (cnt == 1)
                rec["rel_pos"] = best_rel
                rec["coords_norm"] = c["bbox_norm"]
                rec["unit_bbox_norm"] = best_u["bbox_norm"]
            db.append(rec)

    with open(OUT_DB, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)

    al = [r for r in db if r["aligned"] and not r["is_marginal_L0"]]
    disc = [r for r in al if r["unit_type"] == "discrete_unit"]
    body = [r for r in al if r["unit_type"] == "large_body"]
    # Also filter to "effectively associated" (dist <= 0.08)
    disc_assoc = [r for r in disc if r["dist_nearest_unit"] <= 0.08]
    body_assoc = [r for r in body if r["dist_nearest_unit"] <= 0.08]

    print(f"Aligned non-marginal: {len(al)} across {len({r['folio'] for r in al})} folios")
    print(f"Discrete units (all): {len(disc)} | (dist<=0.08): {len(disc_assoc)}")
    print(f"Large bodies (all): {len(body)} | (dist<=0.08): {len(body_assoc)}")

    # Build blind sample contact sheet (12 random discrete_assoc cases, NO morphology shown!)
    rng = random.Random(42)
    sample = rng.sample(disc_assoc, min(12, len(disc_assoc)))
    if sample:
        cols, rows = 4, 3
        sheet = Image.new("RGB", (cols * 224, rows * 224), (240, 240, 240))
        for k, r in enumerate(sample):
            pnum = idx_folios[r["folio"]]["pdf_pages"][0]["pdf1_page"]
            _, _, img = page_cache[pnum]
            H, W, _ = img.shape
            pil_img = Image.fromarray(img)
            lx0, ly0, lx1, ly1 = [int(v * s) for v, s in zip(r["coords_norm"], (W, H, W, H))]
            ux0, uy0, ux1, uy1 = [int(v * s) for v, s in zip(r["unit_bbox_norm"], (W, H, W, H))]
            cx0, cy0 = max(0, min(lx0, ux0) - 40), max(0, min(ly0, uy0) - 40)
            cx1, cy1 = min(W, max(lx1, ux1) + 40), min(H, max(ly1, uy1) + 40)
            crop = pil_img.crop((cx0, cy0, cx1, cy1)).copy()
            d = ImageDraw.Draw(crop)
            d.rectangle([lx0 - cx0, ly0 - cy0, lx1 - cx0, ly1 - cy0], outline=(0, 200, 0), width=2)
            d.rectangle([ux0 - cx0, uy0 - cy0, ux1 - cx0, uy1 - cy0], outline=(0, 80, 255), width=2)
            thumb = crop.resize((220, 220), Image.Resampling.BILINEAR)
            dt = ImageDraw.Draw(thumb)
            dt.rectangle([0, 0, 220, 18], fill=(255, 255, 255))
            dt.text((4, 3), f"s_{k+1:02d} | {r['folio']}.{r['line']} | d={r['dist_nearest_unit']}", fill=(0, 0, 0))
            rr, cc = divmod(k, cols)
            sheet.paste(thumb, (cc * 224 + 2, rr * 224 + 2))
        out_sheet = os.path.join(AUDIT_DIR, "m13d_blind_sample.png")
        sheet.save(out_sheet)
        print("Saved blind sample sheet:", out_sheet)


if __name__ == "__main__":
    main()
