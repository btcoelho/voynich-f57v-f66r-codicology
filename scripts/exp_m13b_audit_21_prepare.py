import json
import os
import re
from collections import defaultdict

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "results", "m12b_visual_units_db.json")
PDF_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/voynich-yale-beinecke-2026-highres-214p.pdf"
INDEX_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/folio_index.json"
OUT_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/m13_21_audit"
BLIND_META = os.path.join(OUT_DIR, "blind_21_cases.json")

# Import blind segmentation from exp_m12b_targeted_visual_units
import sys
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from exp_m12b_targeted_visual_units import (
    bbox_dist_and_relpos,
    dp_align_y,
    parse_zl_labels,
    segment_discrete_units_and_labels,
)

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(DB_PATH) as f:
        db = json.load(f)

    target_keys = {
        (r["folio"], r["line"])
        for r in db
        if r["aligned"] and not r["is_marginal_L0"] and r["unit_type"] == "discrete_unit"
    }
    print("Target discrete_unit cases:", len(target_keys))

    _, fol_labels = parse_zl_labels(ZL_PATH)
    with open(INDEX_PATH) as f:
        idx_folios = json.load(f)["folios"]
    doc = pymupdf.open(PDF_PATH)

    cases = []
    target_folios = sorted({f for f, _ in target_keys})
    for fol in target_folios:
        pnum = idx_folios[fol]["pdf_pages"][0]["pdf1_page"]
        units, cands = segment_discrete_units_and_labels(doc, pnum, target_h=750)
        lbls = fol_labels[fol]
        idxs = dp_align_y(len(lbls), cands)

        # Render full page at 750h for clean cropping
        page = doc[pnum - 1]
        zoom = 750 / page.rect.height
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        W, H = pil_img.size

        for i, lb in enumerate(lbls):
            if (fol, lb["line"]) not in target_keys:
                continue
            c = cands[idxs[i]]
            best_d, best_rel, best_u = 999.0, None, None
            for u in units:
                d, rel = bbox_dist_and_relpos(c["bbox_norm"], u["bbox_norm"])
                if d < best_d:
                    best_d, best_rel, best_u = d, rel, u

            # Compute crop union bbox around label (green) and nearest unit (blue) + margin
            lx0, ly0, lx1, ly1 = [int(v * s) for v, s in zip(c["bbox_norm"], (W, H, W, H))]
            ux0, uy0, ux1, uy1 = [int(v * s) for v, s in zip(best_u["bbox_norm"], (W, H, W, H))]
            cx0 = max(0, min(lx0, ux0) - 45)
            cy0 = max(0, min(ly0, uy0) - 45)
            cx1 = min(W, max(lx1, ux1) + 45)
            cy1 = min(H, max(ly1, uy1) + 45)

            crop = pil_img.crop((cx0, cy0, cx1, cy1)).copy()
            draw = ImageDraw.Draw(crop)
            # Green box = label cluster, Blue box = nearest visual unit
            draw.rectangle([lx0 - cx0, ly0 - cy0, lx1 - cx0, ly1 - cy0], outline=(0, 200, 0), width=2)
            draw.rectangle([ux0 - cx0, uy0 - cy0, ux1 - cx0, uy1 - cy0], outline=(0, 80, 255), width=2)

            cid = f"case_{len(cases) + 1:02d}"
            crop_thumb = crop.resize((220, 220), Image.Resampling.BILINEAR)
            d_lbl = ImageDraw.Draw(crop_thumb)
            d_lbl.rectangle([0, 0, 220, 18], fill=(255, 255, 255))
            d_lbl.text((4, 3), f"{cid} | {fol}.{lb['line']} | {lb['locus_type']}", fill=(0, 0, 0))
            crop_path = os.path.join(OUT_DIR, f"{cid}.png")
            crop_thumb.save(crop_path)

            cases.append({
                "case_id": cid,
                "folio": fol,
                "line": lb["line"],
                "locus_type": lb["locus_type"],
                "dist": best_d,
                "rel_pos": best_rel,
                "unit_area_norm": best_u["area_norm"],
                "crop_path": crop_path,
            })

    # Build 2 contact sheets (12 + 9)
    for sheet_idx, start in enumerate((0, 12), start=1):
        chunk = cases[start:start + 12]
        cols, rows = 4, 3
        sheet = Image.new("RGB", (cols * 224, rows * 224), (240, 240, 240))
        for k, rec in enumerate(chunk):
            im = Image.open(rec["crop_path"])
            r, c_i = divmod(k, cols)
            sheet.paste(im, (c_i * 224 + 2, r * 224 + 2))
        sheet_path = os.path.join(OUT_DIR, f"audit_sheet_{sheet_idx}.png")
        sheet.save(sheet_path)
        print("Saved", sheet_path)

    with open(BLIND_META, "w") as f:
        json.dump(cases, f, indent=2)
    for c in cases:
        print(f"{c['case_id']} | {c['folio']}.{c['line']} | {c['locus_type']} | d={c['dist']} | area={c['unit_area_norm']} | {c['rel_pos']}")


if __name__ == "__main__":
    main()
