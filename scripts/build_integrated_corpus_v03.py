import csv
import json
import os
import re
import urllib.request
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IIIF_DIR = os.path.join(ROOT, "comparative_corpus", "iiif_v03")
SCRATCH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch"
IMG_DIR = os.path.join(SCRATCH, "v03_samples")
SHEET_DIR = os.path.join(SCRATCH, "v03_contact_sheets")
INV_CSV = os.path.join(ROOT, "comparative_corpus", "samples", "v03_integrated_inventory.csv")

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(SHEET_DIR, exist_ok=True)

TARGETS = {
    "UPENN_DIOSCORIDES": [
        ("1r", "prologue_treatise"),
        ("2r", "index_or_list"),
        ("10r", "botanical_unit"),
        ("20r", "botanical_unit"),
        ("50r", "botanical_unit"),
        ("80r", "botanical_unit"),
    ],
    "OXF_ST_JOHNS_17": [
        ("fol. 7v", "cosmological_wheel"),
        ("fol. 13r", "elements_diagram"),
        ("fol. 37v", "computus_rota_or_table"),
        ("fol. 39r", "computus_rota_or_table"),
        ("fol. 40v", "wind_rota_diagram"),
        ("fol. 175r", "medical_recipes"),
    ],
    "BAV_PAL_LAT_1452": [
        ("3r", "computus_treatise"),
        ("55r", "quadrant_diagram"),
        ("98v", "kalendarium_table"),
        ("127v", "bloodletting_diagram"),
        ("185r", "rota_annorum"),
        ("185v", "rota_lunationum"),
    ],
    "OXF_ASHMOLE_399": [
        ("fol. 1r", "treatise_opening"),
        ("fol. 18v", "anatomical_diagram"),
        ("fol. 19r", "anatomical_diagram"),
        ("fol. 21r", "anatomical_diagram"),
        ("fol. 24r", "anatomical_diagram"),
        ("fol. 33r", "practica_recipes"),
    ],
    "CAM_CAIUS_190_223": [
        ("2r", "anatomical_diagram"),
        ("3r", "anatomical_diagram"),
        ("5v", "anatomical_diagram"),
        ("6r", "anatomical_diagram"),
        ("10r", "treatise_recipes"),
        ("43v", "colophon_index"),
    ],
}


def get_label(c):
    lbl = c.get("label", "")
    if isinstance(lbl, dict):
        for v in lbl.values():
            if isinstance(v, list) and v:
                return str(v[0])
        return str(lbl)
    return str(lbl)


def get_image_url(c, width=900):
    # IIIF v2
    imgs = c.get("images", [])
    if imgs:
        res = imgs[0].get("resource", {})
        svc = res.get("service", {})
        if isinstance(svc, list) and svc:
            svc = svc[0]
        sid = svc.get("@id") or svc.get("id")
        if sid:
            return f"{sid.rstrip('/')}/full/{width},/0/default.jpg"
        return res.get("@id") or res.get("id")
    # IIIF v3
    items = c.get("items", [])
    if items:
        annos = items[0].get("items", [])
        if annos:
            body = annos[0].get("body", {})
            svc = body.get("service", [])
            if isinstance(svc, list) and svc:
                sid = svc[0].get("id") or svc[0].get("@id")
                if sid:
                    return f"{sid.rstrip('/')}/full/{width},/0/default.jpg"
            return body.get("id") or body.get("@id")
    return None


def find_canvas(canvases, target_lbl):
    # Exact match first (preferring later match if duplicate 1r in Pal.lat.1452? Wait: in Pal.lat.1452 1r,1v,2r,2v,1r,1v...)
    matches = []
    for idx, c in enumerate(canvases):
        lbl = get_label(c).strip()
        if lbl.lower() == target_lbl.lower():
            matches.append((idx, lbl, c))
    if matches:
        return matches[-1]
    # Substring fallback
    for idx, c in enumerate(canvases):
        lbl = get_label(c).strip()
        if target_lbl.lower() in lbl.lower():
            return (idx, lbl, c)
    return None


def main():
    rows = []
    for ms_id, targets in TARGETS.items():
        mpath = os.path.join(IIIF_DIR, f"{ms_id}.json")
        d = json.load(open(mpath, encoding="utf-8"))
        canvases = d.get("sequences", [{}])[0].get("canvases", []) or d.get("items", [])
        ms_imgs = []
        for t_lbl, role in targets:
            found = find_canvas(canvases, t_lbl)
            if not found:
                print(f"MISSING {ms_id} {t_lbl}")
                continue
            idx, lbl, c = found
            url = get_image_url(c, width=900)
            safe_lbl = re.sub(r"[^A-Za-z0-9_.-]+", "_", lbl)
            fname = f"{ms_id}_{idx}_{safe_lbl}.jpg"
            fpath = os.path.join(IMG_DIR, fname)
            if url and not os.path.exists(fpath):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=20) as r:
                        open(fpath, "wb").write(r.read())
                except Exception as e:
                    print(f"ERR downloading {ms_id} {lbl} ({url}): {e}")
                    fpath = ""
            rows.append({
                "manuscript_id": ms_id,
                "folio": lbl,
                "canvas_index": idx,
                "expected_role": role,
                "image_url": url or "",
                "local_image": fpath,
            })
            if fpath and os.path.exists(fpath):
                ms_imgs.append((lbl, role, fpath))

        # Build 3x2 contact sheet for this manuscript
        if ms_imgs:
            tw, th = 500, 680
            sheet = Image.new("RGB", (tw * 3, th * 2), (245, 245, 245))
            draw = ImageDraw.Draw(sheet)
            for i, (lbl, role, fp) in enumerate(ms_imgs[:6]):
                col = i % 3
                row_i = i // 3
                x0, y0 = col * tw, row_i * th
                try:
                    im = Image.open(fp).convert("RGB")
                    im.thumbnail((tw - 20, th - 50))
                    sheet.paste(im, (x0 + 10, y0 + 35))
                except Exception as e:
                    print("IMG ERR", fp, e)
                draw.text((x0 + 12, y0 + 10), f"{ms_id} | {lbl} ({role})", fill=(20, 20, 20))
            spath = os.path.join(SHEET_DIR, f"{ms_id}_sheet.jpg")
            sheet.save(spath, quality=85)
            print(f"Saved contact sheet {spath} ({len(ms_imgs)} images)")

    with open(INV_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["manuscript_id", "folio", "canvas_index", "expected_role", "image_url", "local_image"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved inventory {INV_CSV} ({len(rows)} folios)")


if __name__ == "__main__":
    main()
