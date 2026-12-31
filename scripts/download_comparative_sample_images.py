import csv
import os
import urllib.request
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESOLVED_CSV = os.path.join(ROOT, "comparative_corpus", "samples", "resolved_sample_canvases.csv")
OUT_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/comparative_images"
OUT_MANIFEST = os.path.join(ROOT, "comparative_corpus", "samples", "downloaded_sample_images.csv")

QUOTAS = {
    ("BL_EGERTON_747", "Plant_images_106v_109r"): 6,
    ("BL_EGERTON_747", "Tractatus_de_herbis_1r_106v"): 12,
    ("TRIN_O_9_10", "Diagrams_75v_76r"): 2,
    ("TRIN_O_9_10", "Herbal_lapidary_89r_113r"): 12,
    ("CUL_KK_6_33", "Part2_astro_tables_1_1r_14v"): 6,
    ("CUL_KK_6_33", "Part3_recipes_2_1r_10v"): 3,
    ("CUL_KK_6_33", "Part3_numbered_recipes_2_29r_onward"): 3,
    ("CUL_EE_1_15", "Mixed_leaf_11r"): 1,
    ("CUL_EE_1_15", "Control_recipes_1r_50v"): 4,
    ("CUL_EE_6_41", "Control_medical_1r_50v"): 4,
    ("CUL_DD_6_9", "Control_recipes_1r_50v"): 4,
}


def iiif_800_url(row):
    svc = row["image_service_id"].strip().rstrip("/")
    if svc:
        return f"{svc}/full/800,/0/default.jpg"
    return row["image_url"].strip()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(RESOLVED_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_stratum = defaultdict(list)
    for r in rows:
        by_stratum[(r["manuscript_id"], r["stratum"])].append(r)

    downloaded = []
    for key, q in QUOTAS.items():
        cands = by_stratum.get(key, [])
        if len(cands) > q:
            step = len(cands) / q
            chosen = [cands[int(i * step)] for i in range(q)]
        else:
            chosen = cands

        for r in chosen:
            url = iiif_800_url(r)
            safe_lbl = r["label"].replace(" ", "_").replace(":", "_").replace("/", "_")
            fname = f"{r['manuscript_id']}_{r['canvas_index']}_{safe_lbl}.jpg"
            fpath = os.path.join(OUT_DIR, fname)
            status = "cached"
            if not os.path.exists(fpath) or os.path.getsize(fpath) < 1000:
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "VoynichComparativeCorpus/0.2"})
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        data = resp.read()
                    with open(fpath, "wb") as out:
                        out.write(data)
                    status = f"http_{resp.status}"
                except Exception as e:
                    # Fallback to direct image_url if 800px IIIF region fails
                    try:
                        req2 = urllib.request.Request(r["image_url"], headers={"User-Agent": "VoynichComparativeCorpus/0.2"})
                        with urllib.request.urlopen(req2, timeout=15) as resp2:
                            data2 = resp2.read()
                        with open(fpath, "wb") as out:
                            out.write(data2)
                        status = f"fallback_http_{resp2.status}"
                    except Exception as e2:
                        status = f"error:{type(e2).__name__}"
            downloaded.append({
                "manuscript_id": r["manuscript_id"],
                "stratum": r["stratum"],
                "canvas_index": r["canvas_index"],
                "label": r["label"],
                "local_path": fpath,
                "source_url": url,
                "status": status,
            })

    with open(OUT_MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["manuscript_id", "stratum", "canvas_index", "label", "local_path", "source_url", "status"])
        w.writeheader()
        w.writerows(downloaded)

    ok = sum(1 for d in downloaded if not d["status"].startswith("error"))
    print(f"Downloaded/cached: {ok}/{len(downloaded)} images to {OUT_DIR}")


if __name__ == "__main__":
    main()
