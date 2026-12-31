import csv
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(ROOT, "comparative_corpus")
META_DIR = os.path.join(CORPUS_DIR, "metadata")
SAMPLES_DIR = os.path.join(CORPUS_DIR, "samples")
ANN_DIR = os.path.join(CORPUS_DIR, "annotations")


def norm_lbl(s):
    s = s.strip().lower()
    s = re.sub(r"^f\.?\s*", "", s)
    return s


def main():
    os.makedirs(ANN_DIR, exist_ok=True)
    with open(os.path.join(META_DIR, "canvases.csv"), newline="", encoding="utf-8") as f:
        canvases = list(csv.DictReader(f))

    by_ms = {}
    for c in canvases:
        by_ms.setdefault(c["manuscript_id"], []).append(c)

    # Define stratified folio selections matching sample_inventory.csv
    strata = [
        ("BL_EGERTON_747", "Tractatus_de_herbis_1r_106v", lambda lbl: bool(re.match(r"^(?:[1-9]|[1-9]\d|10[0-6])[rv]$", norm_lbl(lbl))), 30),
        ("BL_EGERTON_747", "Plant_images_106v_109r", lambda lbl: norm_lbl(lbl) in {"106v", "107r", "107v", "108r", "108v", "109r"}, 10),
        ("TRIN_O_9_10", "Diagrams_75v_76r", lambda lbl: norm_lbl(lbl) in {"75v", "76r"}, 10),
        ("TRIN_O_9_10", "Herbal_lapidary_89r_113r", lambda lbl: bool(re.match(r"^(?:89|9\d|10\d|11[0-3])[rv]$", norm_lbl(lbl))), 30),
        ("CUL_KK_6_33", "Part2_astro_tables_1_1r_14v", lambda lbl: bool(re.match(r"^1:(?:[1-9]|1[0-4])[rv]$", norm_lbl(lbl))), 30),
        ("CUL_KK_6_33", "Part3_recipes_2_1r_10v", lambda lbl: bool(re.match(r"^2:(?:[1-9]|10)[rv]$", norm_lbl(lbl))), 20),
        ("CUL_KK_6_33", "Part3_numbered_recipes_2_29r_onward", lambda lbl: bool(re.match(r"^2:(?:29|[3-9]\d)[rv]$", norm_lbl(lbl))), 30),
        ("CUL_EE_1_15", "Mixed_leaf_11r", lambda lbl: norm_lbl(lbl) == "11r", 5),
        ("CUL_EE_1_15", "Control_recipes_1r_50v", lambda lbl: bool(re.match(r"^(?:[1-4]?\d|50)[rv]$", norm_lbl(lbl))), 30),
        ("CUL_EE_6_41", "Control_medical_1r_50v", lambda lbl: bool(re.match(r"^(?:[1-4]?\d|50)[rv]$", norm_lbl(lbl))), 30),
        ("CUL_DD_6_9", "Control_recipes_1r_50v", lambda lbl: bool(re.match(r"^(?:[1-4]?\d|50)[rv]$", norm_lbl(lbl))), 30),
    ]

    resolved = []
    coding_rows = []
    for ms_id, stratum, pred, limit in strata:
        cands = [c for c in by_ms.get(ms_id, []) if pred(c["label"])]
        if len(cands) > limit:
            step = len(cands) / limit
            chosen = [cands[int(i * step)] for i in range(limit)]
        else:
            chosen = cands
        for c in chosen:
            resolved.append({
                "manuscript_id": ms_id,
                "stratum": stratum,
                "canvas_index": c["canvas_index"],
                "label": c["label"],
                "width": c["width"],
                "height": c["height"],
                "image_url": c["image_url"],
                "image_service_id": c["image_service_id"],
            })
            coding_rows.append({
                "manuscript_id": ms_id,
                "stratum": stratum,
                "folio": c["label"],
                "canvas_index": c["canvas_index"],
                "item_id": f"{ms_id}_{c['canvas_index']}_01",
                "unit_type": "",
                "boundary_signal": "",
                "opening_position": "",
                "body_form": "",
                "text_image_relation": "",
                "image_unit_count": "",
                "codicological_context": "",
                "confidence": "",
            })

    res_path = os.path.join(SAMPLES_DIR, "resolved_sample_canvases.csv")
    with open(res_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["manuscript_id", "stratum", "canvas_index", "label", "width", "height", "image_url", "image_service_id"])
        w.writeheader()
        w.writerows(resolved)

    code_path = os.path.join(ANN_DIR, "protocol_v0.1_coding_sheet.csv")
    with open(code_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "manuscript_id", "stratum", "folio", "canvas_index", "item_id",
            "unit_type", "boundary_signal", "opening_position", "body_form",
            "text_image_relation", "image_unit_count", "codicological_context", "confidence"
        ])
        w.writeheader()
        w.writerows(coding_rows)

    print("Resolved sample canvases:", len(resolved))
    from collections import Counter
    for (ms, st), cnt in Counter((r["manuscript_id"], r["stratum"]) for r in resolved).items():
        print(f"  {ms:16s} | {st:38s} | n={cnt}")


if __name__ == "__main__":
    main()
