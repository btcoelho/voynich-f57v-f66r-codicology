import csv
import json
import math
import os
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
INV_V03 = os.path.join(ROOT, "comparative_corpus", "samples", "v03_integrated_inventory.csv")
OUT_CSV = os.path.join(ROOT, "comparative_corpus", "annotations", "protocol_v0.3_integrated_coding_sheet.csv")
OUT_JSON = os.path.join(ROOT, "results", "m18_integrated_traditions_comparison.json")

# Visually audited coding for the 30 folios of v0.3 (inspected across all 5 contact sheets)
V03_AUDIT = {
    # 1. UPENN_DIOSCORIDES (Dioscorides Tradition)
    ("UPENN_DIOSCORIDES", "1r"): ("dioscorides", "plant_plate", "blank_space", "label_sequence", "inside_figure", "no", "no", "short_labels", "Full-page botanical drawings with short red/black labels; no prose"),
    ("UPENN_DIOSCORIDES", "2r"): ("dioscorides", "plant_plate", "blank_space", "label_sequence", "inside_figure", "no", "no", "short_labels", "Botanical drawing with short labels + top note; no prose"),
    ("UPENN_DIOSCORIDES", "10r"): ("dioscorides", "plant_plate", "blank_space", "label_sequence", "inside_figure", "no", "no", "short_labels", "Botanical drawings with short red labels; no prose"),
    ("UPENN_DIOSCORIDES", "20r"): ("dioscorides", "index_list", "rubric", "list", "unrelated", "no", "no", "short_labels", "Numbered index list (195-219) with red numbers; no illustrations"),
    ("UPENN_DIOSCORIDES", "39 [=50r]"): ("dioscorides", "herbal_prose", "initial", "prose", "unrelated", "no", "no", "none", "Numbered herbal prose chapters (146-147) with large red initials; no figures"),
    ("UPENN_DIOSCORIDES", "107 [=80r]"): ("dioscorides", "herbal_prose", "initial", "prose", "unrelated", "no", "no", "none", "Numbered herbal prose chapters (196, 297-300) with large red initials; no figures"),

    # 2. OXF_ST_JOHNS_17 (Astronomical & Cosmological Tradition - Thorney Computus)
    ("OXF_ST_JOHNS_17", "fol. 7v"): ("astro_cosmo", "cosmological_wheel", "colour", "mixed_diagram_prose", "inside_figure", "yes", "yes", "mixed_ring_labels_and_blocks", "Byrhtferth diagram: circular/diamond rings with multi-word labels and short prose blocks"),
    ("OXF_ST_JOHNS_17", "fol. 13r"): ("astro_cosmo", "treatise_plus_diagram", "initial", "mixed_diagram_prose", "integrated", "yes", "no", "short_labels", "Prose treatise + connected circular schematic diagram on same page"),
    ("OXF_ST_JOHNS_17", "fol. 37v"): ("astro_cosmo", "planetary_rota_in_prose", "colour", "mixed_diagram_prose", "inside_figure", "yes", "yes", "continuous_circular_text", "Concentric planetary rota with continuous circular text embedded in prose treatise"),
    ("OXF_ST_JOHNS_17", "fol. 39r"): ("astro_cosmo", "treatise_plus_diagram", "initial", "mixed_diagram_prose", "integrated", "yes", "yes", "short_labels", "Prose treatise + circular spheres diagram at bottom"),
    ("OXF_ST_JOHNS_17", "fol. 40v"): ("astro_cosmo", "wind_rota_plus_lists", "colour", "mixed_diagram_prose", "inside_figure", "yes", "yes", "radial_and_ring_labels", "12-sector circular wind rota + prose above + marginal prognostications"),
    ("OXF_ST_JOHNS_17", "fol. 175r"): ("astro_cosmo", "medical_recipes", "initial", "recipe_formula", "unrelated", "no", "no", "none", "2-col medical recipes with red rubricated initials"),

    # 3. BAV_PAL_LAT_1452 (Astronomical & Cosmological Tradition - 15th c. Compendium)
    ("BAV_PAL_LAT_1452", "3r"): ("astro_cosmo", "computus_treatise", "initial", "prose", "unrelated", "no", "no", "none", "Computus prose with large historiated initial and marginal glosses"),
    ("BAV_PAL_LAT_1452", "55r"): ("astro_cosmo", "quadrant_diagram", "colour", "label_sequence", "inside_figure", "no", "yes", "radial_arc_text", "Quadrant arc diagram with curved radial scales and text labels"),
    ("BAV_PAL_LAT_1452", "98v"): ("astro_cosmo", "kalendarium_table", "colour", "table", "integrated", "no", "no", "none", "Astronomical calendar table with red/black columns"),
    ("BAV_PAL_LAT_1452", "127v"): ("astro_cosmo", "bloodletting_diagram", "colour", "label_sequence", "inside_figure", "no", "no", "numbered_callouts", "Aderlassmann with numbered callouts (1-29) keyed to external text"),
    ("BAV_PAL_LAT_1452", "185r"): ("astro_cosmo", "rota_annorum", "colour", "mixed_diagram_prose", "inside_figure", "yes", "yes", "periodic_letter_number_rings", "Rota annorum concentric letter/number rings + rubricated prose/keys below"),
    ("BAV_PAL_LAT_1452", "185v"): ("astro_cosmo", "rota_lunationum", "colour", "mixed_diagram_prose", "inside_figure", "yes", "yes", "periodic_month_rings", "Rota lunationum concentric lunar/month rings + prose below"),

    # 4. OXF_ASHMOLE_399 (Medical-Diagrammatic Tradition)
    ("OXF_ASHMOLE_399", "fol. 1r"): ("med_diag", "medical_treatise", "initial", "prose", "unrelated", "no", "no", "none", "2-col medical treatise with rubricated initials"),
    ("OXF_ASHMOLE_399", "fol. 18v"): ("med_diag", "medical_treatise", "initial", "prose", "unrelated", "no", "no", "none", "3-col anatomical treatise text with rubricated initials"),
    ("OXF_ASHMOLE_399", "fol. 19r"): ("med_diag", "anatomical_figure_plus_prose", "initial", "mixed_diagram_prose", "integrated", "yes", "no", "short_labels_and_prose", "Full-page anatomical figure (Nine-figure series) with prose blocks and labels"),
    ("OXF_ASHMOLE_399", "fol. 21r"): ("med_diag", "anatomical_figure_plus_prose", "initial", "mixed_diagram_prose", "integrated", "yes", "no", "short_labels_and_prose", "Full-page anatomical figure with prose blocks and labels"),
    ("OXF_ASHMOLE_399", "fol. 24r"): ("med_diag", "treatise_with_inline_diagrams", "initial", "mixed_diagram_prose", "integrated", "yes", "no", "short_labels", "2-col medical prose with two inline organ diagrams"),
    ("OXF_ASHMOLE_399", "fol. 33r"): ("med_diag", "narrative_medical_scenes", "blank_space", "illustration_only", "integrated", "no", "no", "none", "Full-page medical scenes without text"),

    # 5. CAM_CAIUS_190_223 (Medical-Diagrammatic Tradition - 1440)
    ("CAM_CAIUS_190_223", "2r"): ("med_diag", "anatomical_figure_plus_prose", "rubric", "mixed_diagram_prose", "integrated", "yes", "no", "short_labels", "Anatomical figure with labels + prose blocks at top/bottom"),
    ("CAM_CAIUS_190_223", "3r"): ("med_diag", "anatomical_figure_plus_prose", "blank_space", "mixed_diagram_prose", "integrated", "yes", "no", "short_labels", "Anatomical skeleton figure with labels + prose block at bottom"),
    ("CAM_CAIUS_190_223", "5v"): ("med_diag", "anatomical_diagram", "colour", "label_sequence", "inside_figure", "no", "no", "short_labels", "Schematic anatomical diagram with short labels only"),
    ("CAM_CAIUS_190_223", "6r"): ("med_diag", "anatomical_diagram", "colour", "label_sequence", "inside_figure", "no", "no", "short_labels", "Schematic anatomical diagram with short labels only"),
    ("CAM_CAIUS_190_223", "10r"): ("med_diag", "medical_recipes", "initial", "recipe_formula", "unrelated", "no", "no", "none", "Medical recipes with large red initials and marginal Nota"),
    ("CAM_CAIUS_190_223", "43v"): ("med_diag", "treatise_colophon_recipes", "initial", "recipe_formula", "unrelated", "no", "no", "none", "Prose/colophon + recipes with red rubricated initials"),
}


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
                is_para_start = ltype.startswith("@") or "<%>" in text
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({"line": lnum, "lt": lt, "is_para_start": is_para_start, "tokens": toks})
    return headers, folios


def vec_distances(v1, v2):
    euclid = math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))
    manhattan = sum(abs(a - b) for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    cos_sim = sum(a * b for a, b in zip(v1, v2)) / (n1 * n2) if (n1 > 0 and n2 > 0) else 0.0
    return {
        "euclidean": round(euclid, 3),
        "manhattan": round(manhattan, 3),
        "cosine_dist": round(1.0 - cos_sim, 4),
    }


def main():
    # 1. Write v0.3 audited coding CSV
    inv_rows = list(csv.DictReader(open(INV_V03, encoding="utf-8")))
    coded_rows = []
    for r in inv_rows:
        key = (r["manuscript_id"], r["folio"])
        if key not in V03_AUDIT:
            raise KeyError(f"Missing audit for {key}")
        trad, utype, bsig, bform, rel, mixed_pf, has_circ, circ_reg, notes = V03_AUDIT[key]
        coded_rows.append({
            "manuscript_id": r["manuscript_id"],
            "tradition": trad,
            "folio": r["folio"],
            "canvas_index": r["canvas_index"],
            "unit_type": utype,
            "boundary_signal": bsig,
            "body_form": bform,
            "text_image_relation": rel,
            "mixed_prose_diagram_folio": mixed_pf,
            "has_circular_structure": has_circ,
            "circular_text_regime": circ_reg,
            "confidence": "certain",
            "notes": notes,
        })

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(coded_rows[0].keys()))
        w.writeheader()
        w.writerows(coded_rows)

    # 2. Summarize by Tradition & Manuscript
    by_trad = defaultdict(list)
    by_ms = defaultdict(list)
    for r in coded_rows:
        by_trad[r["tradition"]].append(r)
        by_ms[r["manuscript_id"]].append(r)

    def trad_summary(rows):
        n = len(rows)
        return {
            "n_folios": n,
            "explicit_rubric_initial_colour_pct": round(100 * sum(1 for r in rows if r["boundary_signal"] in ("initial", "rubric", "colour")) / n, 1),
            "mixed_prose_diagram_folio_pct": round(100 * sum(1 for r in rows if r["mixed_prose_diagram_folio"] == "yes") / n, 1),
            "has_circular_structure_pct": round(100 * sum(1 for r in rows if r["has_circular_structure"] == "yes") / n, 1),
            "circular_regimes": dict(Counter(r["circular_text_regime"] for r in rows if r["has_circular_structure"] == "yes")),
            "body_forms": dict(Counter(r["body_form"] for r in rows)),
        }

    trad_summaries = {k: trad_summary(v) for k, v in sorted(by_trad.items())}
    ms_summaries = {k: trad_summary(v) for k, v in sorted(by_ms.items())}

    # 3. Build 8-feature structural vectors for Integrated Sub-Regimes vs Voynich
    # Features:
    # 1. ext_rubric_initial_colour_or_pct
    # 2. short_entry_1to5w
    # 3. long_entry_gt15w
    # 4. visual_figure_attached
    # 5. label_sequence_form
    # 6. circular_or_grid_geometry
    # 7. conventional_opening
    # 8. continuous_body
    def med_subvec(rows):
        n = len(rows)
        f1 = sum(1 for r in rows if r["boundary_signal"] in ("initial", "rubric", "colour")) / n
        f2 = sum(1 for r in rows if r["body_form"] in ("label_sequence", "list", "table")) / n
        f3 = sum(1 for r in rows if r["body_form"] in ("prose", "recipe_formula", "mixed_diagram_prose")) / n
        f4 = sum(1 for r in rows if r["text_image_relation"] in ("inside_figure", "integrated")) / n
        f5 = sum(1 for r in rows if r["body_form"] == "label_sequence") / n
        f6 = sum(1 for r in rows if r["has_circular_structure"] == "yes" or r["body_form"] == "table") / n
        f7 = sum(1 for r in rows if r["boundary_signal"] in ("initial", "rubric", "colour")) / n
        f8 = sum(1 for r in rows if r["body_form"] in ("prose", "recipe_formula", "mixed_diagram_prose")) / n
        return [round(x, 3) for x in (f1, f2, f3, f4, f5, f6, f7, f8)]

    med_subgroups = {
        "Dioscorides_Prose_Index": [r for r in coded_rows if r["tradition"] == "dioscorides" and r["body_form"] in ("prose", "list")],
        "Dioscorides_Botanical_Plates": [r for r in coded_rows if r["tradition"] == "dioscorides" and r["body_form"] == "label_sequence"],
        "AstroCosmo_Treatise_Recipes": [r for r in coded_rows if r["tradition"] == "astro_cosmo" and r["body_form"] in ("prose", "recipe_formula")],
        "AstroCosmo_Circular_Rotae": [r for r in coded_rows if r["tradition"] == "astro_cosmo" and r["has_circular_structure"] == "yes"],
        "MedDiag_Prose_Recipes": [r for r in coded_rows if r["tradition"] == "med_diag" and r["body_form"] in ("prose", "recipe_formula")],
        "MedDiag_Figures_and_Mixed": [r for r in coded_rows if r["tradition"] == "med_diag" and r["body_form"] in ("mixed_diagram_prose", "label_sequence")],
    }
    med_vecs = {k: med_subvec(v) for k, v in med_subgroups.items()}

    # Parse Voynich
    headers, folios = parse_zl(ZL_PATH)
    voy_prose, voy_labels, voy_rings = [], [], []
    folio_regimes = defaultdict(set)

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        cur_para = None
        for ln in lines:
            toks = ln["tokens"]
            if ln["lt"].startswith("P"):
                folio_regimes[fol].add("Prose")
                if ln["is_para_start"] or cur_para is None:
                    if cur_para is not None:
                        voy_prose.append(cur_para)
                    cur_para = {"folio": fol, "has_ext_marker": int(ln["is_para_start"]), "tokens": list(toks)}
                else:
                    cur_para["tokens"].extend(toks)
            else:
                if cur_para is not None:
                    voy_prose.append(cur_para)
                    cur_para = None
                if ln["lt"].startswith("L"):
                    folio_regimes[fol].add("Labels")
                    voy_labels.append({"folio": fol, "has_ext_marker": 0, "tokens": toks})
                elif ln["lt"] in ("Cc", "Cr"):
                    folio_regimes[fol].add("Rings")
                    voy_rings.append({"folio": fol, "has_ext_marker": 0, "tokens": toks})
        if cur_para is not None:
            voy_prose.append(cur_para)

    def voy_vec(entries, is_prose=False, visual_attached=False, label_seq=False, ring_geom=False):
        n = len(entries)
        f1 = sum(e["has_ext_marker"] for e in entries) / n if is_prose else 0.0
        f2 = sum(1 for e in entries if len(e["tokens"]) <= 5) / n
        f3 = sum(1 for e in entries if len(e["tokens"]) > 15) / n
        f4 = 1.0 if visual_attached else 0.0
        f5 = 1.0 if label_seq else 0.0
        f6 = 1.0 if ring_geom else 0.0
        f7 = sum(1 for e in entries if e["tokens"][0].startswith("o") or e["tokens"][0][0] in ("t", "k", "p", "f")) / n
        f8 = sum(1 for e in entries if len(e["tokens"]) > 5) / n if not label_seq else 0.0
        return [round(x, 3) for x in (f1, f2, f3, f4, f5, f6, f7, f8)]

    voy_vecs = {
        "Voynich_Prose": voy_vec(voy_prose, is_prose=True, visual_attached=False, label_seq=False, ring_geom=False),
        "Voynich_Labels": voy_vec(voy_labels, is_prose=False, visual_attached=True, label_seq=True, ring_geom=False),
        "Voynich_Rings": voy_vec(voy_rings, is_prose=False, visual_attached=True, label_seq=False, ring_geom=True),
    }

    distances = {}
    for vk, vv in voy_vecs.items():
        distances[vk] = {mk: vec_distances(vv, mv) for mk, mv in med_vecs.items()}

    out = {
        "experiment": "M18_Integrated_Traditions_Comparison_v03",
        "counts": {
            "v03_audited_folios": len(coded_rows),
            "v03_manuscripts": len(by_ms),
            "voynich_folios": len(folio_regimes),
        },
        "tradition_summaries": trad_summaries,
        "manuscript_summaries": ms_summaries,
        "voynich_mixed_folio_pct": round(100 * sum(1 for s in folio_regimes.values() if len(s) >= 2) / len(folio_regimes), 1),
        "feature_vectors": {"voynich": voy_vecs, "medieval_v03": med_vecs},
        "distances_voynich_vs_v03_subregimes": distances,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {OUT_CSV} ({len(coded_rows)} folios)")
    print(f"Saved {OUT_JSON}")
    print("Tradition summaries:", json.dumps(trad_summaries, indent=2))
    print("Distances:")
    for vk, row in distances.items():
        best = sorted(row.items(), key=lambda x: x[1]["euclidean"])
        print(f"  {vk} nearest -> " + ", ".join(f"{k}={v['euclidean']}" for k, v in best[:3]))


if __name__ == "__main__":
    main()
