import csv
import json
import math
import os
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
MED_CSV = os.path.join(ROOT, "comparative_corpus", "annotations", "protocol_v0.1_coding_sheet.csv")
OUT_JSON = os.path.join(ROOT, "results", "m17_three_regime_structural_alignment.json")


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
                    folios[fol].append({
                        "line": lnum,
                        "lt": lt,
                        "is_para_start": is_para_start,
                        "tokens": toks,
                    })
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
    headers, folios = parse_zl(ZL_PATH)

    # ---------------------------------------------------------
    # 1. Audited Medieval Corpus -> 3 Documentary Regimes
    # ---------------------------------------------------------
    med_rows = []
    with open(MED_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["confidence"] == "certain":
                med_rows.append(row)

    # Map each audited folio to one of the 3 ancient documentary regimes:
    # A. Ancient_Recipes_and_Treatises: recipe + continuous prose/verse
    # B. Ancient_Botanical_and_Diagram_Labels: isolated plant labels + Zodiac Man labels (excl. circular sphere)
    # C. Ancient_Circular_and_Astro_Apparatus: Sphere of Apuleius (O.9.10 f.75v) + Astro calendar/tables (Kk.6.33 Part 2)
    def med_3regime(r):
        if r["manuscript_id"] == "TRIN_O_9_10" and r["folio"] == "75v":
            return "Ancient_Circular_and_Astro_Apparatus"
        if r["unit_type"] == "table_entry":
            return "Ancient_Circular_and_Astro_Apparatus"
        if r["body_form"] == "label_sequence":
            return "Ancient_Botanical_and_Diagram_Labels"
        return "Ancient_Recipes_and_Treatises"

    med_groups = defaultdict(list)
    for r in med_rows:
        med_groups[med_3regime(r)].append(r)

    # Also keep strict circular-only vs astro-table breakdown for transparency
    med_subgroups = {
        "Ancient_Recipes_and_Treatises_All": [r for r in med_rows if med_3regime(r) == "Ancient_Recipes_and_Treatises"],
        "Ancient_Recipes_Only": [r for r in med_rows if r["unit_type"] == "recipe"],
        "Ancient_Treatises_Prose_Verse_Only": [r for r in med_rows if r["body_form"] in ("prose", "verse")],
        "Ancient_Botanical_and_Diagram_Labels_All": [r for r in med_rows if med_3regime(r) == "Ancient_Botanical_and_Diagram_Labels"],
        "Ancient_Circular_and_Astro_Apparatus_All": [r for r in med_rows if med_3regime(r) == "Ancient_Circular_and_Astro_Apparatus"],
        "Ancient_Circular_Wheel_Only_O910_75v": [r for r in med_rows if r["manuscript_id"] == "TRIN_O_9_10" and r["folio"] == "75v"],
    }

    # 8-feature structural vector:
    # 1. ext_rubric_initial_colour_or_pct (explicit graphic/rubric boundary)
    # 2. short_entry_1to5w (short label/cell regime)
    # 3. long_entry_gt15w (multi-clause / ring / continuous regime)
    # 4. visual_figure_attached (inside_figure, below, integrated)
    # 5. label_sequence_form (label_sequence)
    # 6. structured_grid_or_ring_geometry (circular wheel/ring or astro grid/table)
    # 7. conventional_opening (rubric/initial/colour or o-/gallows)
    # 8. continuous_prose_or_formula_body (prose/verse/recipe/long-ring)
    feature_names = [
        "ext_rubric_initial_colour_or_pct",
        "short_entry_1to5w",
        "long_entry_gt15w",
        "visual_figure_attached",
        "label_sequence_form",
        "structured_grid_or_ring_geometry",
        "conventional_opening",
        "continuous_body",
    ]

    def med_vec(rows):
        n = len(rows)
        if n == 0:
            return [0.0] * 8
        f1 = sum(1 for r in rows if r["boundary_signal"] in ("initial", "rubric", "colour", "paragraph_break")) / n
        f2 = sum(1 for r in rows if r["body_form"] in ("label_sequence", "table")) / n
        f3 = sum(1 for r in rows if r["body_form"] in ("prose", "verse", "recipe_formula")) / n
        f4 = sum(1 for r in rows if r["text_image_relation"] in ("inside_figure", "below", "integrated")) / n
        f5 = sum(1 for r in rows if r["body_form"] == "label_sequence") / n
        f6 = sum(1 for r in rows if r["body_form"] == "table" or (r["manuscript_id"] == "TRIN_O_9_10" and r["folio"] == "75v")) / n
        f7 = sum(1 for r in rows if r["boundary_signal"] in ("initial", "rubric", "colour")) / n
        f8 = sum(1 for r in rows if r["body_form"] in ("prose", "verse", "recipe_formula")) / n
        return [round(x, 3) for x in (f1, f2, f3, f4, f5, f6, f7, f8)]

    # ---------------------------------------------------------
    # 2. Voynich Corpus -> 3 Regimes (Prose, Labels, Rings)
    # ---------------------------------------------------------
    voy_prose = []
    voy_labels = []
    voy_rings = []

    folio_regimes = defaultdict(set)
    quire_regimes = defaultdict(set)
    hand_regimes = defaultdict(set)
    folio_meta = {}

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        folio_meta[fol] = {"Q": q, "H": h, "I": sec}
        cur_para = None
        for ln in lines:
            toks = ln["tokens"]
            if ln["lt"].startswith("P"):
                folio_regimes[fol].add("Prose")
                quire_regimes[q].add("Prose")
                hand_regimes[f"H{h}"].add("Prose")
                if ln["is_para_start"] or cur_para is None:
                    if cur_para is not None:
                        voy_prose.append(cur_para)
                    cur_para = {
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "has_ext_marker": int(ln["is_para_start"]),
                        "tokens": list(toks),
                    }
                else:
                    cur_para["tokens"].extend(toks)
            else:
                if cur_para is not None:
                    voy_prose.append(cur_para)
                    cur_para = None
                if ln["lt"].startswith("L"):
                    folio_regimes[fol].add("Labels")
                    quire_regimes[q].add("Labels")
                    hand_regimes[f"H{h}"].add("Labels")
                    voy_labels.append({
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "has_ext_marker": 0, "tokens": toks,
                    })
                elif ln["lt"] in ("Cc", "Cr"):
                    folio_regimes[fol].add("Rings")
                    quire_regimes[q].add("Rings")
                    hand_regimes[f"H{h}"].add("Rings")
                    voy_rings.append({
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "has_ext_marker": 0, "tokens": toks,
                    })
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
    med_vecs = {k: med_vec(v) for k, v in med_subgroups.items()}

    # 3x3 Alignment Matrix (Voynich 3 regimes vs 3 Ancient regimes)
    ancient_3 = [
        "Ancient_Recipes_and_Treatises_All",
        "Ancient_Botanical_and_Diagram_Labels_All",
        "Ancient_Circular_and_Astro_Apparatus_All",
    ]
    alignment_3x3 = {}
    for vk, vv in voy_vecs.items():
        alignment_3x3[vk] = {}
        for ak in ancient_3:
            alignment_3x3[vk][ak] = vec_distances(vv, med_vecs[ak])

    # Also detailed distances including Circular Wheel Only & Recipes/Treatises split
    alignment_detailed = {}
    for vk, vv in voy_vecs.items():
        alignment_detailed[vk] = {ak: vec_distances(vv, av) for ak, av in med_vecs.items()}

    # ---------------------------------------------------------
    # 3. Co-habitation / Unification Index: Medieval vs Voynich
    # ---------------------------------------------------------
    med_ms_regimes = defaultdict(set)
    med_stratum_regimes = defaultdict(set)
    med_folio_regimes = defaultdict(set)
    for r in med_rows:
        reg = med_3regime(r)
        med_ms_regimes[r["manuscript_id"]].add(reg)
        med_stratum_regimes[f"{r['manuscript_id']}|{r['stratum']}"].add(reg)
        med_folio_regimes[f"{r['manuscript_id']}|{r['folio']}"].add(reg)

    cohabitation = {
        "medieval": {
            "n_manuscripts": len(med_ms_regimes),
            "manuscripts_with_all_3_regimes": sum(1 for s in med_ms_regimes.values() if len(s) == 3),
            "manuscripts_with_2_regimes": sum(1 for s in med_ms_regimes.values() if len(s) == 2),
            "manuscripts_with_1_regime": sum(1 for s in med_ms_regimes.values() if len(s) == 1),
            "strata_with_ge2_regimes": sum(1 for s in med_stratum_regimes.values() if len(s) >= 2),
            "n_strata": len(med_stratum_regimes),
            "folios_with_ge2_regimes": sum(1 for s in med_folio_regimes.values() if len(s) >= 2),
            "n_folios": len(med_folio_regimes),
            "by_manuscript": {k: sorted(v) for k, v in sorted(med_ms_regimes.items())},
        },
        "voynich": {
            "n_folios_with_any_regime": len(folio_regimes),
            "folios_with_all_3_regimes": sorted([f for f, s in folio_regimes.items() if len(s) == 3]),
            "n_folios_with_all_3_regimes": sum(1 for s in folio_regimes.values() if len(s) == 3),
            "n_folios_with_2_regimes": sum(1 for s in folio_regimes.values() if len(s) == 2),
            "n_folios_with_1_regime": sum(1 for s in folio_regimes.values() if len(s) == 1),
            "n_quires": len(quire_regimes),
            "quires_with_all_3_regimes": sorted([q for q, s in quire_regimes.items() if len(s) == 3]),
            "n_quires_with_all_3_regimes": sum(1 for s in quire_regimes.values() if len(s) == 3),
            "quires_with_2_regimes": sorted([q for q, s in quire_regimes.items() if len(s) == 2]),
            "hands_with_all_3_regimes": sorted([h for h, s in hand_regimes.items() if len(s) == 3]),
            "by_hand": {k: sorted(v) for k, v in sorted(hand_regimes.items())},
        },
    }

    # ---------------------------------------------------------
    # 4. Within-Hand Morphological Regime Switching in Voynich
    # ---------------------------------------------------------
    # For hands that write >=2 regimes (H1, H2, H4), measure q_init, o_init, gallows_init, no_chsh
    def morph_stats(entries):
        if not entries:
            return None
        toks = [t for e in entries for t in e["tokens"]]
        nt = len(toks)
        ne = len(entries)
        return {
            "n_entries": ne,
            "n_tokens": nt,
            "entry_init_o_pct": round(100 * sum(1 for e in entries if e["tokens"][0].startswith("o")) / ne, 1),
            "entry_init_gallows_pct": round(100 * sum(1 for e in entries if e["tokens"][0][0] in ("t", "k", "p", "f")) / ne, 1),
            "tok_q_init_pct": round(100 * sum(1 for t in toks if t.startswith("q")) / nt, 1),
            "tok_o_init_pct": round(100 * sum(1 for t in toks if t.startswith("o")) / nt, 1),
            "tok_no_chsh_pct": round(100 * sum(1 for t in toks if "ch" not in t and "sh" not in t) / nt, 1),
        }

    within_hand_switching = {}
    for h in ("1", "2", "3", "4", "5"):
        p_sub = [e for e in voy_prose if e["H"] == h]
        l_sub = [e for e in voy_labels if e["H"] == h]
        r_sub = [e for e in voy_rings if e["H"] == h]
        within_hand_switching[f"H{h}"] = {
            "Prose": morph_stats(p_sub),
            "Labels": morph_stats(l_sub),
            "Rings": morph_stats(r_sub),
        }

    # Also within the exact folios that contain >=2 regimes (e.g. f57v, f66r, etc.)
    multiregime_folios = [f for f, s in folio_regimes.items() if len(s) >= 2]
    within_shared_folios = {
        "n_folios_ge2_regimes": len(multiregime_folios),
        "Prose": morph_stats([e for e in voy_prose if e["folio"] in multiregime_folios]),
        "Labels": morph_stats([e for e in voy_labels if e["folio"] in multiregime_folios]),
        "Rings": morph_stats([e for e in voy_rings if e["folio"] in multiregime_folios]),
    }

    out = {
        "experiment": "M17_Three_Regime_Structural_Alignment",
        "counts": {
            "medieval_audited_folios": len(med_rows),
            "voynich_prose_entries": len(voy_prose),
            "voynich_label_entries": len(voy_labels),
            "voynich_ring_entries": len(voy_rings),
        },
        "feature_names": feature_names,
        "feature_vectors": {
            "voynich": voy_vecs,
            "medieval": med_vecs,
        },
        "alignment_3x3_distances": alignment_3x3,
        "alignment_detailed_distances": alignment_detailed,
        "cohabitation_unification_index": cohabitation,
        "within_hand_morphological_switching": within_hand_switching,
        "within_shared_folios_switching": within_shared_folios,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {OUT_JSON}")
    print("3x3 Alignment (Euclidean):")
    for vk, row in alignment_3x3.items():
        print(f"  {vk}: " + ", ".join(f"{ak}={d['euclidean']}" for ak, d in row.items()))
    print("Cohabitation:", json.dumps(cohabitation, indent=2))


if __name__ == "__main__":
    main()
