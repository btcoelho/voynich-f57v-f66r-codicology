import csv
import json
import os
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODING_CSV = os.path.join(ROOT, "comparative_corpus", "annotations", "protocol_v0.1_coding_sheet.csv")
OUT_JSON = os.path.join(ROOT, "comparative_corpus", "annotations", "protocol_v0.1_audited_summary.json")

# Human-audited codicological coding from visual inspection of sheets 1-4 (48 folios).
# Uninspected folios remain blank in the coding sheet.
AUDITED_RULES = [
    # BL_EGERTON_747
    ("BL_EGERTON_747", "Plant_images_106v_109r", {
        "unit_type": "plant_entry", "boundary_signal": "blank_space", "opening_position": "below_or_beside_plant",
        "body_form": "label_sequence", "text_image_relation": "below", "image_unit_count": "2",
        "codicological_context": "parchment; separate plant-image gathering ff.106v-109r", "confidence": "certain",
    }),
    ("BL_EGERTON_747", "Tractatus_de_herbis_1r_106v", {
        "unit_type": "plant_entry", "boundary_signal": "initial", "opening_position": "rubricated_initial_in_col",
        "body_form": "prose", "text_image_relation": "integrated", "image_unit_count": "2",
        "codicological_context": "parchment; 2-col layout with painted plant figures", "confidence": "certain",
    }),
    # TRIN_O_9_10
    ("TRIN_O_9_10", "Diagrams_75v_76r", {
        "unit_type": "diagram_label", "boundary_signal": "colour", "opening_position": "sector_or_body_label",
        "body_form": "label_sequence", "text_image_relation": "inside_figure", "image_unit_count": "1",
        "codicological_context": "parchment; 75v Sphere of Apuleius / 76r Zodiac Man", "confidence": "certain",
    }),
    ("TRIN_O_9_10", "Herbal_lapidary_89r_113r", {
        "unit_type": "plant_entry", "boundary_signal": "initial", "opening_position": "blue_red_initial_plus_marginal_rubric",
        "body_form": "verse", "text_image_relation": "unrelated", "image_unit_count": "0",
        "codicological_context": "parchment; 2-col continuous verse; no plant illustrations", "confidence": "certain",
    }),
    # CUL_KK_6_33
    ("CUL_KK_6_33", "Part2_astro_tables_1_1r_14v", {
        "unit_type": "table_entry", "boundary_signal": "colour", "opening_position": "red_header_above_grid",
        "body_form": "table", "text_image_relation": "integrated", "image_unit_count": "1",
        "codicological_context": "parchment; Part 2 astronomical calendar/tables", "confidence": "certain",
    }),
    ("CUL_KK_6_33", "Part3_recipes_2_1r_10v", {
        "unit_type": "recipe", "boundary_signal": "rubric", "opening_position": "red_rubric_line_start",
        "body_form": "recipe_formula", "text_image_relation": "unrelated", "image_unit_count": "0",
        "codicological_context": "paper/parchment; single-col medical recipes + later numbering", "confidence": "certain",
    }),
    ("CUL_KK_6_33", "Part3_numbered_recipes_2_29r_onward", {
        "unit_type": "recipe", "boundary_signal": "rubric", "opening_position": "red_rubric_and_paraph",
        "body_form": "recipe_formula", "text_image_relation": "unrelated", "image_unit_count": "0",
        "codicological_context": "single-col recipes with marginal/rubricated boundaries", "confidence": "certain",
    }),
    # Curious Cures controls
    ("CUL_EE_1_15", "Mixed_leaf_11r", {
        "unit_type": "diagram_label", "boundary_signal": "blank_space", "opening_position": "body_label_around_zodiac_man",
        "body_form": "label_sequence", "text_image_relation": "inside_figure", "image_unit_count": "1",
        "codicological_context": "paper; f.11r zodiac man + mnemonic verse + recipe", "confidence": "certain",
    }),
    ("CUL_EE_1_15", "Control_recipes_1r_50v", {
        "unit_type": "recipe", "boundary_signal": "paragraph_break", "opening_position": "indented_or_headed_entry",
        "body_form": "recipe_formula", "text_image_relation": "unrelated", "image_unit_count": "0",
        "codicological_context": "paper; cursive medical recipes and index list", "confidence": "certain",
    }),
    ("CUL_EE_6_41", "Control_medical_1r_50v", {
        "unit_type": "continuous_treatise", "boundary_signal": "initial", "opening_position": "blue_red_flourished_initial",
        "body_form": "prose", "text_image_relation": "unrelated", "image_unit_count": "0",
        "codicological_context": "parchment; 1-col/2-col scholastic treatise + marginal notes", "confidence": "certain",
    }),
    ("CUL_DD_6_9", "Control_recipes_1r_50v", {
        "unit_type": "recipe", "boundary_signal": "blank_space", "opening_position": "centered_or_underlined_heading",
        "body_form": "recipe_formula", "text_image_relation": "unrelated", "image_unit_count": "0",
        "codicological_context": "paper; household/medical recipes with blank-space separation", "confidence": "certain",
    }),
]


def main():
    with open(os.path.join(ROOT, "comparative_corpus", "samples", "downloaded_sample_images.csv"), newline="", encoding="utf-8") as f:
        dl = {(r["manuscript_id"], r["stratum"], r["canvas_index"]) for r in csv.DictReader(f)}

    # Keep only the 48 folios actually inspected on sheets 1-4
    inspected_keys = set()
    with open(os.path.join(ROOT, "comparative_corpus", "samples", "downloaded_sample_images.csv"), newline="", encoding="utf-8") as f:
        all_dl = list(csv.DictReader(f))
    for grp in (
        [r for r in all_dl if r["manuscript_id"] == "BL_EGERTON_747"][:12],
        [r for r in all_dl if r["manuscript_id"] == "TRIN_O_9_10"][:12],
        [r for r in all_dl if r["manuscript_id"] == "CUL_KK_6_33"][:12],
        [r for r in all_dl if r["manuscript_id"] in ("CUL_EE_1_15", "CUL_EE_6_41", "CUL_DD_6_9")][:12],
    ):
        for r in grp:
            inspected_keys.add((r["manuscript_id"], r["stratum"], r["canvas_index"]))

    rule_map = {(ms, st): vals for ms, st, vals in AUDITED_RULES}
    with open(CODING_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    n_audited = 0
    for r in rows:
        key = (r["manuscript_id"], r["stratum"], r["canvas_index"])
        if key in inspected_keys and (r["manuscript_id"], r["stratum"]) in rule_map:
            r.update(rule_map[(r["manuscript_id"], r["stratum"])])
            n_audited += 1

    fields = list(rows[0].keys())
    with open(CODING_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    audited_rows = [r for r in rows if r["confidence"] == "certain"]
    summary = {
        "n_total_coding_rows": len(rows),
        "n_visually_audited_folios": n_audited,
        "by_unit_type": dict(Counter(r["unit_type"] for r in audited_rows)),
        "by_boundary_signal": dict(Counter(r["boundary_signal"] for r in audited_rows)),
        "by_body_form": dict(Counter(r["body_form"] for r in audited_rows)),
        "by_text_image_relation": dict(Counter(r["text_image_relation"] for r in audited_rows)),
        "by_manuscript_stratum": {
            f"{ms}|{st}": {
                "n": len(sub),
                "unit_type": sub[0]["unit_type"],
                "boundary_signal": sub[0]["boundary_signal"],
                "body_form": sub[0]["body_form"],
                "text_image_relation": sub[0]["text_image_relation"],
            }
            for (ms, st), sub in sorted(
                defaultdict(list, {
                    (ms, st): [r for r in audited_rows if r["manuscript_id"] == ms and r["stratum"] == st]
                    for ms, st in {(r["manuscript_id"], r["stratum"]) for r in audited_rows}
                }).items()
            )
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
