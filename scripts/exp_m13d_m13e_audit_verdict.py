import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "results", "m13d_m13e_audit_verdict.json")


def main():
    verdict = {
        "module": "M13D_M13E",
        "blind_sample_size": 12,
        "blind_sample_image": "scratch/voynich_rings/m13d_audit/m13d_blind_sample.png",
        "blind_sample_audit": {
            "pass_clean_discrete_and_unambiguous": 0,
            "partial_merged_figures": 2,
            "false_positives_vellum_prose_or_gutter": 10,
            "details": {
                "s_01_f68r3.17": "aged-vellum saturation patch over prose block",
                "s_02_f67v2.19": "aged-vellum saturation patch over prose header",
                "s_03_f82r.37": "merged vertical strip of multiple nymphs + text",
                "s_04_f75v.51": "bookbinding gutter/crease",
                "s_05_f73v.1": "bookbinding gutter/crease",
                "s_06_f68r3.20": "large multi-star/text bounding box",
                "s_07_f68r3.16": "aged-vellum saturation patch over prose block",
                "s_08_f68r3.14": "aged-vellum saturation patch over prose block",
                "s_09_f89v1.23": "merged multi-jar/root region + prose",
                "s_10_f67v2.20": "aged-vellum saturation patch over prose",
                "s_11_f99v.18": "merged roots + text lines",
                "s_12_f89v2.25": "merged multi-jar/root region + prose",
            },
        },
        "M13E_verdict": "NOT_TESTABLE_WITH_AVAILABLE_DATA",
        "explanation": (
            "Even after strict vellum masking and pigment-only thresholding, 10/12 blind sample cases are "
            "aged-vellum saturation patches over prose, bookbinding gutters, or multi-figure merges, and 2/12 "
            "merge adjacent figures/text. Without human-curated bounding boxes of discrete figures and labels, "
            "the visual-unit hypothesis is declared not testable with the available automated image data."
        ),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2)
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
