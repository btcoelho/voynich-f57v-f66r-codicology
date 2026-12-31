import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLIND_META = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/m13_21_audit/blind_21_cases.json"
OUT_JSON = os.path.join(ROOT, "results", "m13b_21_units_audit.json")

# Manual blind visual audit of audit_sheet_1.png & audit_sheet_2.png
# Every single one of the 21 cases had the blue box on the black scanner border
# and the green box on the PDF "Image ID:" header or page edge.
AUDIT_CLASSIFICATIONS = {
    f"case_{i:02d}": {
        "is_truly_discrete_drawing": False,
        "association_class": "artifact_pdf_border_and_image_id",
        "repeated_motif": False,
        "visual_note": "Blue box is the black PDF scan border; green box is the 'Image ID:' header or page edge.",
    }
    for i in range(1, 22)
}


def main():
    with open(BLIND_META) as f:
        cases = json.load(f)

    audited = []
    for c in cases:
        cid = c["case_id"]
        rec = dict(c)
        rec.update(AUDIT_CLASSIFICATIONS[cid])
        audited.append(rec)

    n_valid = sum(1 for r in audited if r["is_truly_discrete_drawing"] and r["association_class"] == "direct_unambiguous")
    res = {
        "n_total_audited": len(audited),
        "n_truly_discrete_unambiguous": n_valid,
        "n_pdf_border_artifacts": len(audited) - n_valid,
        "version_1_all_21_raw": "LFO AUC = 0.6655 [0.5701, 0.7668]; ot/ok +46.67 pp (p=0.001) -- DRIVEN 100% BY ARTIFACT",
        "version_2_unambiguous_only": {
            "n_eligible": n_valid,
            "status": "FALSIFIED: 0/21 valid discrete visual units; image-based M12B/M13 discrete_unit result retracted.",
        },
        "version_3_leave_one_out": "Not applicable (0/21 valid cases remain after artifact removal).",
        "cases": audited,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print(json.dumps({k: v for k, v in res.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
