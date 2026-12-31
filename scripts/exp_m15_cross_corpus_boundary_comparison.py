import json
import os
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
AUDITED_SUMMARY = os.path.join(ROOT, "comparative_corpus", "annotations", "protocol_v0.1_audited_summary.json")
OUT_JSON = os.path.join(ROOT, "results", "m15_cross_corpus_boundary_comparison.json")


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


def stats_num(vals):
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    n = len(s)
    return {
        "n": n,
        "min": s[0],
        "p25": s[int(0.25 * (n - 1))],
        "median": s[int(0.5 * (n - 1))],
        "p75": s[int(0.75 * (n - 1))],
        "max": s[-1],
        "mean": round(sum(s) / n, 2),
    }


def main():
    headers, folios = parse_zl(ZL_PATH)
    with open(AUDITED_SUMMARY) as f:
        med_sum = json.load(f)

    # Extract Voynich entry classes
    prose_paras = []
    solo_lbls = []
    multi_lbls = []
    ring_entries = []

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        cur_para = None
        for ln in lines:
            toks = ln["tokens"]
            if ln["lt"].startswith("P"):
                if ln["is_para_start"] or cur_para is None:
                    if cur_para is not None:
                        prose_paras.append(cur_para)
                    cur_para = {
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "has_ext_marker": ln["is_para_start"],
                        "tokens": list(toks), "n_lines": 1,
                    }
                else:
                    cur_para["tokens"].extend(toks)
                    cur_para["n_lines"] += 1
            else:
                if cur_para is not None:
                    prose_paras.append(cur_para)
                    cur_para = None
                if ln["lt"].startswith("L"):
                    rec = {"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks, "lt": ln["lt"]}
                    if len(toks) == 1:
                        solo_lbls.append(rec)
                    else:
                        multi_lbls.append(rec)
                elif ln["lt"] in ("Cc", "Cr"):
                    ring_entries.append({"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks})
        if cur_para is not None:
            prose_paras.append(cur_para)

    def voy_summary(entries, is_prose=False):
        n = len(entries)
        ext_pct = round(100 * sum(1 for e in entries if e.get("has_ext_marker", False)) / n, 1) if is_prose else 0.0
        # Conventional opening markers in Voynich:
        # - For prose paragraphs: gallows-initial (t/k/p/f) or o-initial
        # - For labels/rings: o-/ot-/ok- initial, plus global no_q
        first_toks = [e["tokens"][0] for e in entries]
        init_o_pct = round(100 * sum(1 for t in first_toks if t.startswith("o")) / n, 1)
        init_gallows_pct = round(100 * sum(1 for t in first_toks if t[0] in ("t", "k", "p", "f")) / n, 1)
        no_q_all_pct = round(100 * sum(1 for e in entries if all(not t.startswith("q") for t in e["tokens"])) / n, 1)

        by_hand = {}
        for h in ("1", "2", "3", "4", "5"):
            sub = [e for e in entries if e["H"] == h]
            if len(sub) >= 3:
                by_hand[f"H{h}"] = {
                    "n": len(sub),
                    "init_o_pct": round(100 * sum(1 for e in sub if e["tokens"][0].startswith("o")) / len(sub), 1),
                    "init_gallows_pct": round(100 * sum(1 for e in sub if e["tokens"][0][0] in ("t", "k", "p", "f")) / len(sub), 1),
                    "no_q_all_pct": round(100 * sum(1 for e in sub if all(not t.startswith("q") for t in e["tokens"])) / len(sub), 1),
                }

        by_sec = {}
        for s in sorted({e["I"] for e in entries}):
            sub = [e for e in entries if e["I"] == s]
            if len(sub) >= 3:
                by_sec[s] = {
                    "n": len(sub),
                    "init_o_pct": round(100 * sum(1 for e in sub if e["tokens"][0].startswith("o")) / len(sub), 1),
                    "init_gallows_pct": round(100 * sum(1 for e in sub if e["tokens"][0][0] in ("t", "k", "p", "f")) / len(sub), 1),
                }

        return {
            "n_entries": n,
            "external_graphic_marker_pct": ext_pct,
            "word_count_dist": stats_num([len(e["tokens"]) for e in entries]),
            "init_o_pct": init_o_pct,
            "init_gallows_tkpf_pct": init_gallows_pct,
            "no_q_entire_entry_pct": no_q_all_pct,
            "by_hand": by_hand,
            "by_section": by_sec,
        }

    voynich_classes = {
        "Voynich_Prose_Paragraphs": voy_summary(prose_paras, is_prose=True),
        "Voynich_Solo_Labels_1w": voy_summary(solo_lbls, is_prose=False),
        "Voynich_Multiword_Labels_ge2w": voy_summary(multi_lbls, is_prose=False),
        "Voynich_Diagram_Rings": voy_summary(ring_entries, is_prose=False),
    }

    # Structured 6-variable comparison matrix (Medieval Comparators vs Voynich Classes)
    medieval_groups = {
        "Medieval_Labeled_Diagrams_O910_Ee115": {
            "folios_audited": ["TRIN_O_9_10: 75v, 76r", "CUL_EE_1_15: 11r"],
            "external_boundary_marker": "100% colour/spatial subunit enclosure (red ink circle/lines or anatomical body)",
            "first_element_position": "directly inside or beside visual subunit (sector, body part)",
            "conventional_opening_formula": "direct nominal sign/body-part name (no rubricated Take/Accipe)",
            "entry_length_elements": "short labels (1-3 words per subunit)",
            "text_visual_unit_relation": "inside_figure / direct subunit mapping",
            "consistency_sections_hands": "consistent across O.9.10 (15th c. main hand) and Ee.1.15 (15th c. cursive)",
        },
        "Medieval_Recipes_Kk633_Dd69_Ee115": {
            "folios_audited": ["CUL_KK_6_33: Part 3 (n=6)", "CUL_DD_6_9 (n=3)", "CUL_EE_1_15 (n=4)"],
            "external_boundary_marker": "100% explicit (red rubrics/paraphs in Kk.6.33; blank space + underlined headings in Dd.6.9; paragraph breaks in Ee.1.15)",
            "first_element_position": "line-start / centered heading above recipe body",
            "conventional_opening_formula": "highly conventionalized: rubricated title ('For...', 'A charme...') + imperative ('Take...', 'Accipe...')",
            "entry_length_elements": "multi-line prose blocks (~25-80+ words per recipe)",
            "text_visual_unit_relation": "unrelated (text-only; zero visual units)",
            "consistency_sections_hands": "consistent in boundary existence across hands, but marker device varies by codex (rubric vs blank/underline)",
        },
        "Medieval_Herbals_Egerton747_O910": {
            "folios_audited": ["BL_EGERTON_747: 1r-106v (n=6) & 106v-109r (n=6)", "TRIN_O_9_10: 89r-113r (n=10)"],
            "external_boundary_marker": "100% explicit (painted blue/red initials + marginal rubrics in 1r-106v & O.9.10; blank space in 106v-109r)",
            "first_element_position": "column-start initial (text) or immediately below/beside plant (106v-109r)",
            "conventional_opening_formula": "conventionalized plant name / 'De ...' chapter heading + blue/red initial",
            "entry_length_elements": "bimodal: 1-3 word plant labels (106v-109r) vs 20-100+ word chapters (1r-106v, O.9.10)",
            "text_visual_unit_relation": "below (106v-109r) vs integrated in 2-col (1r-106v) vs unrelated verse (O.9.10)",
            "consistency_sections_hands": "strictly uniform within each stratum; sharp shift between Egerton text+image and image-only gathering",
        },
    }

    res = {
        "voynich_classes": voynich_classes,
        "medieval_audited_summary": med_sum,
        "medieval_six_variable_profiles": medieval_groups,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== VOYNICH CLASSES (BOUNDARY REGULARITY) ===")
    for k, v in voynich_classes.items():
        print(f"{k:32s} | n={v['n_entries']:4d} | ext_mark={v['external_graphic_marker_pct']:5.1f}% | med_w={v['word_count_dist']['median']:3d} (IQR {v['word_count_dist']['p25']}-{v['word_count_dist']['p75']}) | init_o={v['init_o_pct']:5.1f}% | gallows={v['init_gallows_tkpf_pct']:5.1f}% | no_q_all={v['no_q_entire_entry_pct']:5.1f}%")


if __name__ == "__main__":
    main()
