import json
import os
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "hand_function_matrix.json")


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
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({"line": lnum, "lt": lt, "tokens": toks})
    return headers, folios


def classify_locus(lt):
    if lt.startswith("P"):
        return "Prosa"
    if lt == "L0" or lt == "Lx":
        return "Anotacoes_Marginais"
    if lt.startswith("L"):
        return "Rotulos"
    if lt.startswith(("C", "R")):
        return "Diagramas"
    return "Outros"


def summarize_cells(lines_list):
    toks = [t for x in lines_list for t in x["tokens"]]
    n_tok = len(toks)
    n_lin = len(lines_list)
    if not n_tok or not n_lin:
        return None
    last_chars = [x["tokens"][-1][-1] for x in lines_list]
    return {
        "n_folios": len({x["folio"] for x in lines_list}),
        "quires": sorted({x["Q"] for x in lines_list if x["Q"]}),
        "sections": sorted({x["I"] for x in lines_list if x["I"]}),
        "n_lines": n_lin,
        "n_tokens": n_tok,
        "mean_tok_len": round(sum(len(t) for t in toks) / n_tok, 2),
        "q_pct": round(100.0 * sum(1 for t in toks if t.startswith("q")) / n_tok, 2),
        "no_chsh_pct": round(100.0 * sum(1 for t in toks if "ch" not in t and "sh" not in t) / n_tok, 2),
        "ary_pct": round(100.0 * sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n_tok, 2),
        "mg_end_pct": round(100.0 * sum(1 for c in last_chars if c in ("m", "g")) / n_lin, 2),
        "y_end_pct": round(100.0 * sum(1 for c in last_chars if c == "y") / n_lin, 2),
        "n_end_pct": round(100.0 * sum(1 for c in last_chars if c == "n") / n_lin, 2),
        "r_end_pct": round(100.0 * sum(1 for c in last_chars if c == "r") / n_lin, 2),
    }


def main():
    headers, folios = parse_zl(ZL_PATH)
    hands = ("1", "2", "3", "4", "5")
    funcs = ("Prosa", "Rotulos", "Anotacoes_Marginais", "Diagramas")

    by_hand_func = defaultdict(list)
    by_hand_func_sec_q = defaultdict(list)

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        h = hdr.get("H", "")
        q = hdr.get("Q", "")
        sec = hdr.get("I", "")
        if h not in hands:
            continue
        for ln in lines:
            fc = classify_locus(ln["lt"])
            if fc not in funcs:
                continue
            item = {"folio": fol, "Q": q, "H": h, "I": sec, "lt": ln["lt"], "tokens": ln["tokens"]}
            by_hand_func[(f"H{h}", fc)].append(item)
            by_hand_func_sec_q[(f"H{h}", fc, q, sec)].append(item)

    matrix = {}
    for h in hands:
        hk = f"H{h}"
        matrix[hk] = {}
        for fc in funcs:
            s = summarize_cells(by_hand_func[(hk, fc)])
            if s:
                matrix[hk][fc] = s

    # Detailed breakdown by Hand x Function x Quire x Section (for cells with >= 10 tokens)
    detailed_rows = []
    for (hk, fc, q, sec), items in sorted(by_hand_func_sec_q.items()):
        s = summarize_cells(items)
        if s and s["n_tokens"] >= 10:
            detailed_rows.append({"Hand": hk, "Function": fc, "Quire": q, "Section": sec, **s})

    # Test consistency of functional direction (Prosa vs Non-Prosa: Rotulos/Diagramas) across ALL 5 hands
    within_hand_contrasts = {}
    for h in hands:
        hk = f"H{h}"
        p = matrix[hk].get("Prosa")
        nonp_items = by_hand_func[(hk, "Rotulos")] + by_hand_func[(hk, "Diagramas")]
        np_sum = summarize_cells(nonp_items)
        if p and np_sum:
            within_hand_contrasts[hk] = {
                "Prosa_tokens": p["n_tokens"],
                "NonProsa_Rot_Diag_tokens": np_sum["n_tokens"],
                "delta_q_pct_NonP_minus_P": round(np_sum["q_pct"] - p["q_pct"], 2),
                "delta_no_chsh_pct_NonP_minus_P": round(np_sum["no_chsh_pct"] - p["no_chsh_pct"], 2),
                "delta_ary_pct_NonP_minus_P": round(np_sum["ary_pct"] - p["ary_pct"], 2),
                "delta_mg_end_pct_NonP_minus_P": round(np_sum["mg_end_pct"] - p["mg_end_pct"], 2),
            }

    out = {
        "matrix_Hand_x_Function": matrix,
        "within_hand_functional_contrasts_NonProsa_minus_Prosa": within_hand_contrasts,
        "detailed_Hand_x_Function_x_Quire_x_Section_ge10toks": detailed_rows,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== MATRIX: HAND (H1-H5) x FUNCTION ===")
    for hk in ("H1", "H2", "H3", "H4", "H5"):
        print(f"\n[{hk}]")
        for fc in funcs:
            if fc in matrix[hk]:
                s = matrix[hk][fc]
                print(f"  {fc:20s} | fol={s['n_folios']:3d} Q={','.join(s['quires']):15s} I={','.join(s['sections']):9s} | tok={s['n_tokens']:5d} len={s['mean_tok_len']:.2f} | q={s['q_pct']:5.2f}% no_chsh={s['no_chsh_pct']:5.2f}% ary={s['ary_pct']:5.2f}% | mg_end={s['mg_end_pct']:5.2f}% y_end={s['y_end_pct']:5.2f}%")

    print("\n=== WITHIN-HAND FUNCTIONAL CONTRASTS (Non-Prosa [Rotulos+Diagramas] minus Prosa) ===")
    for hk, c in within_hand_contrasts.items():
        print(f"  {hk}: {c}")


if __name__ == "__main__":
    main()
