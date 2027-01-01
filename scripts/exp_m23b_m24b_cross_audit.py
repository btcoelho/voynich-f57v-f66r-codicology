import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ZL = os.path.join(ROOT, "data", "ZL3b-n.txt")
DEFAULT_OUT = os.path.join(ROOT, "results", "m23b_m24b_cross_audit.json")


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    return w.replace("-", "").strip()


def parse_zl(path):
    headers = {}
    folios = defaultdict(list)
    folio_order = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                headers[fol] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                if fol not in folio_order:
                    folio_order.append(fol)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                prefix_sym = ltype[0] if ltype and ltype[0] in ("@", "*", "+", "=", "#", "~") else ""
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({
                        "line": lnum,
                        "lt": lt,
                        "prefix_sym": prefix_sym,
                        "has_pct": "<%>" in text,
                        "tokens": toks,
                    })
    return headers, folios, folio_order


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_ZL)
    ap.add_argument("--output", default=DEFAULT_OUT)
    args = ap.parse_args()

    headers, folios, folio_order = parse_zl(args.input)
    all_prose, all_rings, s_paras = [], [], []
    for fol in folio_order:
        if fol not in folios:
            continue
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        cur_para = None
        fol_paras = []
        for ln in folios[fol]:
            toks = ln["tokens"]
            if ln["lt"].startswith("P"):
                is_start = ln["has_pct"] or ln["prefix_sym"] == "@"
                if is_start or cur_para is None:
                    if cur_para is not None:
                        fol_paras.append(cur_para)
                    cur_para = {"folio": fol, "Q": q, "H": h, "I": sec, "tokens": list(toks)}
                else:
                    cur_para["tokens"].extend(toks)
            else:
                if cur_para is not None:
                    fol_paras.append(cur_para)
                    cur_para = None
                if ln["lt"] in ("Cc", "Cr"):
                    all_rings.append({"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks})
        if cur_para is not None:
            fol_paras.append(cur_para)
        for idx, p in enumerate(fol_paras):
            p["para_idx"] = idx
            all_prose.append(p)
            if sec == "S":
                s_paras.append(p)

    prose_tok_counts = Counter(t for p in all_prose for t in p["tokens"])
    prose_tok_secs = defaultdict(set)
    for p in all_prose:
        for t in p["tokens"]:
            prose_tok_secs[t].add(p["I"])

    z_toks_raw = [t for r in all_rings if r["I"] == "Z" for t in r["tokens"]]
    m23b_inv = {t for t in z_toks_raw if 1 <= prose_tok_counts.get(t, 0) <= 15}
    m24b_inv = {t for t in m23b_inv if len(prose_tok_secs[t]) <= 2}
    poly_only = m23b_inv - m24b_inv

    # Load M23B and M24B top-10 lists if present
    m23b_json = os.path.join(ROOT, "results", "m23b_q10_corrected_matched_null_audit.json")
    m24b_json = os.path.join(ROOT, "results", "m24b_q11_length_quire_adjusted.json")
    with open(m23b_json, "r", encoding="utf-8") as f:
        d23 = json.load(f)
    with open(m24b_json, "r", encoding="utf-8") as f:
        d24 = json.load(f)

    m23b_top10 = set(d23["sensitivity_and_ablations"]["Rings_Z->S"]["top10_removed"])
    m24b_top10 = set(d24["section_4_5_quire_T_analysis"]["top10_Z_in_T"])

    # Per-token correspondence across M23B and M24B
    rows = []
    for t in sorted(m23b_inv):
        hits_H = [f"{p['folio']}#p{p['para_idx']}" for p in s_paras if p["Q"] == "H" and t in set(p["tokens"])]
        hits_T = [f"{p['folio']}#p{p['para_idx']}" for p in s_paras if p["Q"] == "T" and t in set(p["tokens"])]
        occ_S = sum(p["tokens"].count(t) for p in s_paras)
        sz_paras = [f"{p['folio']}#p{p['para_idx']}" for p in s_paras if len(set(p["tokens"]) & m24b_inv) >= 2 and t in set(p["tokens"])]
        rows.append({
            "token": t,
            "global_prose_freq": prose_tok_counts[t],
            "n_prose_secs": len(prose_tok_secs[t]),
            "prose_secs": sorted(prose_tok_secs[t]),
            "in_m23b_inv_204": True,
            "in_m24b_clean_127": t in m24b_inv,
            "in_m23b_top10": t in m23b_top10,
            "in_m24b_top10_T": t in m24b_top10,
            "hits_S_total": len(hits_H) + len(hits_T),
            "hits_S_H": len(hits_H),
            "hits_S_T": len(hits_T),
            "occ_S_total": occ_S,
            "n_m24_sz_paras": len(sz_paras),
        })

    rows.sort(key=lambda r: (-r["hits_S_total"], -r["global_prose_freq"], r["token"]))

    # Quantify overlap of excess
    m23_obs_top10 = sum(r["hits_S_total"] for r in rows if r["in_m23b_top10"])
    m24_T_obs_top10 = sum(r["hits_S_T"] for r in rows if r["in_m24b_top10_T"])
    m23_obs_clean = sum(r["hits_S_total"] for r in rows if r["in_m24b_clean_127"])
    m23_obs_poly = sum(r["hits_S_total"] for r in rows if not r["in_m24b_clean_127"])

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "experiment": "M23B_M24B_Cross_Audit",
        "metadata": {
            "input": args.input,
            "input_sha256": sha256_file(args.input),
            "elapsed_sec": elapsed,
        },
        "methodological_comparison": {
            "shared_data_source": "ZL3b-n.txt (same 279 S paragraphs, same clean_word and Cc/Cr ring parser)",
            "inventory_difference": {
                "M23B_Rings_Z": len(m23b_inv),
                "M24B_r_z_clean_15": len(m24b_inv),
                "polyvalent_tokens_in_M23B_only": len(poly_only),
                "m24b_is_strict_subset_of_m23b": m24b_inv.issubset(m23b_inv),
            },
            "unit_difference": {
                "M23B": "paragraph-type hits summed across S (279 paragraphs: H+T)",
                "M24B": "binary hits_ge2 / count hits_z_distinct / occ_z_total per paragraph, plus T-only matched null (272 paragraphs)",
            },
            "top10_overlap": {
                "M23B_top10": sorted(m23b_top10),
                "M24B_T_top10": sorted(m24b_top10),
                "shared_between_both_top10": sorted(m23b_top10 & m24b_top10),
                "M23B_hits_S_total": sum(r["hits_S_total"] for r in rows),
                "M23B_hits_S_from_clean127": m23_obs_clean,
                "M23B_hits_S_from_poly77": m23_obs_poly,
                "M23B_hits_S_from_M23B_top10": m23_obs_top10,
                "M24B_T_hits_total": sum(r["hits_S_T"] for r in rows if r["in_m24b_clean_127"]),
                "M24B_T_hits_from_M24B_top10": m24_T_obs_top10,
            },
        },
        "top30_token_correspondence": rows[:30],
        "all_204_tokens_summary_count": len(rows),
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {args.output} in {elapsed}s")


if __name__ == "__main__":
    main()
