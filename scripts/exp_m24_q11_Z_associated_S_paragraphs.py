import json
import math
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))), "data", "ZL3b-n.txt")
OUT_JSON = os.path.join(ROOT, "results", "m24_q11_Z_associated_S_paragraphs.json")

random.seed(42)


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
                is_para_start = ltype.startswith("@") or ltype.startswith("*") or "<%>" in text
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({
                        "line": lnum,
                        "lt": lt,
                        "raw_ltype": ltype,
                        "prefix_sym": prefix_sym,
                        "has_pct": "<%>" in text,
                        "is_para_start": is_para_start,
                        "tokens": toks,
                    })
    return headers, folios, folio_order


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


def perm_diff_p(vals_a, vals_b, n_perm=1000):
    obs = (sum(vals_a) / len(vals_a)) - (sum(vals_b) / len(vals_b))
    pool = list(vals_a) + list(vals_b)
    na = len(vals_a)
    rng = random.Random(42)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        d = (sum(pool[:na]) / na) - (sum(pool[na:]) / (len(pool) - na))
        if abs(d) >= abs(obs) - 1e-12:
            ge += 1
    return round(obs, 4), round((ge + 1) / (n_perm + 1), 4)


def main():
    headers, folios, folio_order = parse_zl(ZL_PATH)

    all_prose, all_rings = [], []
    folio_has_nonprose = {}
    s_paras = []

    for fol in folio_order:
        if fol not in folios:
            continue
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        lines = folios[fol]
        folio_has_nonprose[fol] = any(not ln["lt"].startswith("P") for ln in lines)

        cur_para = None
        fol_paras = []
        for ln in lines:
            toks = ln["tokens"]
            if ln["lt"].startswith("P"):
                # Note: in ZL, paragraph start is @P0 or <*> / <%>
                is_start = ln["has_pct"] or ln["prefix_sym"] == "@"
                if is_start or cur_para is None:
                    if cur_para is not None:
                        fol_paras.append(cur_para)
                    cur_para = {
                        "folio": fol,
                        "Q": q,
                        "H": h,
                        "I": sec,
                        "side": "r" if "r" in fol else "v",
                        "open_sym": ln["prefix_sym"] or ("pct" if ln["has_pct"] else "none"),
                        "open_raw_lt": ln["raw_ltype"],
                        "n_lines": 1,
                        "tokens": list(toks),
                    }
                else:
                    cur_para["tokens"].extend(toks)
                    cur_para["n_lines"] += 1
            else:
                if cur_para is not None:
                    fol_paras.append(cur_para)
                    cur_para = None
                if ln["lt"] in ("Cc", "Cr"):
                    all_rings.append({"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks})
        if cur_para is not None:
            fol_paras.append(cur_para)

        for idx, p in enumerate(fol_paras):
            p["para_idx_in_folio"] = idx
            p["n_paras_in_folio"] = len(fol_paras)
            p["is_first_para"] = int(idx == 0)
            p["is_last_para"] = int(idx == len(fol_paras) - 1)
            p["folio_has_nonprose"] = int(folio_has_nonprose[fol])
            all_prose.append(p)
            if sec == "S":
                s_paras.append(p)

    # Prose rare vocab & Z-ring clean repertoire (1 <= prose_freq <= 15, <= 2 prose sections)
    prose_tok_counts = Counter(t for p in all_prose for t in p["tokens"])
    prose_tok_secs = defaultdict(set)
    for p in all_prose:
        for t in p["tokens"]:
            prose_tok_secs[t].add(p["I"])

    z_rare_all = {t for r in all_rings if r["I"] == "Z" for t in r["tokens"] if 1 <= prose_tok_counts.get(t, 0) <= 15}
    z_rare_clean = {t for t in z_rare_all if len(prose_tok_secs[t]) <= 2}
    non_z_rare = {w for w, c in prose_tok_counts.items() if 1 <= c <= 15 and w not in z_rare_all}

    # Score every S paragraph
    for idx, p in enumerate(s_paras):
        toks = p["tokens"]
        nt = len(toks)
        vocab = set(toks)
        p["s_global_idx"] = idx
        p["n_tokens"] = nt
        p["hits_z_clean"] = len(vocab & z_rare_clean)
        p["hits_z_all"] = len(vocab & z_rare_all)
        p["non_z_rare_density"] = len(vocab & non_z_rare) / nt
        p["z_clean_density"] = p["hits_z_clean"] / nt
        ft = toks[0]
        p["init_gallows"] = int(ft[0] in ("t", "k", "p", "f"))
        p["init_o"] = int(ft.startswith("o"))
        p["tok_q_pct"] = sum(1 for t in toks if t.startswith("q")) / nt
        p["tok_o_pct"] = sum(1 for t in toks if t.startswith("o")) / nt
        p["tok_no_chsh_pct"] = sum(1 for t in toks if "ch" not in t and "sh" not in t) / nt
        p["tok_end_m_pct"] = sum(1 for t in toks if t.endswith("m")) / nt
        p["tok_end_y_pct"] = sum(1 for t in toks if t.endswith("y")) / nt
        p["ttr"] = len(vocab) / nt
        p["mean_tlen"] = sum(len(t) for t in toks) / nt
        p["is_star_open"] = int("*" in p["open_raw_lt"] or p["open_sym"] == "*")

    # Pre-registered selection rule:
    # S_Z: hits_z_clean >= 2
    # S_Ctrl_all: hits_z_clean == 0
    # S_Ctrl_matched: 1-to-1 length-matched (closest n_tokens without replacement) from S_Ctrl_all
    s_z = [p for p in s_paras if p["hits_z_clean"] >= 2]
    s_ctrl_pool = [p for p in s_paras if p["hits_z_clean"] == 0]

    used = set()
    s_ctrl_matched = []
    # Match in deterministic order (sorted by n_tokens descending so tightest matches at tail/head)
    for pz in sorted(s_z, key=lambda x: -x["n_tokens"]):
        best_i, best_diff = None, 10**9
        for i, pc in enumerate(s_ctrl_pool):
            if i in used:
                continue
            diff = abs(pc["n_tokens"] - pz["n_tokens"])
            if diff < best_diff:
                best_diff = diff
                best_i = i
        if best_i is not None:
            used.add(best_i)
            s_ctrl_matched.append(s_ctrl_pool[best_i])

    def summarize_group(grp, name):
        n = len(grp)
        return {
            "name": name,
            "n_paras": n,
            "n_tokens": stats_num([p["n_tokens"] for p in grp]),
            "n_lines": stats_num([p["n_lines"] for p in grp]),
            "para_idx_in_folio": stats_num([p["para_idx_in_folio"] for p in grp]),
            "is_first_para_pct": round(100 * sum(p["is_first_para"] for p in grp) / n, 1),
            "is_last_para_pct": round(100 * sum(p["is_last_para"] for p in grp) / n, 1),
            "non_z_rare_density_pct": round(100 * sum(p["non_z_rare_density"] for p in grp) / n, 2),
            "init_gallows_pct": round(100 * sum(p["init_gallows"] for p in grp) / n, 1),
            "init_o_pct": round(100 * sum(p["init_o"] for p in grp) / n, 1),
            "tok_q_pct": round(100 * sum(p["tok_q_pct"] for p in grp) / n, 2),
            "tok_o_pct": round(100 * sum(p["tok_o_pct"] for p in grp) / n, 2),
            "tok_no_chsh_pct": round(100 * sum(p["tok_no_chsh_pct"] for p in grp) / n, 2),
            "tok_end_m_pct": round(100 * sum(p["tok_end_m_pct"] for p in grp) / n, 2),
            "tok_end_y_pct": round(100 * sum(p["tok_end_y_pct"] for p in grp) / n, 2),
            "ttr_mean": round(sum(p["ttr"] for p in grp) / n, 4),
            "mean_tlen": round(sum(p["mean_tlen"] for p in grp) / n, 3),
            "recto_pct": round(100 * sum(1 for p in grp if p["side"] == "r") / n, 1),
            "folio_has_nonprose_pct": round(100 * sum(p["folio_has_nonprose"] for p in grp) / n, 1),
            "open_sym_counts": dict(Counter(p["open_sym"] for p in grp)),
            "hands": dict(Counter(p["H"] for p in grp)),
            "quires": dict(Counter(p["Q"] for p in grp)),
        }

    # Permutation comparisons: S_Z vs S_Ctrl_matched (length-matched!)
    features_to_test = [
        ("n_tokens", lambda p: p["n_tokens"]),
        ("is_first_para", lambda p: p["is_first_para"]),
        ("is_last_para", lambda p: p["is_last_para"]),
        ("non_z_rare_density", lambda p: p["non_z_rare_density"]),
        ("init_gallows", lambda p: p["init_gallows"]),
        ("init_o", lambda p: p["init_o"]),
        ("tok_q_pct", lambda p: p["tok_q_pct"]),
        ("tok_o_pct", lambda p: p["tok_o_pct"]),
        ("tok_no_chsh_pct", lambda p: p["tok_no_chsh_pct"]),
        ("tok_end_m_pct", lambda p: p["tok_end_m_pct"]),
        ("tok_end_y_pct", lambda p: p["tok_end_y_pct"]),
        ("ttr", lambda p: p["ttr"]),
        ("mean_tlen", lambda p: p["mean_tlen"]),
        ("recto", lambda p: int(p["side"] == "r")),
        ("folio_has_nonprose", lambda p: p["folio_has_nonprose"]),
    ]

    matched_tests = {}
    for fname, fn in features_to_test:
        d, pval = perm_diff_p([fn(p) for p in s_z], [fn(p) for p in s_ctrl_matched], n_perm=1000)
        matched_tests[fname] = {"diff_SZ_minus_Ctrl": d, "perm_p": pval}

    # Also test Q11.3: spatial & folio/quire distribution of S_Z across S
    s_folios = sorted({p["folio"] for p in s_paras})
    sz_fol_counts = Counter(p["folio"] for p in s_z)
    sz_matched_fol_counts = Counter(p["folio"] for p in s_ctrl_matched)
    obs_n_fols_sz = len(sz_fol_counts)
    obs_max_fol_sz = max(sz_fol_counts.values()) if sz_fol_counts else 0
    # Mean global index of S_Z vs S_Ctrl_matched in S
    idx_diff, idx_p = perm_diff_p([p["s_global_idx"] for p in s_z], [p["s_global_idx"] for p in s_ctrl_matched], n_perm=1000)

    # Permutation of folio dispersion among S paragraphs of matched length (1000 draws)
    # Compare obs_n_fols_sz vs random draws of len(s_z) paragraphs from (s_z + s_ctrl_matched)
    pool_2n = s_z + s_ctrl_matched
    rng = random.Random(42)
    perm_n_fols, perm_max_fol = [], []
    for _ in range(1000):
        samp = rng.sample(pool_2n, len(s_z))
        fc = Counter(p["folio"] for p in samp)
        perm_n_fols.append(len(fc))
        perm_max_fol.append(max(fc.values()))

    q11_3_org = {
        "total_S_folios": len(s_folios),
        "S_Z_folios_hit": obs_n_fols_sz,
        "S_Ctrl_matched_folios_hit": len(sz_matched_fol_counts),
        "perm_mean_folios_hit": round(sum(perm_n_fols) / 1000, 2),
        "perm_p_concentrated_fewer_folios": round((sum(1 for x in perm_n_fols if x <= obs_n_fols_sz) + 1) / 1001, 4),
        "S_Z_max_in_single_folio": obs_max_fol_sz,
        "perm_mean_max_in_folio": round(sum(perm_max_fol) / 1000, 2),
        "S_Z_mean_global_idx_diff_vs_matched": idx_diff,
        "S_Z_global_idx_perm_p": idx_p,
        "S_Z_by_folio": dict(sorted(sz_fol_counts.items())),
        "S_Z_by_quire": dict(Counter(p["Q"] for p in s_z)),
    }

    out = {
        "experiment": "M24_Q11_Z_Associated_S_Paragraphs",
        "pre_registered_rule": {
            "z_rare_clean_n_tokens": len(z_rare_clean),
            "rule": "hits_z_clean >= 2 vs 1-to-1 length-matched hits_z_clean == 0 in S",
            "total_S_paragraphs": len(s_paras),
            "n_S_Z": len(s_z),
            "n_S_Ctrl_all_zero": len(s_ctrl_pool),
            "n_S_Ctrl_matched": len(s_ctrl_matched),
        },
        "group_summaries": {
            "S_Z": summarize_group(s_z, "S_Z (hits_z_clean >= 2)"),
            "S_Ctrl_matched": summarize_group(s_ctrl_matched, "S_Ctrl_matched (hits == 0, length-matched)"),
            "S_Ctrl_all_zero": summarize_group(s_ctrl_pool, "S_Ctrl_all_zero (unmatched)"),
        },
        "matched_permutation_tests_SZ_vs_Ctrl": matched_tests,
        "Q11_3_codicological_organization": q11_3_org,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {OUT_JSON}")
    print("Rule counts:", json.dumps(out["pre_registered_rule"], indent=2))
    print("Matched Perm Tests:", json.dumps(matched_tests, indent=2))
    print("Q11.3 Organization:", json.dumps(q11_3_org, indent=2))


if __name__ == "__main__":
    main()
