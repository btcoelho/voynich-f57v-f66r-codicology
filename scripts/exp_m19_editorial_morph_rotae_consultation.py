import csv
import json
import math
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
V01_CSV = os.path.join(ROOT, "comparative_corpus", "annotations", "protocol_v0.1_coding_sheet.csv")
V03_CSV = os.path.join(ROOT, "comparative_corpus", "annotations", "protocol_v0.3_integrated_coding_sheet.csv")
OUT_JSON = os.path.join(ROOT, "results", "m19_editorial_morph_rotae_consultation.json")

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
    return headers, folios, folio_order


def auc_score(y_true, y_score):
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1] == 1)
        rank_sum += pos_in_tie * avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fit_logistic_gd(X, y, lr=0.25, steps=300, l2=0.01):
    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n, d = Xa.shape
    means = Xa.mean(axis=0)
    stds = Xa.std(axis=0)
    stds = np.where(stds > 1e-12, stds, 1.0)
    Xs = (Xa - means) / stds
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(steps):
        z = np.clip(b + Xs @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - ya
        b -= lr * float(err.mean())
        w -= lr * ((Xs.T @ err) / n + l2 * w)
    return w, b, means, stds


def predict_logistic(X, model):
    w, b, means, stds = model
    Xa = np.asarray(X, dtype=np.float64)
    Xs = (Xa - means) / stds
    z = np.clip(b + Xs @ w, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).tolist()


def eval_group_oos(records, feat_fn, y_fn, group_key):
    groups = sorted({r[group_key] for r in records})
    y_all, p_all = [], []
    by_group = {}
    for g in groups:
        train = [r for r in records if r[group_key] != g]
        test = [r for r in records if r[group_key] == g]
        y_tr = [y_fn(r) for r in train]
        y_te = [y_fn(r) for r in test]
        if len(set(y_tr)) < 2 or len(set(y_te)) < 2:
            continue
        model = fit_logistic_gd([feat_fn(r) for r in train], y_tr)
        preds = predict_logistic([feat_fn(r) for r in test], model)
        g_auc = auc_score(y_te, preds)
        by_group[g] = {
            "n_test": len(test),
            "n_pos": sum(y_te),
            "n_neg": len(y_te) - sum(y_te),
            "auc": round(g_auc, 4) if g_auc is not None else None,
        }
        y_all.extend(y_te)
        p_all.extend(preds)
    overall = auc_score(y_all, p_all)
    return round(overall, 4) if overall is not None else None, by_group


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


def ring_periodicity_metrics(toks):
    n = len(toks)
    if n < 4:
        return None
    ttr = len(set(toks)) / n
    c = Counter(toks)
    if len(c) <= 1:
        h_norm = 0.0
    else:
        ent = -sum((v / n) * math.log2(v / n) for v in c.values())
        h_norm = ent / math.log2(len(c))
    # Exact token autocorrelation and prefix-class autocorrelation for lags 2..min(20, n//2)
    max_lag = min(20, n // 2)
    best_tok_ac, best_tok_lag = 0.0, None
    best_pref_ac, best_pref_lag = 0.0, None
    prefs = [t[:2] if len(t) >= 2 else t for t in toks]
    for lag in range(2, max_lag + 1):
        matches_tok = sum(1 for i in range(n - lag) if toks[i] == toks[i + lag]) / (n - lag)
        if matches_tok > best_tok_ac:
            best_tok_ac, best_tok_lag = matches_tok, lag
        matches_pref = sum(1 for i in range(n - lag) if prefs[i] == prefs[i + lag]) / (n - lag)
        if matches_pref > best_pref_ac:
            best_pref_ac, best_pref_lag = matches_pref, lag
    return {
        "n_tokens": n,
        "ttr": round(ttr, 4),
        "h_norm": round(h_norm, 4),
        "max_tok_ac": round(best_tok_ac, 4),
        "best_tok_lag": best_tok_lag,
        "max_pref_ac": round(best_pref_ac, 4),
        "best_pref_lag": best_pref_lag,
    }


def jaccard(s1, s2):
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def main():
    headers, folios, folio_order = parse_zl(ZL_PATH)

    # ---------------------------------------------------------
    # Q4: Editorial Integration (Medieval 78 audited folios / 11 MSS vs Voynich)
    # ---------------------------------------------------------
    med_v01 = [r for r in csv.DictReader(open(V01_CSV, encoding="utf-8")) if r["confidence"] == "certain"]
    med_v03 = [r for r in csv.DictReader(open(V03_CSV, encoding="utf-8")) if r["confidence"] == "certain"]

    med_ms_stats = {}
    # v0.1 MSS
    for ms in sorted({r["manuscript_id"] for r in med_v01}):
        sub = [r for r in med_v01 if r["manuscript_id"] == ms]
        strata = {r["stratum"] for r in sub}
        forms = {r["body_form"] for r in sub}
        ext_pct = round(100 * sum(1 for r in sub if r["boundary_signal"] in ("initial", "rubric", "colour", "paragraph_break")) / len(sub), 1)
        med_ms_stats[ms] = {
            "corpus": "v0.1",
            "n_folios": len(sub),
            "n_strata": len(strata),
            "n_body_forms": len(forms),
            "mixed_folio_pct": 0.0,  # 0/48 in v0.1
            "explicit_ext_boundary_pct": ext_pct,
        }
    # v0.3 MSS (integrated compendia)
    for ms in sorted({r["manuscript_id"] for r in med_v03}):
        sub = [r for r in med_v03 if r["manuscript_id"] == ms]
        forms = {r["body_form"] for r in sub}
        mixed_pct = round(100 * sum(1 for r in sub if r["mixed_prose_diagram_folio"] == "yes") / len(sub), 1)
        ext_pct = round(100 * sum(1 for r in sub if r["boundary_signal"] in ("initial", "rubric", "colour")) / len(sub), 1)
        med_ms_stats[ms] = {
            "corpus": "v0.3_integrated",
            "tradition": sub[0]["tradition"],
            "n_folios": len(sub),
            "n_body_forms": len(forms),
            "mixed_folio_pct": mixed_pct,
            "explicit_ext_boundary_pct": ext_pct,
        }

    # Voynich entries & folio-level regime tracking
    voy_prose, voy_labels, voy_rings = [], [], []
    folio_regimes = defaultdict(set)
    quire_regimes = defaultdict(set)
    hand_regimes = defaultdict(set)
    folio_first_line_is_para_start = []
    folio_paragraphs = defaultdict(list)

    for fol in folio_order:
        if fol not in folios:
            continue
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        lines = folios[fol]
        if lines and lines[0]["lt"].startswith("P"):
            folio_first_line_is_para_start.append((fol, sec, int(lines[0]["is_para_start"])))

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
                        folio_paragraphs[fol].append(cur_para)
                    cur_para = {
                        "folio": fol, "Q": q, "H": h, "I": sec, "cls": "Prose",
                        "has_ext_marker": int(ln["is_para_start"]), "tokens": list(toks),
                    }
                else:
                    cur_para["tokens"].extend(toks)
            else:
                if cur_para is not None:
                    voy_prose.append(cur_para)
                    folio_paragraphs[fol].append(cur_para)
                    cur_para = None
                if ln["lt"].startswith("L"):
                    folio_regimes[fol].add("Labels")
                    quire_regimes[q].add("Labels")
                    hand_regimes[f"H{h}"].add("Labels")
                    voy_labels.append({
                        "folio": fol, "Q": q, "H": h, "I": sec, "cls": "Labels",
                        "has_ext_marker": 0, "tokens": toks, "lt": ln["lt"],
                    })
                elif ln["lt"] in ("Cc", "Cr"):
                    folio_regimes[fol].add("Rings")
                    quire_regimes[q].add("Rings")
                    hand_regimes[f"H{h}"].add("Rings")
                    voy_rings.append({
                        "folio": fol, "Q": q, "H": h, "I": sec, "cls": "Rings",
                        "has_ext_marker": 0, "tokens": toks, "lt": ln["lt"],
                    })
        if cur_para is not None:
            voy_prose.append(cur_para)
            folio_paragraphs[fol].append(cur_para)

    all_entries = voy_prose + voy_labels + voy_rings
    for e in all_entries:
        e["page_type"] = "mixed_page" if len(folio_regimes[e["folio"]]) >= 2 else "pure_page"

    q4_editorial_integration = {
        "medieval_11_mss": med_ms_stats,
        "medieval_summary": {
            "total_audited_folios": len(med_v01) + len(med_v03),
            "v01_mixed_folio_pct": 0.0,
            "v03_integrated_mixed_folio_pct": round(100 * sum(1 for r in med_v03 if r["mixed_prose_diagram_folio"] == "yes") / len(med_v03), 1),
            "v03_astro_cosmo_mixed_pct": round(100 * sum(1 for r in med_v03 if r["tradition"] == "astro_cosmo" and r["mixed_prose_diagram_folio"] == "yes") / sum(1 for r in med_v03 if r["tradition"] == "astro_cosmo"), 1),
            "v03_med_diag_mixed_pct": round(100 * sum(1 for r in med_v03 if r["tradition"] == "med_diag" and r["mixed_prose_diagram_folio"] == "yes") / sum(1 for r in med_v03 if r["tradition"] == "med_diag"), 1),
            "v03_explicit_ext_boundary_pct": round(100 * sum(1 for r in med_v03 if r["boundary_signal"] in ("initial", "rubric", "colour")) / len(med_v03), 1),
        },
        "voynich_summary": {
            "n_folios": len(folio_regimes),
            "mixed_folio_pct": round(100 * sum(1 for s in folio_regimes.values() if len(s) >= 2) / len(folio_regimes), 1),
            "folios_all_3_regimes_pct": round(100 * sum(1 for s in folio_regimes.values() if len(s) == 3) / len(folio_regimes), 1),
            "quires_ge2_regimes_pct": round(100 * sum(1 for s in quire_regimes.values() if len(s) >= 2) / len(quire_regimes), 1),
            "hands_all_3_regimes": sorted([k for k, v in hand_regimes.items() if len(v) == 3]),
            "prose_ext_marker_pct": round(100 * sum(e["has_ext_marker"] for e in voy_prose) / len(voy_prose), 1),
            "nonprose_ext_marker_pct": 0.0,
        },
    }

    # ---------------------------------------------------------
    # Q5: Morphological Convention OOS by Hand (LOHO), Quire (LOQO), and Page Type
    # Strictly internal morphology (NO entry length, NO external <%> marker!)
    # ---------------------------------------------------------
    def morph_feats(e):
        toks = e["tokens"]
        nt = len(toks)
        ft = toks[0]
        return [
            int(ft.startswith("o")),
            int(ft.startswith("ot") or ft.startswith("ok")),
            int(ft[0] in ("t", "k", "p", "f")),
            sum(1 for t in toks if t.startswith("q")) / nt,
            sum(1 for t in toks if "ch" not in t and "sh" not in t) / nt,
            sum(1 for t in toks if t.endswith("m")) / nt,
        ]

    def run_q5_pair(name, pos_cls, neg_cls):
        sub = [e for e in all_entries if e["cls"] in (pos_cls, neg_cls)]
        y_fn = lambda e: 1 if e["cls"] == pos_cls else 0
        loho_auc, loho_by_hand = eval_group_oos(sub, morph_feats, y_fn, "H")
        loqo_auc, _ = eval_group_oos(sub, morph_feats, y_fn, "Q")
        loso_auc, _ = eval_group_oos(sub, morph_feats, y_fn, "I")
        # Page-type control: train on pure pages, test on mixed pages (and vice versa), plus within mixed pages
        pure_sub = [e for e in sub if e["page_type"] == "pure_page"]
        mixed_sub = [e for e in sub if e["page_type"] == "mixed_page"]
        mixed_loho, _ = eval_group_oos(mixed_sub, morph_feats, y_fn, "H")
        mixed_loqo, _ = eval_group_oos(mixed_sub, morph_feats, y_fn, "Q")

        # Cross page-type generalization (if both pure and mixed have both classes)
        cross_pure_to_mixed = None
        if len({y_fn(e) for e in pure_sub}) == 2 and len({y_fn(e) for e in mixed_sub}) == 2:
            m = fit_logistic_gd([morph_feats(e) for e in pure_sub], [y_fn(e) for e in pure_sub])
            p = predict_logistic([morph_feats(e) for e in mixed_sub], m)
            cross_pure_to_mixed = round(auc_score([y_fn(e) for e in mixed_sub], p), 4)

        return {
            "n_pos": sum(1 for e in sub if e["cls"] == pos_cls),
            "n_neg": sum(1 for e in sub if e["cls"] == neg_cls),
            "LOHO_AUC": loho_auc,
            "LOQO_AUC": loqo_auc,
            "LOSO_AUC": loso_auc,
            "LOHO_by_hand": loho_by_hand,
            "within_mixed_pages_n": len(mixed_sub),
            "within_mixed_pages_LOHO_AUC": mixed_loho,
            "within_mixed_pages_LOQO_AUC": mixed_loqo,
            "train_pure_test_mixed_AUC": cross_pure_to_mixed,
        }

    q5_morphological_convention = {
        "Prose_vs_Labels": run_q5_pair("Prose_vs_Labels", "Prose", "Labels"),
        "Prose_vs_Rings": run_q5_pair("Prose_vs_Rings", "Prose", "Rings"),
        "Rings_vs_Labels": run_q5_pair("Rings_vs_Labels", "Rings", "Labels"),
    }

    # ---------------------------------------------------------
    # Q6: Rotae Compared (Periodic vs Non-Periodic, Cc vs Cr, Order & Text-Space)
    # ---------------------------------------------------------
    ring_metrics = []
    for r in voy_rings:
        m = ring_periodicity_metrics(r["tokens"])
        if m:
            toks = r["tokens"]
            nt = len(toks)
            m["folio"] = r["folio"]
            m["lt"] = r["lt"]
            m["I"] = r["I"]
            m["H"] = r["H"]
            m["init_o"] = int(toks[0].startswith("o"))
            m["q_init_pct"] = round(100 * sum(1 for t in toks if t.startswith("q")) / nt, 1)
            m["end_m_pct"] = round(100 * sum(1 for t in toks if t.endswith("m")) / nt, 1)
            # First half vs second half o-init rate (positional gradient inside ring)
            mid = nt // 2
            m["o_first_half_pct"] = round(100 * sum(1 for t in toks[:mid] if t.startswith("o")) / max(1, mid), 1)
            m["o_second_half_pct"] = round(100 * sum(1 for t in toks[mid:] if t.startswith("o")) / max(1, nt - mid), 1)
            ring_metrics.append(m)

    periodic_rings = [m for m in ring_metrics if m["max_tok_ac"] >= 0.40]
    cc_rings = [m for m in ring_metrics if m["lt"] == "Cc"]
    cr_rings = [m for m in ring_metrics if m["lt"] == "Cr"]

    q6_rotae = {
        "n_rings_ge4w": len(ring_metrics),
        "n_cc_circular": len(cc_rings),
        "n_cr_radial": len(cr_rings),
        "n_strictly_periodic_tok_ac_ge040": len(periodic_rings),
        "periodic_rings_list": [
            {"folio": m["folio"], "lt": m["lt"], "n_tokens": m["n_tokens"], "ttr": m["ttr"], "max_tok_ac": m["max_tok_ac"], "best_tok_lag": m["best_tok_lag"]}
            for m in periodic_rings
        ],
        "overall_rings": {
            "n_tokens": stats_num([m["n_tokens"] for m in ring_metrics]),
            "ttr": stats_num([m["ttr"] for m in ring_metrics]),
            "h_norm": stats_num([m["h_norm"] for m in ring_metrics]),
            "max_tok_ac": stats_num([m["max_tok_ac"] for m in ring_metrics]),
            "max_pref_ac": stats_num([m["max_pref_ac"] for m in ring_metrics]),
            "o_first_half_mean_pct": round(sum(m["o_first_half_pct"] for m in ring_metrics) / len(ring_metrics), 1),
            "o_second_half_mean_pct": round(sum(m["o_second_half_pct"] for m in ring_metrics) / len(ring_metrics), 1),
        },
        "Cc_vs_Cr": {
            "Cc": {
                "n": len(cc_rings),
                "n_tokens_median": stats_num([m["n_tokens"] for m in cc_rings])["median"] if cc_rings else None,
                "ttr_mean": round(sum(m["ttr"] for m in cc_rings) / len(cc_rings), 3) if cc_rings else None,
                "max_tok_ac_mean": round(sum(m["max_tok_ac"] for m in cc_rings) / len(cc_rings), 3) if cc_rings else None,
                "init_o_pct": round(100 * sum(m["init_o"] for m in cc_rings) / len(cc_rings), 1) if cc_rings else None,
            },
            "Cr": {
                "n": len(cr_rings),
                "n_tokens_median": stats_num([m["n_tokens"] for m in cr_rings])["median"] if cr_rings else None,
                "ttr_mean": round(sum(m["ttr"] for m in cr_rings) / len(cr_rings), 3) if cr_rings else None,
                "max_tok_ac_mean": round(sum(m["max_tok_ac"] for m in cr_rings) / len(cr_rings), 3) if cr_rings else None,
                "init_o_pct": round(100 * sum(m["init_o"] for m in cr_rings) / len(cr_rings), 1) if cr_rings else None,
            },
        },
    }

    # ---------------------------------------------------------
    # 4th Question: Consultation Architecture vs Linear Reading
    # ---------------------------------------------------------
    # 1. Folio boundary alignment: how often does a prose folio start with a new paragraph (<%> / @)?
    # Compare against baseline paragraph-start rate across all prose lines!
    all_p_lines = [ln for fol in folio_order for ln in folios.get(fol, []) if ln["lt"].startswith("P")]
    baseline_p_start_rate = sum(1 for ln in all_p_lines if ln["is_para_start"]) / len(all_p_lines)
    folio_start_rate = sum(x[2] for x in folio_first_line_is_para_start) / len(folio_first_line_is_para_start)

    by_sec_fol_start = {}
    for sec in sorted({x[1] for x in folio_first_line_is_para_start}):
        sub = [x for x in folio_first_line_is_para_start if x[1] == sec]
        by_sec_fol_start[sec] = {
            "n_prose_start_folios": len(sub),
            "starts_with_para_marker_pct": round(100 * sum(x[2] for x in sub) / len(sub), 1),
        }

    # 2. Unit density per folio by section (paragraphs per folio, words per folio)
    unit_arch_by_sec = {}
    for sec in sorted({headers[f].get("I", "") for f in folio_regimes if headers[f].get("I", "")}):
        sec_fols = [f for f in folio_regimes if headers[f].get("I", "") == sec]
        p_counts = [len(folio_paragraphs[f]) for f in sec_fols if folio_paragraphs[f]]
        w_counts = [sum(len(p["tokens"]) for p in folio_paragraphs[f]) for f in sec_fols if folio_paragraphs[f]]
        unit_arch_by_sec[sec] = {
            "n_folios": len(sec_fols),
            "n_prose_folios": len(p_counts),
            "paras_per_prose_folio_median": stats_num(p_counts)["median"] if p_counts else 0,
            "words_per_prose_folio_median": stats_num(w_counts)["median"] if w_counts else 0,
            "single_or_two_para_folio_pct": round(100 * sum(1 for c in p_counts if c <= 2) / len(p_counts), 1) if p_counts else 0.0,
        }

    # 3. Lexical continuity (Jaccard) within same folio vs adjacent folios in same section vs non-adjacent same section
    intra_folio_jacc = defaultdict(list)
    adj_folio_jacc = defaultdict(list)
    nonadj_folio_jacc = defaultdict(list)

    for sec in sorted({headers[f].get("I", "") for f in folio_regimes if headers[f].get("I", "")}):
        sec_fols = [f for f in folio_order if f in folio_paragraphs and headers.get(f, {}).get("I", "") == sec and folio_paragraphs[f]]
        # Intra-folio paragraph pairs
        for f in sec_fols:
            ps = folio_paragraphs[f]
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    intra_folio_jacc[sec].append(jaccard(set(ps[i]["tokens"]), set(ps[j]["tokens"])))
        # Adjacent folio pairs (last para of f_i vs first para of f_{i+1})
        for i in range(len(sec_fols) - 1):
            f1, f2 = sec_fols[i], sec_fols[i + 1]
            p1, p2 = folio_paragraphs[f1][-1], folio_paragraphs[f2][0]
            adj_folio_jacc[sec].append(jaccard(set(p1["tokens"]), set(p2["tokens"])))
        # Non-adjacent folio pairs (distance >= 3)
        for i in range(len(sec_fols)):
            for j in range(i + 3, min(len(sec_fols), i + 8)):
                p1, p2 = folio_paragraphs[sec_fols[i]][0], folio_paragraphs[sec_fols[j]][0]
                nonadj_folio_jacc[sec].append(jaccard(set(p1["tokens"]), set(p2["tokens"])))

    continuity_by_sec = {}
    for sec in sorted(set(intra_folio_jacc.keys()) | set(adj_folio_jacc.keys())):
        continuity_by_sec[sec] = {
            "intra_folio_jaccard_mean": round(sum(intra_folio_jacc[sec]) / len(intra_folio_jacc[sec]), 4) if intra_folio_jacc[sec] else None,
            "adj_folio_jaccard_mean": round(sum(adj_folio_jacc[sec]) / len(adj_folio_jacc[sec]), 4) if adj_folio_jacc[sec] else None,
            "nonadj_folio_jaccard_mean": round(sum(nonadj_folio_jacc[sec]) / len(nonadj_folio_jacc[sec]), 4) if nonadj_folio_jacc[sec] else None,
            "n_intra_pairs": len(intra_folio_jacc[sec]),
            "n_adj_pairs": len(adj_folio_jacc[sec]),
        }

    q4_consultation = {
        "folio_boundary_reset": {
            "n_prose_opening_folios": len(folio_first_line_is_para_start),
            "folio_starts_with_para_marker_pct": round(100 * folio_start_rate, 1),
            "baseline_prose_line_para_start_pct": round(100 * baseline_p_start_rate, 1),
            "ratio_folio_start_over_baseline": round(folio_start_rate / baseline_p_start_rate, 2),
            "by_section": by_sec_fol_start,
        },
        "unit_architecture_by_section": unit_arch_by_sec,
        "lexical_continuity_jaccard_by_section": continuity_by_sec,
    }

    out = {
        "experiment": "M19_Editorial_Morph_Rotae_Consultation",
        "Q4_editorial_integration": q4_editorial_integration,
        "Q5_morphological_convention_oos": q5_morphological_convention,
        "Q6_rotae_compared": q6_rotae,
        "Q7_consultation_vs_linear_architecture": q4_consultation,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {OUT_JSON}")
    print("Q5 LOHO/LOQO:", json.dumps({k: {"LOHO": v["LOHO_AUC"], "LOQO": v["LOQO_AUC"], "mixed_LOHO": v["within_mixed_pages_LOHO_AUC"], "pure_to_mixed": v["train_pure_test_mixed_AUC"]} for k, v in q5_morphological_convention.items()}, indent=2))
    print("Q6 Rotae:", json.dumps({"n_rings": q6_rotae["n_rings_ge4w"], "n_periodic": q6_rotae["n_strictly_periodic_tok_ac_ge040"], "periodic": q6_rotae["periodic_rings_list"], "Cc_vs_Cr": q6_rotae["Cc_vs_Cr"]}, indent=2))
    print("Consultation:", json.dumps(q4_consultation["folio_boundary_reset"], indent=2))
    print("Unit arch:", json.dumps(unit_arch_by_sec, indent=2))
    print("Continuity:", json.dumps(continuity_by_sec, indent=2))


if __name__ == "__main__":
    main()
