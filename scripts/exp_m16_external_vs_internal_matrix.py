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
MED_CSV = os.path.join(ROOT, "comparative_corpus", "annotations", "protocol_v0.1_coding_sheet.csv")
OUT_JSON = os.path.join(ROOT, "results", "m16_external_vs_internal_matrix.json")

random.seed(42)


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
                has_at = ltype.startswith("@")
                has_pct = "<%>" in text
                is_para_start = has_at or has_pct
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({
                        "line": lnum,
                        "lt": lt,
                        "has_at": has_at,
                        "has_pct": has_pct,
                        "is_para_start": is_para_start,
                        "tokens": toks,
                    })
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


def eval_oos_auc(records, feat_fn, y_fn, group_key="folio", k_folds=5):
    # Group-stratified / deterministic k-fold or LOQO
    groups = sorted({r[group_key] for r in records})
    if group_key == "Q":
        folds = [[g] for g in groups]
    else:
        rng = random.Random(42)
        groups_shuf = list(groups)
        rng.shuffle(groups_shuf)
        folds = [groups_shuf[i::k_folds] for i in range(k_folds)]

    y_all, p_all = [], []
    for test_groups in folds:
        tg_set = set(test_groups)
        train = [r for r in records if r[group_key] not in tg_set]
        test = [r for r in records if r[group_key] in tg_set]
        if not train or not test:
            continue
        y_tr = [y_fn(r) for r in train]
        y_te = [y_fn(r) for r in test]
        if len(set(y_tr)) < 2 or len(set(y_te)) < 2:
            continue
        X_tr = [feat_fn(r) for r in train]
        X_te = [feat_fn(r) for r in test]
        model = fit_logistic_gd(X_tr, y_tr)
        preds = predict_logistic(X_te, model)
        y_all.extend(y_te)
        p_all.extend(preds)
    auc = auc_score(y_all, p_all)
    return round(auc, 4) if auc is not None else None, len(y_all)


def entropy_bits(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    c = Counter(labels)
    return -sum((v / n) * math.log2(v / n) for v in c.values() if v > 0)


def mutual_info_bits(labels, x_tuples):
    n = len(labels)
    hy = entropy_bits(labels)
    groups = defaultdict(list)
    for y, x in zip(labels, x_tuples):
        groups[x].append(y)
    hy_given_x = sum((len(ys) / n) * entropy_bits(ys) for ys in groups.values())
    mi = max(0.0, hy - hy_given_x)
    return round(mi, 4), round(hy, 4), round(100.0 * mi / hy, 1) if hy > 0 else 0.0


def token_feats(tok):
    return {
        "q_init": int(tok.startswith("q")),
        "no_chsh": int("ch" not in tok and "sh" not in tok),
        "o_init": int(tok.startswith("o")),
        "ot_init": int(tok.startswith("ot")),
        "ok_init": int(tok.startswith("ok")),
        "gallows_init": int(tok[0] in ("t", "k", "p", "f")),
        "end_m": int(tok.endswith("m")),
        "end_ry_ly": int(tok.endswith("ary") or tok.endswith("aly") or tok.endswith("oly")),
        "tlen": len(tok),
    }


def tlen_matched_diff(toks_a, toks_b, feat_key, n_perm=1000):
    by_len_a = defaultdict(list)
    by_len_b = defaultdict(list)
    for t in toks_a:
        by_len_a[len(t)].append(token_feats(t)[feat_key])
    for t in toks_b:
        by_len_b[len(t)].append(token_feats(t)[feat_key])

    common_lens = sorted(set(by_len_a.keys()) & set(by_len_b.keys()))
    if not common_lens:
        return None
    weights = {L: min(len(by_len_a[L]), len(by_len_b[L])) for L in common_lens}
    total_w = sum(weights.values())
    if total_w == 0:
        return None

    rate_a = sum(weights[L] * (sum(by_len_a[L]) / len(by_len_a[L])) for L in common_lens) / total_w
    rate_b = sum(weights[L] * (sum(by_len_b[L]) / len(by_len_b[L])) for L in common_lens) / total_w
    obs_diff = rate_a - rate_b

    strata = []
    for L in common_lens:
        pool = by_len_a[L] + by_len_b[L]
        strata.append((weights[L], pool, len(by_len_a[L]), len(by_len_b[L]), sum(pool)))

    rng = random.Random(42)
    ge_count = 0
    for _ in range(n_perm):
        ra, rb = 0.0, 0.0
        for wL, pool, na, nb, tot1 in strata:
            if na <= nb:
                s1 = sum(rng.sample(pool, na))
            else:
                s1 = tot1 - sum(rng.sample(pool, nb))
            pa = s1 / na
            pb = (tot1 - s1) / nb
            ra += wL * pa
            rb += wL * pb
        if abs((ra - rb) / total_w) >= abs(obs_diff) - 1e-12:
            ge_count += 1
    return {
        "n_matched_weight": total_w,
        "rate_a_pct": round(100 * rate_a, 1),
        "rate_b_pct": round(100 * rate_b, 1),
        "diff_pp": round(100 * obs_diff, 1),
        "perm_p": round((ge_count + 1) / (n_perm + 1), 4),
    }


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
    # 1. Load Audited Medieval Corpus (confidence == 'certain')
    # ---------------------------------------------------------
    med_rows = []
    with open(MED_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["confidence"] == "certain":
                med_rows.append(row)

    # Group medieval folios into 4 functional genres + by manuscript
    def med_genre(r):
        ut, bf = r["unit_type"], r["body_form"]
        if ut == "diagram_label":
            return "Medieval_Diagrams"
        if ut == "plant_entry" and bf == "label_sequence":
            return "Medieval_Isolated_Plants"
        if ut == "recipe":
            return "Medieval_Recipes"
        if ut == "table_entry":
            return "Medieval_Astro_Tables"
        return "Medieval_Continuous_Prose_Verse"

    med_by_genre = defaultdict(list)
    for r in med_rows:
        med_by_genre[med_genre(r)].append(r)

    # ---------------------------------------------------------
    # 2. Extract Voynich Entries & Prose Lines
    # ---------------------------------------------------------
    prose_paras = []
    solo_lbls = []
    multi_lbls = []
    ring_entries = []
    prose_lines = []

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        cur_para = None
        for ln in lines:
            toks = ln["tokens"]
            if ln["lt"].startswith("P"):
                prose_lines.append({
                    "folio": fol, "Q": q, "H": h, "I": sec,
                    "is_para_start": int(ln["is_para_start"]),
                    "has_pct": int(ln["has_pct"]),
                    "has_at": int(ln["has_at"]),
                    "tokens": toks,
                    "first_tok": toks[0],
                    "n_words": len(toks),
                })
                if ln["is_para_start"] or cur_para is None:
                    if cur_para is not None:
                        prose_paras.append(cur_para)
                    cur_para = {
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "cls": "Prose_Paragraphs",
                        "has_ext_marker": int(ln["is_para_start"]),
                        "tokens": list(toks),
                        "n_lines": 1,
                    }
                else:
                    cur_para["tokens"].extend(toks)
                    cur_para["n_lines"] += 1
            else:
                if cur_para is not None:
                    prose_paras.append(cur_para)
                    cur_para = None
                if ln["lt"].startswith("L"):
                    cls = "Solo_Labels" if len(toks) == 1 else "Multiword_Labels"
                    rec = {
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "cls": cls, "has_ext_marker": 0,
                        "tokens": toks, "lt": ln["lt"],
                    }
                    if len(toks) == 1:
                        solo_lbls.append(rec)
                    else:
                        multi_lbls.append(rec)
                elif ln["lt"] in ("Cc", "Cr"):
                    ring_entries.append({
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "cls": "Diagram_Rings", "has_ext_marker": 0,
                        "tokens": toks, "lt": ln["lt"],
                    })
        if cur_para is not None:
            prose_paras.append(cur_para)

    all_entries = prose_paras + solo_lbls + multi_lbls + ring_entries
    for e in all_entries:
        toks = e["tokens"]
        ft = toks[0]
        e["n_words"] = len(toks)
        e["init_o"] = int(ft.startswith("o"))
        e["init_ot"] = int(ft.startswith("ot"))
        e["init_ok"] = int(ft.startswith("ok"))
        e["init_gallows"] = int(ft[0] in ("t", "k", "p", "f"))
        e["no_q_all"] = int(all(not t.startswith("q") for t in toks))
        e["no_chsh_init"] = int("ch" not in ft and "sh" not in ft)
        e["is_ring_layout"] = int(e["cls"] == "Diagram_Rings")
        e["is_label_layout"] = int(e["cls"] in ("Solo_Labels", "Multiword_Labels"))
        e["len_bin"] = (
            "1w" if len(toks) == 1 else
            "2_5w" if len(toks) <= 5 else
            "6_15w" if len(toks) <= 15 else
            "16_50w" if len(toks) <= 50 else "gt50w"
        )

    # ---------------------------------------------------------
    # Q1: External Signals vs Internal Writing Features
    # ---------------------------------------------------------
    y_4class = [e["cls"] for e in all_entries]
    mi_ext_pct_only = mutual_info_bits(y_4class, [(e["has_ext_marker"],) for e in all_entries])
    mi_ext_full = mutual_info_bits(y_4class, [(e["has_ext_marker"], e["is_label_layout"], e["is_ring_layout"]) for e in all_entries])
    mi_int_only = mutual_info_bits(y_4class, [(e["init_o"], e["init_gallows"], e["no_q_all"], e["no_chsh_init"]) for e in all_entries])
    mi_ext_plus_int = mutual_info_bits(
        y_4class,
        [(e["has_ext_marker"], e["init_o"], e["init_gallows"], e["no_q_all"], e["no_chsh_init"]) for e in all_entries],
    )

    # Binary Prose vs Non-Prose OOS AUC (5-fold LFO & LOQO)
    y_prose_bin = lambda e: 1 if e["cls"] == "Prose_Paragraphs" else 0
    f_ext_marker = lambda e: [e["has_ext_marker"]]
    f_internal = lambda e: [e["init_o"], e["init_gallows"], e["no_q_all"], e["no_chsh_init"]]
    f_combined = lambda e: [e["has_ext_marker"], e["init_o"], e["init_gallows"], e["no_q_all"], e["no_chsh_init"]]

    q1_entry_auc = {
        "all_entries_prose_vs_nonprose": {
            "n": len(all_entries),
            "ext_marker_only_LFO": eval_oos_auc(all_entries, f_ext_marker, y_prose_bin, "folio")[0],
            "ext_marker_only_LOQO": eval_oos_auc(all_entries, f_ext_marker, y_prose_bin, "Q")[0],
            "internal_only_LFO": eval_oos_auc(all_entries, f_internal, y_prose_bin, "folio")[0],
            "internal_only_LOQO": eval_oos_auc(all_entries, f_internal, y_prose_bin, "Q")[0],
            "combined_LFO": eval_oos_auc(all_entries, f_combined, y_prose_bin, "folio")[0],
            "combined_LOQO": eval_oos_auc(all_entries, f_combined, y_prose_bin, "Q")[0],
        }
    }

    # Length-matched Prose (10..50w) vs Diagram Rings (10..50w)
    len_matched = [e for e in (prose_paras + ring_entries) if 10 <= e["n_words"] <= 50]
    q1_entry_auc["len_matched_10_50w_prose_vs_rings"] = {
        "n_prose": sum(1 for e in len_matched if e["cls"] == "Prose_Paragraphs"),
        "n_rings": sum(1 for e in len_matched if e["cls"] == "Diagram_Rings"),
        "ext_marker_only_LFO": eval_oos_auc(len_matched, f_ext_marker, y_prose_bin, "folio")[0],
        "internal_only_LFO": eval_oos_auc(len_matched, f_internal, y_prose_bin, "folio")[0],
        "combined_LFO": eval_oos_auc(len_matched, f_combined, y_prose_bin, "folio")[0],
    }

    # Within-prose line-level boundary test: paragraph-start line vs continuation line
    for pl in prose_lines:
        ft = pl["first_tok"]
        pl["init_gallows"] = int(ft[0] in ("t", "k", "p", "f"))
        pl["init_o"] = int(ft.startswith("o"))
        pl["no_q_first"] = int(not ft.startswith("q"))
        pl["no_chsh_first"] = int("ch" not in ft and "sh" not in ft)
        pl["first_tok_len"] = len(ft)

    y_pstart = lambda pl: pl["is_para_start"]
    f_pl_int = lambda pl: [pl["init_gallows"], pl["init_o"], pl["no_q_first"], pl["no_chsh_first"], pl["first_tok_len"]]
    f_pl_ext = lambda pl: [pl["has_pct"] or pl["has_at"]]

    pl_starts = [pl for pl in prose_lines if pl["is_para_start"] == 1]
    pl_cont = [pl for pl in prose_lines if pl["is_para_start"] == 0]
    pl_by_hand = {}
    for h in ("1", "2", "3", "4", "5"):
        sub = [pl for pl in prose_lines if pl["H"] == h]
        if sum(pl["is_para_start"] for pl in sub) >= 10:
            pl_by_hand[f"H{h}"] = {
                "n_lines": len(sub),
                "n_starts": sum(pl["is_para_start"] for pl in sub),
                "internal_LFO_AUC": eval_oos_auc(sub, f_pl_int, y_pstart, "folio")[0],
                "start_gallows_pct": round(100 * sum(pl["init_gallows"] for pl in sub if pl["is_para_start"]) / sum(pl["is_para_start"] for pl in sub), 1),
                "cont_gallows_pct": round(100 * sum(pl["init_gallows"] for pl in sub if not pl["is_para_start"]) / sum(1 - pl["is_para_start"] for pl in sub), 1),
            }

    q1_prose_lines = {
        "n_total_lines": len(prose_lines),
        "n_para_starts": len(pl_starts),
        "n_continuations": len(pl_cont),
        "start_has_ext_marker_pct": round(100 * sum(pl["is_para_start"] for pl in pl_starts) / len(pl_starts), 1),
        "start_gallows_pct": round(100 * sum(pl["init_gallows"] for pl in pl_starts) / len(pl_starts), 1),
        "cont_gallows_pct": round(100 * sum(pl["init_gallows"] for pl in pl_cont) / len(pl_cont), 1),
        "start_init_o_pct": round(100 * sum(pl["init_o"] for pl in pl_starts) / len(pl_starts), 1),
        "cont_init_o_pct": round(100 * sum(pl["init_o"] for pl in pl_cont) / len(pl_cont), 1),
        "internal_LFO_AUC": eval_oos_auc(prose_lines, f_pl_int, y_pstart, "folio")[0],
        "internal_LOQO_AUC": eval_oos_auc(prose_lines, f_pl_int, y_pstart, "Q")[0],
        "external_LFO_AUC": eval_oos_auc(prose_lines, f_pl_ext, y_pstart, "folio")[0],
        "by_hand": pl_by_hand,
    }

    # Medieval audited boundary signals summary
    med_boundary_summary = {}
    for g, rows in sorted(med_by_genre.items()):
        sig_counts = Counter(r["boundary_signal"] for r in rows)
        med_boundary_summary[g] = {
            "n_folios": len(rows),
            "manuscripts": sorted({r["manuscript_id"] for r in rows}),
            "explicit_external_signal_pct": round(100 * sum(1 for r in rows if r["boundary_signal"] != "none") / len(rows), 1),
            "rubric_initial_colour_pct": round(100 * sum(1 for r in rows if r["boundary_signal"] in ("initial", "rubric", "colour")) / len(rows), 1),
            "signals": dict(sig_counts),
        }

    # ---------------------------------------------------------
    # Q2: Unified 6-Feature Structural Matrix & Pairwise Distances
    # ---------------------------------------------------------
    # Features (all in [0, 1]):
    # 1. ext_rubric_initial_colour_or_pct: explicit external graphic/rubric boundary marker
    # 2. short_1to5w: short entry regime (1-5 words / label sequence)
    # 3. visual_unit_attached: text_image_relation in (inside_figure, below, integrated) or diagram/label
    # 4. non_prose_label_seq: label_sequence / non-prose entry
    # 5. conventional_opening: o-/ot-/ok- or gallows in Voynich; rubric/initial/colour in Medieval
    # 6. lacks_continuous_body: no continuous body (>5w prose/recipe/verse)

    def med_vec(rows):
        n = len(rows)
        f1 = sum(1 for r in rows if r["boundary_signal"] in ("initial", "rubric", "colour", "paragraph_break")) / n
        f2 = sum(1 for r in rows if r["body_form"] in ("label_sequence", "table")) / n
        f3 = sum(1 for r in rows if r["text_image_relation"] in ("inside_figure", "below", "integrated")) / n
        f4 = sum(1 for r in rows if r["body_form"] == "label_sequence") / n
        f5 = sum(1 for r in rows if r["boundary_signal"] in ("initial", "rubric", "colour")) / n
        f6 = sum(1 for r in rows if r["body_form"] in ("label_sequence", "table")) / n
        return [round(x, 3) for x in (f1, f2, f3, f4, f5, f6)]

    def voy_vec(entries, is_prose=False, visual_attached=False, non_prose_label=False):
        n = len(entries)
        f1 = sum(e["has_ext_marker"] for e in entries) / n if is_prose else 0.0
        f2 = sum(1 for e in entries if e["n_words"] <= 5) / n
        f3 = 1.0 if visual_attached else 0.0
        f4 = 1.0 if non_prose_label else 0.0
        f5 = sum(1 for e in entries if e["init_o"] or e["init_gallows"]) / n
        f6 = sum(1 for e in entries if e["n_words"] <= 5) / n if not non_prose_label else 1.0
        return [round(x, 3) for x in (f1, f2, f3, f4, f5, f6)]

    feature_names = [
        "ext_marker_or_rubric_initial",
        "short_1to5w_regime",
        "visual_unit_attached",
        "non_prose_label_seq",
        "conventional_opening",
        "lacks_continuous_body",
    ]

    matrix_vectors = {
        "Medieval_Diagrams": med_vec(med_by_genre["Medieval_Diagrams"]),
        "Medieval_Isolated_Plants": med_vec(med_by_genre["Medieval_Isolated_Plants"]),
        "Medieval_Recipes": med_vec(med_by_genre["Medieval_Recipes"]),
        "Medieval_Continuous_Prose_Verse": med_vec(med_by_genre["Medieval_Continuous_Prose_Verse"]),
        "Voynich_Prose_Paragraphs": voy_vec(prose_paras, is_prose=True, visual_attached=False, non_prose_label=False),
        "Voynich_Solo_Labels": voy_vec(solo_lbls, is_prose=False, visual_attached=True, non_prose_label=True),
        "Voynich_Multiword_Labels": voy_vec(multi_lbls, is_prose=False, visual_attached=True, non_prose_label=True),
        "Voynich_Diagram_Rings": voy_vec(ring_entries, is_prose=False, visual_attached=True, non_prose_label=False),
    }

    med_targets = [
        "Medieval_Diagrams",
        "Medieval_Isolated_Plants",
        "Medieval_Recipes",
        "Medieval_Continuous_Prose_Verse",
    ]
    voy_sources = [
        "Voynich_Multiword_Labels",
        "Voynich_Solo_Labels",
        "Voynich_Diagram_Rings",
        "Voynich_Prose_Paragraphs",
    ]
    pairwise_distances = {}
    for vs in voy_sources:
        pairwise_distances[vs] = {}
        for mt in med_targets:
            pairwise_distances[vs][mt] = vec_distances(matrix_vectors[vs], matrix_vectors[mt])

    # Controls for Multiword Labels by Hand, Section, and Length (2w vs >=3w)
    multi_controls = {
        "by_hand": {},
        "by_section": {},
        "by_length": {},
    }
    for h in ("1", "2", "3", "4", "5"):
        sub = [e for e in multi_lbls if e["H"] == h]
        if len(sub) >= 3:
            v = voy_vec(sub, is_prose=False, visual_attached=True, non_prose_label=True)
            multi_controls["by_hand"][f"H{h}_n{len(sub)}"] = {
                "vec": v,
                "dist_to_Med_Diagrams": vec_distances(v, matrix_vectors["Medieval_Diagrams"])["euclidean"],
                "dist_to_Med_Plants": vec_distances(v, matrix_vectors["Medieval_Isolated_Plants"])["euclidean"],
                "dist_to_Med_Recipes": vec_distances(v, matrix_vectors["Medieval_Recipes"])["euclidean"],
            }
    for sec in sorted({e["I"] for e in multi_lbls}):
        sub = [e for e in multi_lbls if e["I"] == sec]
        if len(sub) >= 3:
            v = voy_vec(sub, is_prose=False, visual_attached=True, non_prose_label=True)
            multi_controls["by_section"][f"{sec}_n{len(sub)}"] = {
                "vec": v,
                "dist_to_Med_Diagrams": vec_distances(v, matrix_vectors["Medieval_Diagrams"])["euclidean"],
                "dist_to_Med_Plants": vec_distances(v, matrix_vectors["Medieval_Isolated_Plants"])["euclidean"],
                "dist_to_Med_Recipes": vec_distances(v, matrix_vectors["Medieval_Recipes"])["euclidean"],
            }
    for label_len, sub in [
        ("2w", [e for e in multi_lbls if e["n_words"] == 2]),
        ("ge3w", [e for e in multi_lbls if e["n_words"] >= 3]),
    ]:
        if sub:
            v = voy_vec(sub, is_prose=False, visual_attached=True, non_prose_label=True)
            multi_controls["by_length"][f"{label_len}_n{len(sub)}"] = {
                "vec": v,
                "dist_to_Med_Diagrams": vec_distances(v, matrix_vectors["Medieval_Diagrams"])["euclidean"],
                "dist_to_Med_Plants": vec_distances(v, matrix_vectors["Medieval_Isolated_Plants"])["euclidean"],
                "dist_to_Med_Recipes": vec_distances(v, matrix_vectors["Medieval_Recipes"])["euclidean"],
            }

    # ---------------------------------------------------------
    # Q3: Are Diagram Rings (Cc/Cr) a Distinct Class or Label Extension?
    # ---------------------------------------------------------
    def entry_profile(entries):
        n = len(entries)
        return {
            "n_entries": n,
            "n_folios": len({e["folio"] for e in entries}),
            "n_tokens": sum(e["n_words"] for e in entries),
            "words_per_entry": stats_num([e["n_words"] for e in entries]),
            "ext_marker_pct": round(100 * sum(e["has_ext_marker"] for e in entries) / n, 1),
            "init_o_pct": round(100 * sum(e["init_o"] for e in entries) / n, 1),
            "init_ot_pct": round(100 * sum(e["init_ot"] for e in entries) / n, 1),
            "init_ok_pct": round(100 * sum(e["init_ok"] for e in entries) / n, 1),
            "init_gallows_pct": round(100 * sum(e["init_gallows"] for e in entries) / n, 1),
            "no_q_all_pct": round(100 * sum(e["no_q_all"] for e in entries) / n, 1),
            "no_chsh_init_pct": round(100 * sum(e["no_chsh_init"] for e in entries) / n, 1),
        }

    def token_profile(entries):
        toks = [t for e in entries for t in e["tokens"]]
        n = len(toks)
        feats = [token_feats(t) for t in toks]
        return toks, {
            "n_tokens": n,
            "mean_tlen": round(sum(f["tlen"] for f in feats) / n, 2),
            "q_init_pct": round(100 * sum(f["q_init"] for f in feats) / n, 1),
            "no_chsh_pct": round(100 * sum(f["no_chsh"] for f in feats) / n, 1),
            "o_init_pct": round(100 * sum(f["o_init"] for f in feats) / n, 1),
            "ot_init_pct": round(100 * sum(f["ot_init"] for f in feats) / n, 1),
            "ok_init_pct": round(100 * sum(f["ok_init"] for f in feats) / n, 1),
            "gallows_init_pct": round(100 * sum(f["gallows_init"] for f in feats) / n, 1),
            "end_m_pct": round(100 * sum(f["end_m"] for f in feats) / n, 1),
            "end_ry_ly_pct": round(100 * sum(f["end_ry_ly"] for f in feats) / n, 1),
        }

    toks_prose, tp_prose = token_profile(prose_paras)
    toks_solo, tp_solo = token_profile(solo_lbls)
    toks_multi, tp_multi = token_profile(multi_lbls)
    toks_rings, tp_rings = token_profile(ring_entries)

    tlen_contrasts = {}
    for name, comp_toks in [
        ("Rings_vs_Solo_Labels", toks_solo),
        ("Rings_vs_Multiword_Labels", toks_multi),
        ("Rings_vs_Prose_Paragraphs", toks_prose),
    ]:
        tlen_contrasts[name] = {
            fk: tlen_matched_diff(toks_rings, comp_toks, fk, n_perm=1000)
            for fk in ("q_init", "no_chsh", "o_init", "ot_init", "ok_init", "end_m", "end_ry_ly")
        }

    # Entry-level OOS classification (morphology-only, no entry length!)
    def ring_vs_other_auc(others):
        comb = ring_entries + others
        y_fn = lambda e: 1 if e["cls"] == "Diagram_Rings" else 0
        # Morphology-only features: entry token rates (not entry length!)
        def f_morph(e):
            toks = e["tokens"]
            nt = len(toks)
            return [
                e["init_o"],
                e["init_gallows"],
                sum(1 for t in toks if t.startswith("q")) / nt,
                sum(1 for t in toks if "ch" not in t and "sh" not in t) / nt,
                sum(1 for t in toks if t.startswith("o")) / nt,
                sum(1 for t in toks if t.endswith("m")) / nt,
            ]
        return {
            "n_rings": len(ring_entries),
            "n_other": len(others),
            "morph_only_LFO_AUC": eval_oos_auc(comb, f_morph, y_fn, "folio")[0],
            "morph_only_LOQO_AUC": eval_oos_auc(comb, f_morph, y_fn, "Q")[0],
        }

    rings_by_hand_sec = {
        "by_hand": {},
        "by_section": {},
    }
    for h in ("1", "2", "3", "4", "5"):
        sub = [e for e in ring_entries if e["H"] == h]
        if sub:
            rings_by_hand_sec["by_hand"][f"H{h}"] = entry_profile(sub)
    for sec in sorted({e["I"] for e in ring_entries}):
        sub = [e for e in ring_entries if e["I"] == sec]
        if sub:
            rings_by_hand_sec["by_section"][sec] = entry_profile(sub)

    out = {
        "experiment": "M16_External_vs_Internal_Feature_Matrix",
        "counts": {
            "medieval_audited_certain_folios": len(med_rows),
            "voynich_prose_paragraphs": len(prose_paras),
            "voynich_solo_labels": len(solo_lbls),
            "voynich_multiword_labels": len(multi_lbls),
            "voynich_diagram_rings": len(ring_entries),
            "voynich_prose_lines": len(prose_lines),
        },
        "Q1_external_vs_internal_boundaries": {
            "voynich_4class_mutual_information": {
                "ext_pct_marker_only": mi_ext_pct_only,
                "ext_marker_plus_layout": mi_ext_full,
                "internal_morph_only": mi_int_only,
                "combined_pct_plus_internal": mi_ext_plus_int,
            },
            "voynich_entry_oos_auc": q1_entry_auc,
            "voynich_within_prose_lines": q1_prose_lines,
            "medieval_audited_boundaries": med_boundary_summary,
        },
        "Q2_multiword_labels_vs_medieval_genres": {
            "feature_names": feature_names,
            "feature_matrix": matrix_vectors,
            "pairwise_distances_to_medieval": pairwise_distances,
            "multiword_label_controls": multi_controls,
        },
        "Q3_diagram_rings_vs_labels_and_prose": {
            "entry_profiles": {
                "Diagram_Rings": entry_profile(ring_entries),
                "Solo_Labels": entry_profile(solo_lbls),
                "Multiword_Labels": entry_profile(multi_lbls),
                "Prose_Paragraphs": entry_profile(prose_paras),
            },
            "token_profiles": {
                "Diagram_Rings": tp_rings,
                "Solo_Labels": tp_solo,
                "Multiword_Labels": tp_multi,
                "Prose_Paragraphs": tp_prose,
            },
            "tlen_matched_permutation_contrasts": tlen_contrasts,
            "oos_morph_only_classification": {
                "Rings_vs_All_Labels": ring_vs_other_auc(solo_lbls + multi_lbls),
                "Rings_vs_Multiword_Labels": ring_vs_other_auc(multi_lbls),
                "Rings_vs_Prose_Paragraphs": ring_vs_other_auc(prose_paras),
            },
            "rings_by_hand_and_section": rings_by_hand_sec,
        },
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {OUT_JSON}")
    print("Q1 MI:", json.dumps(out["Q1_external_vs_internal_boundaries"]["voynich_4class_mutual_information"], indent=2))
    print("Q1 Entry AUC:", json.dumps(q1_entry_auc, indent=2))
    print("Q1 Prose Lines:", json.dumps(q1_prose_lines, indent=2))
    print("Q2 Distances (Multiword_Labels):", json.dumps(pairwise_distances["Voynich_Multiword_Labels"], indent=2))
    print("Q3 OOS Morph-Only:", json.dumps(out["Q3_diagram_rings_vs_labels_and_prose"]["oos_morph_only_classification"], indent=2))


if __name__ == "__main__":
    main()
