import json
import math
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "m11e_robustness_and_final_audit.json")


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


def fit_logreg(X, y, l2=2.0, lr=0.6, steps=600):
    n = len(X)
    d = len(X[0])
    pos = sum(y)
    neg = n - pos
    w = [0.0] * d
    b = math.log((pos + 0.5) / (neg + 0.5))
    counts = defaultdict(int)
    for row, yi in zip(X, y):
        counts[(tuple(row), yi)] += 1
    grouped = [(list(r), yi, c) for (r, yi), c in counts.items()]
    for _ in range(steps):
        gw = [0.0] * d
        gb = 0.0
        for row, yi, cnt in grouped:
            z = max(-20.0, min(20.0, b + sum(wj * xj for wj, xj in zip(w, row))))
            p = 1.0 / (1.0 + math.exp(-z))
            err = (p - yi) * cnt
            gb += err
            for j in range(d):
                gw[j] += err * row[j]
        b -= lr * (gb / n)
        for j in range(d):
            w[j] -= lr * (gw[j] / n + (l2 / n) * w[j])
    return w, b


def pred_logreg(model, X):
    w, b = model
    return [1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, b + sum(wj * xj for wj, xj in zip(w, r)))))) for r in X]


def auc_score(y_true, y_score):
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    paired = sorted(zip(y_score, y_true), key=lambda z: z[0])
    rank_sum = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(paired[k][1] for k in range(i, j))
        rank_sum += pos_in_tie * avg_rank
        i = j
    u = rank_sum - n_pos * (n_pos + 1) / 2.0
    return round(u / (n_pos * n_neg), 4)


def folio_boot_ci_auc(recs, scores, n_boot=500, seed=42):
    rng = random.Random(seed)
    by_fol = defaultdict(list)
    for r, s in zip(recs, scores):
        by_fol[r["folio"]].append((r["y"], s))
    fols = sorted(by_fol.keys())
    bs = []
    for _ in range(n_boot):
        samp = [p for _ in range(len(fols)) for p in by_fol[rng.choice(fols)]]
        a = auc_score([z[0] for z in samp], [z[1] for z in samp])
        if a is not None:
            bs.append(a)
    bs.sort()
    return [bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs))]] if bs else None


def match_by_len(pos_items, neg_items, ratio=3, seed=42):
    rng = random.Random(seed)
    neg_by_l = defaultdict(list)
    for x in neg_items:
        neg_by_l[x["tlen"]].append(x)
    for k in neg_by_l:
        rng.shuffle(neg_by_l[k])
    mp, mn = [], []
    used = set()
    for p in pos_items:
        pool = [x for x in neg_by_l.get(p["tlen"], []) if id(x) not in used]
        if not pool:
            pool = neg_by_l.get(p["tlen"], [])
        if not pool:
            continue
        chosen = pool[:ratio] if len(pool) >= ratio else pool
        for c in chosen:
            used.add(id(c))
            mn.append(c)
        mp.append(p)
    return mp, mn


def eval_oos_auc(pos_items, neg_items, feat_fn, group_key="folio", n_folds=5, seed=42):
    rng = random.Random(seed)
    pos_l = [dict(x, y=1) for x in pos_items]
    neg_l = [dict(x, y=0) for x in neg_items]
    all_items = pos_l + neg_l
    groups = sorted({x[group_key] for x in all_items})
    if n_folds is None:
        folds = [[g] for g in groups]
    else:
        rng.shuffle(groups)
        folds = [groups[i::n_folds] for i in range(n_folds)]

    oof_recs, oof_scores = [], []
    for i, fg in enumerate(folds):
        fg_set = set(fg)
        tr = [x for x in all_items if x[group_key] not in fg_set]
        te_pos = [x for x in pos_l if x[group_key] in fg_set]
        te_neg = [x for x in neg_l if x[group_key] in fg_set]
        if not te_pos or not te_neg or len({x["y"] for x in tr}) < 2:
            continue
        mp, mn = match_by_len(te_pos, te_neg, ratio=3, seed=seed + i)
        if not mp or not mn:
            continue
        m = fit_logreg([feat_fn(x) + [x["tlen"] / 10.0] for x in tr], [x["y"] for x in tr])
        te_eval = mp + mn
        ps = pred_logreg(m, [feat_fn(x) + [x["tlen"] / 10.0] for x in te_eval])
        oof_recs.extend(te_eval)
        oof_scores.extend(ps)

    return {
        "n_pos_eval": sum(1 for r in oof_recs if r["y"] == 1),
        "n_neg_eval": sum(1 for r in oof_recs if r["y"] == 0),
        "oof_AUC": auc_score([r["y"] for r in oof_recs], oof_scores),
        "folio_boot_ci95": folio_boot_ci_auc(oof_recs, oof_scores, seed=seed),
    }


def tost_equivalence(pos_items, neg_items, fn, margins=(13.0, 10.0, 5.0), ratio=5, n_boot=1000, seed=42):
    rng = random.Random(seed)
    mp, mn = match_by_len(pos_items, neg_items, ratio=ratio, seed=seed)
    pv = [1.0 if fn(x["tok"]) else 0.0 for x in mp]
    nv = [1.0 if fn(x["tok"]) else 0.0 for x in mn]
    diff_pp = 100.0 * ((sum(pv) / len(pv)) - (sum(nv) / len(nv)))

    p_fol = defaultdict(list)
    n_fol = defaultdict(list)
    for x, v in zip(mp, pv):
        p_fol[x["folio"]].append(v)
    for x, v in zip(mn, nv):
        n_fol[x["folio"]].append(v)
    pf, nf = sorted(p_fol.keys()), sorted(n_fol.keys())

    bs = []
    for _ in range(n_boot):
        sp = [v for _ in range(len(pf)) for v in p_fol[rng.choice(pf)]]
        sn = [v for _ in range(len(nf)) for v in n_fol[rng.choice(nf)]]
        if sp and sn:
            bs.append(100.0 * ((sum(sp) / len(sp)) - (sum(sn) / len(sn))))
    bs.sort()
    ci90 = [round(bs[int(0.05 * len(bs))], 2), round(bs[int(0.95 * len(bs))], 2)]
    ci95 = [round(bs[int(0.025 * len(bs))], 2), round(bs[int(0.975 * len(bs))], 2)]

    margin_tests = {}
    for m in margins:
        # Bootstrap TOST p-value: max(P(boot <= -m), P(boot >= +m))
        p_low = sum(1 for d in bs if d <= -m) / len(bs)
        p_high = sum(1 for d in bs if d >= m) / len(bs)
        tost_p = round(max(p_low, p_high), 4)
        equiv_pass = (ci90[0] > -m) and (ci90[1] < m)
        margin_tests[f"pm_{int(m)}pp"] = {
            "pass_ci90": equiv_pass,
            "boot_tost_p": tost_p,
        }
    return {
        "n_pos": len(mp),
        "n_neg": len(mn),
        "pos_pct": round(100 * sum(pv) / len(pv), 2),
        "neg_pct": round(100 * sum(nv) / len(nv), 2),
        "diff_pp": round(diff_pp, 2),
        "ci90_pp": ci90,
        "ci95_pp": ci95,
        "min_passing_margin_pp": round(max(abs(ci90[0]), abs(ci90[1])), 2),
        "margins": margin_tests,
    }


def eval_incremental_same_split(pos_items, neg_items, models_dict, group_key="folio", n_folds=5, seed=42):
    """
    Evaluate multiple feature sets on the EXACT SAME observations and EXACT SAME folds,
    including paired folio-cluster bootstrap CI for delta AUC.
    """
    rng = random.Random(seed)
    pos_l = [dict(x, y=1) for x in pos_items]
    neg_l = [dict(x, y=0) for x in neg_items]
    all_items = pos_l + neg_l
    groups = sorted({x[group_key] for x in all_items})
    if n_folds is None:
        folds = [[g] for g in groups]
    else:
        rng.shuffle(groups)
        folds = [groups[i::n_folds] for i in range(n_folds)]

    # Fix exact test set once per fold
    fold_splits = []
    for i, fg in enumerate(folds):
        fg_set = set(fg)
        tr = [x for x in all_items if x[group_key] not in fg_set]
        te_pos = [x for x in pos_l if x[group_key] in fg_set]
        te_neg = [x for x in neg_l if x[group_key] in fg_set]
        if not te_pos or not te_neg or len({x["y"] for x in tr}) < 2:
            continue
        mp, mn = match_by_len(te_pos, te_neg, ratio=3, seed=seed + i)
        if not mp or not mn:
            continue
        fold_splits.append((tr, mp + mn))

    oof_recs = [r for _, te in fold_splits for r in te]
    oof_preds = {mname: [] for mname in models_dict}

    for tr, te in fold_splits:
        y_tr = [x["y"] for x in tr]
        for mname, fn in models_dict.items():
            m = fit_logreg([fn(x) + [x["tlen"] / 10.0] for x in tr], y_tr)
            ps = pred_logreg(m, [fn(x) + [x["tlen"] / 10.0] for x in te])
            oof_preds[mname].extend(ps)

    y_all = [r["y"] for r in oof_recs]
    aucs = {mname: auc_score(y_all, oof_preds[mname]) for mname in models_dict}
    cis = {mname: folio_boot_ci_auc(oof_recs, oof_preds[mname], seed=seed) for mname in models_dict}

    # Paired folio-cluster bootstrap for consecutive deltas
    mnames = list(models_dict.keys())
    by_fol = defaultdict(list)
    for idx, r in enumerate(oof_recs):
        by_fol[r["folio"]].append(idx)
    fols = sorted(by_fol.keys())
    deltas = {}
    for a, b in zip(mnames[:-1], mnames[1:]):
        bs_d = []
        rng_b = random.Random(seed)
        for _ in range(500):
            idxs = [idx for _ in range(len(fols)) for idx in by_fol[rng_b.choice(fols)]]
            ys = [y_all[j] for j in idxs]
            aa = auc_score(ys, [oof_preds[a][j] for j in idxs])
            ab = auc_score(ys, [oof_preds[b][j] for j in idxs])
            if aa is not None and ab is not None:
                bs_d.append(ab - aa)
        bs_d.sort()
        deltas[f"{b}_minus_{a}"] = {
            "delta_AUC": round(aucs[b] - aucs[a], 4),
            "ci95": [round(bs_d[int(0.025 * len(bs_d))], 4), round(bs_d[int(0.975 * len(bs_d))], 4)],
            "boot_p_le_0": round(sum(1 for d in bs_d if d <= 0) / len(bs_d), 4),
        }

    return {
        "n_pos_eval": sum(y_all),
        "n_neg_eval": len(y_all) - sum(y_all),
        "AUCs": aucs,
        "folio_boot_ci95": cis,
        "incremental_deltas": deltas,
    }


def main():
    headers, folios = parse_zl(ZL_PATH)
    label_openings = []
    all_label_toks = []
    all_prose_toks = []
    prose_init = []
    multi_final = []
    prose_final = []

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        for ln in lines:
            toks = ln["tokens"]
            nw = len(toks)
            if ln["lt"].startswith("L"):
                for idx, t in enumerate(toks):
                    rec = {
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "tok": t, "tlen": len(t), "is_slot1": 1.0 if idx == 0 else 0.0,
                    }
                    all_label_toks.append(rec)
                    if idx == 0:
                        label_openings.append(rec)
                    if nw >= 2 and idx == nw - 1:
                        multi_final.append(rec)
            elif ln["lt"].startswith("P") and nw >= 2:
                for idx, t in enumerate(toks):
                    rec = {
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "tok": t, "tlen": len(t), "is_slot1": 1.0 if idx == 0 else 0.0,
                    }
                    all_prose_toks.append(rec)
                    if idx == 0:
                        prose_init.append(rec)
                    if idx == nw - 1:
                        prose_final.append(rec)

    # 1. M11E.1: Equivalence of closing (-m and -y) at ±13, ±10, ±5 pp
    equiv = {
        "end_m_MultiFinal_vs_ProseFinal": tost_equivalence(multi_final, prose_final, lambda t: t.endswith("m"), (13.0, 10.0, 5.0)),
        "end_y_MultiFinal_vs_ProseFinal": tost_equivalence(multi_final, prose_final, lambda t: t.endswith("y"), (13.0, 10.0, 5.0)),
    }

    # 2. M11E.2: Generalization across ALL 5 hands (H1..H5) with exact counts (obs, folios, quires)
    f_hier = lambda x: [
        1.0 if not x["tok"].startswith("q") else 0.0,
        1.0 if ("ch" not in x["tok"] and "sh" not in x["tok"]) else 0.0,
        1.0 if x["tok"].startswith("o") else 0.0,
        1.0 if x["tok"].startswith("ot") else 0.0,
        1.0 if x["tok"].startswith("ok") else 0.0,
    ]
    hand_gen = {}
    for h in ("1", "2", "3", "4", "5"):
        lp = [x for x in label_openings if x["H"] == h]
        pp = [x for x in prose_init if x["H"] == h]
        l_fols = sorted({x["folio"] for x in lp})
        l_q = sorted({x["Q"] for x in lp})
        p_fols = sorted({x["folio"] for x in pp})
        p_q = sorted({x["Q"] for x in pp})
        info = {
            "label_obs": len(lp), "label_folios": len(l_fols), "label_quires": len(l_q),
            "prose_obs": len(pp), "prose_folios": len(p_fols), "prose_quires": len(p_q),
            "label_no_q_pct": round(100 * sum(1 for x in lp if not x["tok"].startswith("q")) / len(lp), 1) if lp else None,
            "label_init_o_pct": round(100 * sum(1 for x in lp if x["tok"].startswith("o")) / len(lp), 1) if lp else None,
            "prose_init_o_pct": round(100 * sum(1 for x in pp if x["tok"].startswith("o")) / len(pp), 1) if pp else None,
        }
        if len(l_fols) >= 2 and len(p_fols) >= 2:
            info["LFO_5fold"] = eval_oos_auc(lp, pp, f_hier, "folio", 5)
        else:
            info["LFO_5fold"] = "underpowered (<2 label folios)"
        hand_gen[f"H{h}"] = info

    # 3. M11E.3: Incremental comparison on EXACT SAME observations & splits (all L* tokens vs all P* tokens)
    m_reg = lambda x: [1.0 if not x["tok"].startswith("q") else 0.0, 1.0 if ("ch" not in x["tok"] and "sh" not in x["tok"]) else 0.0]
    m_reg_open = lambda x: m_reg(x) + [
        1.0 if x["tok"].startswith("o") else 0.0,
        1.0 if x["tok"].startswith("ot") else 0.0,
        1.0 if x["tok"].startswith("ok") else 0.0,
    ]
    m_reg_open_pos = lambda x: m_reg_open(x) + [
        x["is_slot1"],
        (1.0 if x["tok"].startswith("o") else 0.0) * x["is_slot1"],
        (1.0 if x["tok"].startswith("ot") else 0.0) * x["is_slot1"],
        (1.0 if x["tok"].startswith("ok") else 0.0) * x["is_slot1"],
    ]
    inc_models = {
        "M1_Register": m_reg,
        "M2_Register_plus_Opening": m_reg_open,
        "M3_Register_plus_Opening_plus_Position": m_reg_open_pos,
    }
    incremental = {
        "LFO_5fold": eval_incremental_same_split(all_label_toks, all_prose_toks, inc_models, "folio", 5),
        "LOQO": eval_incremental_same_split(all_label_toks, all_prose_toks, inc_models, "Q", None),
    }

    # 4. M11E.4: Opening robustness — test o_all, ot_only, ok_only, o_other_only, ol_only separately + leave-one-quire-out range
    prefix_fns = {
        "o_all": lambda x: [1.0 if x["tok"].startswith("o") else 0.0],
        "ot_only": lambda x: [1.0 if x["tok"].startswith("ot") else 0.0],
        "ok_only": lambda x: [1.0 if x["tok"].startswith("ok") else 0.0],
        "o_excl_ot_ok": lambda x: [1.0 if (x["tok"].startswith("o") and not x["tok"].startswith(("ot", "ok"))) else 0.0],
        "ol_only": lambda x: [1.0 if x["tok"].startswith("ol") else 0.0],
    }
    opening_robustness = {}
    for pname, pfn in prefix_fns.items():
        opening_robustness[pname] = {
            "count_in_labels": sum(1 for x in label_openings if pfn(x)[0] == 1.0),
            "count_in_prose_init": sum(1 for x in prose_init if pfn(x)[0] == 1.0),
            "LFO_5fold": eval_oos_auc(label_openings, prose_init, pfn, "folio", 5),
            "LOQO": eval_oos_auc(label_openings, prose_init, pfn, "Q", None),
        }

    # 5. M11E.5: Multiplicity control (Benjamini-Hochberg FDR on confirmatory p-values)
    # Collect key confirmatory p-values from M11A-M11E
    conf_pvals = [
        ("M11A_MultiInit_vs_ProseInit_o", 0.001),
        ("M11A_MultiInit_vs_ProseInit_ot", 0.001),
        ("M11A_Solo_vs_ProseInit_o", 0.001),
        ("M11A_MultiInit_vs_MultiSub_o", 0.001),
        ("M11B_MultiFinal_vs_ProseFinal_m_TOST_13pp", equiv["end_m_MultiFinal_vs_ProseFinal"]["margins"]["pm_13pp"]["boot_tost_p"]),
        ("M11C_Delta_M2_vs_M1_LFO", incremental["LFO_5fold"]["incremental_deltas"]["M2_Register_plus_Opening_minus_M1_Register"]["boot_p_le_0"]),
        ("M11C_Delta_M3_vs_M2_LFO", incremental["LFO_5fold"]["incremental_deltas"]["M3_Register_plus_Opening_plus_Position_minus_M2_Register_plus_Opening"]["boot_p_le_0"]),
        ("M11C_Delta_M2_vs_M1_LOQO", incremental["LOQO"]["incremental_deltas"]["M2_Register_plus_Opening_minus_M1_Register"]["boot_p_le_0"]),
        ("M11C_Delta_M3_vs_M2_LOQO", incremental["LOQO"]["incremental_deltas"]["M3_Register_plus_Opening_plus_Position_minus_M2_Register_plus_Opening"]["boot_p_le_0"]),
    ]
    m_tests = len(conf_pvals)
    sorted_p = sorted(enumerate(conf_pvals), key=lambda z: z[1][1])
    bh_adj = [0.0] * m_tests
    prev = 1.0
    for rank_rev, (orig_idx, (tname, pval)) in enumerate(reversed(sorted_p)):
        rank = m_tests - rank_rev
        adj = min(prev, pval * m_tests / rank)
        bh_adj[orig_idx] = round(adj, 4)
        prev = adj
    multiplicity = {
        "n_confirmatory_tests_in_M11": m_tests,
        "confirmatory_BH_FDR": [
            {"test": tname, "raw_p": pval, "bh_q": bh_adj[i]}
            for i, (tname, pval) in enumerate(conf_pvals)
        ],
    }

    res = {
        "M11E_1_ClosingEquivalence": equiv,
        "M11E_2_HandGeneralization_H1_to_H5": hand_gen,
        "M11E_3_IncrementalComparison_SameSplits": incremental,
        "M11E_4_OpeningPrefixRobustness": opening_robustness,
        "M11E_5_MultiplicityControl": multiplicity,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== M11E.1 CLOSING EQUIVALENCE ===")
    print(json.dumps(equiv, indent=2))
    print("\n=== M11E.2 HAND GENERALIZATION (H1-H5) ===")
    print(json.dumps(hand_gen, indent=2))
    print("\n=== M11E.3 INCREMENTAL COMPARISON (EXACT SAME SPLITS) ===")
    print(json.dumps(incremental, indent=2))
    print("\n=== M11E.4 OPENING PREFIX ROBUSTNESS ===")
    print(json.dumps(opening_robustness, indent=2))
    print("\n=== M11E.5 MULTIPLICITY (BH FDR) ===")
    print(json.dumps(multiplicity, indent=2))


if __name__ == "__main__":
    main()
