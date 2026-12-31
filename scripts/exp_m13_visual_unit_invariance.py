import json
import math
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "results", "m12b_visual_units_db.json")
OUT_JSON = os.path.join(ROOT, "results", "m13_visual_unit_invariance.json")


def fit_logreg(X, y, l2=2.0, lr=0.5, steps=800):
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
    for fg in folds:
        fg_set = set(fg)
        tr = [x for x in all_items if x[group_key] not in fg_set]
        te = [x for x in all_items if x[group_key] in fg_set]
        if not te or len({x["y"] for x in tr}) < 2:
            continue
        m = fit_logreg([feat_fn(x) for x in tr], [x["y"] for x in tr])
        ps = pred_logreg(m, [feat_fn(x) for x in te])
        oof_recs.extend(te)
        oof_scores.extend(ps)

    return {
        "n_pos": sum(1 for r in oof_recs if r["y"] == 1),
        "n_neg": sum(1 for r in oof_recs if r["y"] == 0),
        "oof_AUC": auc_score([r["y"] for r in oof_recs], oof_scores),
        "folio_boot_ci95": folio_boot_ci_auc(oof_recs, oof_scores, seed=seed),
    }


def perm_diff_pct(a_vals, b_vals, n_perm=1000, seed=42):
    if not a_vals or not b_vals:
        return None
    rng = random.Random(seed)
    ma, mb = sum(a_vals) / len(a_vals), sum(b_vals) / len(b_vals)
    diff = ma - mb
    comb = a_vals + b_vals
    na = len(a_vals)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(comb)
        if abs((sum(comb[:na]) / na) - (sum(comb[na:]) / (len(comb) - na))) >= abs(diff):
            ge += 1
    return {
        "n_a": len(a_vals),
        "n_b": len(b_vals),
        "a_pct": round(ma, 2),
        "b_pct": round(mb, 2),
        "diff_pp": round(diff, 2),
        "perm_p": round((ge + 1) / (n_perm + 1), 4),
    }


def len_matched_diff(pos_items, neg_items, fn, ratio=3, n_perm=1000, seed=42):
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
    return perm_diff_pct([100.0 if fn(x) else 0.0 for x in mp], [100.0 if fn(x) else 0.0 for x in mn], n_perm=n_perm, seed=seed)


def cosine(v1, v2):
    num = sum(a * b for a, b in zip(v1, v2))
    d1 = math.sqrt(sum(a * a for a in v1))
    d2 = math.sqrt(sum(b * b for b in v2))
    return round(num / (d1 * d2), 4) if d1 > 0 and d2 > 0 else 0.0


def fam_vec(items):
    fams = ("ot", "ok", "o_other", "ol", "non_o")
    n = max(1, len(items))
    return [sum(1 for x in items if x["opening_family"] == f) / n for f in fams]


def main():
    with open(DB_PATH) as f:
        db = json.load(f)

    for r in db:
        r["tlen"] = len(r["first_tok"])

    al_non_marg = [r for r in db if r["aligned"] and not r["is_marginal_L0"]]
    disc_img = [r for r in al_non_marg if r["unit_type"] == "discrete_unit"]
    body_img = [r for r in al_non_marg if r["unit_type"] == "large_body"]

    # ZL functional categories
    disc_zl = [r for r in db if r["locus_type"] in ("Lz", "Ls", "Ln")]
    lf_zl = [r for r in db if r["locus_type"] == "Lf"]
    l0_zl = [r for r in db if r["locus_type"] == "L0"]

    # Test 1: Visual equivalence across sections & hands (cosine similarity of opening-family distributions)
    # Within discrete_zl (Lz vs Ls vs Ln across sections/hands) vs between discrete_zl and L0 / Lf
    sec_vecs_disc = {s: fam_vec([r for r in disc_zl if r["I"] == s]) for s in ("Z", "B", "P", "A", "H") if sum(1 for r in disc_zl if r["I"] == s) >= 3}
    disc_pair_cos = []
    sec_keys = sorted(sec_vecs_disc.keys())
    for i in range(len(sec_keys)):
        for j in range(i + 1, len(sec_keys)):
            disc_pair_cos.append(cosine(sec_vecs_disc[sec_keys[i]], sec_vecs_disc[sec_keys[j]]))

    # Compare discrete_img across hands (H1, H2, H4)
    img_disc_by_hand = {
        f"H{h}": {
            "n": len([r for r in disc_img if r["H"] == h]),
            "init_o_pct": round(100 * sum(1 for r in disc_img if r["H"] == h and r["is_o_ot_ok"]) / max(1, len([r for r in disc_img if r["H"] == h])), 1),
            "ot_ok_pct": round(100 * sum(1 for r in disc_img if r["H"] == h and r["is_ot_or_ok"]) / max(1, len([r for r in disc_img if r["H"] == h])), 1),
        }
        for h in ("1", "2", "4")
    }
    img_body_by_hand = {
        f"H{h}": {
            "n": len([r for r in body_img if r["H"] == h]),
            "init_o_pct": round(100 * sum(1 for r in body_img if r["H"] == h and r["is_o_ot_ok"]) / max(1, len([r for r in body_img if r["H"] == h])), 1),
            "ot_ok_pct": round(100 * sum(1 for r in body_img if r["H"] == h and r["is_ot_or_ok"]) / max(1, len([r for r in body_img if r["H"] == h])), 1),
        }
        for h in ("1", "2", "4")
    }

    # Test 2: Out-of-sample generalization across independent folios (5-fold LFO & LOQO)
    f_open = lambda x: [
        1.0 if x["is_o_ot_ok"] else 0.0,
        1.0 if x["opening_family"] == "ot" else 0.0,
        1.0 if x["opening_family"] == "ok" else 0.0,
        x["tlen"] / 10.0,
    ]
    oos_tests = {
        "Img_Discrete_vs_LargeBody_LFO": eval_oos_auc(disc_img, body_img, f_open, "folio", 5),
        "Img_Discrete_vs_LargeBody_LOQO": eval_oos_auc(disc_img, body_img, f_open, "Q", None),
        "ZL_Discrete_vs_L0_LFO": eval_oos_auc(disc_zl, l0_zl, f_open, "folio", 5),
        "ZL_Discrete_vs_L0_LOQO": eval_oos_auc(disc_zl, l0_zl, f_open, "Q", None),
        "ZL_Discrete_vs_Lf_LFO": eval_oos_auc(disc_zl, lf_zl, f_open, "folio", 5),
        "ZL_Discrete_vs_Lf_LOQO": eval_oos_auc(disc_zl, lf_zl, f_open, "Q", None),
    }

    # Test 3: Distinguishing discrete vs non-individualized elements (raw + length-matched)
    distinction_tests = {
        "Img_Discrete_vs_LargeBody_raw_o": perm_diff_pct([100.0 if r["is_o_ot_ok"] else 0.0 for r in disc_img], [100.0 if r["is_o_ot_ok"] else 0.0 for r in body_img]),
        "Img_Discrete_vs_LargeBody_raw_otok": perm_diff_pct([100.0 if r["is_ot_or_ok"] else 0.0 for r in disc_img], [100.0 if r["is_ot_or_ok"] else 0.0 for r in body_img]),
        "Img_Discrete_vs_LargeBody_lenmatched_otok": len_matched_diff(disc_img, body_img, lambda r: r["is_ot_or_ok"]),
        "ZL_Discrete_vs_Lf_lenmatched_o": len_matched_diff(disc_zl, lf_zl, lambda r: r["is_o_ot_ok"]),
        "ZL_Discrete_vs_Lf_lenmatched_otok": len_matched_diff(disc_zl, lf_zl, lambda r: r["is_ot_or_ok"]),
        "ZL_Discrete_vs_L0_lenmatched_o": len_matched_diff(disc_zl, l0_zl, lambda r: r["is_o_ot_ok"]),
    }

    # Test 4: Multivariable control — does is_discrete_unit still predict ot/ok (and o-)
    # after controlling for Hand + Section + rel_pos + token length?
    hands = sorted({r["H"] for r in al_non_marg})
    secs = sorted({r["I"] for r in al_non_marg})
    rpos = sorted({r["rel_pos"] for r in al_non_marg})

    def mv_row(r, include_disc=True):
        row = []
        if include_disc:
            row.append(1.0 if r["unit_type"] == "discrete_unit" else 0.0)
        for h in hands[1:]:
            row.append(1.0 if r["H"] == h else 0.0)
        for s in secs[1:]:
            row.append(1.0 if r["I"] == s else 0.0)
        for rp in rpos[1:]:
            row.append(1.0 if r["rel_pos"] == rp else 0.0)
        row.append(r["tlen"] / 10.0)
        return row

    y_otok = [1 if r["is_ot_or_ok"] else 0 for r in al_non_marg]
    y_o = [1 if r["is_o_ot_ok"] else 0 for r in al_non_marg]
    m_full_otok = fit_logreg([mv_row(r, True) for r in al_non_marg], y_otok)
    m_base_otok = fit_logreg([mv_row(r, False) for r in al_non_marg], y_otok)
    m_full_o = fit_logreg([mv_row(r, True) for r in al_non_marg], y_o)

    # Permutation test on the partial weight w[0] (is_discrete_unit) within (Hand, Section) strata
    obs_w_otok = m_full_otok[0][0]
    obs_w_o = m_full_o[0][0]
    rng = random.Random(42)
    strata = defaultdict(list)
    for idx, r in enumerate(al_non_marg):
        strata[(r["H"], r["I"])].append(idx)

    ge_otok = 0
    ge_o = 0
    X_base = [mv_row(r, False) for r in al_non_marg]
    disc_col = [1.0 if r["unit_type"] == "discrete_unit" else 0.0 for r in al_non_marg]
    for _ in range(300):
        perm_disc = list(disc_col)
        for idxs in strata.values():
            vals = [perm_disc[i] for i in idxs]
            rng.shuffle(vals)
            for i, v in zip(idxs, vals):
                perm_disc[i] = v
        Xp = [[d] + xb for d, xb in zip(perm_disc, X_base)]
        w_p_otok = fit_logreg(Xp, y_otok, steps=300)[0][0]
        w_p_o = fit_logreg(Xp, y_o, steps=300)[0][0]
        if abs(w_p_otok) >= abs(obs_w_otok):
            ge_otok += 1
        if abs(w_p_o) >= abs(obs_w_o):
            ge_o += 1

    # Also test Hand+Section+Length+Locus_discrete on ZL (n=351: disc_zl vs lf_zl)
    zl_sub = disc_zl + lf_zl
    hands_z = sorted({r["H"] for r in zl_sub})
    secs_z = sorted({r["I"] for r in zl_sub})
    def mv_zl(r):
        row = [1.0 if r["locus_type"] in ("Lz", "Ls", "Ln") else 0.0]
        for h in hands_z[1:]:
            row.append(1.0 if r["H"] == h else 0.0)
        for s in secs_z[1:]:
            row.append(1.0 if r["I"] == s else 0.0)
        row.append(r["tlen"] / 10.0)
        return row
    m_zl_otok = fit_logreg([mv_zl(r) for r in zl_sub], [1 if r["is_ot_or_ok"] else 0 for r in zl_sub])
    m_zl_o = fit_logreg([mv_zl(r) for r in zl_sub], [1 if r["is_o_ot_ok"] else 0 for r in zl_sub])

    res = {
        "Test1_VisualEquivalence_CrossSection_CrossHand": {
            "discrete_zl_section_vectors": {k: [round(x, 3) for x in v] for k, v in sec_vecs_disc.items()},
            "discrete_zl_pairwise_section_cosine_mean": round(sum(disc_pair_cos) / len(disc_pair_cos), 4) if disc_pair_cos else None,
            "cosine_discrete_zl_vs_L0": cosine(fam_vec(disc_zl), fam_vec(l0_zl)),
            "cosine_discrete_zl_vs_Lf": cosine(fam_vec(disc_zl), fam_vec(lf_zl)),
            "img_discrete_by_hand": img_disc_by_hand,
            "img_large_body_by_hand": img_body_by_hand,
        },
        "Test2_CrossFolio_OOS_Generalization": oos_tests,
        "Test3_Discrete_vs_NonIndividualized": distinction_tests,
        "Test4_Multivariable_Controlled_Invariance": {
            "img_n": len(al_non_marg),
            "img_discrete_coef_for_otok": round(obs_w_otok, 4),
            "img_discrete_strata_perm_p_otok": round((ge_otok + 1) / 301, 4),
            "img_discrete_coef_for_o": round(obs_w_o, 4),
            "img_discrete_strata_perm_p_o": round((ge_o + 1) / 301, 4),
            "zl_n_disc_vs_Lf": len(zl_sub),
            "zl_discrete_coef_for_otok": round(m_zl_otok[0][0], 4),
            "zl_discrete_coef_for_o": round(m_zl_o[0][0], 4),
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
