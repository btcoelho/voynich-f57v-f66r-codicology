import json
import math
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "m11e_isolate_positional_effect.json")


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


def match_by_slot_and_len(pos_items, neg_items, ratio=3, seed=42):
    """
    Match each positive token to `ratio` negative tokens with the EXACT SAME
    (is_slot1, tlen) so neither slot prevalence nor token length can leak.
    """
    rng = random.Random(seed)
    neg_by_key = defaultdict(list)
    for x in neg_items:
        neg_by_key[(x["is_slot1"], x["tlen"])].append(x)
    for k in neg_by_key:
        rng.shuffle(neg_by_key[k])
    mp, mn = [], []
    used = set()
    for p in pos_items:
        key = (p["is_slot1"], p["tlen"])
        pool = [x for x in neg_by_key.get(key, []) if id(x) not in used]
        if not pool:
            pool = neg_by_key.get(key, [])
        if not pool:
            continue
        chosen = pool[:ratio] if len(pool) >= ratio else pool
        for c in chosen:
            used.add(id(c))
            mn.append(c)
        mp.append(p)
    return mp, mn


def match_by_len_only(pos_items, neg_items, ratio=2, seed=42):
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


def eval_incremental(pos_items, neg_items, models_dict, match_fn, group_key="folio", n_folds=5, seed=42):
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

    fold_splits = []
    for i, fg in enumerate(folds):
        fg_set = set(fg)
        tr = [x for x in all_items if x[group_key] not in fg_set]
        te_pos = [x for x in pos_l if x[group_key] in fg_set]
        te_neg = [x for x in neg_l if x[group_key] in fg_set]
        if not te_pos or not te_neg or len({x["y"] for x in tr}) < 2:
            continue
        mp, mn = match_fn(te_pos, te_neg, seed=seed + i)
        if not mp or not mn:
            continue
        fold_splits.append((tr, mp + mn))

    oof_recs = [r for _, te in fold_splits for r in te]
    oof_preds = {mname: [] for mname in models_dict}
    for tr, te in fold_splits:
        y_tr = [x["y"] for x in tr]
        for mname, fn in models_dict.items():
            m = fit_logreg([fn(x) + [x["tlen"] / 10.0] for x in tr], y_tr)
            oof_preds[mname].extend(pred_logreg(m, [fn(x) + [x["tlen"] / 10.0] for x in te]))

    y_all = [r["y"] for r in oof_recs]
    aucs = {mname: auc_score(y_all, oof_preds[mname]) for mname in models_dict}
    cis = {mname: folio_boot_ci_auc(oof_recs, oof_preds[mname], seed=seed) for mname in models_dict}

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
    multi_lbl_toks = []
    multi_lbl_init = []
    multi_lbl_sub = []
    short_prose_toks = []
    short_prose_init = []
    short_prose_sub = []

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        for ln in lines:
            toks = ln["tokens"]
            nw = len(toks)
            if ln["lt"].startswith("L") and nw >= 2:
                for idx, t in enumerate(toks):
                    rec = {"folio": fol, "Q": q, "H": h, "I": sec, "tok": t, "tlen": len(t), "is_slot1": 1.0 if idx == 0 else 0.0}
                    multi_lbl_toks.append(rec)
                    if idx == 0:
                        multi_lbl_init.append(rec)
                    else:
                        multi_lbl_sub.append(rec)
            elif ln["lt"].startswith("P") and 2 <= nw <= 4:
                for idx, t in enumerate(toks):
                    rec = {"folio": fol, "Q": q, "H": h, "I": sec, "tok": t, "tlen": len(t), "is_slot1": 1.0 if idx == 0 else 0.0}
                    short_prose_toks.append(rec)
                    if idx == 0:
                        short_prose_init.append(rec)
                    else:
                        short_prose_sub.append(rec)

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
    slot_models = {"M1_Register": m_reg, "M2_Register_plus_Opening": m_reg_open}

    res = {
        "PartA_MultiWordLabels_vs_ShortProse_2to4w_SlotAndLenMatched": {
            "LFO_5fold": eval_incremental(multi_lbl_toks, short_prose_toks, inc_models, match_by_slot_and_len, "folio", 5),
            "LOQO": eval_incremental(multi_lbl_toks, short_prose_toks, inc_models, match_by_slot_and_len, "Q", None),
        },
        "PartB1_Slot1_MultiLabelInit_vs_ShortProseInit_LenMatched": {
            "LFO_5fold": eval_incremental(multi_lbl_init, short_prose_init, slot_models, match_by_len_only, "folio", 5),
            "LOQO": eval_incremental(multi_lbl_init, short_prose_init, slot_models, match_by_len_only, "Q", None),
        },
        "PartB2_SlotGe2_MultiLabelSub_vs_ShortProseSub_LenMatched": {
            "LFO_5fold": eval_incremental(multi_lbl_sub, short_prose_sub, slot_models, match_by_len_only, "folio", 5),
            "LOQO": eval_incremental(multi_lbl_sub, short_prose_sub, slot_models, match_by_len_only, "Q", None),
        },
        "PartB3_Internal_MultiLabelInit_vs_MultiLabelSub_LenMatched": {
            "LFO_5fold": eval_incremental(multi_lbl_init, multi_lbl_sub, slot_models, match_by_len_only, "folio", 5),
            "LOQO": eval_incremental(multi_lbl_init, multi_lbl_sub, slot_models, match_by_len_only, "Q", None),
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
