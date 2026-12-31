import json
import math
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod13_hierarchical_architecture_oos.json")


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


def reg_feats(t):
    return [
        1.0 if not t.startswith("q") else 0.0,
        1.0 if ("ch" not in t and "sh" not in t) else 0.0,
    ]


def o_feats(t):
    return [
        1.0 if t.startswith("o") else 0.0,
        1.0 if t.startswith("ok") else 0.0,
        1.0 if t.startswith("ot") else 0.0,
        1.0 if t.startswith("ol") else 0.0,
    ]


def fit_logreg(X, y, l2=2.0, lr=0.4, steps=1500):
    n = len(X)
    d = len(X[0])
    pos = sum(y)
    neg = n - pos
    w = [0.0] * d
    b = math.log((pos + 0.5) / (neg + 0.5))
    for _ in range(steps):
        gw = [0.0] * d
        gb = 0.0
        for row, yi in zip(X, y):
            z = max(-20.0, min(20.0, b + sum(wj * xj for wj, xj in zip(w, row))))
            p = 1.0 / (1.0 + math.exp(-z))
            err = p - yi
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
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def folio_boot_ci(recs, scores, n_boot=500, seed=42):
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


def eval_oos_pair(pos_items, neg_items, feat_fn, group_key="folio", n_folds=5, seed=42):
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
        m = fit_logreg([feat_fn(x["tok"]) + [x["tlen"] / 10.0] for x in tr], [x["y"] for x in tr])
        te_eval = mp + mn
        ps = pred_logreg(m, [feat_fn(x["tok"]) + [x["tlen"] / 10.0] for x in te_eval])
        oof_recs.extend(te_eval)
        oof_scores.extend(ps)

    return {
        "n_pos_eval": sum(1 for r in oof_recs if r["y"] == 1),
        "n_neg_eval": sum(1 for r in oof_recs if r["y"] == 0),
        "oof_AUC": auc_score([r["y"] for r in oof_recs], oof_scores),
        "folio_boot_ci95": folio_boot_ci(oof_recs, oof_scores, seed=seed),
    }


def summarize_pop(items):
    n = len(items)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "mean_len": round(sum(x["tlen"] for x in items) / n, 2),
        "no_q_pct": round(100 * sum(1 for x in items if not x["tok"].startswith("q")) / n, 2),
        "no_chsh_pct": round(100 * sum(1 for x in items if "ch" not in x["tok"] and "sh" not in x["tok"]) / n, 2),
        "init_o_pct": round(100 * sum(1 for x in items if x["tok"].startswith("o")) / n, 2),
        "ok_pct": round(100 * sum(1 for x in items if x["tok"].startswith("ok")) / n, 2),
        "ot_pct": round(100 * sum(1 for x in items if x["tok"].startswith("ot")) / n, 2),
        "ol_pct": round(100 * sum(1 for x in items if x["tok"].startswith("ol")) / n, 2),
    }


def eval_within_entry_order(entries, group_key="folio", n_folds=5, seed=42):
    rng = random.Random(seed)
    groups = sorted({e[group_key] for e in entries})
    if n_folds is None:
        folds = [[g] for g in groups]
    else:
        rng.shuffle(groups)
        folds = [groups[i::n_folds] for i in range(n_folds)]
    hits = []
    for fg in folds:
        fg_set = set(fg)
        tr = [e for e in entries if e[group_key] not in fg_set]
        te = [e for e in entries if e[group_key] in fg_set]
        if not tr or not te:
            continue
        X_tr, y_tr = [], []
        for e in tr:
            for idx, t in enumerate(e["tokens"]):
                X_tr.append(reg_feats(t) + o_feats(t) + [len(t) / 10.0])
                y_tr.append(1 if idx == 0 else 0)
        m = fit_logreg(X_tr, y_tr)
        for e in te:
            ps = pred_logreg(m, [reg_feats(t) + o_feats(t) + [len(t) / 10.0] for t in e["tokens"]])
            s1 = ps[0]
            s_sub = sum(ps[1:]) / len(ps[1:])
            hits.append(1.0 if s1 > s_sub else (0.5 if s1 == s_sub else 0.0))
    return {"n_entries": len(hits), "order_acc": round(sum(hits) / len(hits), 4) if hits else None}


def main():
    headers, folios = parse_zl(ZL_PATH)
    fol_counts = defaultdict(lambda: [0, 0])
    for fol, lines in folios.items():
        for ln in lines:
            if ln["lt"].startswith("L"):
                fol_counts[fol][0] += len(ln["tokens"])
            elif ln["lt"].startswith("P"):
                fol_counts[fol][1] += len(ln["tokens"])

    pop_f57v = []
    pop_diag_lbl = []
    pop_text_lbl = []
    pop_prose_init = []
    multi_diag = []
    multi_text = []

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        l_n, p_n = fol_counts[fol]
        lbl_frac = l_n / (l_n + p_n) if (l_n + p_n) else 1.0

        for ln in lines:
            toks = ln["tokens"]
            nw = len(toks)
            if fol == "f57v":
                if ln["lt"] in ("Cc", "L0", "Ro"):
                    for t in toks:
                        if len(t) >= 2:
                            pop_f57v.append({"folio": fol, "Q": q, "I": sec, "tok": t, "tlen": len(t)})
            elif ln["lt"].startswith("L"):
                rec = {"folio": fol, "Q": q, "I": sec, "tok": toks[0], "tlen": len(toks[0])}
                if sec in ("A", "C", "Z"):
                    pop_diag_lbl.append(rec)
                    if nw >= 2:
                        multi_diag.append({"folio": fol, "Q": q, "I": sec, "tokens": toks})
                elif sec in ("H", "B", "P", "T") and p_n >= 20 and lbl_frac <= 0.50:
                    pop_text_lbl.append(rec)
                    if nw >= 2:
                        multi_text.append({"folio": fol, "Q": q, "I": sec, "tokens": toks})
            elif ln["lt"].startswith("P") and nw >= 2:
                pop_prose_init.append({"folio": fol, "Q": q, "I": sec, "tok": toks[0], "tlen": len(toks[0])})

    summary = {
        "f57v_ge2": summarize_pop(pop_f57v),
        "Diagrammatic_Labels_ACZ": summarize_pop(pop_diag_lbl),
        "TextPage_Labels_HBPT": summarize_pop(pop_text_lbl),
        "Prose_Init": summarize_pop(pop_prose_init),
    }

    # Level 1: Register (no_q + no_chsh) vs Prose_Init (OOS, len-matched)
    level1 = {
        "DiagLabels_vs_Prose_LFO": eval_oos_pair(pop_diag_lbl, pop_prose_init, reg_feats, "folio", 5),
        "DiagLabels_vs_Prose_LOQO": eval_oos_pair(pop_diag_lbl, pop_prose_init, reg_feats, "Q", None),
        "TextLabels_vs_Prose_LFO": eval_oos_pair(pop_text_lbl, pop_prose_init, reg_feats, "folio", 5),
        "TextLabels_vs_Prose_LOQO": eval_oos_pair(pop_text_lbl, pop_prose_init, reg_feats, "Q", None),
    }
    # f57v is 1 folio / 1 quire, so test f57v vs len-matched Prose using a model trained on Diag+Text vs Prose
    mp_f, mn_f = match_by_len(pop_f57v, pop_prose_init, ratio=4, seed=42)
    m_reg = fit_logreg([reg_feats(x["tok"]) + [x["tlen"] / 10.0] for x in pop_diag_lbl + pop_text_lbl + pop_prose_init],
                       [1] * (len(pop_diag_lbl) + len(pop_text_lbl)) + [0] * len(pop_prose_init))
    ps_f = pred_logreg(m_reg, [reg_feats(x["tok"]) + [x["tlen"] / 10.0] for x in mp_f + mn_f])
    level1["f57v_vs_Prose_OOF_from_OtherLabels"] = {
        "n_pos": len(mp_f),
        "n_neg": len(mn_f),
        "AUC": auc_score([1] * len(mp_f) + [0] * len(mn_f), ps_f),
    }

    # Level 2: Entry type (o- / ok- / ot- / ol-) between DiagLabels, TextLabels, and f57v
    level2 = {
        "DiagLabels_vs_TextLabels_LFO": eval_oos_pair(pop_diag_lbl, pop_text_lbl, o_feats, "folio", 5),
        "DiagLabels_vs_TextLabels_LOQO": eval_oos_pair(pop_diag_lbl, pop_text_lbl, o_feats, "Q", None),
        # Also test register features (no_q, no_chsh) between DiagLabels and TextLabels as negative control!
        "DiagLabels_vs_TextLabels_RegisterOnly_LFO": eval_oos_pair(pop_diag_lbl, pop_text_lbl, reg_feats, "folio", 5),
    }
    # Compare f57v against DiagLabels and TextLabels on o-features (len-matched, model trained on Diag vs Text or direct)
    for tgt_name, tgt_pool in [("DiagLabels", pop_diag_lbl), ("TextLabels", pop_text_lbl)]:
        mp, mn = match_by_len(pop_f57v, tgt_pool, ratio=3, seed=42)
        # Leave f57v completely out: score with simple o-feature weights from Diag vs Prose or direct rate diff
        p_o = sum(1 for x in mp if x["tok"].startswith("o")) / len(mp)
        n_o = sum(1 for x in mn if x["tok"].startswith("o")) / len(mn)
        p_ot = sum(1 for x in mp if x["tok"].startswith("ot")) / len(mp)
        n_ot = sum(1 for x in mn if x["tok"].startswith("ot")) / len(mn)
        level2[f"f57v_vs_{tgt_name}_len_matched"] = {
            "n_f57v": len(mp),
            "n_target": len(mn),
            "f57v_init_o_pct": round(100 * p_o, 2),
            "target_init_o_pct": round(100 * n_o, 2),
            "diff_init_o_pp": round(100 * (p_o - n_o), 2),
            "f57v_ot_pct": round(100 * p_ot, 2),
            "target_ot_pct": round(100 * n_ot, 2),
            "diff_ot_pp": round(100 * (p_ot - n_ot), 2),
        }

    # Level 3: Within-entry order stability separately in DiagLabels vs TextLabels
    level3 = {
        "DiagLabels_multi_LFO": eval_within_entry_order(multi_diag, "folio", 5),
        "DiagLabels_multi_LOQO": eval_within_entry_order(multi_diag, "Q", None),
        "TextLabels_multi_LFO": eval_within_entry_order(multi_text, "folio", 5),
        "TextLabels_multi_LOQO": eval_within_entry_order(multi_text, "Q", None),
    }

    res = {
        "populations_summary": summary,
        "Level1_Register_noQ_noChsh": level1,
        "Level2_EntryType_o_ot_ok": level2,
        "Level3_WithinEntry_Order": level3,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== POPULATIONS SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\n=== LEVEL 1: REGISTER (no_q + no_chsh) ===")
    print(json.dumps(level1, indent=2))
    print("\n=== LEVEL 2: ENTRY TYPE (o- / ot- / ok-) ===")
    print(json.dumps(level2, indent=2))
    print("\n=== LEVEL 3: WITHIN-ENTRY ORDER ===")
    print(json.dumps(level3, indent=2))


if __name__ == "__main__":
    main()
