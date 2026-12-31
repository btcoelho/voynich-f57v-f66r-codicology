import json
import math
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod10e_three_rules_oos.json")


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


def fit_logreg(X, y, l2=1.0, lr=0.5, steps=2000):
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


def rule_features(toks):
    """
    Strictly the 3 pre-fixed rules:
      r1: whole-entry q- absence (1 if NO token starts with 'q', else 0)
      r2: initial no_chsh (1 if first token has no 'ch'/'sh', else 0)
      r3: ary_any (1 if any token ends in ary/aly/oly, else 0)
    """
    r1 = 1.0 if all(not t.startswith("q") for t in toks) else 0.0
    r2 = 1.0 if ("ch" not in toks[0] and "sh" not in toks[0]) else 0.0
    r3 = 1.0 if any(t.endswith(("ary", "aly", "oly")) for t in toks) else 0.0
    return [r1, r2, r3]


def eval_cv(items, group_key, use_r3=False, n_folds=None, seed=42):
    """
    Out-of-sample evaluation either by Leave-One-Group-Out (group_key='Q')
    or K-fold by folio (group_key='folio' with n_folds=5).
    """
    rng = random.Random(seed)
    feat_slice = (lambda r: r) if use_r3 else (lambda r: r[:2])
    if n_folds is None:
        groups = sorted({x[group_key] for x in items})
        folds = [[g] for g in groups]
    else:
        groups = sorted({x[group_key] for x in items})
        rng.shuffle(groups)
        folds = [groups[i::n_folds] for i in range(n_folds)]

    oof_y = []
    oof_p = []
    per_group = {}
    for fg in folds:
        fg_set = set(fg)
        tr = [x for x in items if x[group_key] not in fg_set]
        te = [x for x in items if x[group_key] in fg_set]
        if not te or len({x["y"] for x in tr}) < 2:
            continue
        m = fit_logreg([feat_slice(x["feats"]) for x in tr], [x["y"] for x in tr])
        ps = pred_logreg(m, [feat_slice(x["feats"]) for x in te])
        oof_y.extend(x["y"] for x in te)
        oof_p.extend(ps)
        if n_folds is None and len({x["y"] for x in te}) == 2:
            per_group[fg[0]] = {
                "n_pos": sum(1 for x in te if x["y"] == 1),
                "n_neg": sum(1 for x in te if x["y"] == 0),
                "AUC": auc_score([x["y"] for x in te], ps),
            }

    obs_auc = auc_score(oof_y, oof_p)
    # Folio-cluster bootstrap on OOF predictions
    by_fol = defaultdict(list)
    for x, p in zip([x for fg in folds for x in items if x[group_key] in set(fg)], oof_p):
        by_fol[x["folio"]].append((x["y"], p))
    fols = sorted(by_fol.keys())
    bs_aucs = []
    for _ in range(500):
        samp = [pair for _ in range(len(fols)) for pair in by_fol[rng.choice(fols)]]
        a = auc_score([z[0] for z in samp], [z[1] for z in samp])
        if a is not None:
            bs_aucs.append(a)
    bs_aucs.sort()
    ci = [bs_aucs[int(0.025 * len(bs_aucs))], bs_aucs[int(0.975 * len(bs_aucs))]] if bs_aucs else None

    return {
        "n_pos": sum(oof_y),
        "n_neg": len(oof_y) - sum(oof_y),
        "oof_AUC": obs_auc,
        "folio_boot_ci95": ci,
        "per_quire_AUC": per_group if n_folds is None else None,
    }


def main():
    headers, folios = parse_zl(ZL_PATH)
    multi_lbl = []
    solo_lbl = []
    short_prose = []
    all_prose_ge2 = []

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or h not in ("1", "2", "3", "4", "5"):
            continue
        for ln in lines:
            nw = len(ln["tokens"])
            feats = rule_features(ln["tokens"])
            rec = {"folio": fol, "Q": q, "H": h, "I": sec, "nw": nw, "feats": feats}
            if ln["lt"].startswith("L"):
                if nw >= 2:
                    multi_lbl.append(dict(rec, y=1))
                else:
                    solo_lbl.append(dict(rec, y=1))
            elif ln["lt"].startswith("P") and nw >= 2:
                all_prose_ge2.append(dict(rec, y=0))
                if nw <= 4:
                    short_prose.append(dict(rec, y=0))

    # Task A1: Multi-word labels (>=2w) vs Short prose (2-4w) using Rules 1+2 (no q- anywhere + init no_chsh)
    t_a1_items = multi_lbl + short_prose
    # Task A2: Multi-word labels (>=2w) vs All prose (>=2w) using Rules 1+2
    t_a2_items = multi_lbl + all_prose_ge2
    # Task B: Multi-word labels (y=1) vs Solo labels (y=0) using Rule 3 (ary_any) + Rule 1+2
    solo_as_neg = [dict(x, y=0) for x in solo_lbl]
    t_b_items = multi_lbl + solo_as_neg

    # Also check exact Rule 1+2 hit rate on Multi-word labels per Quire
    r12_rate_multi = round(100.0 * sum(1 for x in multi_lbl if x["feats"][0] == 1.0 and x["feats"][1] == 1.0) / len(multi_lbl), 1)
    r12_rate_short_p = round(100.0 * sum(1 for x in short_prose if x["feats"][0] == 1.0 and x["feats"][1] == 1.0) / len(short_prose), 1)
    r1_rate_multi = round(100.0 * sum(1 for x in multi_lbl if x["feats"][0] == 1.0) / len(multi_lbl), 1)
    r1_rate_short_p = round(100.0 * sum(1 for x in short_prose if x["feats"][0] == 1.0) / len(short_prose), 1)

    out = {
        "rule_rates": {
            "Rule1_no_q_anywhere_MultiLabel_pct": r1_rate_multi,
            "Rule1_no_q_anywhere_ShortProse_pct": r1_rate_short_p,
            "Rule1_and_2_joint_MultiLabel_pct": r12_rate_multi,
            "Rule1_and_2_joint_ShortProse_pct": r12_rate_short_p,
        },
        "TaskA1_MultiLabel_vs_ShortProse_2to4w": {
            "LOQO_Leave_One_Quire_Out": eval_cv(t_a1_items, "Q", use_r3=False, n_folds=None),
            "LFO_5fold_by_Folio": eval_cv(t_a1_items, "folio", use_r3=False, n_folds=5),
        },
        "TaskA2_MultiLabel_vs_AllProse_ge2w": {
            "LOQO_Leave_One_Quire_Out": eval_cv(t_a2_items, "Q", use_r3=False, n_folds=None),
            "LFO_5fold_by_Folio": eval_cv(t_a2_items, "folio", use_r3=False, n_folds=5),
        },
        "TaskB_MultiLabel_vs_SoloLabel_with_Rule3": {
            "LOQO_Leave_One_Quire_Out": eval_cv(t_b_items, "Q", use_r3=True, n_folds=None),
            "LFO_5fold_by_Folio": eval_cv(t_b_items, "folio", use_r3=True, n_folds=5),
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== RULE HIT RATES ===")
    print(out["rule_rates"])
    print("\n=== TASK A1: MULTI-WORD LABELS vs SHORT PROSE (2-4w) [RULES 1+2] ===")
    print("  LOQO:", out["TaskA1_MultiLabel_vs_ShortProse_2to4w"]["LOQO_Leave_One_Quire_Out"])
    print("  5-fold LFO:", out["TaskA1_MultiLabel_vs_ShortProse_2to4w"]["LFO_5fold_by_Folio"])
    print("\n=== TASK A2: MULTI-WORD LABELS vs ALL PROSE (>=2w) [RULES 1+2] ===")
    print("  LOQO:", out["TaskA2_MultiLabel_vs_AllProse_ge2w"]["LOQO_Leave_One_Quire_Out"])
    print("  5-fold LFO:", out["TaskA2_MultiLabel_vs_AllProse_ge2w"]["LFO_5fold_by_Folio"])
    print("\n=== TASK B: MULTI-WORD vs SOLO LABELS [RULES 1+2+3] ===")
    print("  LOQO:", out["TaskB_MultiLabel_vs_SoloLabel_with_Rule3"]["LOQO_Leave_One_Quire_Out"])
    print("  5-fold LFO:", out["TaskB_MultiLabel_vs_SoloLabel_with_Rule3"]["LFO_5fold_by_Folio"])


if __name__ == "__main__":
    main()
