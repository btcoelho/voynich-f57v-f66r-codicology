import json
import math
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "m11_consolidated_protocol.json")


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
                is_para_start = ltype.startswith("@") or "<%>" in text
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({"line": lnum, "lt": lt, "is_para_start": is_para_start, "tokens": toks})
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
    per_group = {}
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
        if n_folds is None and len(fg) == 1:
            per_group[fg[0]] = {
                "n_pos": len(mp),
                "n_neg": len(mn),
                "AUC": auc_score([x["y"] for x in te_eval], ps),
            }

    return {
        "n_pos_eval": sum(1 for r in oof_recs if r["y"] == 1),
        "n_neg_eval": sum(1 for r in oof_recs if r["y"] == 0),
        "oof_AUC": auc_score([r["y"] for r in oof_recs], oof_scores),
        "folio_boot_ci95": folio_boot_ci_auc(oof_recs, oof_scores, seed=seed),
        "per_group": per_group if n_folds is None else None,
    }


def len_matched_diff_ci(pos_items, neg_items, fn, ratio=5, n_perm=1000, n_boot=500, seed=42):
    rng = random.Random(seed)
    mp, mn = match_by_len(pos_items, neg_items, ratio=ratio, seed=seed)
    pv = [1.0 if fn(x["tok"]) else 0.0 for x in mp]
    nv = [1.0 if fn(x["tok"]) else 0.0 for x in mn]
    p_rate = sum(pv) / len(pv)
    n_rate = sum(nv) / len(nv)
    diff = p_rate - n_rate
    comb = pv + nv
    np_l = len(pv)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(comb)
        if abs((sum(comb[:np_l]) / np_l) - (sum(comb[np_l:]) / (len(comb) - np_l))) >= abs(diff):
            ge += 1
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
            bs.append(100 * ((sum(sp) / len(sp)) - (sum(sn) / len(sn))))
    bs.sort()
    return {
        "n_pos": len(mp),
        "n_neg": len(mn),
        "pos_pct": round(100 * p_rate, 2),
        "neg_pct": round(100 * n_rate, 2),
        "diff_pp": round(100 * diff, 2),
        "ci90_pp": [round(bs[int(0.05 * len(bs))], 2), round(bs[int(0.95 * len(bs))], 2)],
        "ci95_pp": [round(bs[int(0.025 * len(bs))], 2), round(bs[int(0.975 * len(bs))], 2)],
        "perm_p": round((ge + 1) / (n_perm + 1), 4),
    }


def main():
    headers, folios = parse_zl(ZL_PATH)
    fol_counts = defaultdict(lambda: [0, 0])
    for fol, lines in folios.items():
        for ln in lines:
            if ln["lt"].startswith("L"):
                fol_counts[fol][0] += len(ln["tokens"])
            elif ln["lt"].startswith("P"):
                fol_counts[fol][1] += len(ln["tokens"])

    buckets = defaultdict(list)
    multi_entries = []

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        for ln in lines:
            toks = ln["tokens"]
            nw = len(toks)
            if fol == "f57v" and ln["lt"] in ("Cc", "L0", "Ro"):
                for t in toks:
                    if len(t) >= 2:
                        buckets["f57v_ge2"].append({"folio": fol, "Q": q, "H": h, "I": sec, "tok": t, "tlen": len(t)})
            elif ln["lt"].startswith("L"):
                if nw == 1:
                    buckets["Solo_label"].append({"folio": fol, "Q": q, "H": h, "I": sec, "tok": toks[0], "tlen": len(toks[0])})
                else:
                    multi_entries.append({"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks})
                    for idx, t in enumerate(toks):
                        rec = {"folio": fol, "Q": q, "H": h, "I": sec, "tok": t, "tlen": len(t)}
                        if idx == 0:
                            buckets["Multi_init"].append(rec)
                        else:
                            buckets["Multi_sub"].append(rec)
                            if idx == nw - 1:
                                buckets["Multi_final"].append(rec)
            elif ln["lt"].startswith("P") and nw >= 2:
                for idx, t in enumerate(toks):
                    rec = {"folio": fol, "Q": q, "H": h, "I": sec, "tok": t, "tlen": len(t)}
                    if idx == 0:
                        buckets["Prose_init"].append(rec)
                    elif idx == nw - 1:
                        buckets["Prose_final"].append(rec)
                    else:
                        buckets["Prose_interior"].append(rec)

    label_openings = buckets["Solo_label"] + buckets["Multi_init"]
    o_fn = lambda t: [1.0 if t.startswith("o") else 0.0, 1.0 if t.startswith("ot") else 0.0, 1.0 if t.startswith("ok") else 0.0]
    reg_fn = lambda t: [1.0 if not t.startswith("q") else 0.0, 1.0 if ("ch" not in t and "sh" not in t) else 0.0]
    hier_fn = lambda t: reg_fn(t) + o_fn(t)

    # M11A: Opening validation (o-/ot-/ok-)
    m11a = {
        "MultiInit_vs_ProseInit_o": len_matched_diff_ci(buckets["Multi_init"], buckets["Prose_init"], lambda t: t.startswith("o")),
        "MultiInit_vs_ProseInit_ot": len_matched_diff_ci(buckets["Multi_init"], buckets["Prose_init"], lambda t: t.startswith("ot")),
        "Solo_vs_ProseInit_o": len_matched_diff_ci(buckets["Solo_label"], buckets["Prose_init"], lambda t: t.startswith("o")),
        "MultiInit_vs_MultiSub_o": len_matched_diff_ci(buckets["Multi_init"], buckets["Multi_sub"], lambda t: t.startswith("o"), ratio=2),
        "OOS_LabelOpenings_vs_ProseInit_o_LFO": eval_oos_auc(label_openings, buckets["Prose_init"], o_fn, "folio", 5),
        "OOS_LabelOpenings_vs_ProseInit_o_LOQO": eval_oos_auc(label_openings, buckets["Prose_init"], o_fn, "Q", None),
        "OOS_LabelOpenings_vs_ProseInit_o_LOSO": eval_oos_auc(label_openings, buckets["Prose_init"], o_fn, "I", None),
    }

    # M11B: Closing equivalence (Multi_final vs Prose_final)
    m11b = {
        "MultiFinal_vs_ProseFinal_end_m": len_matched_diff_ci(buckets["Multi_final"], buckets["Prose_final"], lambda t: t.endswith("m")),
        "MultiFinal_vs_ProseFinal_end_y": len_matched_diff_ci(buckets["Multi_final"], buckets["Prose_final"], lambda t: t.endswith("y")),
        "Solo_vs_ProseFinal_end_m": len_matched_diff_ci(buckets["Solo_label"], buckets["Prose_final"], lambda t: t.endswith("m")),
        "MultiFinal_vs_ProseInterior_end_m": len_matched_diff_ci(buckets["Multi_final"], buckets["Prose_interior"], lambda t: t.endswith("m")),
    }

    # M11C: Incremental hierarchy (Register -> EntryType -> Position)
    m11c = {
        "Step1_Register_only_LabelOpenings_vs_ProseInit_LFO": eval_oos_auc(label_openings, buckets["Prose_init"], reg_fn, "folio", 5),
        "Step1_Register_only_LabelOpenings_vs_ProseInit_LOQO": eval_oos_auc(label_openings, buckets["Prose_init"], reg_fn, "Q", None),
        "Step2_Register_plus_O_LabelOpenings_vs_ProseInit_LFO": eval_oos_auc(label_openings, buckets["Prose_init"], hier_fn, "folio", 5),
        "Step2_Register_plus_O_LabelOpenings_vs_ProseInit_LOQO": eval_oos_auc(label_openings, buckets["Prose_init"], hier_fn, "Q", None),
        "Step2b_O_only_LabelOpenings_vs_f57v_len_matched": len_matched_diff_ci(label_openings, buckets["f57v_ge2"], lambda t: t.startswith("o"), ratio=2),
        "Step3_WithinEntry_Order_MultiInit_vs_MultiSub_O_LFO": eval_oos_auc(buckets["Multi_init"], buckets["Multi_sub"], o_fn, "folio", 5),
        "Step3_WithinEntry_Order_MultiInit_vs_MultiSub_O_LOQO": eval_oos_auc(buckets["Multi_init"], buckets["Multi_sub"], o_fn, "Q", None),
    }

    # M11D: Falsification & Hand/Section/Quire controls
    m11d = {
        "Negative_LengthOnly_MultiInit_vs_MultiSub_LFO": eval_oos_auc(buckets["Multi_init"], buckets["Multi_sub"], lambda t: [], "folio", 5),
        "Negative_RegisterOnly_MultiInit_vs_MultiSub_LFO": eval_oos_auc(buckets["Multi_init"], buckets["Multi_sub"], reg_fn, "folio", 5),
        "ByHand_LabelOpenings_vs_ProseInit_O_LFO": {
            h: eval_oos_auc(
                [x for x in label_openings if x["H"] == h],
                [x for x in buckets["Prose_init"] if x["H"] == h],
                hier_fn, "folio", 5
            )
            for h in ("1", "2", "4")
        },
    }

    res = {"M11A_Abertura": m11a, "M11B_Fecho": m11b, "M11C_Hierarquia": m11c, "M11D_Falsificacao": m11d}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== M11A ABERTURA ===")
    print("OOS LFO:", {k: m11a["OOS_LabelOpenings_vs_ProseInit_o_LFO"][k] for k in ("oof_AUC", "folio_boot_ci95")})
    print("OOS LOQO:", {k: m11a["OOS_LabelOpenings_vs_ProseInit_o_LOQO"][k] for k in ("oof_AUC", "folio_boot_ci95")})
    print("OOS LOSO:", {k: m11a["OOS_LabelOpenings_vs_ProseInit_o_LOSO"][k] for k in ("oof_AUC", "folio_boot_ci95")})
    print("\n=== M11B FECHO (EQUIVALENCIA) ===")
    print(json.dumps(m11b, indent=2))
    print("\n=== M11C HIERARQUIA (INCREMENTAL) ===")
    for k, v in m11c.items():
        if "oof_AUC" in v:
            print(f"{k}: AUC={v['oof_AUC']} {v['folio_boot_ci95']}")
        else:
            print(f"{k}: diff={v['diff_pp']} pp {v['ci95_pp']} p={v['perm_p']}")
    print("\n=== M11D FALSIFICACAO ===")
    for k, v in m11d.items():
        if k == "ByHand_LabelOpenings_vs_ProseInit_O_LFO":
            for hk, hv in v.items():
                print(f"  Hand {hk}: AUC={hv['oof_AUC']} {hv['folio_boot_ci95']}")
        else:
            print(f"{k}: AUC={v['oof_AUC']} {v['folio_boot_ci95']}")


if __name__ == "__main__":
    main()
