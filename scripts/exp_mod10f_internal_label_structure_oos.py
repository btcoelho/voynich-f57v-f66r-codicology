import json
import math
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod10f_internal_label_structure_oos.json")

FEAT_NAMES = [
    "no_q",
    "no_chsh",
    "init_o",
    "init_d",
    "init_y",
    "init_s",
    "end_y",
    "end_n",
    "end_l",
    "end_r",
    "end_m",
]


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


def token_feats(tok):
    return [
        1.0 if not tok.startswith("q") else 0.0,
        1.0 if ("ch" not in tok and "sh" not in tok) else 0.0,
        1.0 if tok.startswith("o") else 0.0,
        1.0 if tok.startswith("d") else 0.0,
        1.0 if tok.startswith("y") else 0.0,
        1.0 if tok.startswith("s") else 0.0,
        1.0 if tok.endswith("y") else 0.0,
        1.0 if tok.endswith("n") else 0.0,
        1.0 if tok.endswith("l") else 0.0,
        1.0 if tok.endswith("r") else 0.0,
        1.0 if tok.endswith("m") else 0.0,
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
    if not bs:
        return None
    return [bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs))]]


def make_folds(items, group_key, n_folds=None, seed=42):
    rng = random.Random(seed)
    groups = sorted({x[group_key] for x in items})
    if n_folds is None:
        return [[g] for g in groups]
    rng.shuffle(groups)
    return [groups[i::n_folds] for i in range(n_folds)]


def match_by_token_length(pos_items, neg_items, ratio=3, seed=42):
    """
    For each positive token, sample up to `ratio` negative tokens of the EXACT same character length
    from `neg_items` (without replacement if possible, else with replacement).
    """
    rng = random.Random(seed)
    neg_by_len = defaultdict(list)
    for x in neg_items:
        neg_by_len[x["tlen"]].append(x)
    for k in neg_by_len:
        rng.shuffle(neg_by_len[k])

    used_ids = set()
    matched_neg = []
    kept_pos = []
    for p in pos_items:
        pool = [x for x in neg_by_len.get(p["tlen"], []) if id(x) not in used_ids]
        if not pool:
            pool = neg_by_len.get(p["tlen"], [])
        if not pool:
            continue
        chosen = pool[:ratio] if len(pool) >= ratio else pool
        for c in chosen:
            used_ids.add(id(c))
            matched_neg.append(c)
        kept_pos.append(p)
    return kept_pos, matched_neg


def eval_oos_token_len_matched(pos_items, neg_items, group_key, n_folds=None, seed=42):
    """
    Out-of-sample CV where:
    - Train split uses all training items (features + normalized token length).
    - Test split is 1:k exact token-length-matched within the held-out group(s),
      so OOF AUC reflects pure morphological signal at equal token length.
    """
    all_items = pos_items + neg_items
    folds = make_folds(all_items, group_key, n_folds=n_folds, seed=seed)
    oof_recs = []
    oof_scores = []
    per_group = {}

    for i, fg in enumerate(folds):
        fg_set = set(fg)
        tr = [x for x in all_items if x[group_key] not in fg_set]
        te_pos = [x for x in pos_items if x[group_key] in fg_set]
        te_neg = [x for x in neg_items if x[group_key] in fg_set]
        if not te_pos or not te_neg or len({x["y"] for x in tr}) < 2:
            continue

        # Match test positives to test negatives of exact same token length (preferring same group; fallback global neg pool if a tiny group lacks exact length)
        m_pos, m_neg = match_by_token_length(te_pos, te_neg, ratio=3, seed=seed + i)
        if not m_pos or not m_neg:
            continue

        X_tr = [x["feats"] + [x["tlen"] / 10.0] for x in tr]
        y_tr = [x["y"] for x in tr]
        model = fit_logreg(X_tr, y_tr)

        te_eval = m_pos + m_neg
        X_te = [x["feats"] + [x["tlen"] / 10.0] for x in te_eval]
        ps = pred_logreg(model, X_te)

        oof_recs.extend(te_eval)
        oof_scores.extend(ps)
        if n_folds is None and len(fg) == 1:
            per_group[fg[0]] = {
                "n_pos": len(m_pos),
                "n_neg": len(m_neg),
                "AUC": auc_score([x["y"] for x in te_eval], ps),
            }

    return {
        "n_pos_eval": sum(1 for r in oof_recs if r["y"] == 1),
        "n_neg_eval": sum(1 for r in oof_recs if r["y"] == 0),
        "oof_AUC": auc_score([r["y"] for r in oof_recs], oof_scores),
        "folio_boot_ci95": folio_boot_ci(oof_recs, oof_scores, seed=seed),
        "per_group_AUC": per_group if n_folds is None else None,
    }


def eval_internal_order_oos(label_entries, group_key, n_folds=None, seed=42):
    """
    Tests whether token 1 (initial) vs tokens 2..k (subsequent) within multi-word labels
    is distinguishable out-of-sample (after controlling for token length), and whether
    within each held-out label entry, score(tok_1) > mean(score(tok_2..k)).
    """
    folds = make_folds(label_entries, group_key, n_folds=n_folds, seed=seed)
    oof_tok_recs = []
    oof_tok_scores = []
    oof_tok_len_only = []
    entry_order_hits = []
    entry_order_len_hits = []
    per_group = {}

    for i, fg in enumerate(folds):
        fg_set = set(fg)
        tr_entries = [e for e in label_entries if e[group_key] not in fg_set]
        te_entries = [e for e in label_entries if e[group_key] in fg_set]
        if not tr_entries or not te_entries:
            continue

        tr_toks = []
        for e in tr_entries:
            for idx, tok in enumerate(e["tokens"]):
                tr_toks.append((token_feats(tok) + [len(tok) / 10.0], 1 if idx == 0 else 0))

        model = fit_logreg([r[0] for r in tr_toks], [r[1] for r in tr_toks])

        # Also evaluate on exact length-matched initial vs subsequent tokens in held-out fold
        te_init = []
        te_sub = []
        grp_hits = []
        for e in te_entries:
            toks = e["tokens"]
            X_e = [token_feats(t) + [len(t) / 10.0] for t in toks]
            ps = pred_logreg(model, X_e)
            s_init = ps[0]
            s_sub_mean = sum(ps[1:]) / len(ps[1:])
            hit = 1.0 if s_init > s_sub_mean else (0.5 if s_init == s_sub_mean else 0.0)
            entry_order_hits.append((e["folio"], hit))
            grp_hits.append(hit)

            l_init = len(toks[0])
            l_sub_mean = sum(len(t) for t in toks[1:]) / len(toks[1:])
            l_hit = 1.0 if l_init > l_sub_mean else (0.5 if l_init == l_sub_mean else 0.0)
            entry_order_len_hits.append(l_hit)

            for idx, tok in enumerate(toks):
                rec = {
                    "folio": e["folio"],
                    "tlen": len(tok),
                    "feats": token_feats(tok),
                    "y": 1 if idx == 0 else 0,
                    "score": ps[idx],
                }
                if idx == 0:
                    te_init.append(rec)
                else:
                    te_sub.append(rec)

        m_init, m_sub = match_by_token_length(te_init, te_sub, ratio=2, seed=seed + i)
        for r in m_init + m_sub:
            oof_tok_recs.append(r)
            oof_tok_scores.append(r["score"])
            oof_tok_len_only.append(r["tlen"])

        if n_folds is None and len(fg) == 1:
            per_group[fg[0]] = {
                "n_entries": len(te_entries),
                "order_acc": round(sum(grp_hits) / len(grp_hits), 4),
            }

    # Folio-cluster bootstrap for entry order accuracy
    rng = random.Random(seed)
    by_fol = defaultdict(list)
    for fol, h in entry_order_hits:
        by_fol[fol].append(h)
    fols = sorted(by_fol.keys())
    bs_acc = []
    for _ in range(500):
        samp = [h for _ in range(len(fols)) for h in by_fol[rng.choice(fols)]]
        if samp:
            bs_acc.append(sum(samp) / len(samp))
    bs_acc.sort()

    return {
        "n_entries": len(entry_order_hits),
        "entry_order_acc": round(sum(h for _, h in entry_order_hits) / len(entry_order_hits), 4),
        "entry_order_acc_ci95": [round(bs_acc[int(0.025 * len(bs_acc))], 4), round(bs_acc[int(0.975 * len(bs_acc))], 4)] if bs_acc else None,
        "length_only_order_acc": round(sum(entry_order_len_hits) / len(entry_order_len_hits), 4),
        "len_matched_tok_oof_AUC": auc_score([r["y"] for r in oof_tok_recs], oof_tok_scores),
        "len_matched_tok_ci95": folio_boot_ci(oof_tok_recs, oof_tok_scores, seed=seed),
        "len_matched_n_init": sum(1 for r in oof_tok_recs if r["y"] == 1),
        "len_matched_n_sub": sum(1 for r in oof_tok_recs if r["y"] == 0),
        "per_group": per_group if n_folds is None else None,
    }


def feature_profile_len_matched(pos_items, neg_items, seed=42):
    m_pos, m_neg = match_by_token_length(pos_items, neg_items, ratio=5, seed=seed)
    rng = random.Random(seed)
    out = {}
    for j, name in enumerate(FEAT_NAMES):
        p_vals = [x["feats"][j] for x in m_pos]
        n_vals = [x["feats"][j] for x in m_neg]
        p_rate = sum(p_vals) / len(p_vals)
        n_rate = sum(n_vals) / len(n_vals)
        diff = p_rate - n_rate
        # Permutation test
        comb = p_vals + n_vals
        np_len = len(p_vals)
        ge = 0
        for _ in range(1000):
            rng.shuffle(comb)
            d_perm = (sum(comb[:np_len]) / np_len) - (sum(comb[np_len:]) / (len(comb) - np_len))
            if abs(d_perm) >= abs(diff):
                ge += 1
        out[name] = {
            "label_pct": round(100 * p_rate, 2),
            "prose_matched_pct": round(100 * n_rate, 2),
            "diff_pp": round(100 * diff, 2),
            "perm_p": round((ge + 1) / 1001, 4),
        }
    return {"n_label": len(m_pos), "n_prose_matched": len(m_neg), "features": out}


def main():
    headers, folios = parse_zl(ZL_PATH)
    label_entries = []
    lbl_init_toks = []
    lbl_sub_toks = []
    prose_init_toks = []
    prose_sub_toks = []

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        for ln in lines:
            toks = ln["tokens"]
            nw = len(toks)
            if ln["lt"].startswith("L") and nw >= 2:
                label_entries.append({"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks})
                for idx, tok in enumerate(toks):
                    rec = {
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "tlen": len(tok), "feats": token_feats(tok), "y": 1,
                    }
                    if idx == 0:
                        lbl_init_toks.append(rec)
                    else:
                        lbl_sub_toks.append(rec)
            elif ln["lt"].startswith("P") and 2 <= nw <= 4:
                for idx, tok in enumerate(toks):
                    rec = {
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "tlen": len(tok), "feats": token_feats(tok), "y": 0,
                    }
                    if idx == 0:
                        prose_init_toks.append(rec)
                    else:
                        prose_sub_toks.append(rec)

    # Per-section descriptive summary of multi-word labels
    sec_summary = {}
    for sec in sorted({e["I"] for e in label_entries}):
        sub = [e for e in label_entries if e["I"] == sec]
        init_toks = [e["tokens"][0] for e in sub]
        all_toks = [t for e in sub for t in e["tokens"]]
        sec_summary[sec] = {
            "n_entries": len(sub),
            "n_tokens": len(all_toks),
            "no_q_all_pct": round(100 * sum(1 for t in all_toks if not t.startswith("q")) / len(all_toks), 1),
            "init_no_chsh_pct": round(100 * sum(1 for t in init_toks if "ch" not in t and "sh" not in t) / len(init_toks), 1),
            "init_o_pct": round(100 * sum(1 for t in init_toks if t.startswith("o")) / len(init_toks), 1),
        }

    res = {
        "n_multiword_labels": len(label_entries),
        "n_initial_tokens": len(lbl_init_toks),
        "n_subsequent_tokens": len(lbl_sub_toks),
        "section_summary": sec_summary,
        "Test1_Initial_vs_MatchedShortProseInit": {
            "len_matched_profile": feature_profile_len_matched(lbl_init_toks, prose_init_toks),
            "LFO_5fold": eval_oos_token_len_matched(lbl_init_toks, prose_init_toks, "folio", n_folds=5),
            "LOQO": eval_oos_token_len_matched(lbl_init_toks, prose_init_toks, "Q", n_folds=None),
            "LOSO_section": eval_oos_token_len_matched(lbl_init_toks, prose_init_toks, "I", n_folds=None),
        },
        "Test2_Subsequent_vs_MatchedShortProseSub": {
            "len_matched_profile": feature_profile_len_matched(lbl_sub_toks, prose_sub_toks),
            "LFO_5fold": eval_oos_token_len_matched(lbl_sub_toks, prose_sub_toks, "folio", n_folds=5),
            "LOQO": eval_oos_token_len_matched(lbl_sub_toks, prose_sub_toks, "Q", n_folds=None),
            "LOSO_section": eval_oos_token_len_matched(lbl_sub_toks, prose_sub_toks, "I", n_folds=None),
        },
        "Test3_InternalOrder_Initial_vs_Subsequent": {
            "LFO_5fold": eval_internal_order_oos(label_entries, "folio", n_folds=5),
            "LOQO": eval_internal_order_oos(label_entries, "Q", n_folds=None),
            "LOSO_section": eval_internal_order_oos(label_entries, "I", n_folds=None),
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== SECTION SUMMARY ===")
    print(json.dumps(sec_summary, indent=2))
    for k in ["Test1_Initial_vs_MatchedShortProseInit", "Test2_Subsequent_vs_MatchedShortProseSub"]:
        print(f"\n=== {k} ===")
        print("LFO_5fold:", {x: res[k]["LFO_5fold"][x] for x in ("n_pos_eval", "n_neg_eval", "oof_AUC", "folio_boot_ci95")})
        print("LOQO:", {x: res[k]["LOQO"][x] for x in ("n_pos_eval", "n_neg_eval", "oof_AUC", "folio_boot_ci95")})
        print("LOSO_section:", {x: res[k]["LOSO_section"][x] for x in ("n_pos_eval", "n_neg_eval", "oof_AUC", "folio_boot_ci95")})
        print("LOSO per_section:", res[k]["LOSO_section"]["per_group_AUC"])
        sig_feats = {fn: fv for fn, fv in res[k]["len_matched_profile"]["features"].items() if fv["perm_p"] <= 0.05}
        print("Significant len-matched features (p<=0.05):", sig_feats)

    print("\n=== Test3_InternalOrder_Initial_vs_Subsequent ===")
    for cv in ("LFO_5fold", "LOQO", "LOSO_section"):
        print(cv, res["Test3_InternalOrder_Initial_vs_Subsequent"][cv])


if __name__ == "__main__":
    main()
