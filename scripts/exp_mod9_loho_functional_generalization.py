import json
import math
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod9_loho_functional_generalization.json")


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


def extract_features(lines_list):
    toks = [t for x in lines_list for t in x["tokens"]]
    n_tok = len(toks)
    n_lin = len(lines_list)
    last_chars = [x["tokens"][-1][-1] for x in lines_list]
    return [
        sum(len(t) for t in toks) / n_tok,
        sum(1 for t in toks if t.startswith("q")) / n_tok,
        sum(1 for t in toks if "ch" not in t and "sh" not in t) / n_tok,
        sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n_tok,
        sum(1 for c in last_chars if c in ("m", "g")) / n_lin,
        sum(1 for c in last_chars if c == "y") / n_lin,
        sum(1 for c in last_chars if c == "n") / n_lin,
        sum(1 for c in last_chars if c == "r") / n_lin,
    ]


def fit_ridge_logreg(X, y, l2=1.0, lr=0.2, steps=400):
    """Standardized logistic regression (gradient descent with L2)."""
    n = len(X)
    d = len(X[0])
    means = [sum(row[j] for row in X) / n for j in range(d)]
    stds = []
    for j in range(d):
        v = sum((row[j] - means[j]) ** 2 for row in X) / max(1, n - 1)
        stds.append(math.sqrt(v) if v > 1e-12 else 1.0)
    Xs = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X]

    w = [0.0] * d
    b = 0.0
    for _ in range(steps):
        gw = [0.0] * d
        gb = 0.0
        for row, yi in zip(Xs, y):
            z = max(-20.0, min(20.0, b + sum(wj * xj for wj, xj in zip(w, row))))
            p = 1.0 / (1.0 + math.exp(-z))
            err = p - yi
            gb += err
            for j in range(d):
                gw[j] += err * row[j]
        b -= lr * (gb / n)
        for j in range(d):
            w[j] -= lr * (gw[j] / n + (l2 / n) * w[j])
    return means, stds, w, b


def predict_logreg(model, X):
    means, stds, w, b = model
    preds = []
    for row in X:
        z = max(-20.0, min(20.0, b + sum(wj * ((row[j] - means[j]) / stds[j]) for j, wj in enumerate(w))))
        preds.append(1.0 / (1.0 + math.exp(-z)))
    return preds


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


def bal_acc(y_true, y_score, thresh=0.5):
    tp = sum(1 for y, s in zip(y_true, y_score) if y == 1 and s >= thresh)
    fn = sum(1 for y, s in zip(y_true, y_score) if y == 1 and s < thresh)
    tn = sum(1 for y, s in zip(y_true, y_score) if y == 0 and s < thresh)
    fp = sum(1 for y, s in zip(y_true, y_score) if y == 0 and s >= thresh)
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    return round(0.5 * (tpr + tnr), 4)


def main():
    random.seed(42)
    headers, folios = parse_zl(ZL_PATH)
    target_hands = ("1", "2", "4", "5")

    # Build locus-level units: (folio, hand, quire, section, label_0_or_1, lines_list)
    # label 0 = Prosa (lt starts with P); label 1 = Non-Prosa (L*, C*, R*)
    units = []
    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        h = hdr.get("H", "")
        if h not in target_hands:
            continue
        q = hdr.get("Q", "")
        sec = hdr.get("I", "")
        p_lines = [dict(x, folio=fol) for x in lines if x["lt"].startswith("P")]
        np_lines = [dict(x, folio=fol) for x in lines if not x["lt"].startswith("P")]
        if sum(len(x["tokens"]) for x in p_lines) >= 5:
            units.append({
                "folio": fol, "H": h, "Q": q, "I": sec, "y": 0,
                "lines": p_lines, "feats": extract_features(p_lines),
                "types": {t for x in p_lines for t in x["tokens"]},
            })
        if sum(len(x["tokens"]) for x in np_lines) >= 5:
            units.append({
                "folio": fol, "H": h, "Q": q, "I": sec, "y": 1,
                "lines": np_lines, "feats": extract_features(np_lines),
                "types": {t for x in np_lines for t in x["tokens"]},
            })

    all_q = sorted({u["Q"] for u in units if u["Q"]})
    all_i = sorted({u["I"] for u in units if u["I"]})

    loho_results = {}
    for held_h in target_hands:
        train_u = [u for u in units if u["H"] != held_h]
        test_u = [u for u in units if u["H"] == held_h]
        y_tr = [u["y"] for u in train_u]
        y_te = [u["y"] for u in test_u]

        # Model 1: Morphological + Terminal (raw features)
        X_tr_m = [u["feats"] for u in train_u]
        X_te_m = [u["feats"] for u in test_u]
        m_morph = fit_ridge_logreg(X_tr_m, y_tr, l2=2.0)
        p_morph = predict_logreg(m_morph, X_te_m)

        # Model 2: Hand-centered Morphological+Terminal (learns within-hand functional shifts!)
        hand_means = {}
        for h in target_hands:
            sub = [u["feats"] for u in train_u if u["H"] == h]
            if sub:
                hand_means[h] = [sum(r[j] for r in sub) / len(sub) for j in range(len(sub[0]))]
        X_tr_hc = [[u["feats"][j] - hand_means[u["H"]][j] for j in range(len(u["feats"]))] for u in train_u]
        # For held-out hand, center using held-out hand's overall mean (unsupervised, no labels!)
        te_mean = [sum(u["feats"][j] for u in test_u) / len(test_u) for j in range(len(test_u[0]))]
        X_te_hc = [[u["feats"][j] - te_mean[j] for j in range(len(u["feats"]))] for u in test_u]
        m_hc = fit_ridge_logreg(X_tr_hc, y_tr, l2=2.0)
        p_hc = predict_logreg(m_hc, X_te_hc)

        # Model 3: Vocabulary-disjoint (0% word type overlap with held-out hand!)
        te_vocab = {t for u in test_u for t in u["types"]}
        tr_disjoint_X = []
        tr_disjoint_y = []
        for u in train_u:
            filtered_lines = []
            for ln in u["lines"]:
                ftoks = [t for t in ln["tokens"] if t not in te_vocab]
                if ftoks:
                    filtered_lines.append({"tokens": ftoks})
            if sum(len(x["tokens"]) for x in filtered_lines) >= 5:
                tr_disjoint_X.append(extract_features(filtered_lines))
                tr_disjoint_y.append(u["y"])
        m_disj = fit_ridge_logreg(tr_disjoint_X, tr_disjoint_y, l2=2.0)
        p_disj = predict_logreg(m_disj, X_te_m)

        # Baseline A: Quire-only model
        X_tr_q = [[1.0 if u["Q"] == q else 0.0 for q in all_q] for u in train_u]
        X_te_q = [[1.0 if u["Q"] == q else 0.0 for q in all_q] for u in test_u]
        m_q = fit_ridge_logreg(X_tr_q, y_tr, l2=2.0)
        p_q = predict_logreg(m_q, X_te_q)

        # Baseline B: Section-only model
        X_tr_i = [[1.0 if u["I"] == sec else 0.0 for sec in all_i] for u in train_u]
        X_te_i = [[1.0 if u["I"] == sec else 0.0 for sec in all_i] for u in test_u]
        m_i = fit_ridge_logreg(X_tr_i, y_tr, l2=2.0)
        p_i = predict_logreg(m_i, X_te_i)

        # Baseline C: Hand-identity-only (constant prediction on unseen hand -> AUC = 0.50)
        # Also test Section-controlled subset: train ONLY on Herbal (I=H) or non-disjoint sections if possible
        te_secs = {u["I"] for u in test_u}
        train_same_sec = [u for u in train_u if u["I"] in te_secs]
        auc_same_sec = None
        if len({u["y"] for u in train_same_sec}) == 2 and len(train_same_sec) >= 6:
            m_ss = fit_ridge_logreg([u["feats"] for u in train_same_sec], [u["y"] for u in train_same_sec], l2=2.0)
            p_ss = predict_logreg(m_ss, X_te_m)
            auc_same_sec = auc_score(y_te, p_ss)

        # Folio-level permutation test on AUC (1,000 shuffles of test labels)
        obs_auc = auc_score(y_te, p_morph)
        ge_auc = 0
        for _ in range(1000):
            y_sh = y_te[:]
            random.shuffle(y_sh)
            if auc_score(y_sh, p_morph) >= obs_auc:
                ge_auc += 1

        loho_results[f"test_H{held_h}"] = {
            "n_test_units": len(test_u),
            "n_prose": sum(1 for y in y_te if y == 0),
            "n_nonprose": sum(1 for y in y_te if y == 1),
            "morph_terminal_AUC": obs_auc,
            "morph_terminal_bal_acc": bal_acc(y_te, p_morph),
            "p_perm_auc": round(ge_auc / 1000.0, 4),
            "hand_centered_AUC": auc_score(y_te, p_hc),
            "hand_centered_bal_acc": bal_acc(y_te, p_hc),
            "vocab_disjoint_0pct_overlap_AUC": auc_score(y_te, p_disj),
            "same_section_trained_AUC": auc_same_sec,
            "baseline_quire_only_AUC": auc_score(y_te, p_q),
            "baseline_section_only_AUC": auc_score(y_te, p_i),
            "baseline_hand_only_AUC": 0.5,
        }

    # Global pooled summary across all 4 held-out folds
    out = {
        "target_hands": ["H1", "H2", "H4", "H5"],
        "n_total_units_ge5tok": len(units),
        "loho_by_held_out_hand": loho_results,
        "mean_AUC_across_4_hands": {
            "morph_terminal": round(sum(v["morph_terminal_AUC"] for v in loho_results.values()) / 4, 4),
            "hand_centered": round(sum(v["hand_centered_AUC"] for v in loho_results.values()) / 4, 4),
            "vocab_disjoint": round(sum(v["vocab_disjoint_0pct_overlap_AUC"] for v in loho_results.values()) / 4, 4),
            "quire_only_baseline": round(sum(v["baseline_quire_only_AUC"] for v in loho_results.values()) / 4, 4),
            "section_only_baseline": round(sum(v["baseline_section_only_AUC"] for v in loho_results.values()) / 4, 4),
            "hand_only_baseline": 0.5,
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== LEAVE-ONE-HAND-OUT (LOHO) FUNCTIONAL GENERALIZATION (H1, H2, H4, H5) ===")
    for k, v in loho_results.items():
        print(f"\n[{k}] (n={v['n_test_units']}: {v['n_prose']} Prosa, {v['n_nonprose']} Nao-Prosa)")
        print(f"  Morph+Terminal: AUC={v['morph_terminal_AUC']} (bal_acc={v['morph_terminal_bal_acc']}, p={v['p_perm_auc']})")
        print(f"  Hand-centered:  AUC={v['hand_centered_AUC']} (bal_acc={v['hand_centered_bal_acc']})")
        print(f"  Vocab-disjoint: AUC={v['vocab_disjoint_0pct_overlap_AUC']} | Same-section train AUC={v['same_section_trained_AUC']}")
        print(f"  Baselines:      Quire-only={v['baseline_quire_only_AUC']} | Section-only={v['baseline_section_only_AUC']} | Hand-only=0.50")

    print("\n=== MEAN AUC ACROSS ALL 4 HELD-OUT HANDS ===")
    print(out["mean_AUC_across_4_hands"])


if __name__ == "__main__":
    main()
