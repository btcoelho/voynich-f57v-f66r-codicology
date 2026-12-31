import json
import math
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod9b_strict_prosa_vs_rotulos_oos.json")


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


def fit_ridge_logreg(X, y, l2=2.0, lr=0.2, steps=400):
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


def main():
    random.seed(42)
    headers, folios = parse_zl(ZL_PATH)
    target_hands = ("1", "2", "4", "5")

    # Strict Prosa (P*) vs Rótulos (L*) per folio (>= 3 tokens so H4/H5 labels are retained)
    units = []
    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        h = hdr.get("H", "")
        if h not in target_hands:
            continue
        q = hdr.get("Q", "")
        sec = hdr.get("I", "")
        p_lines = [x for x in lines if x["lt"].startswith("P")]
        l_lines = [x for x in lines if x["lt"].startswith("L")]
        if sum(len(x["tokens"]) for x in p_lines) >= 5:
            units.append({"folio": fol, "H": h, "Q": q, "I": sec, "y": 0, "feats": extract_features(p_lines)})
        if sum(len(x["tokens"]) for x in l_lines) >= 3:
            units.append({"folio": fol, "H": h, "Q": q, "I": sec, "y": 1, "feats": extract_features(l_lines)})

    all_h = list(target_hands)
    all_q = sorted({u["Q"] for u in units if u["Q"]})

    results = {}
    for held_h in target_hands:
        test_u = [u for u in units if u["H"] == held_h]
        y_te = [u["y"] for u in test_u]
        test_qs = {u["Q"] for u in test_u}
        test_is = {u["I"] for u in test_u}

        # 1. Exclude Hand only
        tr_h = [u for u in units if u["H"] != held_h]
        # 2. Exclude Hand AND all Quires present in test_u
        tr_hq = [u for u in units if u["H"] != held_h and u["Q"] not in test_qs]
        # 3. Exclude Hand AND all Quires AND all Sections present in test_u
        tr_hqi = [u for u in units if u["H"] != held_h and u["Q"] not in test_qs and u["I"] not in test_is]

        def eval_train(tr_set):
            if not tr_set or len({u["y"] for u in tr_set}) < 2:
                return {"n_train": len(tr_set), "AUC": None}
            m = fit_ridge_logreg([u["feats"] for u in tr_set], [u["y"] for u in tr_set])
            preds = predict_logreg(m, [u["feats"] for u in test_u])
            obs = auc_score(y_te, preds)
            ge = 0
            for _ in range(1000):
                y_sh = y_te[:]
                random.shuffle(y_sh)
                if auc_score(y_sh, preds) >= obs:
                    ge += 1
            return {
                "n_train": len(tr_set),
                "n_train_prose": sum(1 for u in tr_set if u["y"] == 0),
                "n_train_labels": sum(1 for u in tr_set if u["y"] == 1),
                "AUC": obs,
                "p_perm": round(ge / 1000.0, 4),
            }

        # Baseline: Hand + Quire metadata-only model (trained on tr_h, tested on held_h)
        X_tr_hq = [[1.0 if u["H"] == h else 0.0 for h in all_h] + [1.0 if u["Q"] == q else 0.0 for q in all_q] for u in tr_h]
        X_te_hq = [[1.0 if u["H"] == h else 0.0 for h in all_h] + [1.0 if u["Q"] == q else 0.0 for q in all_q] for u in test_u]
        m_meta = fit_ridge_logreg(X_tr_hq, [u["y"] for u in tr_h])
        p_meta = predict_logreg(m_meta, X_te_hq)

        results[f"test_H{held_h}"] = {
            "n_test_prose": sum(1 for y in y_te if y == 0),
            "n_test_labels": sum(1 for y in y_te if y == 1),
            "cond1_exclude_Hand": eval_train(tr_h),
            "cond2_exclude_Hand_and_Quires": eval_train(tr_hq),
            "cond3_exclude_Hand_Quires_and_Sections": eval_train(tr_hqi),
            "baseline_Hand_plus_Quire_only_AUC": auc_score(y_te, p_meta),
        }

    out = {"task": "Strict Prosa vs Rotulos (L*) OOS Generalization", "by_held_out_hand": results}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== STRICT PROSA vs ROTULOS (L*) OOS GENERALIZATION ===")
    for k, v in results.items():
        print(f"\n[{k}] (Prosa={v['n_test_prose']}, Rotulos={v['n_test_labels']})")
        print(f"  1. Excl Hand:             {v['cond1_exclude_Hand']}")
        print(f"  2. Excl Hand+Quires:      {v['cond2_exclude_Hand_and_Quires']}")
        print(f"  3. Excl Hand+Quires+Sec:  {v['cond3_exclude_Hand_Quires_and_Sections']}")
        print(f"  Baseline (Hand+Quire):    AUC={v['baseline_Hand_plus_Quire_only_AUC']}")


if __name__ == "__main__":
    main()
