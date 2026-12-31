import json
import math
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod14_independent_positional_order.json")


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


def feats_o(t):
    return [1.0 if t.startswith("o") else 0.0, 1.0 if t.startswith("ot") else 0.0, 1.0 if t.startswith("ok") else 0.0]


def feats_m(t):
    return [1.0 if t.endswith("m") else 0.0]


def feats_sub_no_om(t):
    """Morphology WITHOUT o-/ot-/ok- and WITHOUT -m."""
    return [
        1.0 if ("ch" not in t and "sh" not in t) else 0.0,
        1.0 if t.startswith("d") else 0.0,
        1.0 if t.startswith("y") else 0.0,
        1.0 if t.startswith("s") else 0.0,
        1.0 if t.endswith("y") else 0.0,
        1.0 if t.endswith("n") else 0.0,
        1.0 if t.endswith("l") else 0.0,
        1.0 if t.endswith("r") else 0.0,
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


def eval_order_ablation(entries, feat_fn, group_key="folio", n_folds=5, seed=42):
    rng = random.Random(seed)
    groups = sorted({e[group_key] for e in entries})
    if n_folds is None:
        folds = [[g] for g in groups]
    else:
        rng.shuffle(groups)
        folds = [groups[i::n_folds] for i in range(n_folds)]

    hits = []
    pair_hits_init_vs_final = []
    by_hand = defaultdict(list)
    by_quire = defaultdict(list)

    for fg in folds:
        fg_set = set(fg)
        tr = [e for e in entries if e[group_key] not in fg_set]
        te = [e for e in entries if e[group_key] in fg_set]
        if not tr or not te:
            continue
        X_tr, y_tr = [], []
        for e in tr:
            for idx, t in enumerate(e["tokens"]):
                X_tr.append(feat_fn(t))
                y_tr.append(1 if idx == 0 else 0)
        m = fit_logreg(X_tr, y_tr)
        for e in te:
            ps = pred_logreg(m, [feat_fn(t) for t in e["tokens"]])
            s1 = ps[0]
            s_sub = sum(ps[1:]) / len(ps[1:])
            s_last = ps[-1]
            h_sub = 1.0 if s1 > s_sub else (0.5 if s1 == s_sub else 0.0)
            h_last = 1.0 if s1 > s_last else (0.5 if s1 == s_last else 0.0)
            hits.append((e["folio"], h_sub))
            pair_hits_init_vs_final.append((e["folio"], h_last))
            by_hand[e["H"]].append(h_sub)
            by_quire[e["Q"]].append(h_sub)

    # Folio-cluster bootstrap CI
    by_fol = defaultdict(list)
    for fol, h in hits:
        by_fol[fol].append(h)
    fols = sorted(by_fol.keys())
    bs = []
    for _ in range(500):
        samp = [h for _ in range(len(fols)) for h in by_fol[rng.choice(fols)]]
        if samp:
            bs.append(sum(samp) / len(samp))
    bs.sort()
    ci = [round(bs[int(0.025 * len(bs))], 4), round(bs[int(0.975 * len(bs))], 4)] if bs else None

    return {
        "n_entries": len(hits),
        "order_acc_vs_sub_mean": round(sum(h for _, h in hits) / len(hits), 4),
        "folio_boot_ci95": ci,
        "order_acc_init_vs_final": round(sum(h for _, h in pair_hits_init_vs_final) / len(pair_hits_init_vs_final), 4),
        "by_hand": {k: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(by_hand.items())},
        "by_quire": {k: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(by_quire.items())},
    }


def compute_did_gradients(label_entries, prose_entries, n_perm=1000, seed=42):
    """
    Compare within-entry gradient (slot 1 minus final slot) in multi-word labels
    vs token-length-matched short prose (2-4w).
    """
    rng = random.Random(seed)
    # Match each label entry's (init_len, final_len) or match init and final pools independently by exact tlen
    prose_by_pair = defaultdict(list)
    for p in prose_entries:
        prose_by_pair[(len(p["tokens"][0]), len(p["tokens"][-1]))].append(p)

    # Exact (len_init, len_final) matching if available, else independent len_init and len_final matching
    matched_prose = []
    for e in label_entries:
        k = (len(e["tokens"][0]), len(e["tokens"][-1]))
        pool = prose_by_pair.get(k, [])
        if not pool:
            # fallback: +-1 on final
            for dl in (-1, 0, 1):
                pool = prose_by_pair.get((k[0], k[1] + dl), [])
                if pool:
                    break
        if pool:
            matched_prose.extend(rng.sample(pool, min(5, len(pool))))

    checks = [
        ("init_o", lambda t: 1.0 if t.startswith("o") else 0.0),
        ("ot", lambda t: 1.0 if t.startswith("ot") else 0.0),
        ("ok", lambda t: 1.0 if t.startswith("ok") else 0.0),
        ("no_chsh", lambda t: 1.0 if ("ch" not in t and "sh" not in t) else 0.0),
        ("end_m", lambda t: 1.0 if t.endswith("m") else 0.0),
        ("end_y", lambda t: 1.0 if t.endswith("y") else 0.0),
        ("end_n", lambda t: 1.0 if t.endswith("n") else 0.0),
        ("end_l", lambda t: 1.0 if t.endswith("l") else 0.0),
        ("end_r", lambda t: 1.0 if t.endswith("r") else 0.0),
    ]

    out = {"n_labels": len(label_entries), "n_matched_prose_lines": len(matched_prose), "gradients": {}}
    for name, fn in checks:
        lbl_diffs = [fn(e["tokens"][0]) - fn(e["tokens"][-1]) for e in label_entries]
        prs_diffs = [fn(e["tokens"][0]) - fn(e["tokens"][-1]) for e in matched_prose]
        m_lbl = sum(lbl_diffs) / len(lbl_diffs)
        m_prs = sum(prs_diffs) / len(prs_diffs)
        did = m_lbl - m_prs

        comb = lbl_diffs + prs_diffs
        nl = len(lbl_diffs)
        ge = 0
        for _ in range(n_perm):
            rng.shuffle(comb)
            d_p = (sum(comb[:nl]) / nl) - (sum(comb[nl:]) / (len(comb) - nl))
            if abs(d_p) >= abs(did):
                ge += 1

        out["gradients"][name] = {
            "label_init_pct": round(100 * sum(fn(e["tokens"][0]) for e in label_entries) / len(label_entries), 2),
            "label_final_pct": round(100 * sum(fn(e["tokens"][-1]) for e in label_entries) / len(label_entries), 2),
            "label_grad_pp": round(100 * m_lbl, 2),
            "prose_init_pct": round(100 * sum(fn(e["tokens"][0]) for e in matched_prose) / len(matched_prose), 2),
            "prose_final_pct": round(100 * sum(fn(e["tokens"][-1]) for e in matched_prose) / len(matched_prose), 2),
            "prose_grad_pp": round(100 * m_prs, 2),
            "DiD_pp": round(100 * did, 2),
            "perm_p": round((ge + 1) / (n_perm + 1), 4),
        }
    return out


def main():
    headers, folios = parse_zl(ZL_PATH)
    label_entries = []
    prose_entries = []
    seen_seqs = set()
    unique_label_entries = []

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        for ln in lines:
            toks = ln["tokens"]
            nw = len(toks)
            if ln["lt"].startswith("L") and nw >= 2:
                rec = {"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks}
                label_entries.append(rec)
                seq_key = tuple(toks)
                if seq_key not in seen_seqs:
                    seen_seqs.add(seq_key)
                    unique_label_entries.append(rec)
            elif ln["lt"].startswith("P") and 2 <= nw <= 4:
                prose_entries.append({"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks})

    ablations = {
        "Length_only": lambda t: [len(t) / 10.0],
        "O_opening_only": lambda t: feats_o(t),
        "M_right_only": lambda t: feats_m(t),
        "Morph_no_O_no_M": lambda t: feats_sub_no_om(t),
        "Morph_no_O_no_M_plus_Len": lambda t: feats_sub_no_om(t) + [len(t) / 10.0],
        "O_plus_M_only": lambda t: feats_o(t) + feats_m(t),
        "All_plus_Len": lambda t: feats_o(t) + feats_m(t) + feats_sub_no_om(t) + [len(t) / 10.0],
    }

    oos_results = {}
    for name, fn in ablations.items():
        oos_results[name] = {
            "LFO_5fold": eval_order_ablation(label_entries, fn, "folio", 5),
            "LOQO": eval_order_ablation(label_entries, fn, "Q", None),
        }

    # Also test cross-applicability: train on Short Prose (slot 1 vs slot_last) and test on Multi-Word Labels!
    # If label order is purely generic line physics, a model trained on Prose should predict Label order just as well.
    X_p, y_p = [], []
    for e in prose_entries:
        X_p.append(feats_o(e["tokens"][0]) + feats_m(e["tokens"][0]) + feats_sub_no_om(e["tokens"][0]) + [len(e["tokens"][0]) / 10.0])
        y_p.append(1)
        X_p.append(feats_o(e["tokens"][-1]) + feats_m(e["tokens"][-1]) + feats_sub_no_om(e["tokens"][-1]) + [len(e["tokens"][-1]) / 10.0])
        y_p.append(0)
    m_prose = fit_logreg(X_p, y_p)
    prose_transfer_hits = []
    for e in label_entries:
        ps = pred_logreg(m_prose, [feats_o(t) + feats_m(t) + feats_sub_no_om(t) + [len(t) / 10.0] for t in e["tokens"]])
        s1, s_sub = ps[0], sum(ps[1:]) / len(ps[1:])
        prose_transfer_hits.append(1.0 if s1 > s_sub else (0.5 if s1 == s_sub else 0.0))

    res = {
        "n_label_entries": len(label_entries),
        "n_unique_label_sequences": len(unique_label_entries),
        "OOS_order_ablations": oos_results,
        "Prose_trained_model_transferred_to_Labels_acc": round(sum(prose_transfer_hits) / len(prose_transfer_hits), 4),
        "DiD_within_entry_gradients_vs_matched_ShortProse": compute_did_gradients(label_entries, prose_entries),
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== OOS ORDER ABLATIONS (LFO / LOQO) ===")
    for k, v in oos_results.items():
        print(f"{k:26s} | LFO={v['LFO_5fold']['order_acc_vs_sub_mean']} {v['LFO_5fold']['folio_boot_ci95']} | LOQO={v['LOQO']['order_acc_vs_sub_mean']} {v['LOQO']['folio_boot_ci95']}")
    print("\nProse-trained model transferred to Labels acc:", res["Prose_trained_model_transferred_to_Labels_acc"])
    print("\n=== DiD WITHIN-ENTRY GRADIENTS (SLOT 1 - FINAL) vs MATCHED SHORT PROSE ===")
    print(json.dumps(res["DiD_within_entry_gradients_vs_matched_ShortProse"], indent=2))
    print("\n=== ALL_PLUS_LEN BY HAND & QUIRE (LOQO) ===")
    print("By Hand:", oos_results["All_plus_Len"]["LOQO"]["by_hand"])
    print("By Quire:", oos_results["All_plus_Len"]["LOQO"]["by_quire"])


if __name__ == "__main__":
    main()
