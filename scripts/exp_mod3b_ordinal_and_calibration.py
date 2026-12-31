import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3b_ordinal_calibration.json"

ALL_FEATS = [
    "len_1", "len_2_3", "len_4_5", "len_6p",
    "start_q", "start_o", "start_y", "start_d", "start_s", "start_c",
    "has_chsh",
    "end_y", "end_dy", "end_ary_aly_oly", "end_in", "end_ol_al", "end_or_ar",
]
ORD_MAP = {"P": 0, "C": 1, "R": 2, "L": 3}


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path):
    headers = {}
    quire_order = []
    folio_groups = defaultdict(list)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                meta = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                headers[fol] = meta
                q = meta.get("Q", "?")
                if q != "?" and q not in quire_order:
                    quire_order.append(q)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                if lt.startswith("P"):
                    g = "P"
                elif lt.startswith("R"):
                    g = "R"
                elif lt.startswith("C"):
                    g = "C"
                elif lt.startswith("L"):
                    g = "L"
                else:
                    continue
                text_nc = re.sub(r"<!.*?>", "", text)
                raw_toks = [t for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [clean_word(t) for t in raw_toks]
                toks = [t for t in toks if t]
                if toks:
                    folio_groups[(fol, lt, g)].extend(toks)
    loci = []
    for (fol, lt, g), toks in folio_groups.items():
        meta = headers.get(fol, {})
        loci.append({
            "id": f"{fol}.{lt}",
            "folio": fol,
            "Q": meta.get("Q", "?"),
            "H": meta.get("H", "?"),
            "I": meta.get("I", "?"),
            "locus": lt,
            "geom": g,
            "ord": ORD_MAP[g],
            "tokens": toks,
        })
    return quire_order, loci


def extract_vec(w):
    return [
        1.0 if len(w) == 1 else 0.0,
        1.0 if 2 <= len(w) <= 3 else 0.0,
        1.0 if 4 <= len(w) <= 5 else 0.0,
        1.0 if len(w) >= 6 else 0.0,
        1.0 if w.startswith("q") else 0.0,
        1.0 if w.startswith("o") else 0.0,
        1.0 if w.startswith("y") else 0.0,
        1.0 if w.startswith("d") else 0.0,
        1.0 if w.startswith("s") else 0.0,
        1.0 if w.startswith("c") else 0.0,
        1.0 if ("ch" in w or "sh" in w) else 0.0,
        1.0 if w.endswith("y") else 0.0,
        1.0 if w.endswith("dy") else 0.0,
        1.0 if w.endswith(("ary", "aly", "oly")) else 0.0,
        1.0 if w.endswith("in") else 0.0,
        1.0 if w.endswith(("ol", "al")) else 0.0,
        1.0 if w.endswith(("or", "ar")) else 0.0,
    ]


def locus_feat_vec(toks):
    d = len(ALL_FEATS)
    sums = [0.0] * d
    for t in toks:
        v = extract_vec(t)
        for i in range(d):
            sums[i] += v[i]
    n = len(toks)
    return [s / n for s in sums]


def train_nb_pl(train_loci, max_per_class=2000):
    by_c = defaultdict(list)
    for loc in train_loci:
        if loc["geom"] in ("P", "L"):
            by_c[loc["geom"]].extend(loc["tokens"])
    n_cap = min(max_per_class, len(by_c["P"]), len(by_c["L"]))
    d = len(ALL_FEATS)
    probs = {}
    for c in ("P", "L"):
        toks = random.sample(by_c[c], n_cap) if len(by_c[c]) > n_cap else by_c[c]
        fc = [0.0] * d
        for t in toks:
            v = extract_vec(t)
            for i in range(d):
                fc[i] += v[i]
        nc = len(toks)
        probs[c] = [(math.log((fc[i] + 1.0) / (nc + 2.0)), math.log(1.0 - (fc[i] + 1.0) / (nc + 2.0))) for i in range(d)]
    return probs


def score_nb_locus(probs, toks):
    d = len(ALL_FEATS)
    tot = 0.0
    for t in toks:
        v = extract_vec(t)
        for i in range(d):
            tot += (probs["L"][i][0] - probs["P"][i][0]) if v[i] > 0.5 else (probs["L"][i][1] - probs["P"][i][1])
    return tot / len(toks)


def train_ordinal_ridge(train_loci, min_toks=5, l2=1.0):
    # Train locus-level ridge regression on y in {0, 1, 2, 3} with class-balanced sample weights
    locs = [x for x in train_loci if len(x["tokens"]) >= min_toks]
    counts = Counter(x["ord"] for x in locs)
    d = len(ALL_FEATS) + 1  # +1 bias
    # Build weighted X^T X and X^T y
    XtX = [[0.0] * d for _ in range(d)]
    Xty = [0.0] * d
    for x in locs:
        w = 1.0 / counts[x["ord"]]
        fv = locus_feat_vec(x["tokens"]) + [1.0]
        y = float(x["ord"])
        for i in range(d):
            Xty[i] += w * fv[i] * y
            for j in range(d):
                XtX[i][j] += w * fv[i] * fv[j]
    for i in range(d - 1):  # don't regularize bias
        XtX[i][i] += l2
    # Gaussian elimination
    aug = [XtX[i][:] + [Xty[i]] for i in range(d)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        for j in range(col, d + 1):
            aug[col][j] /= div
        for r in range(d):
            if r != col:
                factor = aug[r][col]
                for j in range(col, d + 1):
                    aug[r][j] -= factor * aug[col][j]
    weights = [aug[i][d] for i in range(d)]
    return weights


def score_ordinal_locus(weights, toks):
    fv = locus_feat_vec(toks) + [1.0]
    return sum(w * x for w, x in zip(weights, fv))


def average_ranks(vals):
    n = len(vals)
    idx = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[idx[j + 1]] == vals[idx[i]]:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[idx[k]] = avg_r
        i = j + 1
    return ranks


def spearman_tie_aware(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    rx = average_ranks(xs)
    ry = average_ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    denx = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    deny = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    if denx == 0 or deny == 0:
        return 0.0
    return round(num / (denx * deny), 4)


def kendall_tau_b(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    con = dis = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                con += 1
            else:
                dis += 1
    den = math.sqrt((con + dis + tx) * (con + dis + ty))
    if den == 0:
        return 0.0
    return round((con - dis) / den, 4)


def pairwise_c_index(ords, scores):
    con = tot = 0
    n = len(ords)
    for i in range(n):
        for j in range(i + 1, n):
            if ords[i] != ords[j]:
                tot += 1
                if (ords[i] < ords[j] and scores[i] < scores[j]) or (ords[i] > ords[j] and scores[i] > scores[j]):
                    con += 1
                elif scores[i] == scores[j]:
                    con += 0.5
    return round(con / tot, 4) if tot else None


def roc_auc_pl(ords, scores):
    p_sc = [s for o, s in zip(ords, scores) if o == 0]
    l_sc = [s for o, s in zip(ords, scores) if o == 3]
    if not p_sc or not l_sc:
        return None
    wins = 0.0
    for ps in p_sc:
        for ls in l_sc:
            if ls > ps:
                wins += 1.0
            elif ls == ps:
                wins += 0.5
    return round(wins / (len(p_sc) * len(l_sc)), 4)


def eval_predictions(ords, scores, perm_iters=2000):
    rho = spearman_tie_aware(ords, scores)
    tau = kendall_tau_b(ords, scores)
    c_idx = pairwise_c_index(ords, scores)
    auc = roc_auc_pl(ords, scores)
    # Permutation p-value for Spearman rho
    ge = 0
    shuffled = list(ords)
    for _ in range(perm_iters):
        random.shuffle(shuffled)
        if spearman_tie_aware(shuffled, scores) >= rho:
            ge += 1
    by_g = defaultdict(list)
    for o, s in zip(ords, scores):
        by_g[o].append(s)
    means = {g: round(sum(by_g[ORD_MAP[g]]) / len(by_g[ORD_MAP[g]]), 4) if by_g[ORD_MAP[g]] else None for g in ("P", "C", "R", "L")}
    return {
        "n": len(ords),
        "spearman_rho": rho,
        "kendall_tau_b": tau,
        "perm_p_spearman": round(ge / perm_iters, 4),
        "pairwise_c_index": c_idx,
        "roc_auc_P_vs_L": auc,
        "class_means": means,
    }


def linear_fit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    beta = sxy / sxx if sxx else 1.0
    alpha = my - beta * mx
    ss_res = sum((y - (alpha + beta * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 1.0
    return {"alpha_intercept": round(alpha, 4), "beta_slope": round(beta, 4), "r2": round(r2, 4)}


def main():
    random.seed(42)
    quire_order, loci = parse_zl(ZL_PATH)
    even_q = {q for i, q in enumerate(quire_order) if i % 2 == 0}
    odd_q = {q for i, q in enumerate(quire_order) if i % 2 == 1}

    # Build splits
    splits = {}
    # 5-fold CV
    fols = sorted({x["folio"] for x in loci})
    random.shuffle(fols)
    folds = [set(fols[i::5]) for i in range(5)]
    splits["5fold_Leave_Folios_Out"] = "CV5"
    splits["Leave_Hand_4_Out"] = ([x for x in loci if x["H"] != "4"], [x for x in loci if x["H"] == "4"])
    splits["Leave_Hand_2_Out"] = ([x for x in loci if x["H"] != "2"], [x for x in loci if x["H"] == "2"])
    splits["Leave_Family_A_Out"] = ([x for x in loci if x["I"] != "A"], [x for x in loci if x["I"] == "A"])
    splits["Leave_Family_C_Out"] = ([x for x in loci if x["I"] != "C"], [x for x in loci if x["I"] == "C"])
    splits["Even_to_Odd_Quires"] = ([x for x in loci if x["Q"] in even_q], [x for x in loci if x["Q"] in odd_q])
    splits["Odd_to_Even_Quires"] = ([x for x in loci if x["Q"] in odd_q], [x for x in loci if x["Q"] in even_q])
    splits["NonDiag_to_Diag"] = ([x for x in loci if x["I"] in ("H", "B", "P", "S")], [x for x in loci if x["I"] in ("A", "C", "Z")])

    results_nb = {}
    results_ord = {}
    calibration_data = {}

    for sname, sp in splits.items():
        if sp == "CV5":
            nb_ords, nb_scs = [], []
            ord_ords, ord_scs = [], []
            for fset in folds:
                tr = [x for x in loci if x["folio"] not in fset]
                te = [x for x in loci if x["folio"] in fset]
                nb_m = train_nb_pl(tr)
                ord_w = train_ordinal_ridge(tr)
                for loc in te:
                    if len(loc["tokens"]) >= 5:
                        nb_ords.append(loc["ord"])
                        nb_scs.append(score_nb_locus(nb_m, loc["tokens"]))
                        ord_ords.append(loc["ord"])
                        ord_scs.append(score_ordinal_locus(ord_w, loc["tokens"]))
        else:
            tr, te = sp
            nb_m = train_nb_pl(tr)
            ord_w = train_ordinal_ridge(tr)
            nb_ords, nb_scs = [], []
            ord_ords, ord_scs = [], []
            tr_nb_by_g = defaultdict(list)
            for loc in tr:
                if len(loc["tokens"]) >= 5:
                    tr_nb_by_g[loc["geom"]].append(score_nb_locus(nb_m, loc["tokens"]))
            for loc in te:
                if len(loc["tokens"]) >= 5:
                    nb_ords.append(loc["ord"])
                    nb_scs.append(score_nb_locus(nb_m, loc["tokens"]))
                    ord_ords.append(loc["ord"])
                    ord_scs.append(score_ordinal_locus(ord_w, loc["tokens"]))
            # Calibration comparison for key independent splits
            if sname in ("Even_to_Odd_Quires", "Odd_to_Even_Quires", "NonDiag_to_Diag"):
                te_nb_by_g = defaultdict(list)
                for o, s in zip(nb_ords, nb_scs):
                    g = [k for k, v in ORD_MAP.items() if v == o][0]
                    te_nb_by_g[g].append(s)
                tr_means = [sum(tr_nb_by_g[g]) / len(tr_nb_by_g[g]) for g in ("P", "C", "R", "L") if tr_nb_by_g[g] and te_nb_by_g[g]]
                te_means = [sum(te_nb_by_g[g]) / len(te_nb_by_g[g]) for g in ("P", "C", "R", "L") if tr_nb_by_g[g] and te_nb_by_g[g]]
                fit = linear_fit(tr_means, te_means)
                # Test unsupervised median/mean-centered threshold accuracy on P vs L
                pl_pairs = [(o, s) for o, s in zip(nb_ords, nb_scs) if o in (0, 3)]
                mean_all_te = sum(nb_scs) / len(nb_scs)
                acc_zero = sum(1 for o, s in pl_pairs if (3 if s > 0 else 0) == o) / len(pl_pairs)
                # Shift by difference in train vs test unlabeled mean
                mean_all_tr = sum(v for lst in tr_nb_by_g.values() for v in lst) / sum(len(lst) for lst in tr_nb_by_g.values())
                shift = mean_all_te - mean_all_tr
                acc_shifted = sum(1 for o, s in pl_pairs if (3 if (s - shift) > 0 else 0) == o) / len(pl_pairs)
                calibration_data[sname] = {
                    "train_means_PCRL": {g: round(sum(tr_nb_by_g[g]) / len(tr_nb_by_g[g]), 4) for g in ("P", "C", "R", "L") if tr_nb_by_g[g]},
                    "test_means_PCRL": {g: round(sum(te_nb_by_g[g]) / len(te_nb_by_g[g]), 4) for g in ("P", "C", "R", "L") if te_nb_by_g[g]},
                    "linear_fit_test_vs_train": fit,
                    "unlabeled_mean_shift": round(shift, 4),
                    "P_vs_L_acc_raw_zero": round(acc_zero, 4),
                    "P_vs_L_acc_mean_recentered": round(acc_shifted, 4),
                }

        results_nb[sname] = eval_predictions(nb_ords, nb_scs)
        results_ord[sname] = eval_predictions(ord_ords, ord_scs)

    out = {
        "test1_nb_ordering": results_nb,
        "test2_calibration_analysis": calibration_data,
        "test3_ordinal_ridge_generalization": results_ord,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== 1. ORDERING CONSISTENCY (NB P-L AXIS) ===")
    for k, v in results_nb.items():
        print(f"  {k:24s}: rho={v['spearman_rho']:+.4f} (p={v['perm_p_spearman']:.4f}), tau_b={v['kendall_tau_b']:+.4f}, C={v['pairwise_c_index']:.4f}, AUC(P/L)={v['roc_auc_P_vs_L']}")

    print("\n=== 2. CALIBRATION ANALYSIS (INTERCEPT VS SLOPE) ===")
    for k, v in calibration_data.items():
        print(f"  {k}: fit={v['linear_fit_test_vs_train']} | shift={v['unlabeled_mean_shift']} | acc_zero={v['P_vs_L_acc_raw_zero']} -> acc_recentered={v['P_vs_L_acc_mean_recentered']}")

    print("\n=== 3. ORDINAL RIDGE GENERALIZATION ===")
    for k, v in results_ord.items():
        print(f"  {k:24s}: rho={v['spearman_rho']:+.4f} (p={v['perm_p_spearman']:.4f}), tau_b={v['kendall_tau_b']:+.4f}, C={v['pairwise_c_index']:.4f}, AUC(P/L)={v['roc_auc_P_vs_L']} | means={v['class_means']}")


if __name__ == "__main__":
    main()
