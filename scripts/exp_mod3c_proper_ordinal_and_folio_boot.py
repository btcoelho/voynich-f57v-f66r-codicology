import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3c_results.json"

ALL_FEATS = [
    "len_1", "len_2_3", "len_4_5", "len_6p",
    "start_q", "start_o", "start_y", "start_d", "start_s", "start_c",
    "has_chsh",
    "end_y", "end_dy", "end_ary_aly_oly", "end_in", "end_ol_al", "end_or_ar",
]
ORD_MAP = {"P": 0, "C": 1, "R": 2, "L": 3}


def clean_word(w, mode="first"):
    if mode == "exclude_uncertain" and ("[" in w or "{" in w):
        return ""
    if mode == "second":
        w = re.sub(r"\[[^:\]]+:([^\]]*)\]", r"\1", w)
    else:
        w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path, mode="first"):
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
                toks = [clean_word(t, mode=mode) for t in raw_toks]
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


def extract_vec_eva(w):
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


def extract_vec_glyph_class(w):
    # Alternative encoding: Voynich stroke/glyph-class representation (no exact EVA letters)
    # Gallows: t,k,p,f | Bench: ch,sh | Circle/loop: o,a | Descender/tail: y,q | Minim: i,n,m,r,l | Line: d,s
    g_cnt = sum(1 for c in w if c in "tkpf")
    b_cnt = w.count("ch") + w.count("sh")
    c_cnt = sum(1 for c in w if c in "oa")
    t_cnt = sum(1 for c in w if c in "yq")
    m_cnt = sum(1 for c in w if c in "inmrl")
    L = max(1, len(w))
    return [
        1.0 if L == 1 else 0.0,
        L / 10.0,
        g_cnt / L,
        b_cnt / L,
        c_cnt / L,
        t_cnt / L,
        m_cnt / L,
        1.0 if w[0] in "q" else 0.0,
        1.0 if w[0] in "oa" else 0.0,
        1.0 if w[0] in "ds" else 0.0,
        1.0 if w[-1] in "y" else 0.0,
        1.0 if w[-1] in "rl" else 0.0,
        1.0 if w[-1] in "nm" else 0.0,
    ]


def locus_feat_vec(toks, feat_fn=extract_vec_eva):
    d = len(feat_fn("qokal"))
    sums = [0.0] * d
    for t in toks:
        v = feat_fn(t)
        for i in range(d):
            sums[i] += v[i]
    n = len(toks)
    return [s / n for s in sums]


def train_ordinal_ridge(train_loci, min_toks=5, l2=1.0, feat_fn=extract_vec_eva):
    locs = [x for x in train_loci if len(x["tokens"]) >= min_toks]
    counts = Counter(x["ord"] for x in locs)
    d = len(feat_fn("qokal")) + 1
    XtX = [[0.0] * d for _ in range(d)]
    Xty = [0.0] * d
    for x in locs:
        w = 1.0 / counts[x["ord"]]
        fv = locus_feat_vec(x["tokens"], feat_fn) + [1.0]
        y = float(x["ord"])
        for i in range(d):
            Xty[i] += w * fv[i] * y
            for j in range(d):
                XtX[i][j] += w * fv[i] * fv[j]
    for i in range(d - 1):
        XtX[i][i] += l2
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
    return [aug[i][d] for i in range(d)]


def score_ridge(weights, toks, feat_fn=extract_vec_eva):
    fv = locus_feat_vec(toks, feat_fn) + [1.0]
    return sum(w * x for w, x in zip(weights, fv))


def sigmoid(z):
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def train_cumulative_logit(train_loci, min_toks=5, l2=0.5, lr=0.25, epochs=400, feat_fn=extract_vec_eva):
    """
    Proper Proportional Odds / All-Threshold Cumulative Logit Ordinal Model:
    Models 3 cumulative binary boundaries y >= k (k=1,2,3) with shared slope vector w
    and ordered thresholds theta_1 <= theta_2 <= theta_3:
      P(y >= k | x) = sigmoid(w^T x - theta_k)
    Predicted expected ordinal score = sum_{k=1..3} P(y >= k | x) in [0, 3].
    """
    locs = [x for x in train_loci if len(x["tokens"]) >= min_toks]
    counts = Counter(x["ord"] for x in locs)
    X = [locus_feat_vec(x["tokens"], feat_fn) for x in locs]
    Y = [x["ord"] for x in locs]
    W_samp = [1.0 / (counts[y] * len(counts)) for y in Y]
    d = len(X[0])
    w = [0.0] * d
    theta = [-1.0, 0.0, 1.0]  # ordered thresholds

    for _ in range(epochs):
        gw = [0.0] * d
        gt = [0.0, 0.0, 0.0]
        for x, y, sw in zip(X, Y, W_samp):
            dot = sum(wi * xi for wi, xi in zip(w, x))
            for k_idx, k in enumerate((1, 2, 3)):
                target = 1.0 if y >= k else 0.0
                p = sigmoid(dot - theta[k_idx])
                err = (p - target) * sw
                for i in range(d):
                    gw[i] += err * x[i]
                gt[k_idx] -= err
        for i in range(d):
            gw[i] += l2 * w[i] / len(X)
            w[i] -= lr * gw[i]
        for k_idx in range(3):
            theta[k_idx] -= lr * gt[k_idx]
        # Enforce threshold ordering
        theta.sort()
    return w, theta


def score_cumlogit(model, toks, feat_fn=extract_vec_eva):
    w, theta = model
    x = locus_feat_vec(toks, feat_fn)
    dot = sum(wi * xi for wi, xi in zip(w, x))
    # Expected ordinal value in [0, 3]
    return sum(sigmoid(dot - tk) for tk in theta), dot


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


def spearman(xs, ys):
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
    return round(num / (denx * deny), 4) if denx and deny else 0.0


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
    return round((con - dis) / den, 4) if den else 0.0


def c_index(ords, scores):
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


def metrics(ords, scores):
    mae = round(sum(abs(o - s) for o, s in zip(ords, scores)) / len(ords), 4)
    return {
        "n": len(ords),
        "rho": spearman(ords, scores),
        "tau_b": kendall_tau_b(ords, scores),
        "C": c_index(ords, scores),
        "AUC_PL": roc_auc_pl(ords, scores),
        "MAE": mae,
    }


def folio_bootstrap_ci(folio_items, iters=1000):
    """folio_items: dict folio -> list of (ord, score)"""
    fols = sorted(folio_items.keys())
    nf = len(fols)
    rhos, taus, cs, aucs = [], [], [], []
    by_g_means = {0: [], 1: [], 2: [], 3: []}
    for _ in range(iters):
        samp_fols = [random.choice(fols) for _ in range(nf)]
        ords, scs = [], []
        for f in samp_fols:
            for o, s in folio_items[f]:
                ords.append(o)
                scs.append(s)
        rhos.append(spearman(ords, scs))
        taus.append(kendall_tau_b(ords, scs))
        cs.append(c_index(ords, scs))
        a = roc_auc_pl(ords, scs)
        if a is not None:
            aucs.append(a)
        for g in (0, 1, 2, 3):
            vals = [s for o, s in zip(ords, scs) if o == g]
            if vals:
                by_g_means[g].append(sum(vals) / len(vals))

    def ci95(arr):
        s = sorted(arr)
        return [round(s[int(0.025 * len(s))], 4), round(sum(s) / len(s), 4), round(s[int(0.975 * len(s))], 4)]

    return {
        "n_folios": nf,
        "rho_ci95": ci95(rhos),
        "tau_b_ci95": ci95(taus),
        "C_ci95": ci95(cs),
        "AUC_PL_ci95": ci95(aucs) if aucs else None,
        "class_means_ci95": {
            g_name: ci95(by_g_means[g_idx]) if by_g_means[g_idx] else None
            for g_name, g_idx in ORD_MAP.items()
        },
    }


def main():
    random.seed(42)
    quire_order, loci = parse_zl(ZL_PATH, mode="first")
    even_q = {q for i, q in enumerate(quire_order) if i % 2 == 0}
    odd_q = {q for i, q in enumerate(quire_order) if i % 2 == 1}

    fols = sorted({x["folio"] for x in loci})
    random.shuffle(fols)
    folds = [set(fols[i::5]) for i in range(5)]

    splits = {
        "5fold_LFO": "CV5",
        "Leave_Hand_4": ([x for x in loci if x["H"] != "4"], [x for x in loci if x["H"] == "4"]),
        "Even_to_Odd": ([x for x in loci if x["Q"] in even_q], [x for x in loci if x["Q"] in odd_q]),
        "Odd_to_Even": ([x for x in loci if x["Q"] in odd_q], [x for x in loci if x["Q"] in even_q]),
        "NonDiag_to_Diag": ([x for x in loci if x["I"] in ("H", "B", "P", "S")], [x for x in loci if x["I"] in ("A", "C", "Z")]),
    }

    # --- Task 1: Ordinal Ridge vs Proper Cumulative Logit Ordinal Model ---
    comp_models = {}
    cv5_cum_by_folio = defaultdict(list)
    cv5_ridge_by_folio = defaultdict(list)

    for sname, sp in splits.items():
        r_ords, r_scs = [], []
        c_ords, c_scs = [], []
        if sp == "CV5":
            for fset in folds:
                tr = [x for x in loci if x["folio"] not in fset]
                te = [x for x in loci if x["folio"] in fset]
                rw = train_ordinal_ridge(tr)
                cm = train_cumulative_logit(tr)
                for loc in te:
                    if len(loc["tokens"]) >= 5:
                        rs = score_ridge(rw, loc["tokens"])
                        cs, _ = score_cumlogit(cm, loc["tokens"])
                        r_ords.append(loc["ord"])
                        r_scs.append(rs)
                        c_ords.append(loc["ord"])
                        c_scs.append(cs)
                        cv5_ridge_by_folio[loc["folio"]].append((loc["ord"], rs))
                        cv5_cum_by_folio[loc["folio"]].append((loc["ord"], cs))
        else:
            tr, te = sp
            rw = train_ordinal_ridge(tr)
            cm = train_cumulative_logit(tr)
            for loc in te:
                if len(loc["tokens"]) >= 5:
                    rs = score_ridge(rw, loc["tokens"])
                    cs, _ = score_cumlogit(cm, loc["tokens"])
                    r_ords.append(loc["ord"])
                    r_scs.append(rs)
                    c_ords.append(loc["ord"])
                    c_scs.append(cs)
        comp_models[sname] = {
            "Ordinal_Ridge": metrics(r_ords, r_scs),
            "Cumulative_Logit": metrics(c_ords, c_scs),
        }

    # --- Task 2: Folio-Cluster Bootstrap CIs (1,000 folio resamples) ---
    boot_cis = {
        "CV5_Cumulative_Logit": folio_bootstrap_ci(cv5_cum_by_folio, iters=1000),
        "CV5_Ordinal_Ridge": folio_bootstrap_ci(cv5_ridge_by_folio, iters=1000),
    }

    # --- Task 3: Different Encodings & ZL3b Reading Resolutions (5-fold LFO) ---
    def eval_encoding(loci_set, feat_fn):
        ords, scs = [], []
        fols_l = sorted({x["folio"] for x in loci_set})
        random.seed(42)
        random.shuffle(fols_l)
        flds = [set(fols_l[i::5]) for i in range(5)]
        for fset in flds:
            tr = [x for x in loci_set if x["folio"] not in fset]
            te = [x for x in loci_set if x["folio"] in fset]
            cm = train_cumulative_logit(tr, feat_fn=feat_fn)
            for loc in te:
                if len(loc["tokens"]) >= 5:
                    cs, _ = score_cumlogit(cm, loc["tokens"], feat_fn=feat_fn)
                    ords.append(loc["ord"])
                    scs.append(cs)
        return metrics(ords, scs)

    _, loci_second = parse_zl(ZL_PATH, mode="second")
    _, loci_no_unc = parse_zl(ZL_PATH, mode="exclude_uncertain")
    enc_stability = {
        "EVA_first_reading": eval_encoding(loci, extract_vec_eva),
        "EVA_second_reading": eval_encoding(loci_second, extract_vec_eva),
        "EVA_exclude_uncertain": eval_encoding(loci_no_unc, extract_vec_eva),
        "Glyph_Class_encoding": eval_encoding(loci, extract_vec_glyph_class),
    }

    # --- Task 4: Whole-Folio Ordinal Prediction (including unseen geometric family exclusion) ---
    # For each folio, true ordinal = token-weighted mean ordinal of its loci (0=pure prose, >0..3=mixed/diagram/label)
    # Also evaluate discrete folio class: Pure Prose (0) vs Mixed/Diagram (1..2) vs Label-dominated (3)
    def whole_folio_eval(train_loci, test_loci):
        cm = train_cumulative_logit(train_loci)
        fol_toks = defaultdict(list)
        fol_ord_sum = Counter()
        fol_tok_cnt = Counter()
        for loc in test_loci:
            fol_toks[loc["folio"]].extend(loc["tokens"])
            fol_ord_sum[loc["folio"]] += loc["ord"] * len(loc["tokens"])
            fol_tok_cnt[loc["folio"]] += len(loc["tokens"])
        true_y, pred_y = [], []
        pure_p, any_diag = [], []
        for fol, toks in sorted(fol_toks.items()):
            if len(toks) < 5:
                continue
            ty = fol_ord_sum[fol] / fol_tok_cnt[fol]
            py, _ = score_cumlogit(cm, toks)
            true_y.append(ty)
            pred_y.append(py)
            if ty == 0.0:
                pure_p.append(py)
            elif ty >= 0.8:
                any_diag.append(py)
        auc_fol = None
        if pure_p and any_diag:
            wins = sum(1.0 if d > p else (0.5 if d == p else 0.0) for p in pure_p for d in any_diag)
            auc_fol = round(wins / (len(pure_p) * len(any_diag)), 4)
        return {
            "n_folios": len(true_y),
            "folio_spearman_rho": spearman(true_y, pred_y),
            "folio_kendall_tau_b": kendall_tau_b(true_y, pred_y),
            "mean_pred_pure_prose": round(sum(pure_p) / len(pure_p), 4) if pure_p else None,
            "mean_pred_diagram_ge0.8": round(sum(any_diag) / len(any_diag), 4) if any_diag else None,
            "AUC_pure_prose_vs_diagram_folios": auc_fol,
        }

    # 5-fold whole-folio LFO
    wf_true, wf_pred = [], []
    wf_pure_p, wf_diag = [], []
    for fset in folds:
        tr = [x for x in loci if x["folio"] not in fset]
        te = [x for x in loci if x["folio"] in fset]
        cm = train_cumulative_logit(tr)
        fol_toks = defaultdict(list)
        fol_ord_sum = Counter()
        fol_tok_cnt = Counter()
        for loc in te:
            fol_toks[loc["folio"]].extend(loc["tokens"])
            fol_ord_sum[loc["folio"]] += loc["ord"] * len(loc["tokens"])
            fol_tok_cnt[loc["folio"]] += len(loc["tokens"])
        for fol, toks in sorted(fol_toks.items()):
            if len(toks) < 5:
                continue
            ty = fol_ord_sum[fol] / fol_tok_cnt[fol]
            py, _ = score_cumlogit(cm, toks)
            wf_true.append(ty)
            wf_pred.append(py)
            if ty == 0.0:
                wf_pure_p.append(py)
            elif ty >= 0.8:
                wf_diag.append(py)
    wf_auc = round(sum(1.0 if d > p else (0.5 if d == p else 0.0) for p in wf_pure_p for d in wf_diag) / (len(wf_pure_p) * len(wf_diag)), 4)

    whole_folio_results = {
        "5fold_all_folios": {
            "n_folios": len(wf_true),
            "folio_spearman_rho": spearman(wf_true, wf_pred),
            "folio_kendall_tau_b": kendall_tau_b(wf_true, wf_pred),
            "mean_pred_pure_prose": round(sum(wf_pure_p) / len(wf_pure_p), 4),
            "mean_pred_diagram_ge0.8": round(sum(wf_diag) / len(wf_diag), 4),
            "AUC_pure_prose_vs_diagram_folios": wf_auc,
        },
        "exclude_Family_A_Astro": whole_folio_eval([x for x in loci if x["I"] != "A"], [x for x in loci if x["I"] == "A"]),
        "exclude_Family_C_Cosmo": whole_folio_eval([x for x in loci if x["I"] != "C"], [x for x in loci if x["I"] == "C"]),
        "exclude_ALL_Diagrams_A_C_Z": whole_folio_eval([x for x in loci if x["I"] in ("H", "B", "P", "S")], [x for x in loci if x["I"] in ("A", "C", "Z")]),
    }

    out = {
        "task1_ridge_vs_cumulative_logit": comp_models,
        "task2_folio_bootstrap_ci95": boot_cis,
        "task3_encodings_and_readings": enc_stability,
        "task4_whole_folio_ordinal_prediction": whole_folio_results,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== TASK 1: ORDINAL RIDGE VS CUMULATIVE LOGIT ===")
    for k, v in comp_models.items():
        r = v["Ordinal_Ridge"]
        c = v["Cumulative_Logit"]
        print(f"  {k:16s} | Ridge: rho={r['rho']}, C={r['C']}, AUC={r['AUC_PL']} | CumLogit: rho={c['rho']}, C={c['C']}, AUC={c['AUC_PL']}")

    print("\n=== TASK 2: FOLIO-CLUSTER BOOTSTRAP 95% CI (1,000 FOLIO RESAMPLES) ===")
    for k, v in boot_cis.items():
        print(f"  {k}: rho={v['rho_ci95']}, tau_b={v['tau_b_ci95']}, C={v['C_ci95']}, AUC={v['AUC_PL_ci95']}")
        print(f"    means 95% CI: {v['class_means_ci95']}")

    print("\n=== TASK 3: ENCODINGS & READING RESOLUTIONS (CUMULATIVE LOGIT 5-FOLD) ===")
    for k, v in enc_stability.items():
        print(f"  {k:24s}: {v}")

    print("\n=== TASK 4: WHOLE-FOLIO ORDINAL PREDICTION ===")
    for k, v in whole_folio_results.items():
        print(f"  {k:28s}: {v}")


if __name__ == "__main__":
    main()
