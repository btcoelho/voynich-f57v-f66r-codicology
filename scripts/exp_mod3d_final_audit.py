import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3d_final_audit.json"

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
    folio_groups = defaultdict(list)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                headers[fol] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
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
        q = meta.get("Q", "?")
        b = meta.get("B", "?")
        loci.append({
            "id": f"{fol}.{lt}",
            "folio": fol,
            "Q": q,
            "B": f"{q}_{b}" if (q != "?" and b != "?") else f"fol_{fol}",
            "H": meta.get("H", "?"),
            "I": meta.get("I", "?"),
            "locus": lt,
            "geom": g,
            "ord": ORD_MAP[g],
            "tokens": toks,
        })
    return loci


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


def sigmoid(z):
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def train_cumulative_logit(train_loci, min_toks=5, l2=0.5, lr=0.25, epochs=400):
    locs = [x for x in train_loci if len(x["tokens"]) >= min_toks]
    counts = Counter(x["ord"] for x in locs)
    X = [locus_feat_vec(x["tokens"]) for x in locs]
    Y = [x["ord"] for x in locs]
    W_samp = [1.0 / (counts[y] * len(counts)) for y in Y]
    d = len(X[0])
    w = [0.0] * d
    theta = [-1.0, 0.0, 1.0]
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
        theta.sort()
    return w, theta


def score_cumlogit(model, toks):
    w, theta = model
    x = locus_feat_vec(toks)
    dot = sum(wi * xi for wi, xi in zip(w, x))
    return sum(sigmoid(dot - tk) for tk in theta)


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
    wins = sum(1.0 if ls > ps else (0.5 if ls == ps else 0.0) for ps in p_sc for ls in l_sc)
    return round(wins / (len(p_sc) * len(l_sc)), 4)


def run_group_cv(loci, group_key, k=5):
    groups = sorted({x[group_key] for x in loci})
    random.seed(42)
    random.shuffle(groups)
    folds = [set(groups[i::k]) for i in range(k)]
    ords, scs = [], []
    by_folio = defaultdict(list)
    for fset in folds:
        tr = [x for x in loci if x[group_key] not in fset]
        te = [x for x in loci if x[group_key] in fset]
        assert not ({x[group_key] for x in tr} & {x[group_key] for x in te})
        cm = train_cumulative_logit(tr)
        for loc in te:
            if len(loc["tokens"]) >= 5:
                sc = score_cumlogit(cm, loc["tokens"])
                ords.append(loc["ord"])
                scs.append(sc)
                by_folio[loc["folio"]].append((loc["ord"], sc))
    return {
        "group_key": group_key,
        "n_groups": len(groups),
        "n_loci": len(ords),
        "rho": spearman(ords, scs),
        "tau_b": kendall_tau_b(ords, scs),
        "C": c_index(ords, scs),
        "AUC_PL": roc_auc_pl(ords, scs),
        "by_folio": by_folio,
    }


def main():
    random.seed(42)
    loci = parse_zl(ZL_PATH)

    # --- Task 3: Dependence structure (Folio vs Bifolium vs Quire GroupKFold) ---
    cv_folio = run_group_cv(loci, "folio", k=5)
    cv_bifolium = run_group_cv(loci, "B", k=5)
    cv_quire = run_group_cv(loci, "Q", k=6)  # 18 quires -> 6 folds of 3 quires each

    # --- Task 1: Paired Folio-Cluster Bootstrap of Class Differences (C-P, R-C, L-R, L-C, L-P) ---
    def boot_diffs(by_folio, iters=1000):
        fols = sorted(by_folio.keys())
        nf = len(fols)
        pairs = [("C-P", 1, 0), ("R-C", 2, 1), ("L-R", 3, 2), ("L-C", 3, 1), ("L-P", 3, 0)]
        diffs = {name: [] for name, _, _ in pairs}
        for _ in range(iters):
            samp = [random.choice(fols) for _ in range(nf)]
            g_vals = {0: [], 1: [], 2: [], 3: []}
            for f in samp:
                for o, s in by_folio[f]:
                    g_vals[o].append(s)
            means = {g: (sum(v) / len(v) if v else None) for g, v in g_vals.items()}
            for name, a, b in pairs:
                if means[a] is not None and means[b] is not None:
                    diffs[name].append(means[a] - means[b])
        res = {}
        for name, _, _ in pairs:
            arr = sorted(diffs[name])
            m = len(arr)
            res[name] = {
                "n_valid_boots": m,
                "mean_diff": round(sum(arr) / m, 4),
                "ci95": [round(arr[int(0.025 * m)], 4), round(arr[int(0.975 * m)], 4)],
                "p_le_0": round(sum(1 for v in arr if v <= 0.0) / m, 4),
            }
        return res

    diffs_folio_cv = boot_diffs(cv_folio["by_folio"], iters=1000)
    diffs_quire_cv = boot_diffs(cv_quire["by_folio"], iters=1000)

    # --- Task 4: Whole-Folio Prediction Audit (counts, confusion matrix, individual scores) ---
    fols = sorted({x["folio"] for x in loci})
    random.seed(42)
    random.shuffle(fols)
    folds5 = [set(fols[i::5]) for i in range(5)]

    folio_preds = []
    for fset in folds5:
        tr = [x for x in loci if x["folio"] not in fset]
        te = [x for x in loci if x["folio"] in fset]
        cm = train_cumulative_logit(tr)
        fol_toks = defaultdict(list)
        fol_ord_sum = Counter()
        fol_tok_cnt = Counter()
        fol_meta = {}
        for loc in te:
            fol_toks[loc["folio"]].extend(loc["tokens"])
            fol_ord_sum[loc["folio"]] += loc["ord"] * len(loc["tokens"])
            fol_tok_cnt[loc["folio"]] += len(loc["tokens"])
            fol_meta[loc["folio"]] = (loc["Q"], loc["H"], loc["I"])
        for fol, toks in sorted(fol_toks.items()):
            if len(toks) < 5:
                continue
            ty = fol_ord_sum[fol] / fol_tok_cnt[fol]
            py = score_cumlogit(cm, toks)
            # Discretize true folio class:
            # 0: Pure Prose (ty == 0)
            # 1: Mixed Prose+Labels/Diag (0 < ty < 1.0)
            # 2: Diagram/Ring-dominated (1.0 <= ty < 2.5)
            # 3: Label-dominated (ty >= 2.5)
            if ty == 0.0:
                t_cls = 0
            elif ty < 1.0:
                t_cls = 1
            elif ty < 2.5:
                t_cls = 2
            else:
                t_cls = 3
            # Discretize predicted score using natural midpoints on [0, 3] or empirical cutpoints [0.95, 1.35, 1.75]
            if py < 0.95:
                p_cls = 0
            elif py < 1.35:
                p_cls = 1
            elif py < 1.75:
                p_cls = 2
            else:
                p_cls = 3
            q, h, i_sec = fol_meta[fol]
            folio_preds.append({
                "folio": fol,
                "Q": q, "H": h, "I": i_sec,
                "n_tokens": len(toks),
                "true_ord_mean": round(ty, 4),
                "pred_ord_score": round(py, 4),
                "true_class": t_cls,
                "pred_class": p_cls,
            })

    folio_preds.sort(key=lambda x: -x["pred_ord_score"])
    class_counts = Counter(x["true_class"] for x in folio_preds)
    conf_mat = [[0] * 4 for _ in range(4)]
    for x in folio_preds:
        conf_mat[x["true_class"]][x["pred_class"]] += 1

    # Exact & within-1 accuracy
    exact_acc = sum(conf_mat[i][i] for i in range(4)) / len(folio_preds)
    within1_acc = sum(conf_mat[i][j] for i in range(4) for j in range(4) if abs(i - j) <= 1) / len(folio_preds)

    # Strip by_folio from JSON summary
    dep_summary = {
        name: {k: v for k, v in d.items() if k != "by_folio"}
        for name, d in [
            ("1_Leave_Folios_Out", cv_folio),
            ("2_Leave_Bifolia_Out", cv_bifolium),
            ("3_Leave_Quires_Out", cv_quire),
        ]
    }

    out = {
        "task1_paired_diff_bootstrap": {
            "Leave_Folios_Out_CV": diffs_folio_cv,
            "Leave_Quires_Out_CV": diffs_quire_cv,
        },
        "task2_visual_encoding_status": {
            "status": "BLOCKED_MISSING_FULL_CORPUS_IMAGES",
            "reason": "Local workspace contains only 3 HD folio scans (040, 100, 101) and ad-hoc crops; full 226-folio Beinecke MS 408 image corpus is not present locally.",
        },
        "task3_dependence_structure_cv": dep_summary,
        "task4_whole_folio_audit": {
            "n_folios": len(folio_preds),
            "class_definitions": {
                "0": "Pure Prose (true_ord == 0.0)",
                "1": "Mixed Prose + Labels/Diag (0 < true_ord < 1.0)",
                "2": "Diagram/Rings/Rays (1.0 <= true_ord < 2.5)",
                "3": "Label-dominated (true_ord >= 2.5)",
            },
            "pred_thresholds": [0.95, 1.35, 1.75],
            "true_class_counts": {str(k): class_counts[k] for k in range(4)},
            "confusion_matrix_4x4": conf_mat,
            "exact_4class_acc": round(exact_acc, 4),
            "within_1_class_acc": round(within1_acc, 4),
            "top25_highest_pred_folios": folio_preds[:25],
            "bottom10_lowest_pred_folios": folio_preds[-10:],
            "all_224_folio_predictions": folio_preds,
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== TASK 1: PAIRED BOOTSTRAP OF CLASS DIFFERENCES (1,000 FOLIO RESAMPLES) ===")
    print("  [Leave-Folios-Out]:")
    for k, v in diffs_folio_cv.items():
        print(f"    {k}: mean={v['mean_diff']:+.4f}, CI95={v['ci95']}, p(<=0)={v['p_le_0']:.4f}")
    print("  [Leave-Quires-Out]:")
    for k, v in diffs_quire_cv.items():
        print(f"    {k}: mean={v['mean_diff']:+.4f}, CI95={v['ci95']}, p(<=0)={v['p_le_0']:.4f}")

    print("\n=== TASK 3: DEPENDENCE STRUCTURE CONTROL ===")
    for k, v in dep_summary.items():
        print(f"  {k:22s}: {v}")

    print("\n=== TASK 4: WHOLE-FOLIO AUDIT (N =", len(folio_preds), ") ===")
    print("  True class counts:", dict(sorted(class_counts.items())))
    print("  Confusion matrix (rows=true 0..3, cols=pred 0..3):")
    for i, row in enumerate(conf_mat):
        print(f"    true {i}: {row}")
    print(f"  Exact 4-class acc: {exact_acc:.4f} | Within-1 class acc: {within1_acc:.4f}")
    print("  Top 10 predicted folios:")
    for x in folio_preds[:10]:
        print(f"    {x['folio']:6s} (Q={x['Q']} H={x['H']} I={x['I']} n={x['n_tokens']:3d}): true_ord={x['true_ord_mean']:.2f} (cls {x['true_class']}) | pred={x['pred_ord_score']:.3f} (cls {x['pred_class']})")


if __name__ == "__main__":
    main()
