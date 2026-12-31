import gzip
import io
import json
import math
import os
import random
from collections import Counter, defaultdict

import numpy as np
import pymupdf
from PIL import Image

COMP_GZ = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3f1_data/mod3f1_components.jsonl.gz"
PDF_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/voynich-yale-beinecke-2026-highres-214p.pdf"
INDEX_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/folio_index.json"
CROP_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3f1_data/sample_crops"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3f1_results.json"

SHAPE_KEYS = ["aspect", "solidity", "circularity", "curvature", "hole", "h_sym", "v_sym"]


def feat_vec(r):
    return [float(r[k]) for k in SHAPE_KEYS]


def standardize_fit_apply(X_tr, X_te):
    d = len(X_tr[0])
    means = [sum(x[i] for x in X_tr) / len(X_tr) for i in range(d)]
    stds = [math.sqrt(sum((x[i] - means[i]) ** 2 for x in X_tr) / len(X_tr)) + 1e-6 for i in range(d)]
    return (
        [[(x[i] - means[i]) / stds[i] for i in range(d)] for x in X_tr],
        [[(x[i] - means[i]) / stds[i] for i in range(d)] for x in X_te],
    )


def train_weighted_ridge(X, Y, W_samp, l2=5.0):
    d = len(X[0]) + 1
    XtX = [[0.0] * d for _ in range(d)]
    Xty = [0.0] * d
    for x, y, sw in zip(X, Y, W_samp):
        fv = list(x) + [1.0]
        for i in range(d):
            Xty[i] += sw * fv[i] * y
            for j in range(d):
                XtX[i][j] += sw * fv[i] * fv[j]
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
                fac = aug[r][col]
                for j in range(col, d + 1):
                    aug[r][j] -= fac * aug[col][j]
    return [aug[i][d] for i in range(d)]


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    def avg_r(vals):
        idx = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[idx[j + 1]] == vals[idx[i]]:
                j += 1
            ar = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[idx[k]] = ar
            i = j + 1
        return r
    rx, ry = avg_r(xs), avg_r(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)) * sum((ry[i] - my) ** 2 for i in range(n)))
    return round(num / den, 4) if den else 0.0


def roc_auc(pos_sc, neg_sc):
    if not pos_sc or not neg_sc:
        return None
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos_sc for n in neg_sc)
    return round(wins / (len(pos_sc) * len(neg_sc)), 4)


def run_component_leave_quires_out(comps, k=6):
    # Train on INDIVIDUAL components (weighted 1/(n_comps_in_folio * n_folios_in_class)),
    # evaluate both at individual component level AND aggregated per folio (hierarchical)!
    quires = sorted({c["Q"] for c in comps})
    random.seed(42)
    random.shuffle(quires)
    folds = [set(quires[i::k]) for i in range(k)]

    comp_preds = []  # (true_class, pred_score)
    folio_preds = [] # (folio, Q, true_class, true_ord, mean_pred)

    for qset in folds:
        tr = [c for c in comps if c["Q"] not in qset]
        te = [c for c in comps if c["Q"] in qset]
        if not tr or not te:
            continue
        fol_cnt_tr = Counter(c["folio"] for c in tr)
        cls_fol_cnt_tr = Counter(c[1] for c in set((c["folio"], c["true_class"]) for c in tr))
        # Balanced hierarchical weights so no single folio dominates training
        W_tr = [1.0 / (fol_cnt_tr[c["folio"]] * max(1, cls_fol_cnt_tr[c["true_class"]])) for c in tr]

        X_tr, X_te = standardize_fit_apply([feat_vec(c) for c in tr], [feat_vec(c) for c in te])
        Y_tr = [c["true_ord"] for c in tr]
        w = train_weighted_ridge(X_tr, Y_tr, W_tr)

        te_by_fol = defaultdict(list)
        te_meta = {}
        for c, x in zip(te, X_te):
            sc = sum(wi * xi for wi, xi in zip(w, x + [1.0]))
            comp_preds.append((c["true_class"], sc))
            te_by_fol[c["folio"]].append(sc)
            te_meta[c["folio"]] = (c["Q"], c["true_class"], c["true_ord"])
        for fol, scs in te_by_fol.items():
            q, tc, to = te_meta[fol]
            folio_preds.append((fol, q, tc, to, sum(scs) / len(scs)))

    # Component-level AUC (subsampled equally per folio for fair evaluation)
    c0_fol = [p[4] for p in folio_preds if p[2] == 0]
    c1_fol = [p[4] for p in folio_preds if p[2] == 1]
    c2_fol = [p[4] for p in folio_preds if p[2] == 2]

    # Quire-cluster bootstrap (1,000 resamples of the 18 quires)
    by_q = defaultdict(list)
    for fp in folio_preds:
        by_q[fp[1]].append(fp)
    q_list = sorted(by_q.keys())
    nq = len(q_list)
    boot_aucs, boot_rhos, boot_diffs = [], [], []
    random.seed(42)
    for _ in range(1000):
        samp_q = [random.choice(q_list) for _ in range(nq)]
        samp_f = [fp for q in samp_q for fp in by_q[q]]
        b0 = [fp[4] for fp in samp_f if fp[2] == 0]
        b2 = [fp[4] for fp in samp_f if fp[2] == 2]
        if b0 and b2:
            boot_aucs.append(roc_auc(b2, b0))
            boot_diffs.append((sum(b2) / len(b2)) - (sum(b0) / len(b0)))
        boot_rhos.append(spearman([fp[3] for fp in samp_f], [fp[4] for fp in samp_f]))

    def ci95(arr):
        s = sorted(arr)
        return [round(s[int(0.025 * len(s))], 4), round(sum(s) / len(s), 4), round(s[int(0.975 * len(s))], 4)]

    return {
        "n_components": len(comps),
        "n_folios": len(folio_preds),
        "folio_spearman_rho": spearman([p[3] for p in folio_preds], [p[4] for p in folio_preds]),
        "folio_AUC_diag_vs_prose": roc_auc(c2_fol, c0_fol),
        "folio_means": [
            round(sum(c0_fol) / len(c0_fol), 4) if c0_fol else None,
            round(sum(c1_fol) / len(c1_fol), 4) if c1_fol else None,
            round(sum(c2_fol) / len(c2_fol), 4) if c2_fol else None,
        ],
        "quire_cluster_bootstrap_1000": {
            "AUC_ci95": ci95(boot_aucs) if boot_aucs else None,
            "rho_ci95": ci95(boot_rhos),
            "diff_diag_minus_prose_ci95": ci95(boot_diffs) if boot_diffs else None,
            "p_diff_le_0": round(sum(1 for d in boot_diffs if d <= 0) / len(boot_diffs), 4) if boot_diffs else None,
        },
    }


def save_sample_crops(comps, n_per_class=40):
    os.makedirs(CROP_DIR, exist_ok=True)
    idx_data = json.load(open(INDEX_PATH))
    fol_to_page = {p["folios"][0]: p["pdf1_page"] for p in idx_data["pdf_pages"] if len(p.get("folios", [])) == 1}
    doc = pymupdf.open(PDF_PATH)
    random.seed(42)
    saved = 0
    for cls in (0, 1, 2):
        pool = [c for c in comps if c["true_class"] == cls and c["seg_conf"] >= 0.70]
        if not pool:
            pool = [c for c in comps if c["true_class"] == cls]
        samp = random.sample(pool, min(n_per_class, len(pool)))
        for c in samp:
            fol = c["folio"]
            if fol not in fol_to_page:
                continue
            page = doc[fol_to_page[fol] - 1]
            raw = doc.extract_image(page.get_image_info(xrefs=True)[0]["xref"])["image"]
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            w0, h0 = img.size
            th = 1000
            tw = max(200, int(round(w0 * th / h0)))
            img = img.resize((tw, th), Image.Resampling.BILINEAR)
            my, mx = int(0.06 * th), int(0.06 * tw)
            y1, y2, x1, x2 = c["bbox"]
            crop = img.crop((mx + max(0, x1 - 2), my + max(0, y1 - 2), mx + x2 + 3, my + y2 + 3))
            crop.save(os.path.join(CROP_DIR, f"cls{cls}_{c['id']}.png"))
            saved += 1
    return saved


def main():
    comps = []
    with gzip.open(COMP_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            comps.append(json.loads(line))

    # 1. All segmented components (Leave-Quires-Out + Quire Bootstrap)
    res_all = run_component_leave_quires_out(comps, k=6)

    # 2. Size-matched components ONLY (bh in [8, 16], bw in [6, 16], area in [25, 110])
    size_matched = [c for c in comps if 8 <= c["bh"] <= 16 and 6 <= c["bw"] <= 16 and 25 <= c["area"] <= 110]
    res_size = run_component_leave_quires_out(size_matched, k=6)

    # 3. High-confidence line components ONLY (seg_conf >= 0.75)
    high_conf = [c for c in comps if c["seg_conf"] >= 0.75]
    res_conf = run_component_leave_quires_out(high_conf, k=6)

    # 4. Hierarchical folio-weighted shape comparison within Hand 2 (prose class 0 vs mixed class 1)
    def hand_folio_means(sub):
        by_f = defaultdict(list)
        for c in sub:
            by_f[c["folio"]].append(c)
        out = {}
        for k in SHAPE_KEYS:
            fmeans = [sum(c[k] for c in fc) / len(fc) for fc in by_f.values()]
            out[k] = round(sum(fmeans) / len(fmeans), 4) if fmeans else None
        return {"n_folios": len(by_f), "n_components": len(sub), **out}

    h2_ctrl = {
        "H2_class0_prose": hand_folio_means([c for c in size_matched if c["H"] == "2" and c["true_class"] == 0]),
        "H2_class1_mixed": hand_folio_means([c for c in size_matched if c["H"] == "2" and c["true_class"] == 1]),
        "Global_size_matched_class0": hand_folio_means([c for c in size_matched if c["true_class"] == 0]),
        "Global_size_matched_class2": hand_folio_means([c for c in size_matched if c["true_class"] == 2]),
    }

    n_crops = save_sample_crops(comps, n_per_class=40)

    out = {
        "n_sample_crops_saved": n_crops,
        "1_all_segmented_Leave_Quires_Out": res_all,
        "2_size_matched_bh8_16_bw6_16_Leave_Quires_Out": res_size,
        "3_high_conf_ge0.75_Leave_Quires_Out": res_conf,
        "4_size_matched_hierarchical_profiles": h2_ctrl,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"Saved {n_crops} cropped component PNGs to {CROP_DIR}")
    for name in ("1_all_segmented_Leave_Quires_Out", "2_size_matched_bh8_16_bw6_16_Leave_Quires_Out", "3_high_conf_ge0.75_Leave_Quires_Out"):
        print(f"=== {name} ===")
        print(" ", out[name])
    print("=== 4. SIZE-MATCHED HIERARCHICAL PROFILES ===")
    for k, v in h2_ctrl.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
