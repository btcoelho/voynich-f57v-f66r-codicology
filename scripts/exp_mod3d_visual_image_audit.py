import io
import json
import math
import random
import re
from collections import Counter, defaultdict

import numpy as np
import pymupdf
from PIL import Image

PDF_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/voynich-yale-beinecke-2026-highres-214p.pdf"
INDEX_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/folio_index.json"
MOD3D_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3d_final_audit.json"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3d_visual_image_results.json"


def connected_components_bbox(mask):
    """
    Fast pure-numpy/python 4-connected component bounding boxes on a downsampled binary ink mask.
    """
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=np.uint8)
    ys, xs = np.where(mask)
    comps = []
    # 8-neighbor offsets
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = 1
        min_y = max_y = y0
        min_x = max_x = x0
        area = 0
        sum_y = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            sum_y += cy
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            for dy in (-1, 0, 1):
                ny = cy + dy
                if 0 <= ny < h:
                    for dx in (-1, 0, 1):
                        nx = cx + dx
                        if 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = 1
                            stack.append((ny, nx))
        bh = max_y - min_y + 1
        bw = max_x - min_x + 1
        # Filter strictly to script-scale ink components (exclude noise & large illustration/circle lines)
        if 5 <= bh <= 38 and 3 <= bw <= 60 and 12 <= area <= 700:
            solidity = area / float(bh * bw)
            v_com = ((sum_y / area) - min_y) / max(1.0, float(bh - 1))
            comps.append((bh, bw, area, solidity, v_com))
    return comps


def extract_visual_features(doc, pno):
    page = doc[pno - 1]
    info = page.get_image_info(xrefs=True)
    if info and info[0].get("xref"):
        raw = doc.extract_image(info[0]["xref"])["image"]
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    else:
        pix = page.get_pixmap(dpi=150)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

    # Standardize resolution to height = 1000 px so pixel sizes are comparable across all folios
    w0, h0 = img.size
    target_h = 1000
    target_w = max(200, int(round(w0 * target_h / h0)))
    img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)

    # Crop 6% margin on all sides to exclude binding gutter / page edge shadows
    my = int(0.06 * target_h)
    mx = int(0.06 * target_w)
    arr = arr[my:target_h - my, mx:target_w - mx]

    # Blue channel best separates brown iron-gall ink from reddish/yellow parchment
    b = arr[:, :, 2]
    # Local background via coarse block median / global percentile
    bg = np.percentile(b, 75)
    std_b = np.std(b) + 1e-6
    # Dark ink threshold: significantly darker than local parchment & low saturation (exclude bright green/red/blue paint)
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)
    ink_mask = (b < bg - 1.15 * std_b) & (sat < 65.0)

    comps = connected_components_bbox(ink_mask)
    if len(comps) < 20:
        return None

    bhs = np.array([c[0] for c in comps], dtype=np.float32)
    bws = np.array([c[1] for c in comps], dtype=np.float32)
    areas = np.array([c[2] for c in comps], dtype=np.float32)
    sols = np.array([c[3] for c in comps], dtype=np.float32)
    vcoms = np.array([c[4] for c in comps], dtype=np.float32)
    aspects = bws / bhs

    return [
        float(np.mean(bhs)),
        float(np.mean(bws)),
        float(np.mean(aspects)),
        float(np.std(aspects)),
        float(np.mean(sols)),
        float(np.mean(vcoms)),
        # Visual glyph shape classes (no EVA):
        float(np.mean((bhs >= 18) & (aspects <= 0.85))),   # tall ascender / gallows-like
        float(np.mean((bhs <= 12) & (bws <= 12))),          # compact / minim-like
        float(np.mean((bws >= 18) & (bhs <= 15))),          # wide / bench-like
        float(np.mean(sols < 0.45)),                        # open loop / hollow-like
        float(np.std(areas) / (np.mean(areas) + 1e-6)),     # area CV
        math.log(len(comps) + 1.0),                         # script component density
    ]


def train_ridge(X, Y, W_samp, l2=2.0):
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


def standardize_fit_apply(X_tr, X_te):
    d = len(X_tr[0])
    means = [sum(x[i] for x in X_tr) / len(X_tr) for i in range(d)]
    stds = [math.sqrt(sum((x[i] - means[i]) ** 2 for x in X_tr) / len(X_tr)) + 1e-6 for i in range(d)]
    return (
        [[(x[i] - means[i]) / stds[i] for i in range(d)] for x in X_tr],
        [[(x[i] - means[i]) / stds[i] for i in range(d)] for x in X_te],
    )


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


def main():
    random.seed(42)
    idx_data = json.load(open(INDEX_PATH))
    mod3d = json.load(open(MOD3D_JSON))
    folio_meta = {x["folio"]: x for x in mod3d["task4_whole_folio_audit"]["all_224_folio_predictions"]}

    # Map single-folio PDF pages to folio metadata
    fol_to_page = {}
    for p in idx_data["pdf_pages"]:
        fols = p.get("folios", [])
        if len(fols) == 1 and fols[0] in folio_meta:
            fol_to_page[fols[0]] = p["pdf1_page"]

    doc = pymupdf.open(PDF_PATH)
    visual_rows = []
    for fol, pno in sorted(fol_to_page.items()):
        feats = extract_visual_features(doc, pno)
        if feats is not None:
            m = folio_meta[fol]
            visual_rows.append({
                "folio": fol,
                "Q": m["Q"],
                "H": m["H"],
                "I": m["I"],
                "true_ord": m["true_ord_mean"],
                "true_class": m["true_class"],
                "eva_pred_ord": m["pred_ord_score"],
                "feats": feats,
            })

    # 1. 5-fold Leave-Folios-Out on PURELY VISUAL features
    fols = [r["folio"] for r in visual_rows]
    random.shuffle(fols)
    folds5 = [set(fols[i::5]) for i in range(5)]

    preds_lfo = []
    for fset in folds5:
        tr = [r for r in visual_rows if r["folio"] not in fset]
        te = [r for r in visual_rows if r["folio"] in fset]
        X_tr, X_te = standardize_fit_apply([r["feats"] for r in tr], [r["feats"] for r in te])
        cnt = Counter(r["true_class"] for r in tr)
        W_s = [1.0 / cnt[r["true_class"]] for r in tr]
        w = train_ridge(X_tr, [r["true_ord"] for r in tr], W_s)
        for r, x in zip(te, X_te):
            sc = sum(wi * xi for wi, xi in zip(w, x + [1.0]))
            preds_lfo.append((r, sc))

    # 2. Leave-Quires-Out on PURELY VISUAL features
    quires = sorted({r["Q"] for r in visual_rows})
    random.seed(42)
    random.shuffle(quires)
    q_folds = [set(quires[i::6]) for i in range(6)]
    preds_lqo = []
    for qset in q_folds:
        tr = [r for r in visual_rows if r["Q"] not in qset]
        te = [r for r in visual_rows if r["Q"] in qset]
        X_tr, X_te = standardize_fit_apply([r["feats"] for r in tr], [r["feats"] for r in te])
        cnt = Counter(r["true_class"] for r in tr)
        W_s = [1.0 / cnt[r["true_class"]] for r in tr]
        w = train_ridge(X_tr, [r["true_ord"] for r in tr], W_s)
        for r, x in zip(te, X_te):
            sc = sum(wi * xi for wi, xi in zip(w, x + [1.0]))
            preds_lqo.append((r, sc))

    def summarize_preds(plist):
        trues = [r["true_ord"] for r, _ in plist]
        scs = [sc for _, sc in plist]
        evas = [r["eva_pred_ord"] for r, _ in plist]
        c0 = [sc for r, sc in plist if r["true_class"] == 0]
        c1 = [sc for r, sc in plist if r["true_class"] == 1]
        c2 = [sc for r, sc in plist if r["true_class"] == 2]
        return {
            "n_folios": len(plist),
            "spearman_vs_true_ord": spearman(trues, scs),
            "spearman_vs_eva_pred": spearman(evas, scs),
            "AUC_diagram_vs_pure_prose": roc_auc(c2, c0),
            "mean_class0_pure_prose": round(sum(c0) / len(c0), 4),
            "mean_class1_mixed": round(sum(c1) / len(c1), 4),
            "mean_class2_diagram": round(sum(c2) / len(c2), 4),
        }

    # Note: also test WITHOUT script density (shape-only features 0..10) so density alone doesn't drive it!
    preds_shape_only = []
    for fset in folds5:
        tr = [r for r in visual_rows if r["folio"] not in fset]
        te = [r for r in visual_rows if r["folio"] in fset]
        X_tr, X_te = standardize_fit_apply([r["feats"][:11] for r in tr], [r["feats"][:11] for r in te])
        cnt = Counter(r["true_class"] for r in tr)
        W_s = [1.0 / cnt[r["true_class"]] for r in tr]
        w = train_ridge(X_tr, [r["true_ord"] for r in tr], W_s)
        for r, x in zip(te, X_te):
            sc = sum(wi * xi for wi, xi in zip(w, x + [1.0]))
            preds_shape_only.append((r, sc))

    out = {
        "n_mapped_single_folios": len(visual_rows),
        "Leave_Folios_Out_all_visual": summarize_preds(preds_lfo),
        "Leave_Quires_Out_all_visual": summarize_preds(preds_lqo),
        "Leave_Folios_Out_shape_only_no_density": summarize_preds(preds_shape_only),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== VISUAL IMAGE AUDIT (0% EVA, PURE PIXEL CONNECTED COMPONENTS) ===")
    print("  Mapped single-folio high-res pages:", len(visual_rows))
    for k in ("Leave_Folios_Out_all_visual", "Leave_Quires_Out_all_visual", "Leave_Folios_Out_shape_only_no_density"):
        print(f"  {k}: {out[k]}")


if __name__ == "__main__":
    main()
