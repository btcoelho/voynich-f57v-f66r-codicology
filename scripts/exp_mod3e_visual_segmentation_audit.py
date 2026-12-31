import io
import json
import math
import random
from collections import Counter

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

PDF_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/voynich-yale-beinecke-2026-highres-214p.pdf"
INDEX_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/folio_index.json"
MOD3D_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3d_final_audit.json"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3e_visual_segmentation.json"


def dilate_mask(mask_bool, radius_y, radius_x):
    # Separable box dilation using PIL MaxFilter or numpy slicing
    img = Image.fromarray((mask_bool.astype(np.uint8) * 255))
    # Approximate with MaxFilter on square or two-pass 1D
    if radius_x > 0:
        arr = np.asarray(img, dtype=np.uint8)
        out = np.zeros_like(arr)
        for dx in range(-radius_x, radius_x + 1, max(1, radius_x // 4)):
            if dx == 0:
                out = np.maximum(out, arr)
            elif dx > 0:
                out[:, dx:] = np.maximum(out[:, dx:], arr[:, :-dx])
            else:
                out[:, :dx] = np.maximum(out[:, :dx], arr[:, -dx:])
        arr = out
    else:
        arr = np.asarray(img, dtype=np.uint8)
    if radius_y > 0:
        out = np.zeros_like(arr)
        for dy in range(-radius_y, radius_y + 1, max(1, radius_y // 4)):
            if dy == 0:
                out = np.maximum(out, arr)
            elif dy > 0:
                out[dy:, :] = np.maximum(out[dy:, :], arr[:-dy, :])
            else:
                out[:dy, :] = np.maximum(out[:dy, :], arr[-dy:, :])
        arr = out
    return arr > 0


def connected_components_all(mask):
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=np.uint8)
    ys, xs = np.where(mask)
    small_comps = []   # script-scale
    large_comps = []   # illustration/geometry lines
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
        cy_mid = (min_y + max_y) // 2
        cx_mid = (min_x + max_x) // 2
        if 5 <= bh <= 38 and 3 <= bw <= 60 and 12 <= area <= 700:
            solidity = area / float(bh * bw)
            v_com = ((sum_y / area) - min_y) / max(1.0, float(bh - 1))
            small_comps.append((bh, bw, area, solidity, v_com, cy_mid, cx_mid))
        elif (bh > 40 or bw > 65 or area > 700) and area >= 150:
            large_comps.append((bh, bw, area, min_y, max_y, min_x, max_x))
    return small_comps, large_comps


def summarize_script_comps(comps):
    if len(comps) < 10:
        return [0.0] * 11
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
        float(np.mean((bhs >= 18) & (aspects <= 0.85))),   # tall / gallows-like
        float(np.mean((bhs <= 12) & (bws <= 12))),          # compact / minim-like
        float(np.mean((bws >= 18) & (bhs <= 15))),          # wide / bench-like
        float(np.mean(sols < 0.45)),                        # open loop
        float(np.std(areas) / (np.mean(areas) + 1e-6)),     # area CV
    ]


def extract_three_representations(doc, pno):
    page = doc[pno - 1]
    info = page.get_image_info(xrefs=True)
    if info and info[0].get("xref"):
        raw = doc.extract_image(info[0]["xref"])["image"]
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    else:
        pix = page.get_pixmap(dpi=150)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

    w0, h0 = img.size
    target_h = 1000
    target_w = max(200, int(round(w0 * target_h / h0)))
    img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)

    my = int(0.06 * target_h)
    mx = int(0.06 * target_w)
    arr = arr[my:target_h - my, mx:target_w - mx]
    H_crop, W_crop, _ = arr.shape

    b = arr[:, :, 2]
    bg = np.percentile(b, 75)
    std_b = np.std(b) + 1e-6
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)

    # Dark ink mask (all ink) & pigment mask (colored illustration regions)
    ink_mask = (b < bg - 1.15 * std_b) & (sat < 65.0)
    pigment_mask = (sat >= 42.0) & (b < bg - 0.3 * std_b)

    small_comps, large_comps = connected_components_all(ink_mask)
    if len(small_comps) < 20:
        return None

    # Build pure geometric masks WITHOUT any EVA info:
    # 1. Large-line / geometric drawing mask
    large_mask = np.zeros((H_crop, W_crop), dtype=bool)
    for bh, bw, area, y1, y2, x1, x2 in large_comps:
        large_mask[y1:y2 + 1, x1:x2 + 1] = True
    illus_zone = dilate_mask(pigment_mask | large_mask, radius_y=14, radius_x=14)

    # 2. Text-line / writing mask: horizontal morphological grouping of small components
    small_mask = np.zeros((H_crop, W_crop), dtype=bool)
    for _, _, _, _, _, cy, cx in small_comps:
        small_mask[cy, cx] = True
    # Horizontal smear of ~16 px connects adjacent glyphs into text-line bands
    text_band = dilate_mask(small_mask, radius_y=4, radius_x=16)

    # Partition small components into:
    # - Writing_Mask: inside horizontal text bands AND outside heavy illustration zone (fallback to all text_band if sparse)
    writing_comps = [c for c in small_comps if text_band[c[5], c[6]] and not illus_zone[c[5], c[6]]]
    if len(writing_comps) < 15:
        writing_comps = [c for c in small_comps if text_band[c[5], c[6]]]
    illus_small_comps = [c for c in small_comps if illus_zone[c[5], c[6]]]

    # Rep 1: Full Page (unsegmented)
    f_full = summarize_script_comps(small_comps) + [math.log(len(small_comps) + 1.0)]

    # Rep 2: Illustration Mask (pigment + large drawing geometry + small strokes inside illus_zone, NO text-band features)
    pigment_frac = float(np.mean(pigment_mask))
    illus_zone_frac = float(np.mean(illus_zone))
    n_large = len(large_comps)
    large_area_frac = float(sum(c[2] for c in large_comps) / float(H_crop * W_crop))
    large_mean_aspect = float(np.mean([c[1] / max(1.0, float(c[0])) for c in large_comps])) if large_comps else 0.0
    large_max_span = float(max([max(c[0], c[1]) for c in large_comps]) / float(H_crop)) if large_comps else 0.0
    illus_small_frac = len(illus_small_comps) / float(len(small_comps))
    f_illus = [
        pigment_frac,
        illus_zone_frac,
        math.log(n_large + 1.0),
        large_area_frac,
        large_mean_aspect,
        large_max_span,
        illus_small_frac,
    ] + summarize_script_comps(illus_small_comps)[:5]

    # Rep 3: Writing Mask (isolated script components in text bands outside illustration zones)
    writing_frac = len(writing_comps) / float(len(small_comps))
    f_writing = summarize_script_comps(writing_comps) + [writing_frac]

    return {
        "Full_Page": f_full,
        "Illustration_Mask": f_illus,
        "Writing_Mask": f_writing,
    }


def standardize_fit_apply(X_tr, X_te):
    d = len(X_tr[0])
    means = [sum(x[i] for x in X_tr) / len(X_tr) for i in range(d)]
    stds = [math.sqrt(sum((x[i] - means[i]) ** 2 for x in X_tr) / len(X_tr)) + 1e-6 for i in range(d)]
    return (
        [[(x[i] - means[i]) / stds[i] for i in range(d)] for x in X_tr],
        [[(x[i] - means[i]) / stds[i] for i in range(d)] for x in X_te],
    )


def train_ridge(X, Y, W_samp, l2=3.0):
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


def kendall_tau_b(xs, ys):
    n = len(xs)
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


def roc_auc(pos_sc, neg_sc):
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos_sc for n in neg_sc)
    return round(wins / (len(pos_sc) * len(neg_sc)), 4)


def eval_feature_set(rows, feat_getter, group_key="folio", k=5):
    groups = sorted({r[group_key] for r in rows})
    random.seed(42)
    random.shuffle(groups)
    folds = [set(groups[i::k]) for i in range(k)]
    trues, preds, clss = [], [], []
    for fset in folds:
        tr = [r for r in rows if r[group_key] not in fset]
        te = [r for r in rows if r[group_key] in fset]
        X_tr, X_te = standardize_fit_apply([feat_getter(r) for r in tr], [feat_getter(r) for r in te])
        cnt = Counter(r["true_class"] for r in tr)
        W_s = [1.0 / cnt[r["true_class"]] for r in tr]
        w = train_ridge(X_tr, [r["true_ord"] for r in tr], W_s)
        for r, x in zip(te, X_te):
            sc = sum(wi * xi for wi, xi in zip(w, x + [1.0]))
            trues.append(r["true_ord"])
            preds.append(sc)
            clss.append(r["true_class"])
    c0 = [p for c, p in zip(clss, preds) if c == 0]
    c1 = [p for c, p in zip(clss, preds) if c == 1]
    c2 = [p for c, p in zip(clss, preds) if c == 2]
    return {
        "n": len(preds),
        "rho": spearman(trues, preds),
        "tau_b": kendall_tau_b(trues, preds),
        "AUC_diag_vs_prose": roc_auc(c2, c0),
        "means": [round(sum(c0) / len(c0), 4), round(sum(c1) / len(c1), 4), round(sum(c2) / len(c2), 4)],
    }


def main():
    idx_data = json.load(open(INDEX_PATH))
    mod3d = json.load(open(MOD3D_JSON))
    folio_meta = {x["folio"]: x for x in mod3d["task4_whole_folio_audit"]["all_224_folio_predictions"]}

    fol_to_page = {}
    for p in idx_data["pdf_pages"]:
        fols = p.get("folios", [])
        if len(fols) == 1 and fols[0] in folio_meta:
            fol_to_page[fols[0]] = p["pdf1_page"]

    doc = pymupdf.open(PDF_PATH)
    rows = []
    for fol, pno in sorted(fol_to_page.items()):
        reps = extract_three_representations(doc, pno)
        if reps is not None:
            m = folio_meta[fol]
            rows.append({
                "folio": fol,
                "Q": m["Q"],
                "true_ord": m["true_ord_mean"],
                "true_class": m["true_class"],
                "eva_score": [m["pred_ord_score"]],
                **reps,
            })

    feature_sets = {
        "1_Full_Page": lambda r: r["Full_Page"],
        "2_Illustration_Mask": lambda r: r["Illustration_Mask"],
        "3_Writing_Mask": lambda r: r["Writing_Mask"],
        "4_Illustration+Writing": lambda r: r["Illustration_Mask"] + r["Writing_Mask"],
        "5_EVA_only": lambda r: r["eva_score"],
        "6_EVA+Writing_Mask": lambda r: r["eva_score"] + r["Writing_Mask"],
        "7_EVA+Illustration_Mask": lambda r: r["eva_score"] + r["Illustration_Mask"],
        "8_EVA+Illustration+Writing": lambda r: r["eva_score"] + r["Illustration_Mask"] + r["Writing_Mask"],
    }

    res_lfo = {name: eval_feature_set(rows, fn, group_key="folio", k=5) for name, fn in feature_sets.items()}
    res_lqo = {name: eval_feature_set(rows, fn, group_key="Q", k=6) for name, fn in feature_sets.items()}

    out = {
        "n_folios": len(rows),
        "Leave_Folios_Out_5fold": res_lfo,
        "Leave_Quires_Out_6fold": res_lqo,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"=== VISUAL SEGMENTATION AUDIT (N = {len(rows)} folios) ===")
    print("  [Leave-Folios-Out]:")
    for k, v in res_lfo.items():
        print(f"    {k:28s}: rho={v['rho']:+.4f}, tau_b={v['tau_b']:+.4f}, AUC={v['AUC_diag_vs_prose']:.4f}, means={v['means']}")
    print("  [Leave-Quires-Out]:")
    for k, v in res_lqo.items():
        print(f"    {k:28s}: rho={v['rho']:+.4f}, tau_b={v['tau_b']:+.4f}, AUC={v['AUC_diag_vs_prose']:.4f}, means={v['means']}")


if __name__ == "__main__":
    main()
