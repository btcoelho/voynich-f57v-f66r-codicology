import io
import json
import math
import random
from collections import Counter

import numpy as np
import pymupdf
from PIL import Image

PDF_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/voynich-yale-beinecke-2026-highres-214p.pdf"
INDEX_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/scans/folio_index.json"
MOD3D_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3d_final_audit.json"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3f_glyph_visual_audit.json"


def dilate_mask(mask_bool, radius_y, radius_x):
    arr = mask_bool.astype(np.uint8)
    if radius_x > 0:
        out = np.zeros_like(arr)
        step = max(1, radius_x // 4)
        for dx in range(-radius_x, radius_x + 1, step):
            if dx == 0:
                out = np.maximum(out, arr)
            elif dx > 0:
                out[:, dx:] = np.maximum(out[:, dx:], arr[:, :-dx])
            else:
                out[:, :dx] = np.maximum(out[:, :dx], arr[:, -dx:])
        arr = out
    if radius_y > 0:
        out = np.zeros_like(arr)
        step = max(1, radius_y // 4)
        for dy in range(-radius_y, radius_y + 1, step):
            if dy == 0:
                out = np.maximum(out, arr)
            elif dy > 0:
                out[dy:, :] = np.maximum(out[dy:, :], arr[:-dy, :])
            else:
                out[:dy, :] = np.maximum(out[:dy, :], arr[-dy:, :])
        arr = out
    return arr > 0


def has_enclosed_hole(submask):
    # Flood-fill background from border of submask; any unreached 0 pixel is an enclosed loop/hole
    h, w = submask.shape
    if h < 3 or w < 3:
        return 0
    bg_vis = np.zeros((h, w), dtype=bool)
    stack = []
    for y in range(h):
        if not submask[y, 0]:
            bg_vis[y, 0] = True
            stack.append((y, 0))
        if not submask[y, w - 1]:
            bg_vis[y, w - 1] = True
            stack.append((y, w - 1))
    for x in range(w):
        if not submask[0, x] and not bg_vis[0, x]:
            bg_vis[0, x] = True
            stack.append((0, x))
        if not submask[h - 1, x] and not bg_vis[h - 1, x]:
            bg_vis[h - 1, x] = True
            stack.append((h - 1, x))
    while stack:
        cy, cx = stack.pop()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not submask[ny, nx] and not bg_vis[ny, nx]:
                bg_vis[ny, nx] = True
                stack.append((ny, nx))
    return 1 if np.any((~submask) & (~bg_vis)) else 0


def extract_glyph_features(doc, pno):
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

    ink_mask = (b < bg - 1.15 * std_b) & (sat < 65.0)
    pigment_mask = (sat >= 42.0) & (b < bg - 0.3 * std_b)

    visited = np.zeros((H_crop, W_crop), dtype=np.uint8)
    ys, xs = np.where(ink_mask)
    small_raw = []
    large_boxes = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = 1
        min_y = max_y = y0
        min_x = max_x = x0
        pts = []
        while stack:
            cy, cx = stack.pop()
            pts.append((cy, cx))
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
                if 0 <= ny < H_crop:
                    for dx in (-1, 0, 1):
                        nx = cx + dx
                        if 0 <= nx < W_crop and ink_mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = 1
                            stack.append((ny, nx))
        bh = max_y - min_y + 1
        bw = max_x - min_x + 1
        area = len(pts)
        if 5 <= bh <= 38 and 3 <= bw <= 60 and 12 <= area <= 700:
            small_raw.append((min_y, max_y, min_x, max_x, pts))
        elif (bh > 40 or bw > 65 or area > 700) and area >= 150:
            large_boxes.append((min_y, max_y, min_x, max_x))

    if len(small_raw) < 20:
        return None

    large_mask = np.zeros((H_crop, W_crop), dtype=bool)
    for y1, y2, x1, x2 in large_boxes:
        large_mask[y1:y2 + 1, x1:x2 + 1] = True
    illus_zone = dilate_mask(pigment_mask | large_mask, radius_y=14, radius_x=14)

    small_mask = np.zeros((H_crop, W_crop), dtype=bool)
    for y1, y2, x1, x2, _ in small_raw:
        small_mask[(y1 + y2) // 2, (x1 + x2) // 2] = True
    text_band = dilate_mask(small_mask, radius_y=4, radius_x=16)

    writing_comps = [c for c in small_raw if text_band[(c[0] + c[1]) // 2, (c[2] + c[3]) // 2] and not illus_zone[(c[0] + c[1]) // 2, (c[2] + c[3]) // 2]]
    if len(writing_comps) < 15:
        writing_comps = [c for c in small_raw if text_band[(c[0] + c[1]) // 2, (c[2] + c[3]) // 2]]
    if len(writing_comps) < 10:
        return None

    aspects, sols, circs, curv_proxies, holes, hsyms, vsyms, thicks, bhs, bws = ([] for _ in range(10))
    for y1, y2, x1, x2, pts in writing_comps:
        bh = y2 - y1 + 1
        bw = x2 - x1 + 1
        area = float(len(pts))
        sub = np.zeros((bh, bw), dtype=bool)
        for py, px in pts:
            sub[py - y1, px - x1] = True
        # Perimeter: ink pixels with at least one 4-neighbor background (or on sub-border)
        padded = np.pad(sub, 1, mode="constant", constant_values=False)
        eroded = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
        perim = float(np.sum(sub & (~eroded)))
        perim = max(1.0, perim)

        aspects.append(bw / float(bh))
        sols.append(area / float(bh * bw))
        circs.append(min(1.0, (4.0 * math.pi * area) / (perim * perim)))
        curv_proxies.append(perim / math.sqrt(area))
        holes.append(has_enclosed_hole(sub))
        hsym = float(np.sum(sub & np.fliplr(sub))) / area
        vsym = float(np.sum(sub & np.flipud(sub))) / area
        hsyms.append(hsym)
        vsyms.append(vsym)
        thicks.append(area / perim)
        bhs.append(float(bh))
        bws.append(float(bw))

    # Block A: Shape-intrinsic only (scale/density-free: aspect, solidity, circularity, curvature, holes, symmetry + internal std)
    shape_feats = [
        float(np.mean(aspects)), float(np.std(aspects)),
        float(np.mean(sols)), float(np.std(sols)),
        float(np.mean(circs)), float(np.std(circs)),
        float(np.mean(curv_proxies)), float(np.std(curv_proxies)),
        float(np.mean(holes)),
        float(np.mean(hsyms)), float(np.mean(vsyms)),
    ]
    # Block B: Calligraphy / stroke thickness & glyph scale + variation
    callig_feats = [
        float(np.mean(thicks)), float(np.std(thicks)),
        float(np.mean(bhs)), float(np.std(bhs)),
        float(np.mean(bws)), float(np.std(bws)),
    ]
    # Block C: Spatial / writing density
    spatial_feats = [
        len(writing_comps) / float(len(small_raw)),
        math.log(len(writing_comps) + 1.0),
        float(np.mean(text_band)),
    ]

    return {
        "A_shape": shape_feats,
        "B_callig": callig_feats,
        "C_spatial": spatial_feats,
        "summary_metrics": {
            "aspect": round(float(np.mean(aspects)), 4),
            "solidity": round(float(np.mean(sols)), 4),
            "circularity": round(float(np.mean(circs)), 4),
            "curvature": round(float(np.mean(curv_proxies)), 4),
            "hole_frac": round(float(np.mean(holes)), 4),
            "h_sym": round(float(np.mean(hsyms)), 4),
            "v_sym": round(float(np.mean(vsyms)), 4),
            "thickness": round(float(np.mean(thicks)), 4),
            "glyph_h": round(float(np.mean(bhs)), 2),
        },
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


def eval_cv(rows, feat_fn, group_key="folio", k=5):
    groups = sorted({r[group_key] for r in rows})
    random.seed(42)
    random.shuffle(groups)
    folds = [set(groups[i::k]) for i in range(k)]
    trues, preds, clss = [], [], []
    for fset in folds:
        tr = [r for r in rows if r[group_key] not in fset]
        te = [r for r in rows if r[group_key] in fset]
        X_tr, X_te = standardize_fit_apply([feat_fn(r) for r in tr], [feat_fn(r) for r in te])
        cnt = Counter(r["true_class"] for r in tr)
        W_s = [1.0 / cnt[r["true_class"]] for r in tr]
        w = train_ridge(X_tr, [r["true_ord"] for r in tr], W_s)
        for r, x in zip(te, X_te):
            sc = sum(wi * xi for wi, xi in zip(w, x + [1.0]))
            trues.append(r["true_ord"])
            preds.append(sc)
            clss.append(r["true_class"])
    c0 = [p for c, p in zip(clss, preds) if c == 0]
    c2 = [p for c, p in zip(clss, preds) if c == 2]
    return {"n": len(preds), "rho": spearman(trues, preds), "AUC": roc_auc(c2, c0)}


def eval_leave_hand(rows, feat_fn, target_h):
    tr = [r for r in rows if r["H"] != target_h]
    te = [r for r in rows if r["H"] == target_h]
    X_tr, X_te = standardize_fit_apply([feat_fn(r) for r in tr], [feat_fn(r) for r in te])
    cnt = Counter(r["true_class"] for r in tr)
    W_s = [1.0 / cnt[r["true_class"]] for r in tr]
    w = train_ridge(X_tr, [r["true_ord"] for r in tr], W_s)
    trues, preds, clss = [], [], []
    for r, x in zip(te, X_te):
        sc = sum(wi * xi for wi, xi in zip(w, x + [1.0]))
        trues.append(r["true_ord"])
        preds.append(sc)
        clss.append(r["true_class"])
    c0 = [p for c, p in zip(clss, preds) if c == 0]
    c2 = [p for c, p in zip(clss, preds) if c == 2]
    return {
        "n": len(preds),
        "rho": spearman(trues, preds),
        "AUC": roc_auc(c2, c0),
        "mean_c0": round(sum(c0) / len(c0), 4) if c0 else None,
        "mean_c2": round(sum(c2) / len(c2), 4) if c2 else None,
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
        gf = extract_glyph_features(doc, pno)
        if gf is not None:
            m = folio_meta[fol]
            rows.append({
                "folio": fol,
                "Q": m["Q"],
                "H": m["H"],
                "true_ord": m["true_ord_mean"],
                "true_class": m["true_class"],
                **gf,
            })

    # 1. Compare intrinsic glyph metrics across classes (global & within Hand 4 / Hand 1 / Hand 2)
    def mean_metrics(sub):
        if not sub:
            return None
        keys = list(rows[0]["summary_metrics"].keys())
        return {k: round(sum(r["summary_metrics"][k] for r in sub) / len(sub), 4) for k in keys}

    class_profiles = {
        "global_class0_prose": mean_metrics([r for r in rows if r["true_class"] == 0]),
        "global_class1_mixed": mean_metrics([r for r in rows if r["true_class"] == 1]),
        "global_class2_diag": mean_metrics([r for r in rows if r["true_class"] == 2]),
        "H4_class1_mixed": mean_metrics([r for r in rows if r["H"] == "4" and r["true_class"] == 1]),
        "H4_class2_diag": mean_metrics([r for r in rows if r["H"] == "4" and r["true_class"] == 2]),
        "H2_class0_prose": mean_metrics([r for r in rows if r["H"] == "2" and r["true_class"] == 0]),
        "H2_class1_mixed": mean_metrics([r for r in rows if r["H"] == "2" and r["true_class"] == 1]),
        "H2_class2_diag": mean_metrics([r for r in rows if r["H"] == "2" and r["true_class"] == 2]),
    }

    blocks = {
        "A_Shape_Intrinsic_Only": lambda r: r["A_shape"],
        "B_Calligraphy_Thickness_Size": lambda r: r["B_callig"],
        "C_Spatial_Density_Only": lambda r: r["C_spatial"],
        "AB_Shape_Plus_Calligraphy": lambda r: r["A_shape"] + r["B_callig"],
        "ABC_All_Glyph_Visual": lambda r: r["A_shape"] + r["B_callig"] + r["C_spatial"],
    }

    lfo_res = {k: eval_cv(rows, fn, "folio", 5) for k, fn in blocks.items()}
    lqo_res = {k: eval_cv(rows, fn, "Q", 6) for k, fn in blocks.items()}
    lh4_res = {k: eval_leave_hand(rows, fn, "4") for k, fn in blocks.items()}
    lh1_res = {k: eval_leave_hand(rows, fn, "1") for k, fn in blocks.items()}

    out = {
        "n_folios": len(rows),
        "class_glyph_profiles": class_profiles,
        "Leave_Folios_Out": lfo_res,
        "Leave_Quires_Out": lqo_res,
        "Leave_Hand_4_Out": lh4_res,
        "Leave_Hand_1_Out": lh1_res,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"=== MODULE 3F: GLYPH-LEVEL VISUAL AUDIT (N = {len(rows)} folios) ===")
    print("  [Intrinsic Glyph Profiles]:")
    for k, v in class_profiles.items():
        print(f"    {k:22s}: {v}")
    print("  [Leave-Folios-Out]:")
    for k, v in lfo_res.items():
        print(f"    {k:30s}: {v}")
    print("  [Leave-Quires-Out]:")
    for k, v in lqo_res.items():
        print(f"    {k:30s}: {v}")
    print("  [Leave-Hand-4-Out]:")
    for k, v in lh4_res.items():
        print(f"    {k:30s}: {v}")


if __name__ == "__main__":
    main()
