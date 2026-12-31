import gzip
import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
COMP_GZ = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3f1_data/mod3f1_components.jsonl.gz"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod4_variance_decomposition.json"


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl_loci(path):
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
    folio_tokens = defaultdict(list)
    for (fol, lt, g), toks in folio_groups.items():
        folio_tokens[fol].extend(toks)
        meta = headers.get(fol, {})
        if len(toks) >= 5 and meta.get("H", "?") in ("1", "2", "3", "4", "5"):
            n = len(toks)
            loci.append({
                "folio": fol,
                "H": meta["H"],
                "geom": g,
                "start_q": sum(1 for t in toks if t.startswith("q")) / n,
                "has_chsh": sum(1 for t in toks if ("ch" in t or "sh" in t)) / n,
                "end_ary": sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n,
                "len_1": sum(1 for t in toks if len(t) == 1) / n,
                "mean_len": sum(len(t) for t in toks) / n,
            })
    folio_eva = {}
    for fol, toks in folio_tokens.items():
        n = len(toks)
        if n >= 5:
            folio_eva[fol] = [
                sum(1 for t in toks if t.startswith("q")) / n,
                sum(1 for t in toks if ("ch" in t or "sh" in t)) / n,
                sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n,
                sum(1 for t in toks if len(t) == 1) / n,
                sum(len(t) for t in toks) / n,
                sum(1 for t in toks if t.startswith("o")) / n,
                sum(1 for t in toks if t.startswith("y")) / n,
                sum(1 for t in toks if t.endswith("y")) / n,
                sum(1 for t in toks if t.endswith("dy")) / n,
            ]
    return loci, folio_eva


def fit_ridge(X, Y, l2=1.0):
    d = len(X[0]) + 1
    XtX = [[0.0] * d for _ in range(d)]
    Xty = [0.0] * d
    for x, y in zip(X, Y):
        fv = list(x) + [1.0]
        for i in range(d):
            Xty[i] += fv[i] * y
            for j in range(d):
                XtX[i][j] += fv[i] * fv[j]
    for i in range(d - 1):
        XtX[i][i] += l2
    aug = [XtX[i][:] + [Xty[i]] for i in range(d)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        if abs(div) < 1e-12:
            div = 1e-12
        for j in range(col, d + 1):
            aug[col][j] /= div
        for r in range(d):
            if r != col:
                fac = aug[r][col]
                for j in range(col, d + 1):
                    aug[r][j] -= fac * aug[col][j]
    return [aug[i][d] for i in range(d)]


def cv_r2_by_folio(items, x_fn, y_fn, k=5):
    fols = sorted({it["folio"] for it in items})
    random.seed(42)
    random.shuffle(fols)
    folds = [set(fols[i::k]) for i in range(k)]
    y_true, y_pred = [], []
    for fset in folds:
        tr = [it for it in items if it["folio"] not in fset]
        te = [it for it in items if it["folio"] in fset]
        X_tr = [x_fn(it) for it in tr]
        Y_tr = [y_fn(it) for it in tr]
        w = fit_ridge(X_tr, Y_tr, l2=1.0)
        for it in te:
            fv = x_fn(it) + [1.0]
            y_true.append(y_fn(it))
            y_pred.append(sum(wi * xi for wi, xi in zip(w, fv)))
    my = sum(y_true) / len(y_true)
    ss_tot = sum((y - my) ** 2 for y in y_true)
    ss_res = sum((y - p) ** 2 for y, p in zip(y_true, y_pred))
    return round(1.0 - ss_res / ss_tot, 4) if ss_tot > 0 else 0.0


def one_hot(val, cats):
    return [1.0 if val == c else 0.0 for c in cats]


def main():
    loci, folio_eva = parse_zl_loci(ZL_PATH)

    # Load visual components and aggregate hierarchically per folio
    by_fol_comps = defaultdict(list)
    with gzip.open(COMP_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            by_fol_comps[c["folio"]].append(c)

    vis_folios = []
    vis_metrics = ["solidity", "h_sym", "v_sym", "circularity", "hole", "thickness", "bh"]
    for fol, clist in sorted(by_fol_comps.items()):
        h = clist[0]["H"]
        if h not in ("1", "2", "3", "4", "5") or fol not in folio_eva:
            continue
        row = {
            "folio": fol,
            "H": h,
            "Q": clist[0]["Q"],
            "cls": str(clist[0]["true_class"]),
            "eva_vec": folio_eva[fol],
        }
        for m in vis_metrics:
            row[m] = sum(c[m] for c in clist) / len(clist)
        vis_folios.append(row)

    HANDS = ("1", "2", "3", "4", "5")
    GEOMS = ("P", "C", "R", "L")
    CLASSES = ("0", "1", "2")

    # --- 4A: Variance Partitioning (Hand vs Graphic Function) ---
    eva_targets = ["start_q", "has_chsh", "end_ary", "len_1", "mean_len"]
    part_4A_eva = {}
    for tgt in eva_targets:
        r2_h = cv_r2_by_folio(loci, lambda x: one_hot(x["H"], HANDS), lambda x: x[tgt])
        r2_f = cv_r2_by_folio(loci, lambda x: one_hot(x["geom"], GEOMS), lambda x: x[tgt])
        r2_b = cv_r2_by_folio(loci, lambda x: one_hot(x["H"], HANDS) + one_hot(x["geom"], GEOMS), lambda x: x[tgt])
        part_4A_eva[tgt] = {
            "R2_Hand_only": r2_h,
            "R2_Function_only": r2_f,
            "R2_Hand_plus_Function": r2_b,
            "Unique_Function_given_Hand": round(r2_b - r2_h, 4),
            "Unique_Hand_given_Function": round(r2_b - r2_f, 4),
            "Shared_Confounded": round(r2_h + r2_f - r2_b, 4),
        }

    part_4A_vis = {}
    for tgt in vis_metrics:
        r2_h = cv_r2_by_folio(vis_folios, lambda x: one_hot(x["H"], HANDS), lambda x: x[tgt])
        r2_f = cv_r2_by_folio(vis_folios, lambda x: one_hot(x["cls"], CLASSES), lambda x: x[tgt])
        r2_b = cv_r2_by_folio(vis_folios, lambda x: one_hot(x["H"], HANDS) + one_hot(x["cls"], CLASSES), lambda x: x[tgt])
        part_4A_vis[tgt] = {
            "R2_Hand_only": r2_h,
            "R2_Function_only": r2_f,
            "R2_Hand_plus_Function": r2_b,
            "Unique_Function_given_Hand": round(r2_b - r2_h, 4),
            "Unique_Hand_given_Function": round(r2_b - r2_f, 4),
            "Shared_Confounded": round(r2_h + r2_f - r2_b, 4),
        }

    # --- 4B: Same Function (Pure Prose cls=0) across Hands vs Same Hand (H=1, H=2) across Functions ---
    def group_summary(sub):
        if not sub:
            return None
        return {
            "n_folios": len(sub),
            **{m: round(sum(r[m] for r in sub) / len(sub), 4) for m in ("solidity", "h_sym", "v_sym", "circularity", "hole", "thickness", "bh")},
        }

    prose_by_hand = {f"Prose_H{h}": group_summary([r for r in vis_folios if r["cls"] == "0" and r["H"] == h]) for h in ("1", "2", "3", "5")}
    within_hand_func = {
        "H1_Prose_0": group_summary([r for r in vis_folios if r["H"] == "1" and r["cls"] == "0"]),
        "H1_Mixed_1": group_summary([r for r in vis_folios if r["H"] == "1" and r["cls"] == "1"]),
        "H1_Diag_2": group_summary([r for r in vis_folios if r["H"] == "1" and r["cls"] == "2"]),
        "H2_Prose_0": group_summary([r for r in vis_folios if r["H"] == "2" and r["cls"] == "0"]),
        "H2_Mixed_1": group_summary([r for r in vis_folios if r["H"] == "2" and r["cls"] == "1"]),
    }

    # --- 4C: Residual Test (Does Graphic Function add variance to Visual Shape AFTER controlling EVA + Hand?) ---
    res_4C = {}
    for tgt in ("solidity", "h_sym", "v_sym", "circularity", "hole", "thickness"):
        r2_eva = cv_r2_by_folio(vis_folios, lambda x: x["eva_vec"], lambda x: x[tgt])
        r2_eva_hand = cv_r2_by_folio(vis_folios, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS), lambda x: x[tgt])
        r2_all = cv_r2_by_folio(vis_folios, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS) + one_hot(x["cls"], CLASSES), lambda x: x[tgt])
        res_4C[tgt] = {
            "R2_EVA_only": r2_eva,
            "R2_EVA_plus_Hand": r2_eva_hand,
            "R2_EVA_plus_Hand_plus_Func": r2_all,
            "Unique_Func_given_EVA_Hand": round(r2_all - r2_eva_hand, 4),
        }

    out = {
        "4A_variance_partition_EVA_loci": part_4A_eva,
        "4A_variance_partition_Visual_folios": part_4A_vis,
        "4B_same_function_prose_across_hands": prose_by_hand,
        "4B_same_hand_across_functions": within_hand_func,
        "4C_residual_function_after_EVA_and_Hand": res_4C,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== 4A: VARIANCE PARTITIONING — EVA LOCI (N =", len(loci), ") ===")
    for k, v in part_4A_eva.items():
        print(f"  {k:10s}: R2_H={v['R2_Hand_only']:+.4f}, R2_F={v['R2_Function_only']:+.4f}, R2_Both={v['R2_Hand_plus_Function']:+.4f} | Unique_F={v['Unique_Function_given_Hand']:+.4f}, Unique_H={v['Unique_Hand_given_Function']:+.4f}, Shared={v['Shared_Confounded']:+.4f}")

    print("\n=== 4A: VARIANCE PARTITIONING — VISUAL GLYPHS (N =", len(vis_folios), "folios) ===")
    for k, v in part_4A_vis.items():
        print(f"  {k:11s}: R2_H={v['R2_Hand_only']:+.4f}, R2_F={v['R2_Function_only']:+.4f}, R2_Both={v['R2_Hand_plus_Function']:+.4f} | Unique_F={v['Unique_Function_given_Hand']:+.4f}, Unique_H={v['Unique_Hand_given_Function']:+.4f}, Shared={v['Shared_Confounded']:+.4f}")

    print("\n=== 4B: SAME FUNCTION (PROSE) ACROSS HANDS VS SAME HAND ACROSS FUNCTIONS ===")
    for k, v in prose_by_hand.items():
        print(f"  {k:10s}: {v}")
    for k, v in within_hand_func.items():
        print(f"  {k:10s}: {v}")

    print("\n=== 4C: RESIDUAL OF GRAPHIC FUNCTION AFTER EVA + HAND ===")
    for k, v in res_4C.items():
        print(f"  {k:11s}: {v}")


if __name__ == "__main__":
    main()
