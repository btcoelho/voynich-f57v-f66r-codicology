import gzip
import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
COMP_GZ = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3f1_data/mod3f1_components.jsonl.gz"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod4b_audit.json"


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
                "Q": meta.get("Q", "?"),
                "H": meta["H"],
                "geom": g,
                "start_q": sum(1 for t in toks if t.startswith("q")) / n,
                "has_chsh": sum(1 for t in toks if ("ch" in t or "sh" in t)) / n,
                "end_ary": sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n,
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


def cv_preds(items, x_fn, y_fn, group_key="folio", k=5):
    groups = sorted({it[group_key] for it in items})
    random.seed(42)
    random.shuffle(groups)
    folds = [set(groups[i::k]) for i in range(k)]
    preds = []  # (folio, Q, y_true, y_pred)
    for fset in folds:
        tr = [it for it in items if it[group_key] not in fset]
        te = [it for it in items if it[group_key] in fset]
        if not tr or not te:
            continue
        w = fit_ridge([x_fn(it) for it in tr], [y_fn(it) for it in tr], l2=1.0)
        for it in te:
            fv = x_fn(it) + [1.0]
            yp = sum(wi * xi for wi, xi in zip(w, fv))
            preds.append((it["folio"], it["Q"], y_fn(it), yp))
    return preds


def r2_from_pairs(pairs):
    ys = [p[0] for p in pairs]
    ps = [p[1] for p in pairs]
    my = sum(ys) / len(ys)
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - p) ** 2 for y, p in pairs)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def bootstrap_delta_r2(base_preds, full_preds, cluster_idx=1, iters=1000):
    # base_preds & full_preds aligned by item: (folio, Q, y_true, y_pred)
    by_cluster = defaultdict(list)
    for b, f in zip(base_preds, full_preds):
        by_cluster[b[cluster_idx]].append((b[2], b[3], f[3]))
    clusters = sorted(by_cluster.keys())
    nc = len(clusters)
    deltas = []
    random.seed(42)
    for _ in range(iters):
        samp = [random.choice(clusters) for _ in range(nc)]
        b_pairs = []
        f_pairs = []
        for cl in samp:
            for yt, pb, pf in by_cluster[cl]:
                b_pairs.append((yt, pb))
                f_pairs.append((yt, pf))
        deltas.append(r2_from_pairs(f_pairs) - r2_from_pairs(b_pairs))
    obs_delta = r2_from_pairs([(x[2], x[3]) for x in full_preds]) - r2_from_pairs([(x[2], x[3]) for x in base_preds])
    s = sorted(deltas)
    p_le_0 = sum(1 for d in deltas if d <= 0.0) / iters
    return {
        "obs_delta_R2": round(obs_delta, 4),
        "boot_mean": round(sum(deltas) / iters, 4),
        "ci95": [round(s[int(0.025 * iters)], 4), round(s[int(0.975 * iters)], 4)],
        "p_le_0": "< 0.001" if p_le_0 == 0.0 else round(p_le_0, 4),
    }


def one_hot(val, cats):
    return [1.0 if val == c else 0.0 for c in cats]


def main():
    loci, folio_eva = parse_zl_loci(ZL_PATH)
    by_fol_comps = defaultdict(list)
    with gzip.open(COMP_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            by_fol_comps[c["folio"]].append(c)

    vis_folios = []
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
        for m in ("solidity", "h_sym", "v_sym", "circularity", "hole"):
            row[m] = sum(c[m] for c in clist) / len(clist)
        vis_folios.append(row)

    HANDS = ("1", "2", "3", "4", "5")
    GEOMS = ("P", "C", "R", "L")
    CLASSES = ("0", "1", "2")

    # --- 1. Bootstrap CIs on Delta R2 (4C visual targets & 4A EVA targets) ---
    boot_4C = {}
    for tgt in ("solidity", "h_sym", "v_sym", "circularity", "hole"):
        p_base_lfo = cv_preds(vis_folios, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS), lambda x: x[tgt], "folio", 5)
        p_full_lfo = cv_preds(vis_folios, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS) + one_hot(x["cls"], CLASSES), lambda x: x[tgt], "folio", 5)
        p_base_lqo = cv_preds(vis_folios, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS), lambda x: x[tgt], "Q", 6)
        p_full_lqo = cv_preds(vis_folios, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS) + one_hot(x["cls"], CLASSES), lambda x: x[tgt], "Q", 6)
        boot_4C[tgt] = {
            "LFO_folio_boot": bootstrap_delta_r2(p_base_lfo, p_full_lfo, cluster_idx=0, iters=1000),
            "LQO_quire_boot": bootstrap_delta_r2(p_base_lqo, p_full_lqo, cluster_idx=1, iters=1000),
        }

    boot_4A = {}
    for tgt in ("start_q", "has_chsh", "end_ary"):
        p_base_lqo = cv_preds(loci, lambda x: one_hot(x["H"], HANDS), lambda x: x[tgt], "Q", 6)
        p_full_lqo = cv_preds(loci, lambda x: one_hot(x["H"], HANDS) + one_hot(x["geom"], GEOMS), lambda x: x[tgt], "Q", 6)
        boot_4A[tgt] = bootstrap_delta_r2(p_base_lqo, p_full_lqo, cluster_idx=1, iters=1000)

    # --- 2. Collinearity & Inverted Entry Order (4C) ---
    order_4C = {}
    for tgt in ("solidity", "h_sym", "v_sym", "circularity", "hole"):
        r2_all = r2_from_pairs([(p[2], p[3]) for p in cv_preds(vis_folios, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS) + one_hot(x["cls"], CLASSES), lambda x: x[tgt], "folio", 5)])
        r2_no_f = r2_from_pairs([(p[2], p[3]) for p in cv_preds(vis_folios, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS), lambda x: x[tgt], "folio", 5)])
        r2_no_e = r2_from_pairs([(p[2], p[3]) for p in cv_preds(vis_folios, lambda x: one_hot(x["H"], HANDS) + one_hot(x["cls"], CLASSES), lambda x: x[tgt], "folio", 5)])
        r2_no_h = r2_from_pairs([(p[2], p[3]) for p in cv_preds(vis_folios, lambda x: x["eva_vec"] + one_hot(x["cls"], CLASSES), lambda x: x[tgt], "folio", 5)])
        order_4C[tgt] = {
            "R2_all": round(r2_all, 4),
            "Unique_Func_given_EVA_Hand": round(r2_all - r2_no_f, 4),
            "Unique_EVA_given_Hand_Func": round(r2_all - r2_no_e, 4),
            "Unique_Hand_given_EVA_Func": round(r2_all - r2_no_h, 4),
        }

    # --- 3. Influential Folio / Quire Leverage Check ---
    # Leave-one-folio-out sensitivity on obs_delta_R2 for solidity and start_q
    p_b_sol = cv_preds(vis_folios, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS), lambda x: x["solidity"], "folio", 5)
    p_f_sol = cv_preds(vis_folios, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS) + one_hot(x["cls"], CLASSES), lambda x: x["solidity"], "folio", 5)
    fol_deltas_sol = []
    for drop_f in {p[0] for p in p_b_sol}:
        sub_b = [(p[2], p[3]) for p in p_b_sol if p[0] != drop_f]
        sub_f = [(p[2], p[3]) for p in p_f_sol if p[0] != drop_f]
        fol_deltas_sol.append((drop_f, round(r2_from_pairs(sub_f) - r2_from_pairs(sub_b), 4)))
    fol_deltas_sol.sort(key=lambda x: x[1])

    quire_deltas_q = []
    p_b_q = cv_preds(loci, lambda x: one_hot(x["H"], HANDS), lambda x: x["start_q"], "Q", 6)
    p_f_q = cv_preds(loci, lambda x: one_hot(x["H"], HANDS) + one_hot(x["geom"], GEOMS), lambda x: x["start_q"], "Q", 6)
    for drop_q in {p[1] for p in p_b_q}:
        sub_b = [(p[2], p[3]) for p in p_b_q if p[1] != drop_q]
        sub_f = [(p[2], p[3]) for p in p_f_q if p[1] != drop_q]
        quire_deltas_q.append((drop_q, round(r2_from_pairs(sub_f) - r2_from_pairs(sub_b), 4)))
    quire_deltas_q.sort(key=lambda x: x[1])

    # --- 4. Class Exclusion Sensitivity (drop P, C, R, L in 4A; drop 0, 1, 2 in 4C) ---
    drop_class_4A = {}
    for drop_g in GEOMS:
        sub = [x for x in loci if x["geom"] != drop_g]
        rem_g = tuple(g for g in GEOMS if g != drop_g)
        drop_class_4A[f"exclude_{drop_g}_n{len(sub)}"] = {}
        for tgt in ("start_q", "has_chsh", "end_ary"):
            rb = r2_from_pairs([(p[2], p[3]) for p in cv_preds(sub, lambda x: one_hot(x["H"], HANDS), lambda x: x[tgt], "folio", 5)])
            rf = r2_from_pairs([(p[2], p[3]) for p in cv_preds(sub, lambda x: one_hot(x["H"], HANDS) + one_hot(x["geom"], rem_g), lambda x: x[tgt], "folio", 5)])
            drop_class_4A[f"exclude_{drop_g}_n{len(sub)}"][tgt] = round(rf - rb, 4)

    drop_class_4C = {}
    for drop_c in CLASSES:
        sub = [x for x in vis_folios if x["cls"] != drop_c]
        rem_c = tuple(c for c in CLASSES if c != drop_c)
        drop_class_4C[f"exclude_cls{drop_c}_n{len(sub)}"] = {}
        for tgt in ("solidity", "h_sym", "hole"):
            rb = r2_from_pairs([(p[2], p[3]) for p in cv_preds(sub, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS), lambda x: x[tgt], "folio", 5)])
            rf = r2_from_pairs([(p[2], p[3]) for p in cv_preds(sub, lambda x: x["eva_vec"] + one_hot(x["H"], HANDS) + one_hot(x["cls"], rem_c), lambda x: x[tgt], "folio", 5)])
            drop_class_4C[f"exclude_cls{drop_c}_n{len(sub)}"][tgt] = round(rf - rb, 4)

    out = {
        "n_loci_4A": len(loci),
        "n_folios_4C": len(vis_folios),
        "1_bootstrap_delta_R2_4C": boot_4C,
        "1_bootstrap_delta_R2_4A_LQO": boot_4A,
        "2_collinearity_and_entry_order_4C": order_4C,
        "3_leverage_min_max": {
            "solidity_drop1folio_min_max": [fol_deltas_sol[0], fol_deltas_sol[-1]],
            "start_q_drop1quire_min_max": [quire_deltas_q[0], quire_deltas_q[-1]],
        },
        "4_class_exclusion_4A": drop_class_4A,
        "4_class_exclusion_4C": drop_class_4C,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== 1. BOOTSTRAP 95% CI ON DELTA R2 (4C: Func | EVA + Hand, N=175 folios) ===")
    for k, v in boot_4C.items():
        print(f"  {k:11s} LFO: {v['LFO_folio_boot']} | LQO: {v['LQO_quire_boot']}")
    print("=== 1B. BOOTSTRAP 95% CI ON DELTA R2 (4A: Func | Hand, LQO, N=307 loci) ===")
    for k, v in boot_4A.items():
        print(f"  {k:10s}: {v}")

    print("\n=== 2. ENTRY ORDER / UNIQUE CONTRIBUTIONS (4C) ===")
    for k, v in order_4C.items():
        print(f"  {k:11s}: {v}")

    print("\n=== 3. LEVERAGE (DROP 1 FOLIO / DROP 1 QUIRE MIN-MAX DELTA R2) ===")
    print(" ", out["3_leverage_min_max"])

    print("\n=== 4. CLASS EXCLUSION SENSITIVITY ===")
    print("  4A (EVA loci):")
    for k, v in drop_class_4A.items():
        print(f"    {k:18s}: {v}")
    print("  4C (Visual folios):")
    for k, v in drop_class_4C.items():
        print(f"    {k:18s}: {v}")


if __name__ == "__main__":
    main()
