import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod2b_geometry_controls.json"


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path):
    headers = {}
    records = []  # (folio, H, I, geom_class, token)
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
                meta = headers.get(fol, {})
                h = meta.get("H", "?")
                i_sec = meta.get("I", "?")
                for t in toks:
                    records.append((fol, h, i_sec, g, t))
    return records


def stats(toks):
    n = len(toks)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "mean_len": round(sum(len(t) for t in toks) / n, 2),
        "ttr": round(len(set(toks)) / n, 3),
        "q_pct": round(100 * sum(1 for t in toks if t.startswith("q")) / n, 2),
        "ary_aly_oly_pct": round(100 * sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n, 2),
        "no_chsh_pct": round(100 * sum(1 for t in toks if "ch" not in t and "sh" not in t) / n, 2),
        "single_char_pct": round(100 * sum(1 for t in toks if len(t) == 1) / n, 2),
    }


def extract_features(w):
    return {
        "len_1": len(w) == 1,
        "len_2_3": 2 <= len(w) <= 3,
        "len_4_5": 4 <= len(w) <= 5,
        "len_6p": len(w) >= 6,
        "start_q": w.startswith("q"),
        "start_o": w.startswith("o"),
        "start_y": w.startswith("y"),
        "start_d": w.startswith("d"),
        "start_s": w.startswith("s"),
        "start_c": w.startswith("c"),
        "has_chsh": ("ch" in w or "sh" in w),
        "end_y": w.endswith("y"),
        "end_dy": w.endswith("dy"),
        "end_ary_aly_oly": w.endswith(("ary", "aly", "oly")),
        "end_in": w.endswith("in"),
        "end_ol_al": w.endswith(("ol", "al")),
        "end_or_ar": w.endswith(("or", "ar")),
    }


def train_nb(train_items, classes):
    # Bernoulli Naive Bayes over binary features
    class_counts = Counter(c for _, c in train_items)
    feat_counts = {c: Counter() for c in classes}
    for w, c in train_items:
        feats = extract_features(w)
        for fk, fv in feats.items():
            if fv:
                feat_counts[c][fk] += 1
    total = sum(class_counts.values())
    feat_keys = list(extract_features("qokal").keys())
    model = {}
    for c in classes:
        nc = class_counts[c]
        log_prior = math.log((nc + 1) / (total + len(classes)))
        probs = {}
        for fk in feat_keys:
            p = (feat_counts[c][fk] + 1.0) / (nc + 2.0)
            probs[fk] = (math.log(p), math.log(1.0 - p))
        model[c] = (log_prior, probs)
    return model


def predict_nb(model, w):
    feats = extract_features(w)
    best_c = None
    best_lp = -1e18
    scores = {}
    for c, (lp, probs) in model.items():
        s = lp
        for fk, fv in feats.items():
            s += probs[fk][0] if fv else probs[fk][1]
        scores[c] = s
        if s > best_lp:
            best_lp = s
            best_c = c
    return best_c, scores


def main():
    random.seed(42)
    records = parse_zl(ZL_PATH)
    corpus_freq = Counter(t for _, _, _, _, t in records)

    by_geom = defaultdict(list)
    by_geom_h4 = defaultdict(list)
    for fol, h, i_sec, g, t in records:
        by_geom[g].append(t)
        if h == "4":
            by_geom_h4[g].append(t)

    # --- 1. Control by Hand (Hand 4 only) ---
    test1_h4 = {g: stats(by_geom_h4[g]) for g in ("P", "R", "C", "L")}

    # --- 2. Control by Length (1,000 equal-size subsamples of N=300 tokens) ---
    N_SAMP = 300
    ITERS = 1000
    test2_length = {}
    for label, pool_dict in [("All_Hands", by_geom), ("Hand_4_only", by_geom_h4)]:
        test2_length[label] = {}
        for g in ("P", "R", "C", "L"):
            pool = pool_dict[g]
            if len(pool) < N_SAMP:
                # If Hand 4 P/R/C/L is slightly <300, use min(250, len(pool))
                continue
            ttrs, lens, qs, arys, nochs = [], [], [], [], []
            for _ in range(ITERS):
                samp = random.sample(pool, N_SAMP)
                st = stats(samp)
                ttrs.append(st["ttr"])
                lens.append(st["mean_len"])
                qs.append(st["q_pct"])
                arys.append(st["ary_aly_oly_pct"])
                nochs.append(st["no_chsh_pct"])
            def summarize(arr):
                arr_s = sorted(arr)
                return {
                    "mean": round(sum(arr) / len(arr), 3),
                    "ci95": [round(arr_s[25], 3), round(arr_s[974], 3)],
                }
            test2_length[label][g] = {
                "n_pool": len(pool),
                "n_draw": N_SAMP,
                "ttr": summarize(ttrs),
                "mean_len": summarize(lens),
                "q_pct": summarize(qs),
                "ary_aly_oly_pct": summarize(arys),
                "no_chsh_pct": summarize(nochs),
            }

    # --- 3. Control by Frequency (Unique types & frequency tiers) ---
    test3_freq = {"unique_types": {}, "by_freq_tier": {}}
    for g in ("P", "R", "C", "L"):
        utypes = sorted(set(by_geom[g]))
        test3_freq["unique_types"][g] = stats(utypes)
        test3_freq["by_freq_tier"][g] = {
            "rare_1_2": stats([t for t in by_geom[g] if corpus_freq[t] <= 2]),
            "mid_3_20": stats([t for t in by_geom[g] if 3 <= corpus_freq[t] <= 20]),
            "high_gt20": stats([t for t in by_geom[g] if corpus_freq[t] > 20]),
        }

    # --- 4. Cross-Prediction (5-fold CV Naive Bayes on balanced classes) ---
    # 4A: 4-way balanced (N=350 per class from P, R, C, L)
    # 4B: Binary balanced (Prose P vs Diagram R+C+L, N=1500 each)
    def run_cv(dataset, classes, k=5):
        data = list(dataset)
        random.shuffle(data)
        folds = [data[i::k] for i in range(k)]
        conf = {c: Counter() for c in classes}
        correct = 0
        total = 0
        for fi in range(k):
            test_set = folds[fi]
            train_set = [x for j in range(k) if j != fi for x in folds[j]]
            model = train_nb(train_set, classes)
            for w, true_c in test_set:
                pred_c, _ = predict_nb(model, w)
                conf[true_c][pred_c] += 1
                if pred_c == true_c:
                    correct += 1
                total += 1
        per_class = {}
        for c in classes:
            tp = conf[c][c]
            fn = sum(conf[c].values()) - tp
            fp = sum(conf[oc][c] for oc in classes if oc != c)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            per_class[c] = {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3), "pred_dist": dict(conf[c])}
        return {
            "accuracy": round(correct / total, 4),
            "chance_baseline": round(1.0 / len(classes), 4),
            "per_class": per_class,
        }

    ds_4way = [(w, g) for g in ("P", "R", "C", "L") for w in random.sample(by_geom[g], 350)]
    cv_4way = run_cv(ds_4way, ("P", "R", "C", "L"))

    diag_all = by_geom["R"] + by_geom["C"] + by_geom["L"]
    ds_bin = [(w, "P") for w in random.sample(by_geom["P"], 1500)] + [(w, "DIAG") for w in random.sample(diag_all, 1500)]
    cv_bin = run_cv(ds_bin, ("P", "DIAG"))

    # Also 4-way inside Hand 4 (min class size in Hand 4)
    min_h4 = min(len(by_geom_h4[g]) for g in ("P", "R", "C", "L"))
    ds_h4_4way = [(w, g) for g in ("P", "R", "C", "L") for w in random.sample(by_geom_h4[g], min_h4)]
    cv_h4_4way = run_cv(ds_h4_4way, ("P", "R", "C", "L"))

    out = {
        "test1_hand4_only": test1_h4,
        "test2_equal_length_N300": test2_length,
        "test3_frequency_control": test3_freq,
        "test4_cross_prediction": {
            "4way_balanced_N350": cv_4way,
            "binary_P_vs_DIAG_N1500": cv_bin,
            "hand4_4way_balanced": {"n_per_class": min_h4, **cv_h4_4way},
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== TEST 1: HAND 4 ONLY (SAME SCRIBE!) ===")
    for g in ("P", "R", "C", "L"):
        print(f"  H4 {g}: {test1_h4[g]}")

    print("\n=== TEST 2: EQUAL SAMPLE SIZE (N=300, 1000 draws) ===")
    for g in ("P", "R", "C", "L"):
        d = test2_length["All_Hands"][g]
        print(f"  {g}: TTR={d['ttr']['mean']} {d['ttr']['ci95']} | q-={d['q_pct']['mean']}% | ary={d['ary_aly_oly_pct']['mean']}% | no_chsh={d['no_chsh_pct']['mean']}%")

    print("\n=== TEST 3: FREQUENCY CONTROL (UNIQUE TYPES & RARE TIER <=2) ===")
    for g in ("P", "R", "C", "L"):
        u = test3_freq["unique_types"][g]
        r = test3_freq["by_freq_tier"][g]["rare_1_2"]
        h = test3_freq["by_freq_tier"][g]["high_gt20"]
        print(f"  {g} unique (n={u['n']:4d}): q-={u['q_pct']:5.2f}%, ary={u['ary_aly_oly_pct']:4.2f}%, no_chsh={u['no_chsh_pct']:5.2f}%")
        print(f"    rare<=2 (n={r['n']:4d}): q-={r['q_pct']:5.2f}%, ary={r['ary_aly_oly_pct']:4.2f}%, no_chsh={r['no_chsh_pct']:5.2f}% | high>20 (n={h['n']:5d}): q-={h['q_pct']:5.2f}%, ary={h['ary_aly_oly_pct']:4.2f}%, no_chsh={h['no_chsh_pct']:5.2f}%")

    print("\n=== TEST 4: CROSS-PREDICTION (5-FOLD CV, NO GEOMETRY INFO) ===")
    print(f"  4-way (P/R/C/L, chance=0.25): acc={cv_4way['accuracy']} | per_class F1={{k: v['f1'] for k, v in cv_4way['per_class'].items()}}")
    for c, info in cv_4way["per_class"].items():
        print(f"    true {c}: {info}")
    print(f"  Binary (P vs DIAG, chance=0.50): acc={cv_bin['accuracy']} | per_class F1={{k: v['f1'] for k, v in cv_bin['per_class'].items()}}")
    print(f"  Hand4 4-way (n={min_h4}/class, chance=0.25): acc={cv_h4_4way['accuracy']} | per_class F1={{k: v['f1'] for k, v in cv_h4_4way['per_class'].items()}}")


if __name__ == "__main__":
    main()
