import json
import math
import random
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod3_generalization.json"


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path):
    headers = {}
    loci = []  # list of dicts: folio, Q, H, I, locus_group, geom_class, tokens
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
    for (fol, lt, g), toks in folio_groups.items():
        meta = headers.get(fol, {})
        loci.append({
            "folio": fol,
            "Q": meta.get("Q", "?"),
            "H": meta.get("H", "?"),
            "I": meta.get("I", "?"),
            "locus": lt,
            "geom": g,
            "tokens": toks,
        })
    return loci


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


def train_nb_balanced(train_loci, classes, max_per_class=2000):
    # Sample balanced token sets per class from training loci
    by_c = defaultdict(list)
    for loc in train_loci:
        if loc["geom"] in classes:
            by_c[loc["geom"]].extend(loc["tokens"])
    train_items = []
    n_cap = min(max_per_class, min(len(by_c[c]) for c in classes))
    for c in classes:
        toks = random.sample(by_c[c], n_cap) if len(by_c[c]) > n_cap else by_c[c]
        for t in toks:
            train_items.append((t, c))

    class_counts = Counter(c for _, c in train_items)
    feat_counts = {c: Counter() for c in classes}
    for w, c in train_items:
        for fk, fv in extract_features(w).items():
            if fv:
                feat_counts[c][fk] += 1
    total = sum(class_counts.values())
    feat_keys = list(extract_features("qokal").keys())
    model = {}
    for c in classes:
        nc = class_counts[c]
        lp = math.log((nc + 1) / (total + len(classes)))
        probs = {}
        for fk in feat_keys:
            p = (feat_counts[c][fk] + 1.0) / (nc + 2.0)
            probs[fk] = (math.log(p), math.log(1.0 - p))
        model[c] = (lp, probs)
    return model


def score_token(model, w):
    feats = extract_features(w)
    scores = {}
    for c, (lp, probs) in model.items():
        s = lp
        for fk, fv in feats.items():
            s += probs[fk][0] if fv else probs[fk][1]
        scores[c] = s
    return scores


def score_locus_pl_axis(model_pl, toks):
    # Mean log-odds per token: > 0 means more L-like, < 0 means more P-like
    tot = 0.0
    for w in toks:
        sc = score_token(model_pl, w)
        tot += (sc["L"] - sc["P"])
    return tot / len(toks)


def evaluate_loci(model_pl, test_loci, min_toks=5):
    by_g = defaultdict(list)
    for loc in test_loci:
        if len(loc["tokens"]) >= min_toks:
            s = score_locus_pl_axis(model_pl, loc["tokens"])
            by_g[loc["geom"]].append(s)
    summary = {}
    for g in ("P", "R", "C", "L"):
        vals = by_g.get(g, [])
        if vals:
            summary[g] = {
                "n_loci": len(vals),
                "mean_PL_score": round(sum(vals) / len(vals), 4),
                "pct_L_side_gt0": round(100 * sum(1 for v in vals if v > 0) / len(vals), 1),
            }
    return summary


def main():
    random.seed(42)
    loci = parse_zl(ZL_PATH)
    all_folios = sorted({x["folio"] for x in loci})

    # --- Exp 3.1: Leave-Folios-Out (5-fold GroupKFold by folio) ---
    fol_shuf = list(all_folios)
    random.shuffle(fol_shuf)
    folds = [set(fol_shuf[i::5]) for i in range(5)]

    lfo_locus_scores = defaultdict(list)
    lfo_bin_correct = 0
    lfo_bin_total = 0
    lfo_tok_bin_correct = 0
    lfo_tok_bin_total = 0
    for fset in folds:
        tr = [x for x in loci if x["folio"] not in fset]
        te = [x for x in loci if x["folio"] in fset]
        m_pl = train_nb_balanced(tr, ("P", "L"))
        for loc in te:
            if len(loc["tokens"]) >= 5:
                sc = score_locus_pl_axis(m_pl, loc["tokens"])
                lfo_locus_scores[loc["geom"]].append(sc)
                if loc["geom"] in ("P", "L"):
                    pred = "L" if sc > 0 else "P"
                    if pred == loc["geom"]:
                        lfo_bin_correct += 1
                    lfo_bin_total += 1
            if loc["geom"] in ("P", "L"):
                for w in loc["tokens"]:
                    s = score_token(m_pl, w)
                    pred = "L" if s["L"] > s["P"] else "P"
                    if pred == loc["geom"]:
                        lfo_tok_bin_correct += 1
                    lfo_tok_bin_total += 1

    exp31 = {
        "locus_P_vs_L_accuracy": round(lfo_bin_correct / lfo_bin_total, 4),
        "locus_P_vs_L_n": lfo_bin_total,
        "token_P_vs_L_accuracy": round(lfo_tok_bin_correct / lfo_tok_bin_total, 4),
        "token_P_vs_L_n": lfo_tok_bin_total,
        "continuum_PL_by_geom": {
            g: {
                "n_loci": len(lfo_locus_scores[g]),
                "mean_PL_score": round(sum(lfo_locus_scores[g]) / len(lfo_locus_scores[g]), 4),
                "pct_L_side_gt0": round(100 * sum(1 for v in lfo_locus_scores[g] if v > 0) / len(lfo_locus_scores[g]), 1),
            }
            for g in ("P", "R", "C", "L")
        },
    }

    # --- Exp 3.2: Leave-One-Hand-Out (exclude Hand 4, Hand 2, Hand 1) ---
    exp32 = {}
    for target_h in ("4", "2", "1"):
        tr = [x for x in loci if x["H"] != target_h]
        te = [x for x in loci if x["H"] == target_h]
        m_pl = train_nb_balanced(tr, ("P", "L"))
        ev = evaluate_loci(m_pl, te, min_toks=5)
        # Also check f57v specifically when Hand 1 is excluded
        extra = {}
        if target_h == "1":
            f57v_loci = [x for x in te if x["folio"] == "f57v"]
            extra["f57v_loci"] = [
                {"locus": x["locus"], "geom": x["geom"], "n": len(x["tokens"]), "PL_score": round(score_locus_pl_axis(m_pl, x["tokens"]), 4)}
                for x in f57v_loci
            ]
        exp32[f"exclude_Hand_{target_h}"] = {"continuum_PL": ev, **extra}

    # --- Exp 3.3: Leave-One-Diagram-Family-Out (exclude Z, A, C) ---
    exp33 = {}
    for fam in ("Z", "A", "C"):
        tr = [x for x in loci if x["I"] != fam]
        te = [x for x in loci if x["I"] == fam]
        m_pl = train_nb_balanced(tr, ("P", "L"))
        ev = evaluate_loci(m_pl, te, min_toks=5)
        exp33[f"exclude_Family_{fam}"] = ev

    out = {
        "exp3_1_leave_folios_out": exp31,
        "exp3_2_leave_hand_out": exp32,
        "exp3_3_leave_family_out": exp33,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== EXP 3.1: LEAVE-FOLIOS-OUT (5-FOLD BY FOLIO) ===")
    print(f"  Locus-level P vs L acc: {exp31['locus_P_vs_L_accuracy']} (n={exp31['locus_P_vs_L_n']})")
    print(f"  Token-level P vs L acc: {exp31['token_P_vs_L_accuracy']} (n={exp31['token_P_vs_L_n']})")
    print("  Continuum P-R-C-L (mean log-odds L vs P):")
    for g, st in exp31["continuum_PL_by_geom"].items():
        print(f"    {g}: {st}")

    print("\n=== EXP 3.2: LEAVE-ONE-HAND-OUT ===")
    for k, v in exp32.items():
        print(f"  {k}: {v['continuum_PL']}")
        if "f57v_loci" in v:
            print(f"    f57v detail: {v['f57v_loci']}")

    print("\n=== EXP 3.3: LEAVE-ONE-FAMILY-OUT ===")
    for k, v in exp33.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
