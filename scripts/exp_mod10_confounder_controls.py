import json
import math
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod10_confounder_controls.json")


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    return w.replace("-", "").strip()


def parse_zl(path):
    headers = {}
    folios = defaultdict(list)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                headers[m_hdr.group(1)] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({"line": lnum, "lt": lt, "tokens": toks})
    return headers, folios


def token_feats(t, pos, n_words):
    return {
        "tok": t,
        "len": len(t),
        "is_init": pos == 0,
        "is_final": pos == n_words - 1,
        "is_solo": n_words == 1,
        "n_words": n_words,
        "q": 1.0 if t.startswith("q") else 0.0,
        "no_chsh": 1.0 if ("ch" not in t and "sh" not in t) else 0.0,
        "ary": 1.0 if t.endswith(("ary", "aly", "oly")) else 0.0,
        "mg": 1.0 if t.endswith(("m", "g")) else 0.0,
    }


def matched_within_folio_test(mixed_folios, pos_filter_prose="any", pos_filter_label="any", seed=42):
    """
    Simultaneously controls:
      - Hand, Quire, Section, and Page Composition (EXACT SAME FOLIO!)
      - Token length (EXACT SAME len(token)!)
      - Line position (pos_filter_prose vs pos_filter_label)
    For each folio and each token length L that has both Prose and Label tokens
    satisfying the position filters, compute the within-(folio, length) difference
    (Label_mean - Prose_mean), weighted by harmonic count (n_L * n_P)/(n_L + n_P),
    averaged per folio, then folio-cluster bootstrapped (1,000 draws).
    """
    rng = random.Random(seed)
    folio_deltas = defaultdict(dict)  # fol -> {feat: delta}
    folio_hands = {}
    n_matched_label_toks = 0
    n_matched_prose_toks = 0

    for fol, data in sorted(mixed_folios.items()):
        p_toks = [
            x for x in data["prose"]
            if (pos_filter_prose == "any"
                or (pos_filter_prose == "init" and x["is_init"])
                or (pos_filter_prose == "final" and x["is_final"]))
        ]
        l_toks = [
            x for x in data["labels"]
            if (pos_filter_label == "any"
                or (pos_filter_label == "init" and x["is_init"])
                or (pos_filter_label == "final" and x["is_final"])
                or (pos_filter_label == "solo" and x["is_solo"]))
        ]
        by_len_p = defaultdict(list)
        by_len_l = defaultdict(list)
        for x in p_toks:
            by_len_p[x["len"]].append(x)
        for x in l_toks:
            by_len_l[x["len"]].append(x)

        common_lens = sorted(set(by_len_p) & set(by_len_l))
        if not common_lens:
            continue

        folio_hands[fol] = data["H"]
        for feat in ("q", "no_chsh", "ary", "mg"):
            num = den = 0.0
            for L in common_lens:
                ps = by_len_p[L]
                ls = by_len_l[L]
                w = (len(ps) * len(ls)) / (len(ps) + len(ls))
                mp = sum(x[feat] for x in ps) / len(ps)
                ml = sum(x[feat] for x in ls) / len(ls)
                num += w * (ml - mp)
                den += w
            if den > 0:
                folio_deltas[fol][feat] = num / den
        n_matched_label_toks += sum(len(by_len_l[L]) for L in common_lens)
        n_matched_prose_toks += sum(len(by_len_p[L]) for L in common_lens)

    fols = sorted(folio_deltas.keys())
    res = {
        "n_folios": len(fols),
        "hands_represented": sorted(set(folio_hands.values())),
        "n_matched_label_tokens": n_matched_label_toks,
        "n_matched_prose_tokens": n_matched_prose_toks,
    }
    if not fols:
        return res

    for feat in ("q", "no_chsh", "ary", "mg"):
        vals = [folio_deltas[f][feat] * 100.0 for f in fols]
        obs = sum(vals) / len(vals)
        bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(1000))
        p_two = 2 * min(sum(1 for x in bs if x <= 0) / 1000.0, sum(1 for x in bs if x >= 0) / 1000.0)
        res[feat] = {
            "mean_diff_pp": round(obs, 2),
            "folio_boot_ci95": [round(bs[25], 2), round(bs[975], 2)],
            "p_two_sided": round(min(1.0, p_two), 4),
        }
    return res


def fit_ols_linear_prob(X, y, l2=1.0):
    """Fit ridge regression (normal equations via Gaussian elimination) for interpretable controlled effects."""
    n = len(X)
    d = len(X[0])
    # Build X^T X + l2*I and X^T y
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for row, yi in zip(X, y):
        for i in range(d):
            if row[i] == 0.0:
                continue
            b[i] += row[i] * yi
            for j in range(d):
                if row[j] != 0.0:
                    A[i][j] += row[i] * row[j]
    for i in range(d):
        A[i][i] += l2
    # Gaussian elimination
    for i in range(d):
        piv = max(range(i, d), key=lambda r: abs(A[r][i]))
        A[i], A[piv] = A[piv], A[i]
        b[i], b[piv] = b[piv], b[i]
        diag = A[i][i]
        if abs(diag) < 1e-12:
            continue
        for j in range(i, d):
            A[i][j] /= diag
        b[i] /= diag
        for r in range(d):
            if r != i and abs(A[r][i]) > 1e-12:
                fac = A[r][i]
                for j in range(i, d):
                    A[r][j] -= fac * A[i][j]
                b[r] -= fac * b[i]
    return b


def main():
    random.seed(42)
    headers, folios = parse_zl(ZL_PATH)

    mixed_folios = {}
    all_tokens = []
    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        h = hdr.get("H", "")
        sec = hdr.get("I", "")
        if h not in ("1", "2", "3", "4", "5"):
            continue
        p_toks = []
        l_toks = []
        for ln in lines:
            nw = len(ln["tokens"])
            if ln["lt"].startswith("P"):
                for pos, t in enumerate(ln["tokens"]):
                    tf = token_feats(t, pos, nw)
                    p_toks.append(tf)
                    all_tokens.append((fol, h, sec, 0, tf))
            elif ln["lt"].startswith("L"):
                for pos, t in enumerate(ln["tokens"]):
                    tf = token_feats(t, pos, nw)
                    l_toks.append(tf)
                    all_tokens.append((fol, h, sec, 1, tf))
        if p_toks and l_toks:
            mixed_folios[fol] = {"H": h, "I": sec, "prose": p_toks, "labels": l_toks}

    # Add page composition (label fraction on folio) to all_tokens
    fol_comp = {}
    for fol, lines in folios.items():
        np_c = sum(len(x["tokens"]) for x in lines if x["lt"].startswith("P"))
        nl_c = sum(len(x["tokens"]) for x in lines if x["lt"].startswith("L"))
        tot = np_c + nl_c
        fol_comp[fol] = nl_c / tot if tot else 0.0

    # =========================================================================
    # PART 1: EXACT WITHIN-FOLIO, EXACT LENGTH-MATCHED, POSITION-MATCHED TESTS
    # =========================================================================
    t_any = matched_within_folio_test(mixed_folios, "any", "any")
    t_init = matched_within_folio_test(mixed_folios, "init", "init")
    t_final = matched_within_folio_test(mixed_folios, "final", "final")
    t_solo_vs_init = matched_within_folio_test(mixed_folios, "init", "solo")
    t_solo_vs_final = matched_within_folio_test(mixed_folios, "final", "solo")

    # =========================================================================
    # PART 2: FULL CODEX MULTIVARIATE LINEAR PROBABILITY MODEL (N=34,376 TOKENS)
    # Simultaneously controlling:
    #   - Token length (exact one-hot len 1..10+)
    #   - Line position (is_init, is_final, is_solo, log(n_words))
    #   - Hand (H1..H5)
    #   - Section (H, B, P, S, T, C, A, Z)
    #   - Page composition (label_frac_on_folio)
    # Measuring partial effect (beta_is_label in percentage points) + folio-cluster bootstrap SE/CI!
    # =========================================================================
    secs = sorted({x[2] for x in all_tokens if x[2]})
    hands = ("1", "2", "3", "4", "5")
    lens = list(range(1, 10))  # 1..9, 10+

    def build_row(fol, h, sec, is_lbl, tf):
        row = [1.0, float(is_lbl)]
        row.extend(1.0 if min(tf["len"], 10) == L else 0.0 for L in range(1, 11))
        row.extend([1.0 if tf["is_init"] else 0.0, 1.0 if tf["is_final"] else 0.0, 1.0 if tf["is_solo"] else 0.0, math.log(1.0 + tf["n_words"])])
        row.extend(1.0 if h == hh else 0.0 for hh in hands)
        row.extend(1.0 if sec == ss else 0.0 for ss in secs)
        row.append(fol_comp.get(fol, 0.0))
        return row

    X_all = [build_row(fol, h, sec, is_lbl, tf) for fol, h, sec, is_lbl, tf in all_tokens]
    tokens_by_fol = defaultdict(list)
    for idx_t, (fol, _, _, _, _) in enumerate(all_tokens):
        tokens_by_fol[fol].append(idx_t)
    fol_keys = sorted(tokens_by_fol.keys())

    mv_results = {}
    for feat in ("q", "no_chsh", "ary", "mg"):
        y_all = [tf[feat] for _, _, _, _, tf in all_tokens]
        beta = fit_ols_linear_prob(X_all, y_all, l2=1.0)
        obs_pp = beta[1] * 100.0

        # Folio-cluster bootstrap (200 draws for fast exact CI)
        rng = random.Random(42)
        boots = []
        for _ in range(200):
            samp_fols = [rng.choice(fol_keys) for _ in range(len(fol_keys))]
            Xb = [X_all[i] for f in samp_fols for i in tokens_by_fol[f]]
            yb = [y_all[i] for f in samp_fols for i in tokens_by_fol[f]]
            b_hat = fit_ols_linear_prob(Xb, yb, l2=1.0)
            boots.append(b_hat[1] * 100.0)
        boots.sort()
        p_two = 2 * min(sum(1 for x in boots if x <= 0) / 200.0, sum(1 for x in boots if x >= 0) / 200.0)
        mv_results[feat] = {
            "controlled_label_effect_pp": round(obs_pp, 2),
            "folio_boot_ci95": [round(boots[5], 2), round(boots[195], 2)],
            "p_two_sided": round(min(1.0, p_two), 4),
        }

    out = {
        "part1_within_folio_exact_length_and_pos_matched": {
            "any_pos_within_folio_length_matched": t_any,
            "line_initial_within_folio_length_matched": t_init,
            "line_final_within_folio_length_matched": t_final,
            "solo_label_vs_prose_initial_length_matched": t_solo_vs_init,
            "solo_label_vs_prose_final_length_matched": t_solo_vs_final,
        },
        "part2_multivariate_controlled_all_tokens": {
            "n_tokens": len(all_tokens),
            "n_folios": len(fol_keys),
            "controls": ["exact_token_len_1_to_10+", "is_init", "is_final", "is_solo", "log_line_words", "Hand_H1_to_H5", "Section_I", "folio_label_fraction"],
            "effects_Label_minus_Prose_pp": mv_results,
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== PART 1: EXACT WITHIN-FOLIO + EXACT LENGTH-MATCHED + POSITION-MATCHED ===")
    for name, d in out["part1_within_folio_exact_length_and_pos_matched"].items():
        print(f"\n[{name}] (folios={d['n_folios']}, hands={d['hands_represented']}, L_toks={d['n_matched_label_tokens']}, P_toks={d['n_matched_prose_tokens']})")
        for feat in ("q", "no_chsh", "ary", "mg"):
            if feat in d:
                print(f"  {feat:8s}: {d[feat]}")

    print("\n=== PART 2: MULTIVARIATE CONTROLLED MODEL (N=%d TOKENS, %d FOLIOS) ===" % (len(all_tokens), len(fol_keys)))
    for feat, v in mv_results.items():
        print(f"  {feat:8s}: {v}")


if __name__ == "__main__":
    main()
