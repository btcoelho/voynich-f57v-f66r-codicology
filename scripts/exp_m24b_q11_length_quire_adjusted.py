import json
import math
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = os.path.join(ROOT, "data", "ZL3b-n.txt")
OUT_JSON = os.path.join(ROOT, "results", "m24b_q11_length_quire_adjusted.json")


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    return w.replace("-", "").strip()


def parse_zl(path):
    headers = {}
    folios = defaultdict(list)
    folio_order = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                headers[fol] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                if fol not in folio_order:
                    folio_order.append(fol)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                prefix_sym = ltype[0] if ltype and ltype[0] in ("@", "*", "+", "=", "#", "~") else ""
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({
                        "line": lnum,
                        "lt": lt,
                        "prefix_sym": prefix_sym,
                        "has_pct": "<%>" in text,
                        "tokens": toks,
                    })
    return headers, folios, folio_order


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def wald_p(beta, se):
    if se <= 0 or math.isnan(se):
        return 1.0
    z = abs(beta / se)
    return 2.0 * (1.0 - norm_cdf(z))


def fit_logistic_irls(X, y, names, l2=1e-4, max_iter=50):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    beta = np.zeros(d, dtype=np.float64)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-8)
        grad = X.T @ (y - p) - l2 * beta
        H = X.T @ (w[:, None] * X) + l2 * np.eye(d)
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            break
    eta = np.clip(X @ beta, -25.0, 25.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(p * (1.0 - p), 1e-8)
    H = X.T @ (w[:, None] * X) + l2 * np.eye(d)
    cov = np.linalg.inv(H)
    ses = np.sqrt(np.diag(cov))
    ll = float(np.sum(y * np.log(np.maximum(p, 1e-12)) + (1.0 - y) * np.log(np.maximum(1.0 - p, 1e-12))))
    res = {}
    for i, nm in enumerate(names):
        b, se = float(beta[i]), float(ses[i])
        res[nm] = {
            "coef": round(b, 4),
            "se": round(se, 4),
            "OR": round(math.exp(b), 4) if abs(b) < 20 else None,
            "OR_ci95": [round(math.exp(b - 1.96 * se), 4), round(math.exp(b + 1.96 * se), 4)] if abs(b) + 1.96 * se < 20 else None,
            "p": round(wald_p(b, se), 5),
        }
    return {"log_lik": round(ll, 3), "n": n, "params": res}


def fit_poisson_offset(X, y, offset, names, max_iter=50):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    off = np.asarray(offset, dtype=np.float64)
    n, d = X.shape
    beta = np.zeros(d, dtype=np.float64)
    beta[0] = math.log(max(y.sum() / np.sum(np.exp(off)), 1e-6))
    for _ in range(max_iter):
        eta = np.clip(off + X @ beta, -20.0, 20.0)
        mu = np.exp(eta)
        grad = X.T @ (y - mu)
        H = X.T @ (mu[:, None] * X) + 1e-8 * np.eye(d)
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            break
    eta = np.clip(off + X @ beta, -20.0, 20.0)
    mu = np.exp(eta)
    H = X.T @ (mu[:, None] * X) + 1e-8 * np.eye(d)
    ses = np.sqrt(np.diag(np.linalg.inv(H)))
    ll = float(np.sum(y * eta - mu - np.array([math.lgamma(int(yi) + 1) for yi in y])))
    pearson_chi2 = float(np.sum(((y - mu) ** 2) / np.maximum(mu, 1e-8)))
    disp = pearson_chi2 / max(1, n - d)
    exp_zeros = float(np.sum(np.exp(-mu)))
    obs_zeros = int(np.sum(y == 0))
    params = {}
    for i, nm in enumerate(names):
        b, se = float(beta[i]), float(ses[i])
        params[nm] = {
            "coef": round(b, 4),
            "se": round(se, 4),
            "IRR": round(math.exp(b), 4),
            "IRR_ci95": [round(math.exp(b - 1.96 * se), 4), round(math.exp(b + 1.96 * se), 4)],
            "p": round(wald_p(b, se), 5),
        }
    return {
        "log_lik": round(ll, 3),
        "pearson_dispersion": round(disp, 4),
        "obs_zeros": obs_zeros,
        "exp_zeros_poisson": round(exp_zeros, 2),
        "params": params,
    }


def fit_nb2_offset(X, y, offset, names):
    # Optimize alpha (overdispersion) on grid + IRLS for beta given alpha
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    off = np.asarray(offset, dtype=np.float64)
    n, d = X.shape
    lgamma_y = np.array([math.lgamma(int(yi) + 1) for yi in y])

    def nb_fit_given_alpha(alpha):
        beta = np.zeros(d, dtype=np.float64)
        beta[0] = math.log(max(y.sum() / np.sum(np.exp(off)), 1e-6))
        for _ in range(40):
            eta = np.clip(off + X @ beta, -20.0, 20.0)
            mu = np.exp(eta)
            w = mu / (1.0 + alpha * mu)
            grad = X.T @ ((y - mu) / (1.0 + alpha * mu))
            H = X.T @ (w[:, None] * X) + 1e-8 * np.eye(d)
            step = np.linalg.solve(H, grad)
            beta += step
            if np.max(np.abs(step)) < 1e-6:
                break
        eta = np.clip(off + X @ beta, -20.0, 20.0)
        mu = np.exp(eta)
        inv_a = 1.0 / alpha
        ll = 0.0
        for yi, mui in zip(y, mu):
            ll += math.lgamma(yi + inv_a) - math.lgamma(inv_a) - math.lgamma(yi + 1)
            ll += inv_a * math.log(inv_a / (inv_a + mui)) + yi * math.log(mui / (inv_a + mui))
        w = mu / (1.0 + alpha * mu)
        H = X.T @ (w[:, None] * X) + 1e-8 * np.eye(d)
        ses = np.sqrt(np.diag(np.linalg.inv(H)))
        return ll, beta, ses, mu

    best = None
    for a in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 2.0]:
        res = nb_fit_given_alpha(a)
        if best is None or res[0] > best[0]:
            best = (res[0], a, res[1], res[2], res[3])
    ll, alpha, beta, ses, mu = best
    inv_a = 1.0 / alpha
    exp_zeros = float(np.sum((inv_a / (inv_a + mu)) ** inv_a))
    params = {}
    for i, nm in enumerate(names):
        b, se = float(beta[i]), float(ses[i])
        params[nm] = {
            "coef": round(b, 4),
            "se": round(se, 4),
            "IRR": round(math.exp(b), 4),
            "IRR_ci95": [round(math.exp(b - 1.96 * se), 4), round(math.exp(b + 1.96 * se), 4)],
            "p": round(wald_p(b, se), 5),
        }
    return {
        "alpha": alpha,
        "log_lik": round(float(ll), 3),
        "obs_zeros": int(np.sum(y == 0)),
        "exp_zeros_nb2": round(exp_zeros, 2),
        "params": params,
    }


def perm_diff_p(vals_a, vals_b, n_perm=1000):
    obs = (sum(vals_a) / len(vals_a)) - (sum(vals_b) / len(vals_b))
    pool = list(vals_a) + list(vals_b)
    na = len(vals_a)
    rng = random.Random(42)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        d = (sum(pool[:na]) / na) - (sum(pool[na:]) / (len(pool) - na))
        if abs(d) >= abs(obs) - 1e-12:
            ge += 1
    return round(obs, 4), round((ge + 1) / (n_perm + 1), 4)


def bh_fdr(pvals):
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    qvals = [0.0] * m
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx, p = indexed[rank]
        q = min(prev, p * m / (rank + 1))
        qvals[idx] = round(q, 4)
        prev = q
    return qvals


def main():
    headers, folios, folio_order = parse_zl(ZL_PATH)
    all_prose, all_labels, all_rings = [], [], []
    s_paras = []

    for fol in folio_order:
        if fol not in folios:
            continue
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        cur_para = None
        fol_paras = []
        for ln in folios[fol]:
            toks = ln["tokens"]
            if ln["lt"].startswith("P"):
                is_start = ln["has_pct"] or ln["prefix_sym"] == "@"
                if is_start or cur_para is None:
                    if cur_para is not None:
                        fol_paras.append(cur_para)
                    cur_para = {"folio": fol, "Q": q, "H": h, "I": sec, "side": "r" if "r" in fol else "v", "tokens": list(toks)}
                else:
                    cur_para["tokens"].extend(toks)
            else:
                if cur_para is not None:
                    fol_paras.append(cur_para)
                    cur_para = None
                if ln["lt"].startswith("L"):
                    all_labels.append({"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks})
                elif ln["lt"] in ("Cc", "Cr"):
                    all_rings.append({"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks})
        if cur_para is not None:
            fol_paras.append(cur_para)

        for idx, p in enumerate(fol_paras):
            p["para_idx"] = idx
            all_prose.append(p)
            if sec == "S":
                s_paras.append(p)

    prose_tok_counts = Counter(t for p in all_prose for t in p["tokens"])
    prose_tok_secs = defaultdict(set)
    for p in all_prose:
        for t in p["tokens"]:
            prose_tok_secs[t].add(p["I"])

    def build_clean_inv(toks, max_freq=15):
        return {t for t in toks if 1 <= prose_tok_counts.get(t, 0) <= max_freq and len(prose_tok_secs[t]) <= 2}

    z_toks_raw = [t for r in all_rings if r["I"] == "Z" for t in r["tokens"]]
    c_toks_raw = [t for r in all_rings if r["I"] == "C" for t in r["tokens"]]
    a_toks_raw = [t for r in all_rings if r["I"] == "A" for t in r["tokens"]]

    r_z_clean_15 = build_clean_inv(z_toks_raw, 15)
    r_z_clean_5 = build_clean_inv(z_toks_raw, 5)
    r_c_clean_15 = build_clean_inv(c_toks_raw, 15)
    r_a_clean_15 = build_clean_inv(a_toks_raw, 15)

    non_z_rare_15 = {w for w, c in prose_tok_counts.items() if 1 <= c <= 15 and w not in r_z_clean_15}

    # 4.2 Build 279-paragraph table
    table_279 = []
    for p in s_paras:
        toks = p["tokens"]
        nt = len(toks)
        vocab = set(toks)
        z_types = sorted(vocab & r_z_clean_15)
        occ_z = sum(1 for t in toks if t in r_z_clean_15)
        table_279.append({
            "folio": p["folio"],
            "Q": p["Q"],
            "H": p["H"],
            "side": p["side"],
            "para_idx": p["para_idx"],
            "n_tokens": nt,
            "log_len": math.log(nt),
            "hits_z_distinct": len(z_types),
            "occ_z_total": occ_z,
            "hits_ge2": int(len(z_types) >= 2),
            "non_z_rare_density": round(len(vocab & non_z_rare_15) / nt, 4),
            "z_tokens": z_types,
        })

    # Center log(n_tokens) for interaction interpretability
    mean_log_len = sum(r["log_len"] for r in table_279) / len(table_279)
    X_add = [[1.0, r["log_len"] - mean_log_len, int(r["Q"] == "H")] for r in table_279]
    X_int = [[1.0, r["log_len"] - mean_log_len, int(r["Q"] == "H"), (r["log_len"] - mean_log_len) * int(r["Q"] == "H")] for r in table_279]
    y_pres = [r["hits_ge2"] for r in table_279]
    y_cnt = [r["hits_z_distinct"] for r in table_279]
    y_occ = [r["occ_z_total"] for r in table_279]
    off_len = [r["log_len"] for r in table_279]

    model_A_add = fit_logistic_irls(X_add, y_pres, ["intercept", "log_len_c", "quire_H"])
    model_A_int = fit_logistic_irls(X_int, y_pres, ["intercept", "log_len_c", "quire_H", "log_len_c_x_quire_H"])

    X_q = [[1.0, int(r["Q"] == "H")] for r in table_279]
    model_B_pois = fit_poisson_offset(X_q, y_cnt, off_len, ["intercept", "quire_H"])
    model_B_nb2 = fit_nb2_offset(X_q, y_cnt, off_len, ["intercept", "quire_H"])
    model_C_pois = fit_poisson_offset(X_q, y_occ, off_len, ["intercept", "quire_H"])
    model_C_nb2 = fit_nb2_offset(X_q, y_occ, off_len, ["intercept", "quire_H"])

    # 4.3 Corrected Matched Controls (separate for H and T)
    t_rows = [r for r in table_279 if r["Q"] == "T"]
    h_rows = [r for r in table_279 if r["Q"] == "H"]

    t_pos = [r for r in t_rows if r["hits_ge2"] == 1]
    t_zero = [r for r in t_rows if r["hits_z_distinct"] == 0]
    used_t = set()
    t_ctrl_matched = []
    for rp in sorted(t_pos, key=lambda x: -x["n_tokens"]):
        best_i, best_score = None, (10**9, 10**9)
        for i, rc in enumerate(t_zero):
            if i in used_t:
                continue
            sc = (abs(rc["n_tokens"] - rp["n_tokens"]), abs(rc["para_idx"] - rp["para_idx"]))
            if sc < best_score:
                best_score = sc
                best_i = i
        if best_i is not None:
            used_t.add(best_i)
            t_ctrl_matched.append(t_zero[best_i])

    matched_T_tests = {
        "n_pos_T": len(t_pos),
        "n_ctrl_T": len(t_ctrl_matched),
        "n_tokens_perm": perm_diff_p([r["n_tokens"] for r in t_pos], [r["n_tokens"] for r in t_ctrl_matched]),
        "para_idx_perm": perm_diff_p([r["para_idx"] for r in t_pos], [r["para_idx"] for r in t_ctrl_matched]),
        "non_z_rare_density_perm": perm_diff_p([r["non_z_rare_density"] for r in t_pos], [r["non_z_rare_density"] for r in t_ctrl_matched]),
        "recto_perm": perm_diff_p([int(r["side"] == "r") for r in t_pos], [int(r["side"] == "r") for r in t_ctrl_matched]),
    }

    # 4.4 Quire H exact 7-paragraph audit (f58r, f58v)
    h_detail = [
        {
            "folio": r["folio"],
            "para_idx": r["para_idx"],
            "n_tokens": r["n_tokens"],
            "hits_z_distinct": r["hits_z_distinct"],
            "occ_z_total": r["occ_z_total"],
            "rate_per_100w": round(100 * r["hits_z_distinct"] / r["n_tokens"], 2),
            "z_tokens": r["z_tokens"],
        }
        for r in h_rows
    ]
    h_pos_tokens = [t for r in h_rows if r["hits_ge2"] == 1 for t in r["z_tokens"]]
    h_tok_freq = Counter(h_pos_tokens)
    # LOPO & LOTO on H: rate per 100w in H (total hits / total tokens) vs T
    h_tot_toks = sum(r["n_tokens"] for r in h_rows)
    h_tot_hits = sum(r["hits_z_distinct"] for r in h_rows)
    t_tot_toks = sum(r["n_tokens"] for r in t_rows)
    t_tot_hits = sum(r["hits_z_distinct"] for r in t_rows)
    h_lopo_rates = [
        round(100 * (h_tot_hits - r["hits_z_distinct"]) / (h_tot_toks - r["n_tokens"]), 3)
        for r in h_rows
    ]
    h_loto_rates = [
        round(100 * (h_tot_hits - cnt) / h_tot_toks, 3)
        for tok, cnt in h_tok_freq.items()
    ]

    # 4.5 Quire T specific analysis (272 paragraphs)
    # Length-stratified permutation test INSIDE Quire T: compare Rings_Z clean vs matched-freq/len non-Z rare tokens!
    def fbin(c):
        return "f1" if c == 1 else "f2_5" if c <= 5 else "f6_15"

    def lbin(t):
        return "s" if len(t) <= 4 else "m" if len(t) <= 6 else "l"

    pool_fl = defaultdict(list)
    for w, c in prose_tok_counts.items():
        if 1 <= c <= 15:
            pool_fl[(fbin(c), lbin(w))].append(w)

    t_vocabs = [set(p["tokens"]) for p in s_paras if p["Q"] == "T"]
    t_tok_hits = Counter()
    for v in t_vocabs:
        for t in v:
            if 1 <= prose_tok_counts[t] <= 15:
                t_tok_hits[t] += 1

    def test_inv_in_T(inv_set, n_perm=2000, excl_folio=None):
        if excl_folio is None:
            hmap = t_tok_hits
        else:
            hmap = Counter()
            for p in s_paras:
                if p["Q"] == "T" and p["folio"] != excl_folio:
                    for t in set(p["tokens"]):
                        if 1 <= prose_tok_counts[t] <= 15:
                            hmap[t] += 1
        obs = sum(hmap[t] for t in inv_set)
        need = Counter((fbin(prose_tok_counts[t]), lbin(t)) for t in inv_set)
        strata = []
        for b, k in need.items():
            cands = [hmap[w] for w in pool_fl[b] if w not in inv_set]
            strata.append((cands, k))
        rng = random.Random(42)
        ptot = [sum(sum(rng.sample(cands, k)) for cands, k in strata) for _ in range(n_perm)]
        mt = sum(ptot) / n_perm
        st = math.sqrt(sum((x - mt) ** 2 for x in ptot) / n_perm) or 1.0
        return {
            "n_inv": len(inv_set),
            "obs_hits_T": obs,
            "exp_hits_T": round(mt, 2),
            "oe": round(obs / mt, 3) if mt > 0 else None,
            "z": round((obs - mt) / st, 2),
            "p": round((sum(1 for x in ptot if x >= obs) + 1) / (n_perm + 1), 5),
        }

    t_base = test_inv_in_T(r_z_clean_15, n_perm=2000)
    t_top10 = sorted([(t_tok_hits[t], t) for t in r_z_clean_15], reverse=True)[:10]
    t_excl_top10 = test_inv_in_T(r_z_clean_15 - {t for _, t in t_top10}, n_perm=2000)
    t_folios = sorted({r["folio"] for r in t_rows})
    t_lofo_zs = [(test_inv_in_T(r_z_clean_15, n_perm=500, excl_folio=f)["z"], f) for f in t_folios]
    t_lofo_zs.sort()

    # 5. Hand variation in S
    hand_counts_S = dict(Counter(p["H"] for p in s_paras))

    # 6. Robustness & Falsification (Negative Controls + Thresholds + Rarity 1-5 vs 1-15 + BH FDR)
    # Build matched-size/other-section inventories: Rings_C, Rings_A, Prose_B_clean, Labels_P_clean
    b_prose_toks = [t for p in all_prose if p["I"] == "B" for t in p["tokens"]]
    p_lbl_toks = [t for l in all_labels if l["I"] == "P" for t in l["tokens"]]
    inv_b_clean = build_clean_inv(b_prose_toks, 15)
    inv_p_lbl_clean = build_clean_inv(p_lbl_toks, 15)

    neg_controls = {
        "Rings_Z_clean_1_15": test_inv_in_T(r_z_clean_15, n_perm=2000),
        "Rings_Z_clean_1_5": test_inv_in_T(r_z_clean_5, n_perm=2000),
        "Rings_C_clean_1_15": test_inv_in_T(r_c_clean_15, n_perm=2000),
        "Rings_A_clean_1_15": test_inv_in_T(r_a_clean_15, n_perm=2000),
        "NegCtrl_Prose_B_clean_1_15": test_inv_in_T(inv_b_clean, n_perm=2000),
        "NegCtrl_Labels_P_clean_1_15": test_inv_in_T(inv_p_lbl_clean, n_perm=2000),
    }
    q_nc = bh_fdr([v["p"] for v in neg_controls.values()])
    for k, qv in zip(neg_controls.keys(), q_nc):
        neg_controls[k]["q_bh"] = qv

    # Thresholds 1, 2, 3 in full S (logistic with log_len_c + quire_H)
    thresh_models = {}
    for thr in (1, 2, 3):
        yt = [int(r["hits_z_distinct"] >= thr) for r in table_279]
        thresh_models[f"threshold_ge_{thr}"] = {
            "n_pos_S": sum(yt),
            "n_pos_H": sum(1 for r in h_rows if r["hits_z_distinct"] >= thr),
            "n_pos_T": sum(1 for r in t_rows if r["hits_z_distinct"] >= thr),
            "logistic": fit_logistic_irls(X_add, yt, ["intercept", "log_len_c", "quire_H"]),
        }

    out = {
        "experiment": "M24B_Q11_Length_Quire_Adjusted_Revision",
        "section_4_2_models_all_279": {
            "n_paragraphs": len(table_279),
            "mean_tokens_H": round(sum(r["n_tokens"] for r in h_rows) / len(h_rows), 2),
            "mean_tokens_T": round(sum(r["n_tokens"] for r in t_rows) / len(t_rows), 2),
            "rate_per_100w_H": round(100 * h_tot_hits / h_tot_toks, 3),
            "rate_per_100w_T": round(100 * t_tot_hits / t_tot_toks, 3),
            "A_presence_additive": model_A_add,
            "A_presence_interaction": model_A_int,
            "B_count_poisson_offset": model_B_pois,
            "B_count_nb2_offset": model_B_nb2,
            "C_occurrences_poisson_offset": model_C_pois,
            "C_occurrences_nb2_offset": model_C_nb2,
        },
        "section_4_3_corrected_matched_controls": {
            "Quire_H_limitation": f"H has only {len(h_rows)} paragraphs ({sum(r['hits_ge2'] for r in h_rows)} S_Z, {sum(1 for r in h_rows if r['hits_z_distinct'] == 0)} hits==0); no matched intra-H control pool exists.",
            "Quire_T_length_and_pos_matched": matched_T_tests,
        },
        "section_4_4_quire_H_exact_audit": {
            "paragraphs": h_detail,
            "shared_tokens_in_4_pos": dict(h_tok_freq),
            "LOPO_rate_per_100w_range": [min(h_lopo_rates), max(h_lopo_rates)],
            "LOTO_rate_per_100w_range": [min(h_loto_rates), max(h_loto_rates)],
        },
        "section_4_5_quire_T_analysis": {
            "n_paragraphs_T": len(t_rows),
            "n_folios_T": len(t_folios),
            "Z_in_T_matched_null": t_base,
            "Z_in_T_excl_top10": t_excl_top10,
            "top10_Z_in_T": [t for _, t in t_top10],
            "LOFO_T_z_range": {"min_z": t_lofo_zs[0][0], "min_folio": t_lofo_zs[0][1], "max_z": t_lofo_zs[-1][0]},
        },
        "section_5_hand_variation_in_S": hand_counts_S,
        "section_6_robustness_and_negative_controls": {
            "negative_controls_in_T": neg_controls,
            "thresholds_1_2_3": thresh_models,
        },
        "table_279_paragraphs": table_279,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {OUT_JSON}")
    print("4.2 Rates: H=", out["section_4_2_models_all_279"]["rate_per_100w_H"], "per 100w | T=", out["section_4_2_models_all_279"]["rate_per_100w_T"], "per 100w")
    print("4.2 Model A (add):", json.dumps(model_A_add["params"], indent=2))
    print("4.2 Model B (Pois vs NB2):", model_B_pois["log_lik"], model_B_pois["pearson_dispersion"], "vs NB2", model_B_nb2["log_lik"], "alpha=", model_B_nb2["alpha"], model_B_nb2["params"]["quire_H"])
    print("4.2 Model C (Occ Pois vs NB2):", model_C_pois["log_lik"], model_C_pois["pearson_dispersion"], "vs NB2", model_C_nb2["log_lik"], "alpha=", model_C_nb2["alpha"], model_C_nb2["params"]["quire_H"])
    print("4.3 Matched T:", json.dumps(matched_T_tests, indent=2))
    print("4.4 H Detail:", json.dumps(h_detail, indent=2))
    print("4.5 T Analysis:", json.dumps(out["section_4_5_quire_T_analysis"], indent=2))
    print("5. Hands in S:", hand_counts_S)
    print("6. Negative Controls in T:", json.dumps(neg_controls, indent=2))


if __name__ == "__main__":
    main()
