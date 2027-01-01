import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ZL = os.path.join(ROOT, "data", "ZL3b-n.txt")
DEFAULT_OUT = os.path.join(ROOT, "results", "m24c_q11_cluster_robust.json")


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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def wald_p(beta, se):
    if se <= 0 or math.isnan(se):
        return 1.0
    return 2.0 * (1.0 - norm_cdf(abs(beta / se)))


def cluster_sandwich_cov(X, resid_score, H_inv, clusters):
    """Liang-Zeger cluster-robust sandwich covariance: H_inv @ sum_g (u_g u_g^T) @ H_inv."""
    d = X.shape[1]
    meat = np.zeros((d, d), dtype=np.float64)
    by_c = defaultdict(list)
    for i, c in enumerate(clusters):
        by_c[c].append(i)
    for c, idxs in by_c.items():
        u = np.sum(X[idxs] * resid_score[idxs, None], axis=0)
        meat += np.outer(u, u)
    # Small-cluster finite-sample correction G / (G - 1)
    G = len(by_c)
    scale = (G / (G - 1)) if G > 1 else 1.0
    return scale * (H_inv @ meat @ H_inv)


def fit_logistic_cluster(X, y, names, clusters, l2=1e-4, max_iter=60):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    beta = np.zeros(d, dtype=np.float64)
    n_iter, max_step = 0, 0.0
    for it in range(1, max_iter + 1):
        n_iter = it
        eta = np.clip(X @ beta, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-8)
        grad = X.T @ (y - p) - l2 * beta
        H = X.T @ (w[:, None] * X) + l2 * np.eye(d)
        step = np.linalg.solve(H, grad)
        beta += step
        max_step = float(np.max(np.abs(step)))
        if max_step < 1e-8:
            break
    eta = np.clip(X @ beta, -25.0, 25.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(p * (1.0 - p), 1e-8)
    grad = X.T @ (y - p) - l2 * beta
    H = X.T @ (w[:, None] * X) + l2 * np.eye(d)
    H_inv = np.linalg.inv(H)
    ses_naive = np.sqrt(np.diag(H_inv))
    cov_cl = cluster_sandwich_cov(X, y - p, H_inv, clusters)
    ses_cl = np.sqrt(np.maximum(np.diag(cov_cl), 1e-16))
    ll = float(np.sum(y * np.log(np.maximum(p, 1e-12)) + (1.0 - y) * np.log(np.maximum(1.0 - p, 1e-12))))
    params = {}
    for i, nm in enumerate(names):
        b, se_n, se_c = float(beta[i]), float(ses_naive[i]), float(ses_cl[i])
        params[nm] = {
            "coef": round(b, 4),
            "se_naive": round(se_n, 4),
            "p_naive": round(wald_p(b, se_n), 5),
            "se_cluster_folio": round(se_c, 4),
            "p_cluster_folio": round(wald_p(b, se_c), 5),
            "OR": round(math.exp(b), 4) if abs(b) < 20 else None,
            "OR_ci95_cluster": [round(math.exp(b - 1.96 * se_c), 4), round(math.exp(b + 1.96 * se_c), 4)] if abs(b) + 1.96 * se_c < 20 else None,
        }
    return {
        "n": n,
        "n_clusters": len(set(clusters)),
        "n_iter": n_iter,
        "converged": max_step < 1e-7,
        "max_abs_grad": round(float(np.max(np.abs(grad))), 8),
        "log_lik": round(ll, 3),
        "params": params,
    }


def fit_firth_logistic(X, y, names, max_iter=80):
    """Firth's bias-reduced penalized logistic regression (Jeffreys prior)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    beta = np.zeros(d, dtype=np.float64)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-8)
        H = X.T @ (w[:, None] * X) + 1e-8 * np.eye(d)
        H_inv = np.linalg.inv(H)
        # Hat matrix diagonal h_i = w_i * x_i^T H_inv x_i
        h_diag = w * np.sum((X @ H_inv) * X, axis=1)
        u_star = X.T @ (y - p + h_diag * (0.5 - p))
        step = H_inv @ u_star
        beta += step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    eta = np.clip(X @ beta, -20.0, 20.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(p * (1.0 - p), 1e-8)
    H = X.T @ (w[:, None] * X) + 1e-8 * np.eye(d)
    ses = np.sqrt(np.diag(np.linalg.inv(H)))
    params = {}
    for i, nm in enumerate(names):
        b, se = float(beta[i]), float(ses[i])
        params[nm] = {
            "coef": round(b, 4),
            "se": round(se, 4),
            "OR": round(math.exp(b), 4),
            "OR_ci95": [round(math.exp(b - 1.96 * se), 4), round(math.exp(b + 1.96 * se), 4)],
            "p": round(wald_p(b, se), 5),
        }
    return {"params": params}


def fit_poisson_cluster(X, y, offset, names, clusters, max_iter=60):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    off = np.asarray(offset, dtype=np.float64)
    n, d = X.shape
    beta = np.zeros(d, dtype=np.float64)
    beta[0] = math.log(max(y.sum() / np.sum(np.exp(off)), 1e-6))
    n_iter, max_step = 0, 0.0
    for it in range(1, max_iter + 1):
        n_iter = it
        eta = np.clip(off + X @ beta, -20.0, 20.0)
        mu = np.exp(eta)
        grad = X.T @ (y - mu)
        H = X.T @ (mu[:, None] * X) + 1e-8 * np.eye(d)
        step = np.linalg.solve(H, grad)
        beta += step
        max_step = float(np.max(np.abs(step)))
        if max_step < 1e-8:
            break
    eta = np.clip(off + X @ beta, -20.0, 20.0)
    mu = np.exp(eta)
    H = X.T @ (mu[:, None] * X) + 1e-8 * np.eye(d)
    H_inv = np.linalg.inv(H)
    ses_naive = np.sqrt(np.diag(H_inv))
    cov_cl = cluster_sandwich_cov(X, y - mu, H_inv, clusters)
    ses_cl = np.sqrt(np.maximum(np.diag(cov_cl), 1e-16))
    ll = float(np.sum(y * eta - mu - np.array([math.lgamma(int(yi) + 1) for yi in y])))
    disp = float(np.sum(((y - mu) ** 2) / np.maximum(mu, 1e-8))) / max(1, n - d)
    params = {}
    for i, nm in enumerate(names):
        b, se_n, se_c = float(beta[i]), float(ses_naive[i]), float(ses_cl[i])
        params[nm] = {
            "coef": round(b, 4),
            "se_naive": round(se_n, 4),
            "p_naive": round(wald_p(b, se_n), 5),
            "se_cluster_folio": round(se_c, 4),
            "p_cluster_folio": round(wald_p(b, se_c), 5),
            "IRR": round(math.exp(b), 4),
            "IRR_ci95_cluster": [round(math.exp(b - 1.96 * se_c), 4), round(math.exp(b + 1.96 * se_c), 4)],
        }
    return {
        "n_iter": n_iter,
        "converged": max_step < 1e-7,
        "log_lik": round(ll, 3),
        "pearson_dispersion": round(disp, 4),
        "params": params,
    }


def fit_nb2_cluster(X, y, offset, names, clusters):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    off = np.asarray(offset, dtype=np.float64)
    n, d = X.shape

    def fit_alpha(alpha):
        beta = np.zeros(d, dtype=np.float64)
        beta[0] = math.log(max(y.sum() / np.sum(np.exp(off)), 1e-6))
        for _ in range(50):
            eta = np.clip(off + X @ beta, -20.0, 20.0)
            mu = np.exp(eta)
            w = mu / (1.0 + alpha * mu)
            grad = X.T @ ((y - mu) / (1.0 + alpha * mu))
            H = X.T @ (w[:, None] * X) + 1e-8 * np.eye(d)
            step = np.linalg.solve(H, grad)
            beta += step
            if float(np.max(np.abs(step))) < 1e-7:
                break
        eta = np.clip(off + X @ beta, -20.0, 20.0)
        mu = np.exp(eta)
        inv_a = 1.0 / alpha
        ll = sum(
            math.lgamma(yi + inv_a) - math.lgamma(inv_a) - math.lgamma(yi + 1)
            + inv_a * math.log(inv_a / (inv_a + mui)) + yi * math.log(mui / (inv_a + mui))
            for yi, mui in zip(y, mu)
        )
        w = mu / (1.0 + alpha * mu)
        H = X.T @ (w[:, None] * X) + 1e-8 * np.eye(d)
        H_inv = np.linalg.inv(H)
        ses_naive = np.sqrt(np.diag(H_inv))
        cov_cl = cluster_sandwich_cov(X, (y - mu) / (1.0 + alpha * mu), H_inv, clusters)
        ses_cl = np.sqrt(np.maximum(np.diag(cov_cl), 1e-16))
        return ll, beta, ses_naive, ses_cl, mu

    best = None
    for a in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 2.0]:
        res = fit_alpha(a)
        if best is None or res[0] > best[0]:
            best = (res[0], a, res[1], res[2], res[3], res[4])
    ll, alpha, beta, ses_n, ses_c, mu = best
    params = {}
    for i, nm in enumerate(names):
        b, se_n, se_c = float(beta[i]), float(ses_n[i]), float(ses_c[i])
        params[nm] = {
            "coef": round(b, 4),
            "se_naive": round(se_n, 4),
            "p_naive": round(wald_p(b, se_n), 5),
            "se_cluster_folio": round(se_c, 4),
            "p_cluster_folio": round(wald_p(b, se_c), 5),
            "IRR": round(math.exp(b), 4),
            "IRR_ci95_cluster": [round(math.exp(b - 1.96 * se_c), 4), round(math.exp(b + 1.96 * se_c), 4)],
        }
    return {"alpha": alpha, "log_lik": round(float(ll), 3), "params": params}


def hungarian_min_cost(cost_matrix):
    """Exact Jonker-Volgenant / Hungarian O(n^3) min-cost assignment for n_rows <= n_cols."""
    n = len(cost_matrix)
    m = len(cost_matrix[0])
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost_matrix[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = [-1] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            ans[p[j] - 1] = j - 1
    return ans


def perm_diff_p(vals_a, vals_b, n_perm=5000, seed=42):
    obs = (sum(vals_a) / len(vals_a)) - (sum(vals_b) / len(vals_b))
    pool = list(vals_a) + list(vals_b)
    na = len(vals_a)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        d = (sum(pool[:na]) / na) - (sum(pool[na:]) / (len(pool) - na))
        if abs(d) >= abs(obs) - 1e-12:
            ge += 1
    return round(obs, 4), round((ge + 1) / (n_perm + 1), 5)


def smd(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / max(1, len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / max(1, len(b) - 1)
    s = math.sqrt((va + vb) / 2.0)
    return round((ma - mb) / s, 4) if s > 1e-12 else 0.0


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
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_ZL)
    ap.add_argument("--output", default=DEFAULT_OUT)
    ap.add_argument("--permutations", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    headers, folios, folio_order = parse_zl(args.input)
    all_prose, all_labels, all_rings, s_paras = [], [], [], []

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

    # 2.1 Validate 279-paragraph table
    table_279 = []
    seen_keys = set()
    for p in s_paras:
        key = (p["folio"], p["para_idx"])
        assert key not in seen_keys, f"Duplicate paragraph {key}"
        seen_keys.add(key)
        toks = p["tokens"]
        nt = len(toks)
        assert nt > 0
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
        })

    validation_279 = {
        "n_paragraphs": len(table_279),
        "unique_folio_para_keys": len(seen_keys),
        "by_quire": dict(Counter(r["Q"] for r in table_279)),
        "by_hand": dict(Counter(r["H"] for r in table_279)),
        "n_folios_by_quire": {q: len({r["folio"] for r in table_279 if r["Q"] == q}) for q in ("H", "T")},
        "hand_3_confounding": "NOT_TESTABLE_WITH_AVAILABLE_DATA: 279/279 S paragraphs belong to Hand 3.",
    }

    # 2.2 & 2.3 Cluster-robust models (clustered by 24 S folios) + Firth + Flexible Length + Folio-level aggregation
    clusters_fol = [r["folio"] for r in table_279]
    mean_log_len = sum(r["log_len"] for r in table_279) / len(table_279)
    X_add = [[1.0, r["log_len"] - mean_log_len, int(r["Q"] == "H")] for r in table_279]
    X_q = [[1.0, int(r["Q"] == "H")] for r in table_279]
    y_pres = [r["hits_ge2"] for r in table_279]
    y_cnt = [r["hits_z_distinct"] for r in table_279]
    y_occ = [r["occ_z_total"] for r in table_279]
    off_len = [r["log_len"] for r in table_279]

    model_A_cl = fit_logistic_cluster(X_add, y_pres, ["intercept", "log_len_c", "quire_H"], clusters_fol)
    model_A_firth = fit_firth_logistic(X_add, y_pres, ["intercept", "log_len_c", "quire_H"])
    model_B_pois_cl = fit_poisson_cluster(X_q, y_cnt, off_len, ["intercept", "quire_H"], clusters_fol)
    model_B_nb2_cl = fit_nb2_cluster(X_q, y_cnt, off_len, ["intercept", "quire_H"], clusters_fol)
    model_B_pois_flex = fit_poisson_cluster(X_add, y_cnt, off_len, ["intercept", "log_len_c", "quire_H"], clusters_fol)
    model_C_pois_cl = fit_poisson_cluster(X_q, y_occ, off_len, ["intercept", "quire_H"], clusters_fol)
    model_C_nb2_cl = fit_nb2_cluster(X_q, y_occ, off_len, ["intercept", "quire_H"], clusters_fol)

    # Folio-level aggregation (n = 24 folios: 2 H vs 22 T)
    fol_agg = defaultdict(lambda: {"Q": None, "n_tokens": 0, "hits": 0, "occ": 0, "n_paras": 0})
    for r in table_279:
        d = fol_agg[r["folio"]]
        d["Q"] = r["Q"]
        d["n_tokens"] += r["n_tokens"]
        d["hits"] += r["hits_z_distinct"]
        d["occ"] += r["occ_z_total"]
        d["n_paras"] += 1

    fol_list = sorted(fol_agg.keys())
    fol_rates = [100.0 * fol_agg[f]["hits"] / fol_agg[f]["n_tokens"] for f in fol_list]
    h_idx = [i for i, f in enumerate(fol_list) if fol_agg[f]["Q"] == "H"]
    obs_h_mean_rate = sum(fol_rates[i] for i in h_idx) / len(h_idx)
    obs_t_mean_rate = sum(fol_rates[i] for i in range(len(fol_list)) if i not in h_idx) / (len(fol_list) - len(h_idx))
    obs_rate_diff = obs_h_mean_rate - obs_t_mean_rate

    # Exact permutation test over all C(24, 2) = 276 pairs of folios
    all_pairs = list(itertools.combinations(range(len(fol_list)), len(h_idx)))
    ge_1sided, ge_2sided = 0, 0
    for pair in all_pairs:
        hm = sum(fol_rates[i] for i in pair) / len(pair)
        tm = sum(fol_rates[i] for i in range(len(fol_list)) if i not in pair) / (len(fol_list) - len(pair))
        d = hm - tm
        if d >= obs_rate_diff - 1e-12:
            ge_1sided += 1
        if abs(d) >= abs(obs_rate_diff) - 1e-12:
            ge_2sided += 1

    X_fol = [[1.0, int(fol_agg[f]["Q"] == "H")] for f in fol_list]
    y_fol_cnt = [fol_agg[f]["hits"] for f in fol_list]
    off_fol = [math.log(fol_agg[f]["n_tokens"]) for f in fol_list]
    fol_pois = fit_poisson_cluster(X_fol, y_fol_cnt, off_fol, ["intercept", "quire_H"], fol_list)

    # H LOFO (f58r only vs T, f58v only vs T)
    h_lofo = {}
    for keep_h in ("f58r", "f58v"):
        sub = [r for r in table_279 if r["Q"] == "T" or r["folio"] == keep_h]
        Xs = [[1.0, int(r["Q"] == "H")] for r in sub]
        ys = [r["hits_z_distinct"] for r in sub]
        offs = [r["log_len"] for r in sub]
        cs = [r["folio"] for r in sub]
        h_lofo[f"only_{keep_h}_vs_T"] = fit_poisson_cluster(Xs, ys, offs, ["intercept", "quire_H"], cs)["params"]["quire_H"]

    # 2.4 Improved Matched Controls in T (without replacement, optimal bipartite + strict caliper)
    t_rows = [r for r in table_279 if r["Q"] == "T"]
    t_pos = [r for r in t_rows if r["hits_ge2"] == 1]
    t_zero = [r for r in t_rows if r["hits_z_distinct"] == 0]

    sd_len = math.sqrt(sum((r["n_tokens"] - sum(x["n_tokens"] for x in t_rows) / len(t_rows)) ** 2 for r in t_rows) / len(t_rows))
    cost = []
    for rp in t_pos:
        row_c = []
        for rc in t_zero:
            c = abs(rp["n_tokens"] - rc["n_tokens"]) / sd_len + 0.1 * abs(rp["para_idx"] - rc["para_idx"]) + 0.2 * int(rp["side"] != rc["side"])
            row_c.append(c)
        cost.append(row_c)
    assign = hungarian_min_cost(cost)
    matched_opt = [t_zero[j] for j in assign]

    # Strict caliper matching: |len_diff| <= 15 tokens (without replacement)
    pairs_caliper = []
    used_cal = set()
    for rp in sorted(t_pos, key=lambda x: -x["n_tokens"]):
        cands = [(abs(rp["n_tokens"] - rc["n_tokens"]), abs(rp["para_idx"] - rc["para_idx"]), i, rc) for i, rc in enumerate(t_zero) if i not in used_cal and abs(rp["n_tokens"] - rc["n_tokens"]) <= 15]
        if cands:
            cands.sort()
            _, _, best_i, best_rc = cands[0]
            used_cal.add(best_i)
            pairs_caliper.append((rp, best_rc))

    def balance_report(pos_list, ctrl_list):
        return {
            "n_pos": len(pos_list),
            "n_ctrl": len(ctrl_list),
            "mean_len_pos": round(sum(r["n_tokens"] for r in pos_list) / len(pos_list), 2),
            "mean_len_ctrl": round(sum(r["n_tokens"] for r in ctrl_list) / len(ctrl_list), 2),
            "smd_len": smd([r["n_tokens"] for r in pos_list], [r["n_tokens"] for r in ctrl_list]),
            "n_tokens_perm": perm_diff_p([r["n_tokens"] for r in pos_list], [r["n_tokens"] for r in ctrl_list], n_perm=args.permutations),
            "para_idx_perm": perm_diff_p([r["para_idx"] for r in pos_list], [r["para_idx"] for r in ctrl_list], n_perm=args.permutations),
            "non_z_rare_density_perm": perm_diff_p([r["non_z_rare_density"] for r in pos_list], [r["non_z_rare_density"] for r in ctrl_list], n_perm=args.permutations),
            "recto_perm": perm_diff_p([int(r["side"] == "r") for r in pos_list], [int(r["side"] == "r") for r in ctrl_list], n_perm=args.permutations),
        }

    matched_T_audit = {
        "before_matching_all_T": balance_report(t_pos, t_zero),
        "optimal_bipartite_all_21": balance_report(t_pos, matched_opt),
        "strict_caliper_le_15_tokens": balance_report([p for p, _ in pairs_caliper], [c for _, c in pairs_caliper]),
        "unmatched_long_T_pos_under_caliper15": [
            {"folio": rp["folio"], "para_idx": rp["para_idx"], "n_tokens": rp["n_tokens"]}
            for rp in t_pos if rp not in [p for p, _ in pairs_caliper]
        ],
    }

    # 2.5 Specific test inside Quire T (exact-frequency + length-bin null & progressive exploratory ablations)
    def lbin(t):
        return "s" if len(t) <= 4 else "m" if len(t) <= 6 else "l"

    pool_exact = defaultdict(list)
    for w, c in prose_tok_counts.items():
        if 1 <= c <= 15:
            pool_exact[(c, lbin(w))].append(w)

    t_tok_hits = Counter()
    for p in s_paras:
        if p["Q"] == "T":
            for t in set(p["tokens"]):
                if 1 <= prose_tok_counts[t] <= 15:
                    t_tok_hits[t] += 1

    def test_in_T_exact(inv_set, n_perm=5000, excl_folio=None):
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
        need = Counter((prose_tok_counts[t], lbin(t)) for t in inv_set)
        strata = [([hmap[w] for w in sorted(pool_exact[b]) if w not in inv_set], k) for b, k in sorted(need.items())]
        ptot = [sum(sum(rng.sample(cands, k)) for cands, k in strata) for _ in range(n_perm)]
        mt = sum(ptot) / n_perm
        st = math.sqrt(sum((x - mt) ** 2 for x in ptot) / n_perm) or 1.0
        return {
            "n_inv": len(inv_set),
            "obs": obs,
            "exp": round(mt, 2),
            "oe": round(obs / mt, 3) if mt > 0 else None,
            "z": round((obs - mt) / st, 2),
            "p": round((sum(1 for x in ptot if x >= obs) + 1) / (n_perm + 1), 5),
        }

    ranked_T = [t for _, t in sorted([(t_tok_hits[t], t) for t in r_z_clean_15], reverse=True)]
    prog_T = []
    for k in [0, 1, 2, 5, 10, 15]:
        res = test_in_T_exact(r_z_clean_15 - set(ranked_T[:k]), n_perm=args.permutations)
        prog_T.append({"removed_k": k, "removed_tokens": ranked_T[:k], **res})
    q_prog = bh_fdr([x["p"] for x in prog_T])
    for x, qv in zip(prog_T, q_prog):
        x["q_bh_exploratory"] = qv

    b_prose_toks = [t for p in all_prose if p["I"] == "B" for t in p["tokens"]]
    p_lbl_toks = [t for l in all_labels if l["I"] == "P" for t in l["tokens"]]
    neg_T_exact = {
        "Rings_Z_clean_1_15": test_in_T_exact(r_z_clean_15, n_perm=args.permutations),
        "Rings_Z_clean_1_5": test_in_T_exact(r_z_clean_5, n_perm=args.permutations),
        "Rings_C_clean_1_15": test_in_T_exact(r_c_clean_15, n_perm=args.permutations),
        "Rings_A_clean_1_15": test_in_T_exact(r_a_clean_15, n_perm=args.permutations),
        "NegCtrl_Prose_B_clean_1_15": test_in_T_exact(build_clean_inv(b_prose_toks, 15), n_perm=args.permutations),
        "NegCtrl_Labels_P_clean_1_15": test_in_T_exact(build_clean_inv(p_lbl_toks, 15), n_perm=args.permutations),
    }
    q_neg = bh_fdr([v["p"] for v in neg_T_exact.values()])
    for k, qv in zip(neg_T_exact.keys(), q_neg):
        neg_T_exact[k]["q_bh"] = qv

    t_folios = sorted({r["folio"] for r in t_rows})
    lofo_T_full = sorted([(test_in_T_exact(r_z_clean_15, n_perm=500, excl_folio=f)["z"], f) for f in t_folios])
    lofo_T_excl10 = sorted([(test_in_T_exact(r_z_clean_15 - set(ranked_T[:10]), n_perm=500, excl_folio=f)["z"], f) for f in t_folios])

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "experiment": "M24C_Q11_Cluster_Robust_Second_Audit",
        "metadata": {
            "input": args.input,
            "input_sha256": sha256_file(args.input),
            "permutations": args.permutations,
            "seed": args.seed,
            "elapsed_sec": elapsed,
        },
        "section_2_1_validation_279": validation_279,
        "section_2_2_2_3_cluster_and_small_sample_models": {
            "A_logistic_cluster_folio": model_A_cl,
            "A_logistic_firth_penalized": model_A_firth,
            "B_count_poisson_cluster_folio": model_B_pois_cl,
            "B_count_nb2_cluster_folio": model_B_nb2_cl,
            "B_count_poisson_flexible_len_cluster": model_B_pois_flex,
            "C_occ_poisson_cluster_folio": model_C_pois_cl,
            "C_occ_nb2_cluster_folio": model_C_nb2_cl,
            "folio_level_24_folios": {
                "n_H_folios": 2,
                "n_T_folios": 22,
                "mean_rate_per_100w_H": round(obs_h_mean_rate, 3),
                "mean_rate_per_100w_T": round(obs_t_mean_rate, 3),
                "exact_perm_276_p_1sided": round(ge_1sided / len(all_pairs), 5),
                "exact_perm_276_p_2sided": round(ge_2sided / len(all_pairs), 5),
                "poisson_folio_aggregated": fol_pois,
            },
            "H_LOFO_vs_T": h_lofo,
        },
        "section_2_4_matched_controls_T": matched_T_audit,
        "section_2_5_quire_T_exact_freq_null": {
            "progressive_ablations_exploratory": prog_T,
            "negative_controls_in_T": neg_T_exact,
            "LOFO_T_full_z_range": {"min_z": lofo_T_full[0][0], "min_folio": lofo_T_full[0][1], "max_z": lofo_T_full[-1][0]},
            "LOFO_T_excl10_z_range": {"min_z": lofo_T_excl10[0][0], "min_folio": lofo_T_excl10[0][1], "max_z": lofo_T_excl10[-1][0]},
        },
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {args.output} in {elapsed}s")


if __name__ == "__main__":
    main()
