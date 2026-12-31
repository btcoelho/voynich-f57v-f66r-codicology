import json
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod10d_multiword_label_positions.json")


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


def pos_role(idx, n):
    if idx == 0:
        return "initial"
    if idx == n - 1:
        return "final"
    return "medial"


def summarize_toks(toks):
    n = len(toks)
    if not n:
        return {"n": 0}
    return {
        "n": n,
        "mean_len": round(sum(len(t) for t in toks) / n, 2),
        "q_pct": round(100.0 * sum(1 for t in toks if t.startswith("q")) / n, 2),
        "no_chsh_pct": round(100.0 * sum(1 for t in toks if "ch" not in t and "sh" not in t) / n, 2),
        "ary_pct": round(100.0 * sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n, 2),
    }


def length_matched_perm(l_toks, p_toks, feat_fn, n_perm=2000, seed=42):
    """Compare L tokens vs P tokens matched on exact token length (and already filtered by position)."""
    rng = random.Random(seed)
    by_lp = defaultdict(list)
    by_ll = defaultdict(list)
    for t in p_toks:
        by_lp[len(t)].append(feat_fn(t))
    for t in l_toks:
        by_ll[len(t)].append(feat_fn(t))
    common = sorted(set(by_lp) & set(by_ll))
    if not common:
        return None
    strata = []
    num = den = 0.0
    for L in common:
        ps, ls = by_lp[L], by_ll[L]
        w = (len(ps) * len(ls)) / (len(ps) + len(ls))
        num += w * (sum(ls) / len(ls) - sum(ps) / len(ps))
        den += w
        strata.append((w, ps, ls))
    obs = 100.0 * num / den
    ge = 0
    for _ in range(n_perm):
        p_num = 0.0
        for w, ps, ls in strata:
            pool = ps + ls
            nl = len(ls)
            rng.shuffle(pool)
            ls_p, ps_p = pool[:nl], pool[nl:]
            p_num += w * (sum(ls_p) / len(ls_p) - sum(ps_p) / len(ps_p))
        if abs(100.0 * p_num / den) >= abs(obs):
            ge += 1
    return {
        "n_L": sum(len(by_ll[L]) for L in common),
        "n_P": sum(len(by_lp[L]) for L in common),
        "diff_L_minus_P_pp": round(obs, 2),
        "p_perm_two_sided": round(ge / n_perm, 4),
    }


def main():
    headers, folios = parse_zl(ZL_PATH)

    multi_by_pos = defaultdict(list)
    prose_all_by_pos = defaultdict(list)
    prose_short_by_pos = defaultdict(list)  # prose lines with 2..4 words (matching multi-word label line length!)
    multi_line_lengths = defaultdict(int)

    # Also collect within-folio pairs for multi-word labels vs prose by position
    fol_multi = defaultdict(lambda: defaultdict(list))
    fol_prose = defaultdict(lambda: defaultdict(list))

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        if hdr.get("H", "") not in ("1", "2", "3", "4", "5"):
            continue
        for ln in lines:
            nw = len(ln["tokens"])
            if ln["lt"].startswith("L") and nw >= 2:
                multi_line_lengths[nw] += 1
                for i, t in enumerate(ln["tokens"]):
                    r = pos_role(i, nw)
                    multi_by_pos[r].append(t)
                    fol_multi[fol][r].append(t)
            elif ln["lt"].startswith("P") and nw >= 2:
                for i, t in enumerate(ln["tokens"]):
                    r = pos_role(i, nw)
                    prose_all_by_pos[r].append(t)
                    fol_prose[fol][r].append(t)
                    if nw <= 4:
                        prose_short_by_pos[r].append(t)

    # Compare by position (initial, medial, final)
    pos_summary = {}
    for r in ("initial", "medial", "final"):
        lt = multi_by_pos[r]
        pa = prose_all_by_pos[r]
        ps = prose_short_by_pos[r]
        pos_summary[r] = {
            "Multi_word_labels": summarize_toks(lt),
            "Prose_short_2to4w": summarize_toks(ps),
            "Prose_all_ge2w": summarize_toks(pa),
            "length_matched_vs_Prose_short_2to4w": {
                "q": length_matched_perm(lt, ps, lambda t: 1.0 if t.startswith("q") else 0.0),
                "no_chsh": length_matched_perm(lt, ps, lambda t: 1.0 if ("ch" not in t and "sh" not in t) else 0.0),
                "ary": length_matched_perm(lt, ps, lambda t: 1.0 if t.endswith(("ary", "aly", "oly")) else 0.0),
            },
            "length_matched_vs_Prose_all": {
                "q": length_matched_perm(lt, pa, lambda t: 1.0 if t.startswith("q") else 0.0),
                "no_chsh": length_matched_perm(lt, pa, lambda t: 1.0 if ("ch" not in t and "sh" not in t) else 0.0),
                "ary": length_matched_perm(lt, pa, lambda t: 1.0 if t.endswith(("ary", "aly", "oly")) else 0.0),
            },
        }

    # Within-folio paired test by position (on folios that have both multi-word labels in pos r and prose in pos r)
    within_folio_pos = {}
    for r in ("initial", "medial", "final"):
        fols_r = [f for f in fol_multi if fol_multi[f][r] and fol_prose[f][r]]
        dq_list = []
        dnc_list = []
        for f in fols_r:
            ml = summarize_toks(fol_multi[f][r])
            mp = summarize_toks(fol_prose[f][r])
            dq_list.append(ml["q_pct"] - mp["q_pct"])
            dnc_list.append(ml["no_chsh_pct"] - mp["no_chsh_pct"])
        if fols_r:
            rng = random.Random(42)
            def boot(vals):
                bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(1000))
                p_two = 2 * min(sum(1 for x in bs if x <= 0) / 1000.0, sum(1 for x in bs if x >= 0) / 1000.0)
                return {"mean_pp": round(sum(vals) / len(vals), 2), "ci95": [round(bs[25], 2), round(bs[975], 2)], "p_two": round(min(1.0, p_two), 4)}
            within_folio_pos[r] = {"n_folios": len(fols_r), "q": boot(dq_list), "no_chsh": boot(dnc_list)}

    out = {
        "multiword_label_line_lengths_distribution": dict(sorted(multi_line_lengths.items())),
        "by_position_role": pos_summary,
        "within_folio_by_position": within_folio_pos,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("Multi-word label line lengths:", out["multiword_label_line_lengths_distribution"])
    print("\n=== POSITION-BY-POSITION: MULTI-WORD LABELS vs PROSE ===")
    for r in ("initial", "medial", "final"):
        d = pos_summary[r]
        print(f"\n[{r.upper()}]")
        print(f"  Multi-word labels:   {d['Multi_word_labels']}")
        print(f"  Prose short (2-4w):  {d['Prose_short_2to4w']}")
        print(f"  Prose all (>=2w):    {d['Prose_all_ge2w']}")
        print(f"  Len-matched vs Short:{d['length_matched_vs_Prose_short_2to4w']}")
        print(f"  Len-matched vs All:  {d['length_matched_vs_Prose_all']}")
        if r in within_folio_pos:
            print(f"  Within-folio paired: {within_folio_pos[r]}")


if __name__ == "__main__":
    main()
