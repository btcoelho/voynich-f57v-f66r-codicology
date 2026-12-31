import json
import random
import re
from collections import Counter

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/exp6_results.json"

M15_WORDS = [
    "rary", "rals", "qor", "dary", "ykeol",
    "saly", "salf", "fary", "qotesy", "ykaly",
    "doly", "saiin", "qokal", "qolsa", "raral"
]
M15_SET = set(M15_WORDS)


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path):
    headers = {}
    folios = {}  # folio -> list of line dicts
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                hdr = m_hdr.group(2)
                meta = dict(re.findall(r"\$([A-Z])=([^\s>]+)", hdr))
                headers[fol] = meta
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                is_para_start = "<%>" in text
                is_para_end = "<$>" in text
                text_nc = re.sub(r"<!.*?>", "", text)
                raw_toks = [t for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [clean_word(t) for t in raw_toks]
                toks = [t for t in toks if t]
                folios.setdefault(fol, []).append({
                    "line": lnum,
                    "locus_type": ltype,
                    "is_para_start": is_para_start,
                    "is_para_end": is_para_end,
                    "tokens": toks,
                })
    return headers, folios


def folio_stats(fol, lines, meta):
    # Exclude f66r.1-15 if fol == 'f66r'
    toks = []
    for x in lines:
        if fol == "f66r" and 1 <= x["line"] <= 15:
            continue
        toks.extend(x["tokens"])
    n = len(toks)
    tset = set(toks)
    shared = sorted(M15_SET & tset)
    shared_tokens = sum(toks.count(w) for w in shared)
    ary_cnt = sum(1 for t in toks if t.endswith(("ary", "aly", "oly")))
    q_cnt = sum(1 for t in toks if t.startswith("q"))
    r_cnt = sum(1 for t in toks if t.startswith("r"))
    no_chsh = sum(1 for t in toks if "ch" not in t and "sh" not in t)
    return {
        "folio": fol,
        "I": meta.get("I", "?"),
        "H": meta.get("H", "?"),
        "L": meta.get("L", "?"),
        "Q": meta.get("Q", "?"),
        "n_tokens": n,
        "shared_types_n": len(shared),
        "shared_types": shared,
        "shared_tokens": shared_tokens,
        "shared_rate_per_100": round(100 * shared_tokens / n, 3) if n else 0.0,
        "ary_aly_oly_pct": round(100 * ary_cnt / n, 2) if n else 0.0,
        "q_pct": round(100 * q_cnt / n, 2) if n else 0.0,
        "r_pct": round(100 * r_cnt / n, 2) if n else 0.0,
        "no_chsh_pct": round(100 * no_chsh / n, 2) if n else 0.0,
    }


def main():
    random.seed(42)
    headers, folios = parse_zl(ZL_PATH)

    all_stats = []
    for fol, lines in folios.items():
        st = folio_stats(fol, lines, headers.get(fol, {}))
        if st["n_tokens"] > 0:
            all_stats.append(st)

    # 1. Rank all folios by shared_types_n, then shared_rate_per_100
    ranked_all_types = sorted(all_stats, key=lambda x: (-x["shared_types_n"], -x["shared_rate_per_100"], x["folio"]))
    # 2. Rank all $I=S (Stars/Recipes) folios
    stars_folios = [x for x in all_stats if x["I"] == "S"]
    ranked_stars_types = sorted(stars_folios, key=lambda x: (-x["shared_types_n"], -x["shared_rate_per_100"], x["folio"]))
    ranked_stars_ary = sorted(stars_folios, key=lambda x: (-x["ary_aly_oly_pct"], x["folio"]))

    # 3. Length-controlled Monte Carlo: draw N=378 (f58r size) and N=753 (f58r+f58v size)
    #    tokens from the rest of $I=S (excluding f58r/f58v) and measure:
    #    (a) how often >=5 distinct M15 types appear in 378 tokens (f58r)
    #    (b) how often ary/aly/oly% >= 8.99% in 378 tokens (f58r) or >= 8.23% in 753 tokens (f58r+v)
    other_S_tokens = []
    for fol, lines in folios.items():
        if headers.get(fol, {}).get("I") == "S" and fol not in ("f58r", "f58v"):
            for x in lines:
                other_S_tokens.extend(x["tokens"])

    # Also test against all Hand 3 tokens (excluding f58r/f58v)
    other_H3_tokens = []
    for fol, lines in folios.items():
        if headers.get(fol, {}).get("H") == "3" and fol not in ("f58r", "f58v"):
            for x in lines:
                other_H3_tokens.extend(x["tokens"])

    f58r_toks = [t for x in folios["f58r"] for t in x["tokens"]]
    f58v_toks = [t for x in folios["f58v"] for t in x["tokens"]]
    f58_both = f58r_toks + f58v_toks
    f58r_shared_types = len(M15_SET & set(f58r_toks))
    f58_both_shared_types = len(M15_SET & set(f58_both))
    f58r_ary = sum(1 for t in f58r_toks if t.endswith(("ary", "aly", "oly"))) / len(f58r_toks)
    f58_both_ary = sum(1 for t in f58_both if t.endswith(("ary", "aly", "oly"))) / len(f58_both)

    def mc_test(pool, n_draw, obs_types, obs_ary, iters=10000):
        ge_types = 0
        ge_ary = 0
        ge_both = 0
        pool_n = len(pool)
        # Draw contiguous blocks to preserve text autocorrelation, AND i.i.d. draws
        ge_types_blk = 0
        ge_ary_blk = 0
        ge_both_blk = 0
        for _ in range(iters):
            samp = random.sample(pool, n_draw)
            t_cnt = len(M15_SET & set(samp))
            a_rate = sum(1 for t in samp if t.endswith(("ary", "aly", "oly"))) / n_draw
            if t_cnt >= obs_types:
                ge_types += 1
            if a_rate >= obs_ary:
                ge_ary += 1
            if t_cnt >= obs_types and a_rate >= obs_ary:
                ge_both += 1

            start = random.randint(0, pool_n - n_draw)
            blk = pool[start:start + n_draw]
            tb = len(M15_SET & set(blk))
            ab = sum(1 for t in blk if t.endswith(("ary", "aly", "oly"))) / n_draw
            if tb >= obs_types:
                ge_types_blk += 1
            if ab >= obs_ary:
                ge_ary_blk += 1
            if tb >= obs_types and ab >= obs_ary:
                ge_both_blk += 1

        return {
            "pool_size": pool_n,
            "n_draw": n_draw,
            "obs_types": obs_types,
            "obs_ary_pct": round(100 * obs_ary, 2),
            "iid_p_types": ge_types / iters,
            "iid_p_ary": ge_ary / iters,
            "iid_p_both": ge_both / iters,
            "block_p_types": ge_types_blk / iters,
            "block_p_ary": ge_ary_blk / iters,
            "block_p_both": ge_both_blk / iters,
        }

    mc_results = {
        "f58r_vs_other_I_S": mc_test(other_S_tokens, len(f58r_toks), f58r_shared_types, f58r_ary),
        "f58rv_vs_other_I_S": mc_test(other_S_tokens, len(f58_both), f58_both_shared_types, f58_both_ary),
        "f58r_vs_other_Hand3": mc_test(other_H3_tokens, len(f58r_toks), f58r_shared_types, f58r_ary),
        "f58rv_vs_other_Hand3": mc_test(other_H3_tokens, len(f58_both), f58_both_shared_types, f58_both_ary),
    }

    # 4. Positional analysis inside f58r and f58v for M15 words and -ary/-aly/-oly words
    pos_details = {}
    for fol in ("f58r", "f58v"):
        m15_hits = []
        ary_pos = Counter()
        other_pos = Counter()
        for x in folios[fol]:
            toks = x["tokens"]
            L = len(toks)
            for i, t in enumerate(toks):
                if L == 1:
                    pos = "solo"
                elif i == 0:
                    pos = "line_first"
                elif i == L - 1:
                    pos = "line_last"
                else:
                    pos = "line_mid"
                if t.endswith(("ary", "aly", "oly")):
                    ary_pos[pos] += 1
                else:
                    other_pos[pos] += 1
                if t in M15_SET:
                    m15_hits.append({
                        "line": x["line"],
                        "word": t,
                        "pos_in_line": pos,
                        "idx": i + 1,
                        "line_len": L,
                        "para_start": x["is_para_start"],
                    })
        pos_details[fol] = {
            "m15_hits": m15_hits,
            "ary_aly_oly_line_pos": dict(ary_pos),
            "other_line_pos": dict(other_pos),
        }

    # 5. Also check top 15 folios codex-wide by ary_aly_oly_pct (n >= 50 tokens)
    prose_ge50 = [x for x in all_stats if x["n_tokens"] >= 50]
    top_ary_ge50 = sorted(prose_ge50, key=lambda x: (-x["ary_aly_oly_pct"], x["folio"]))[:15]

    out = {
        "n_all_folios": len(all_stats),
        "n_stars_folios": len(stars_folios),
        "top15_all_folios_by_m15_shared_types": ranked_all_types[:15],
        "all_stars_folios_by_m15_shared_types": ranked_stars_types,
        "top15_folios_ge50_by_ary_aly_oly_pct": top_ary_ge50,
        "mc_controls": mc_results,
        "f58_positional_details": pos_details,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== 1. TOP 15 FOLIOS CODEX-WIDE BY SHARED M15 TYPES ===")
    for r in ranked_all_types[:15]:
        print(f"  {r['folio']:6s} (I={r['I']} H={r['H']} L={r['L']} n={r['n_tokens']:3d}): types={r['shared_types_n']} ({r['shared_types']}), toks={r['shared_tokens']} ({r['shared_rate_per_100']}%), ary={r['ary_aly_oly_pct']}%")

    print("\n=== 2. ALL $I=S (STARS/RECIPES) FOLIOS BY -ary/-aly/-oly% (TOP 10) ===")
    for r in ranked_stars_ary[:10]:
        print(f"  {r['folio']:6s} (H={r['H']} L={r['L']} n={r['n_tokens']:3d}): ary={r['ary_aly_oly_pct']:5.2f}%, types={r['shared_types_n']} {r['shared_types']}")

    print("\n=== 3. TOP 15 FOLIOS (n>=50) CODEX-WIDE BY -ary/-aly/-oly% ===")
    for r in top_ary_ge50:
        print(f"  {r['folio']:6s} (I={r['I']} H={r['H']} L={r['L']} n={r['n_tokens']:3d}): ary={r['ary_aly_oly_pct']:5.2f}%, q-={r['q_pct']:5.2f}%, no_chsh={r['no_chsh_pct']:5.2f}%, shared_m15={r['shared_types_n']}")

    print("\n=== 4. MONTE CARLO CONTROLS (10,000 draws) ===")
    for k, v in mc_results.items():
        print(f"  {k}: {v}")

    print("\n=== 5. F58R/V POSITIONAL DETAILS ===")
    for fol, d in pos_details.items():
        print(f"  {fol}: ary_pos={d['ary_aly_oly_line_pos']} | other_pos={d['other_line_pos']}")
        print(f"    m15_hits ({len(d['m15_hits'])}): {d['m15_hits']}")


if __name__ == "__main__":
    main()
