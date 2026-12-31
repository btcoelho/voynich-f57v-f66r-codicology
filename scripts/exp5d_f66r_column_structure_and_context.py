import json
import re
from collections import Counter

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/exp5d_results.json"


def clean_word(w):
    # Resolve [a:b] to first option 'a' consistently with exp5/5c
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path):
    headers = {}
    loci = {}  # folio -> list of (line_num, locus_type, raw_text, tokens)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                headers[m_hdr.group(1)] = m_hdr.group(2)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                # Strip inline comments <! ... >
                text_nc = re.sub(r"<!.*?>", "", text)
                # Split on . and , and whitespace
                raw_toks = [t for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [clean_word(t) for t in raw_toks]
                toks = [t for t in toks if t]
                loci.setdefault(fol, []).append({
                    "line": lnum,
                    "locus_type": ltype,
                    "raw": text.strip(),
                    "tokens": toks,
                })
    return headers, loci


def main():
    headers, loci = parse_zl(ZL_PATH)

    # 1. Detailed vertical profile of f66r.1-15
    f66r_lines = loci.get("f66r", [])
    m15 = [x for x in f66r_lines if 1 <= x["line"] <= 15]
    m15_profile = []
    for item in m15:
        w = item["tokens"][0] if item["tokens"] else ""
        suf3 = w[-3:] if len(w) >= 3 else w
        has_target_suf = suf3 in ("ary", "aly", "oly")
        pref = w[0] if w else ""
        m15_profile.append({
            "pos": item["line"],
            "locus_type": item["locus_type"],
            "raw": item["raw"],
            "word": w,
            "len": len(w),
            "pref": pref,
            "suf3": suf3,
            "has_ary_aly_oly": has_target_suf,
            "has_ch_sh": ("ch" in w or "sh" in w),
        })

    # Vertical split: top (1-5), mid (6-10), bot (11-15)
    thirds = {}
    for name, lo, hi in [("top_1_5", 1, 5), ("mid_6_10", 6, 10), ("bot_11_15", 11, 15)]:
        sub = [x for x in m15_profile if lo <= x["pos"] <= hi]
        thirds[name] = {
            "words": [x["word"] for x in sub],
            "ary_aly_oly_count": sum(1 for x in sub if x["has_ary_aly_oly"]),
            "q_count": sum(1 for x in sub if x["pref"] == "q"),
            "r_count": sum(1 for x in sub if x["pref"] == "r"),
            "s_count": sum(1 for x in sub if x["pref"] == "s"),
        }

    # Mean position of each group
    def mean_pos(pred):
        ps = [x["pos"] for x in m15_profile if pred(x)]
        return round(sum(ps) / len(ps), 2) if ps else None, ps

    vertical_positions = {
        "ary_aly_oly": mean_pos(lambda x: x["has_ary_aly_oly"]),
        "q_prefix": mean_pos(lambda x: x["pref"] == "q"),
        "r_prefix": mean_pos(lambda x: x["pref"] == "r"),
        "s_prefix": mean_pos(lambda x: x["pref"] == "s"),
    }

    # 2. Rest of f66r (loci 16+)
    f66r_rest = [x for x in f66r_lines if x["line"] > 15]
    f66r_locus_summary = Counter()
    f66r_other_labels = []
    f66r_prose_tokens = []
    for x in f66r_rest:
        lt = x["locus_type"]
        f66r_locus_summary[lt] += len(x["tokens"])
        if "P" in lt:
            f66r_prose_tokens.extend(x["tokens"])
        else:
            f66r_other_labels.append({
                "line": x["line"],
                "locus_type": lt,
                "tokens": x["tokens"],
            })

    m15_words = [x["word"] for x in m15_profile]
    m15_set = set(m15_words)

    # 3. Quire 8 + boundary folios
    quire_folios = ["f57r", "f57v", "f58r", "f58v", "f65r", "f65v", "f66r", "f66v", "f67r1"]
    folio_context = {}
    for fol in quire_folios:
        flines = loci.get(fol, [])
        if fol == "f66r":
            toks = f66r_prose_tokens + [t for lbl in f66r_other_labels for t in lbl["tokens"]]
        else:
            toks = [t for x in flines for t in x["tokens"]]
        tset = set(toks)
        shared = sorted(m15_set & tset)
        n = len(toks)
        ary_cnt = sum(1 for t in toks if t.endswith(("ary", "aly", "oly")))
        q_cnt = sum(1 for t in toks if t.startswith("q"))
        r_cnt = sum(1 for t in toks if t.startswith("r"))
        no_chsh = sum(1 for t in toks if "ch" not in t and "sh" not in t)
        folio_context[fol] = {
            "header": headers.get(fol, ""),
            "n_tokens": n,
            "shared_with_m15": shared,
            "shared_counts": {w: toks.count(w) for w in shared},
            "ary_aly_oly_pct": round(100 * ary_cnt / n, 2) if n else 0.0,
            "q_pct": round(100 * q_cnt / n, 2) if n else 0.0,
            "r_pct": round(100 * r_cnt / n, 2) if n else 0.0,
            "no_chsh_pct": round(100 * no_chsh / n, 2) if n else 0.0,
        }

    # Check if any m15 word is a hapax or near-hapax in the entire manuscript
    all_counts = Counter()
    for fol, flines in loci.items():
        for x in flines:
            all_counts.update(x["tokens"])
    m15_corpus_freq = {w: all_counts[w] for w in m15_words}

    res = {
        "m15_vertical_profile": m15_profile,
        "m15_thirds": thirds,
        "m15_mean_positions": vertical_positions,
        "m15_corpus_freq": m15_corpus_freq,
        "f66r_rest_locus_token_counts": dict(f66r_locus_summary),
        "f66r_other_labels": f66r_other_labels,
        "quire_and_boundary_context": folio_context,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    print("=== 1. F66R.1-15 VERTICAL PROFILE ===")
    for x in m15_profile:
        tags = []
        if x["has_ary_aly_oly"]:
            tags.append(f"-{x['suf3']}")
        if x["pref"] in ("q", "r", "s"):
            tags.append(f"{x['pref']}-")
        print(f"  pos {x['pos']:2d} ({x['locus_type']:3s}): {x['word']:8s} | corpus_n={m15_corpus_freq[x['word']]:3d} | {' '.join(tags)}")

    print("\n=== 2. THIRDS (TOP 1-5 / MID 6-10 / BOT 11-15) ===")
    for k, v in thirds.items():
        print(f"  {k}: ary/aly/oly={v['ary_aly_oly_count']}/5, q-={v['q_count']}/5, r-={v['r_count']}/5, s-={v['s_count']}/5 | {v['words']}")
    print("  mean positions:", vertical_positions)

    print("\n=== 3. F66R OTHER LOCI & QUIRE 8 CONTEXT ===")
    print("  f66r rest locus token counts:", dict(f66r_locus_summary))
    print("  f66r other labels:", f66r_other_labels)
    for fol, info in folio_context.items():
        print(f"  {fol:5s} (n={info['n_tokens']:3d}) [{info['header']}]:")
        print(f"    ary/aly/oly={info['ary_aly_oly_pct']:5.2f}%, q-={info['q_pct']:5.2f}%, r-={info['r_pct']:5.2f}%, no_chsh={info['no_chsh_pct']:5.2f}%")
        print(f"    shared with m15: {info['shared_counts']}")


if __name__ == "__main__":
    main()
