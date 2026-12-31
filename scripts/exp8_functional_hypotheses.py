import json
import math
import re
from collections import Counter

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/exp8_results.json"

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
    folios = {}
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
                text_nc = re.sub(r"<!.*?>", "", text)
                raw_toks = [t for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [clean_word(t) for t in raw_toks]
                toks = [t for t in toks if t]
                folios.setdefault(fol, []).append({
                    "line": lnum,
                    "locus_type": ltype,
                    "is_para_start": is_para_start,
                    "tokens": toks,
                })
    return headers, folios


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    rx = sorted(range(n), key=lambda i: xs[i])
    ry = sorted(range(n), key=lambda i: ys[i])
    rank_x = [0] * n
    rank_y = [0] * n
    for r, i in enumerate(rx):
        rank_x[i] = r + 1
    for r, i in enumerate(ry):
        rank_y[i] = r + 1
    d2 = sum((rank_x[i] - rank_y[i]) ** 2 for i in range(n))
    return round(1 - (6 * d2) / (n * (n * n - 1)), 4)


def main():
    headers, folios = parse_zl(ZL_PATH)

    # --- H8a: Index / Repertoire tests ---
    # 1. Paragraph counts and coverage in f58r, f58v, f66r body
    h8a_para = {}
    for fol in ("f58r", "f58v", "f66r"):
        paras = []
        cur = []
        for x in folios[fol]:
            if fol == "f66r" and 1 <= x["line"] <= 15:
                continue
            if "P" not in x["locus_type"]:
                continue
            if x["is_para_start"] and cur:
                paras.append(cur)
                cur = []
            cur.extend(x["tokens"])
        if cur:
            paras.append(cur)
        para_hits = [sorted(M15_SET & set(p)) for p in paras]
        h8a_para[fol] = {
            "n_paragraphs": len(paras),
            "paras_with_m15_hit": sum(1 for h in para_hits if h),
            "hits_per_para": para_hits,
        }

    # 2. Order correlation (Spearman) between M15 vertical order (1..15) and first occurrence in f58r
    f58r_toks = [t for x in folios["f58r"] for t in x["tokens"]]
    shared_f58r = [(i + 1, w, f58r_toks.index(w) + 1) for i, w in enumerate(M15_WORDS) if w in f58r_toks]
    rho_f58r = spearman([x[0] for x in shared_f58r], [x[2] for x in shared_f58r])

    # --- H8b: Specialized Nomenclature tests ---
    # Distribution of the 9 non-hapax M15 words across sections ($I) and locus types (Prose P vs Label L)
    section_totals = Counter()
    section_m15_hits = Counter()
    word_dist = {}
    for w in M15_WORDS:
        word_dist[w] = {"total": 0, "in_P": 0, "in_L": 0, "by_I": Counter(), "by_H": Counter()}

    for fol, lines in folios.items():
        meta = headers.get(fol, {})
        sec = meta.get("I", "?")
        hnd = meta.get("H", "?")
        for x in lines:
            if fol == "f66r" and 1 <= x["line"] <= 15:
                continue
            lt = x["locus_type"]
            cls = "L" if "L" in lt else ("P" if "P" in lt else "O")
            for t in x["tokens"]:
                section_totals[sec] += 1
                if t in M15_SET:
                    section_m15_hits[sec] += 1
                    word_dist[t]["total"] += 1
                    if cls == "P":
                        word_dist[t]["in_P"] += 1
                    elif cls == "L":
                        word_dist[t]["in_L"] += 1
                    word_dist[t]["by_I"][sec] += 1
                    word_dist[t]["by_H"][hnd] += 1

    sec_rates = {}
    for sec, tot in sorted(section_totals.items()):
        hits = section_m15_hits[sec]
        sec_rates[sec] = {
            "total_tokens": tot,
            "m15_hits": hits,
            "rate_per_1000": round(1000 * hits / tot, 3) if tot else 0.0,
        }

    # Total in_L vs in_P for the 9 repeated words (excluding f66r.1-15)
    tot_in_P = sum(v["in_P"] for v in word_dist.values())
    tot_in_L = sum(v["in_L"] for v in word_dist.values())
    tot_occ = sum(v["total"] for v in word_dist.values())

    # Compare M15 hapax rate (40%) against all real label lists of 8..35 tokens
    corpus_counts = Counter(t for fol, lines in folios.items() for x in lines for t in x["tokens"])
    lbl_lists_hapax = []
    for fol, lines in folios.items():
        if fol == "f66r":
            continue
        ltoks = [t for x in lines if "L" in x["locus_type"] for t in x["tokens"]]
        if 8 <= len(ltoks) <= 35:
            hp = 100.0 * sum(1 for t in ltoks if corpus_counts[t] == 1) / len(ltoks)
            lbl_lists_hapax.append((fol, headers.get(fol, {}).get("I", "?"), len(ltoks), round(hp, 2)))
    lbl_lists_hapax.sort(key=lambda x: -x[3])

    # --- H8c: Correspondence Register across Quire 8 (f57r, f57v, f58r, f58v, f65r/v, f66r, f66v) ---
    # Check whether M15 combines distinct structural profiles from Quire 8 folios:
    # Specifically: f57v (r-, no_chsh), f58r/v (-ary/-aly/-oly, q-, 5 shared words), f66r/f57r/f66v (Hand 5, dary/qokal/saiin)
    q8_fols = ["f57r", "f57v", "f58r", "f58v", "f65v", "f66r", "f66v"]
    q8_profiles = {}
    for fol in q8_fols:
        toks = []
        for x in folios[fol]:
            if fol == "f66r" and 1 <= x["line"] <= 15:
                continue
            toks.extend(x["tokens"])
        n = len(toks)
        q8_profiles[fol] = {
            "H": headers[fol].get("H", "?"),
            "I": headers[fol].get("I", "?"),
            "n": n,
            "r_pct": round(100 * sum(1 for t in toks if t.startswith("r")) / n, 2),
            "q_pct": round(100 * sum(1 for t in toks if t.startswith("q")) / n, 2),
            "ary_aly_oly_pct": round(100 * sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n, 2),
            "no_chsh_pct": round(100 * sum(1 for t in toks if "ch" not in t and "sh" not in t) / n, 2),
            "shared_m15": sorted(M15_SET & set(toks)),
        }

    # Check internal partition of M15 into non-overlapping subsets:
    # Subset A (shared with f58r/v): qor, ykeol, ykaly, saiin, qokal (5)
    # Subset B (r-initial, like f57v's r- spike): rary, rals, raral (3)
    # Subset C (remaining -ary/-aly/-oly or s-/f-/q- hapax/rare): dary, saly, salf, fary, qotesy, doly, qolsa (7)
    # Measure if Subset A and Subset B are completely disjoint and how each word distributes
    word_dist_clean = {
        w: {
            "total_outside_m15": v["total"],
            "in_P": v["in_P"],
            "in_L": v["in_L"],
            "by_I": dict(v["by_I"]),
            "by_H": dict(v["by_H"]),
        }
        for w, v in word_dist.items()
    }

    out = {
        "H8a_index_repertoire": {
            "paragraph_coverage": h8a_para,
            "f58r_order_pairs": shared_f58r,
            "f58r_spearman_rho": rho_f58r,
        },
        "H8b_specialized_nomenclature": {
            "outside_m15_total_occurrences": tot_occ,
            "outside_m15_in_prose_P": tot_in_P,
            "outside_m15_in_labels_L": tot_in_L,
            "section_rates_per_1000": sec_rates,
            "short_label_lists_hapax_top5": lbl_lists_hapax[:5],
            "short_label_lists_hapax_mean": round(sum(x[3] for x in lbl_lists_hapax) / len(lbl_lists_hapax), 2),
            "m15_hapax_pct": 40.0,
            "word_distributions": word_dist_clean,
        },
        "H8c_correspondence_register": {
            "quire8_folio_profiles": q8_profiles,
        },
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== H8a: INDEX / REPERTOIRE ===")
    for fol, info in h8a_para.items():
        print(f"  {fol}: {info['paras_with_m15_hit']}/{info['n_paragraphs']} paragraphs have M15 hits | {info['hits_per_para']}")
    print("  f58r order pairs (m15_pos, word, f58r_tok_idx):", shared_f58r, "| Spearman rho =", rho_f58r)

    print("\n=== H8b: SPECIALIZED NOMENCLATURE ===")
    print(f"  Outside f66r.1-15: total={tot_occ} occurrences -> in_Prose={tot_in_P} ({100*tot_in_P/tot_occ:.1f}%), in_Labels={tot_in_L} ({100*tot_in_L/tot_occ:.1f}%)")
    print("  Rates per 1000 tokens by section ($I):")
    for sec, info in sorted(sec_rates.items(), key=lambda kv: -kv[1]["rate_per_1000"]):
        print(f"    I={sec:2s}: {info['rate_per_1000']:6.3f} / 1000 ({info['m15_hits']}/{info['total_tokens']})")
    print(f"  Hapax rate: M15=40.0% vs 36 short label lists mean={out['H8b_specialized_nomenclature']['short_label_lists_hapax_mean']}% | top5={lbl_lists_hapax[:5]}")

    print("\n=== H8c: CORRESPONDENCE REGISTER IN QUIRE 8 ===")
    for fol, p in q8_profiles.items():
        print(f"  {fol:5s} (H={p['H']} I={p['I']} n={p['n']:3d}): r-={p['r_pct']:4.2f}%, q-={p['q_pct']:5.2f}%, ary={p['ary_aly_oly_pct']:5.2f}%, no_chsh={p['no_chsh_pct']:5.2f}% | shared={p['shared_m15']}")


if __name__ == "__main__":
    main()
