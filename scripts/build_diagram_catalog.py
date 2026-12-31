import json
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/diagram_catalog.json"


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def parse_zl(path):
    headers = {}
    folios = {}
    order = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                hdr = m_hdr.group(2)
                headers[fol] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", hdr))
                if fol not in folios:
                    folios[fol] = []
                    order.append(fol)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                text_nc = re.sub(r"<!.*?>", "", text)
                raw_toks = [t for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [clean_word(t) for t in raw_toks]
                toks = [t for t in toks if t]
                folios.setdefault(fol, []).append({
                    "line": lnum,
                    "locus_type": ltype,
                    "tokens": toks,
                })
    return order, headers, folios


def max_autocorr(seq):
    n = len(seq)
    if n < 8:
        return 0.0, 0
    best_ac = 0.0
    best_lag = 0
    for lag in range(2, n // 2 + 1):
        matches = sum(1 for i in range(n) if seq[i] == seq[(i + lag) % n])
        ac = matches / n
        if ac > best_ac:
            best_ac = ac
            best_lag = lag
    return round(best_ac, 4), best_lag


def morph_stats(toks):
    n = len(toks)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "mean_len": round(sum(len(t) for t in toks) / n, 2),
        "single_char_pct": round(100 * sum(1 for t in toks if len(t) == 1) / n, 1),
        "ary_aly_oly_pct": round(100 * sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n, 1),
        "no_chsh_pct": round(100 * sum(1 for t in toks if "ch" not in t and "sh" not in t) / n, 1),
        "q_pct": round(100 * sum(1 for t in toks if t.startswith("q")) / n, 1),
        "r_pct": round(100 * sum(1 for t in toks if t.startswith("r")) / n, 1),
        "ttr": round(len(set(toks)) / n, 3),
    }


def main():
    order, headers, folios = parse_zl(ZL_PATH)

    diagram_folios = []
    ring_loci_all = []
    geom_buckets = defaultdict(list)  # C_ring, R_radial, L_label, P_prose
    by_hand = defaultdict(list)

    for fol in order:
        meta = headers.get(fol, {})
        lines = folios.get(fol, [])
        h = meta.get("H", "?")
        q = meta.get("Q", "?")
        i_sec = meta.get("I", "?")

        # Group tokens by locus prefix & exact locus group
        c_toks = []
        r_toks = []
        l_toks = []
        p_toks = []
        ring_groups = defaultdict(list)  # e.g., C1, C2, R1, R2

        for ln in lines:
            lt = re.sub(r"^[@+*=#~]", "", ln["locus_type"])
            toks = ln["tokens"]
            if lt.startswith("C"):
                c_toks.extend(toks)
                ring_groups[lt].extend(toks)
                geom_buckets["C_circular"].extend(toks)
            elif lt.startswith("R"):
                r_toks.extend(toks)
                ring_groups[lt].extend(toks)
                geom_buckets["R_radial"].extend(toks)
            elif lt.startswith("L"):
                l_toks.extend(toks)
                geom_buckets["L_labels_in_diag"].extend(toks)
            elif lt.startswith("P"):
                p_toks.extend(toks)
                geom_buckets["P_prose_in_diag"].extend(toks)

        if not c_toks and not r_toks:
            continue

        # Analyze each C*/R* ring on this folio
        folio_rings_info = []
        max_fol_ac = 0.0
        max_fol_lag = 0
        for rg, rtoks in sorted(ring_groups.items()):
            ac, lag = max_autocorr(rtoks)
            st = morph_stats(rtoks)
            r_info = {
                "folio": fol,
                "Q": q, "H": h, "I": i_sec,
                "locus": rg,
                **st,
                "max_ac": ac,
                "best_lag": lag,
            }
            folio_rings_info.append(r_info)
            ring_loci_all.append(r_info)
            if ac > max_fol_ac:
                max_fol_ac = ac
                max_fol_lag = lag

        all_diag_toks = c_toks + r_toks + l_toks
        f_rec = {
            "folio": fol,
            "Q": q, "H": h, "I": i_sec,
            "n_ring_loci": len(ring_groups),
            "ring_loci_names": sorted(ring_groups.keys()),
            "has_prose": len(p_toks) > 0,
            "c_tokens": len(c_toks),
            "r_tokens": len(r_toks),
            "l_tokens": len(l_toks),
            "p_tokens": len(p_toks),
            "max_ring_ac": max_fol_ac,
            "max_ring_lag": max_fol_lag,
            "diag_morph": morph_stats(all_diag_toks),
        }
        diagram_folios.append(f_rec)
        by_hand[h].append(f_rec)

    # Top periodic rings across all 28 diagram folios
    ring_loci_sorted_ac = sorted(ring_loci_all, key=lambda x: (-x["max_ac"], -x["n"]))
    # Single-char / short-token rings (mean_len <= 2.5)
    short_rings = [r for r in ring_loci_all if r["mean_len"] <= 2.5]

    geom_summary = {k: morph_stats(v) for k, v in geom_buckets.items()}
    hand_summary = {}
    for h, flist in sorted(by_hand.items()):
        hand_summary[h] = {
            "n_diagram_folios": len(flist),
            "folios": [x["folio"] for x in flist],
            "sections": sorted({x["I"] for x in flist}),
            "with_prose": sum(1 for x in flist if x["has_prose"]),
            "mean_ring_loci": round(sum(x["n_ring_loci"] for x in flist) / len(flist), 2),
        }

    out = {
        "n_diagram_folios": len(diagram_folios),
        "n_ring_loci": len(ring_loci_all),
        "diagram_folios": diagram_folios,
        "top15_periodic_rings": ring_loci_sorted_ac[:15],
        "short_token_rings_meanlen_le_2.5": short_rings,
        "geometry_vs_writing": geom_summary,
        "by_hand_summary": hand_summary,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"=== 1. DIAGRAM FOLIOS: {len(diagram_folios)} | RING/RADIAL LOCI: {len(ring_loci_all)} ===")
    for f in diagram_folios:
        print(f"  {f['folio']:6s} (Q={f['Q']} H={f['H']} I={f['I']}): rings={f['n_ring_loci']} {f['ring_loci_names']} | C={f['c_tokens']} R={f['r_tokens']} L={f['l_tokens']} P={f['p_tokens']} | maxAC={f['max_ring_ac']} (lag={f['max_ring_lag']})")

    print("\n=== 2. TOP 10 PERIODIC RINGS (MaxAC) ===")
    for r in ring_loci_sorted_ac[:10]:
        print(f"  {r['folio']:6s} {r['locus']:4s} (H={r['H']} n={r['n']:3d}): maxAC={r['max_ac']:.4f} lag={r['best_lag']:2d} | mean_len={r['mean_len']}, single%={r['single_char_pct']}, TTR={r['ttr']}")

    print(f"\n=== 3. SHORT-TOKEN RINGS (mean_len <= 2.5, n={len(short_rings)}) ===")
    for r in short_rings:
        print(f"  {r['folio']:6s} {r['locus']:4s} (H={r['H']} n={r['n']:3d}): mean_len={r['mean_len']}, single%={r['single_char_pct']}, maxAC={r['max_ac']} (lag={r['best_lag']})")

    print("\n=== 4. BY HAND SUMMARY ===")
    for h, info in hand_summary.items():
        print(f"  Hand {h}: {info}")

    print("\n=== 5. GEOMETRY VS WRITING (C_circular vs R_radial vs L_labels vs P_prose) ===")
    for k, st in geom_summary.items():
        print(f"  {k:18s}: {st}")


if __name__ == "__main__":
    main()
