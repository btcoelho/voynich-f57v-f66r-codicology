import json
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/codex_structural_catalog.json"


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
                meta = dict(re.findall(r"\$([A-Z])=([^\s>]+)", hdr))
                headers[fol] = meta
                if fol not in folios:
                    folios[fol] = []
                    order.append(fol)
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                rare_signs = re.findall(r"@\d+;", text)
                text_nc = re.sub(r"<!.*?>", "", text)
                raw_toks = [t for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [clean_word(t) for t in raw_toks]
                toks = [t for t in toks if t]
                folios.setdefault(fol, []).append({
                    "line": lnum,
                    "locus_type": ltype,
                    "tokens": toks,
                    "rare_signs": rare_signs,
                })
    return order, headers, folios


def main():
    order, headers, folios = parse_zl(ZL_PATH)

    folio_records = []
    quires = defaultdict(lambda: defaultdict(list))  # Q -> B -> [folio_rec]
    marginal_catalog = []

    for fol in order:
        meta = headers.get(fol, {})
        lines = folios.get(fol, [])
        q = meta.get("Q", "?")
        b = meta.get("B", "?")
        i_sec = meta.get("I", "?")
        h = meta.get("H", "?")
        lang = meta.get("L", "?")
        x_mark = meta.get("X", "")

        prose_toks = []
        label_toks = []
        ring_toks = []
        l0_lines = 0
        l0_toks = []
        l0_single_char = 0
        lx_lines = 0
        lx_toks = []
        rare_cnt = 0
        locus_types = Counter()

        for ln in lines:
            lt = ln["locus_type"]
            # Strip leading @ / + / * / =
            lt_clean = re.sub(r"^[@+*=#~]", "", lt)
            locus_types[lt_clean] += 1
            rare_cnt += len(ln["rare_signs"])
            if lt_clean.startswith("P"):
                prose_toks.extend(ln["tokens"])
            elif lt_clean.startswith(("C", "R")):
                ring_toks.extend(ln["tokens"])
            elif lt_clean.startswith("L"):
                label_toks.extend(ln["tokens"])
                if lt_clean == "L0":
                    l0_lines += 1
                    l0_toks.extend(ln["tokens"])
                    if len(ln["tokens"]) == 1 and len(ln["tokens"][0]) <= 2:
                        l0_single_char += 1
                elif lt_clean == "Lx":
                    lx_lines += 1
                    lx_toks.extend(ln["tokens"])

        total_toks = len(prose_toks) + len(label_toks) + len(ring_toks)
        # Classify layout
        if len(ring_toks) > 0:
            layout = "Diagrama/Aneis+Texto" if len(prose_toks) > 0 else "Diagrama/Aneis"
        elif len(prose_toks) > 0 and (len(label_toks) > 0 or i_sec in ("H", "P", "B")):
            layout = "Texto+Desenho/Rotulos"
        elif len(prose_toks) > 0:
            layout = "Prosa_Pura"
        else:
            layout = "Rotulos/Sem_Prosa"

        rec = {
            "folio": fol,
            "Q": q,
            "P": meta.get("P", "?"),
            "B": b,
            "I": i_sec,
            "H": h,
            "L": lang,
            "X": x_mark,
            "layout": layout,
            "total_tokens": total_toks,
            "prose_tokens": len(prose_toks),
            "label_tokens": len(label_toks),
            "ring_tokens": len(ring_toks),
            "l0_lines": l0_lines,
            "l0_single_char": l0_single_char,
            "lx_lines": lx_lines,
            "rare_signs_n": rare_cnt,
        }
        folio_records.append(rec)
        quires[q][b].append(rec)

        if l0_lines > 0 or lx_lines > 0 or x_mark:
            all_marg = l0_toks + lx_toks
            n_m = len(all_marg)
            ary_m = round(100 * sum(1 for t in all_marg if t.endswith(("ary", "aly", "oly"))) / n_m, 1) if n_m else 0.0
            no_chsh_m = round(100 * sum(1 for t in all_marg if "ch" not in t and "sh" not in t) / n_m, 1) if n_m else 0.0
            marginal_catalog.append({
                "folio": fol,
                "Q": q, "B": b, "I": i_sec, "H": h, "L": lang, "X": x_mark,
                "l0_lines": l0_lines,
                "l0_tokens": len(l0_toks),
                "l0_single_char": l0_single_char,
                "lx_lines": lx_lines,
                "lx_tokens": len(lx_toks),
                "ary_aly_oly_pct": ary_m,
                "no_chsh_pct": no_chsh_m,
                "rare_signs_n": rare_cnt,
            })

    # Summarize bifolia
    bifolium_catalog = []
    quire_summary = {}
    for q in sorted(quires.keys()):
        q_hands = set()
        q_langs = set()
        q_secs = set()
        q_bifolia_n = 0
        for b in sorted(quires[q].keys()):
            frecs = quires[q][b]
            hands = sorted({r["H"] for r in frecs if r["H"] != "?"})
            langs = sorted({r["L"] for r in frecs if r["L"] != "?"})
            secs = sorted({r["I"] for r in frecs if r["I"] != "?"})
            q_hands.update(hands)
            q_langs.update(langs)
            q_secs.update(secs)
            q_bifolia_n += 1
            bifolium_catalog.append({
                "Q": q,
                "B": b,
                "folios": [r["folio"] for r in frecs],
                "hands": hands,
                "langs": langs,
                "sections": secs,
                "is_multihand": len(hands) > 1,
                "is_multilang": len(langs) > 1,
                "is_multisec": len(secs) > 1,
                "has_I_T": any(r["I"] == "T" for r in frecs),
                "has_X_or_L0_ge4": any(bool(r["X"]) or r["l0_lines"] >= 4 for r in frecs),
                "rare_signs_total": sum(r["rare_signs_n"] for r in frecs),
            })
        quire_summary[q] = {
            "n_bifolia": q_bifolia_n,
            "n_folios": sum(len(v) for v in quires[q].values()),
            "hands": sorted(q_hands),
            "langs": sorted(q_langs),
            "sections": sorted(q_secs),
        }

    layout_counts = Counter(r["layout"] for r in folio_records)
    multihand_bifolia = [b for b in bifolium_catalog if b["is_multihand"]]
    multilang_bifolia = [b for b in bifolium_catalog if b["is_multilang"]]
    l0_ge4 = [m for m in marginal_catalog if m["l0_lines"] >= 4]

    out = {
        "total_folios": len(folio_records),
        "total_quires": len(quire_summary),
        "total_bifolia": len(bifolium_catalog),
        "layout_counts": dict(layout_counts),
        "quire_summary": quire_summary,
        "multihand_bifolia": multihand_bifolia,
        "multilang_bifolia": multilang_bifolia,
        "marginal_l0_ge4": l0_ge4,
        "marginal_catalog_all": marginal_catalog,
        "bifolium_catalog": bifolium_catalog,
        "folio_records": folio_records,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"Total folios: {len(folio_records)} | Quires: {len(quire_summary)} | Bifolia: {len(bifolium_catalog)}")
    print("Layouts:", dict(layout_counts))
    print(f"Multihand bifolia ({len(multihand_bifolia)}):")
    for b in multihand_bifolia:
        print(f"  Q={b['Q']} B={b['B']}: {b['folios']} | hands={b['hands']} langs={b['langs']} secs={b['sections']} rare={b['rare_signs_total']}")
    print(f"Multilang bifolia ({len(multilang_bifolia)}):")
    for b in multilang_bifolia:
        print(f"  Q={b['Q']} B={b['B']}: {b['folios']} | langs={b['langs']} hands={b['hands']}")
    print(f"Marginal columns L0 >= 4 ({len(l0_ge4)}):")
    for m in l0_ge4:
        print(f"  {m['folio']:6s} (Q={m['Q']} B={m['B']} H={m['H']} I={m['I']}): L0_lines={m['l0_lines']}, L0_single={m['l0_single_char']}, Lx={m['lx_lines']}, X={m['X']}, ary={m['ary_aly_oly_pct']}%, no_chsh={m['no_chsh_pct']}%")
    print(f"All marginal/X folios count: {len(marginal_catalog)}")


if __name__ == "__main__":
    main()
