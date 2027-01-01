import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
OUT_JSON = BASE_DIR / "f66r_analysis.json"


def clean_word(w: str) -> str:
    # Remove IVTFF inline markers, uncertainties, and keep base EVA/extended tokens
    w = re.sub(r"<![^>]*>", "", w)
    w = re.sub(r"<[^>]*>", "", w)
    w = re.sub(r"\[([^\]:]+):[^\]]+\]", r"\1", w)  # take first reading in [a:b]
    w = w.replace("{", "").replace("}", "")
    w = w.strip(".,!?* \t\r\n")
    return w


def parse_zl(path: Path):
    folio_meta = {}
    pages = defaultdict(list)  # folio -> list of (locus_type, line_no, raw_text)
    current_folio = None

    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m_page = re.match(r"^<([^.>]+)>\s+<!(.*)>$", line)
        if m_page:
            current_folio = m_page.group(1)
            meta_str = m_page.group(2)
            meta = dict(re.findall(r"\$([A-Z])=([A-Za-z0-9]+)", meta_str))
            folio_meta[current_folio] = meta
            continue

        m_line = re.match(r"^<([^.>]+)\.(\d+)[^,]*,([^>]+)>\s+(.*)$", line)
        if m_line:
            fol = m_line.group(1)
            lno = int(m_line.group(2))
            loc = m_line.group(3)
            txt = m_line.group(4)
            pages[fol].append((lno, loc, txt))
    return folio_meta, pages


def extract_words(text: str) -> list[str]:
    text = re.sub(r"<![^>]*>", "", text)
    text = re.sub(r"<[^>]*>", "", text)
    tokens = re.split(r"[.,\s]+", text)
    out = []
    for t in tokens:
        cw = clean_word(t)
        if cw and cw != "-":
            out.append(cw)
    return out


def cosine_sim(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    num = sum(c1[k] * c2[k] for k in common)
    den1 = math.sqrt(sum(v * v for v in c1.values()))
    den2 = math.sqrt(sum(v * v for v in c2.values()))
    return num / (den1 * den2) if den1 and den2 else 0.0


def main():
    folio_meta, pages = parse_zl(ZL_PATH)

    # 1. Extract f66r components
    f66r_lines = pages["f66r"]
    margin_words = []   # lines 1..15
    margin_chars = []   # lines 16..49
    paragraphs = []     # list of list of (lno, words)
    cur_p = []
    lx_words = []

    for lno, loc, txt in f66r_lines:
        if 1 <= lno <= 15:
            margin_words.append((lno, extract_words(txt)))
        elif 16 <= lno <= 49:
            margin_chars.append((lno, clean_word(txt)))
        elif 50 <= lno <= 81:
            is_new = "<%>" in txt
            is_end = "<$>" in txt
            ws = extract_words(txt)
            if is_new and cur_p:
                paragraphs.append(cur_p)
                cur_p = []
            cur_p.append((lno, ws))
            if is_end:
                paragraphs.append(cur_p)
                cur_p = []
        elif loc.endswith("Lx"):
            lx_words.extend(extract_words(txt))
    if cur_p:
        paragraphs.append(cur_p)

    # Flatten f66r main text
    f66r_all_words = [w for p in paragraphs for _, ws in p for w in ws]
    f66r_word_set = set(f66r_all_words)

    # 2. Build section corpora (excluding f66r itself)
    section_counts = defaultdict(Counter)
    word_locations = defaultdict(list)

    for fol, lines in pages.items():
        if fol == "f66r":
            continue
        sec = folio_meta.get(fol, {}).get("I", "?")
        lang = folio_meta.get(fol, {}).get("L", "?")
        sec_key = f"{sec}(L={lang})"
        for lno, loc, txt in lines:
            ws = extract_words(txt)
            section_counts[sec_key].update(ws)
            for w in ws:
                if len(word_locations[w]) < 50:
                    word_locations[w].append(f"{fol}.{lno}")

    # 3. Check margin words occurrence in f66r and across MS
    mword_flat = [w for _, ws in margin_words for w in ws]
    mword_stats = []
    for lno, ws in margin_words:
        for w in ws:
            in_f66r = f66r_all_words.count(w)
            other_cnt = sum(c[w] for c in section_counts.values())
            sample_locs = word_locations[w][:5]
            mword_stats.append({
                "line": lno,
                "word": w,
                "in_f66r_body": in_f66r,
                "elsewhere_in_ms": other_cnt,
                "sample_locs": sample_locs,
            })

    # 4. Check margin chars vs f66r body lines (16..49 vs 50..81)
    # Also check @169, @172, @195 across whole MS
    special_chars = ["@169;", "@172;", "@195;"]
    special_hits = {}
    for sc in special_chars:
        hits = []
        for fol, lines in pages.items():
            for lno, loc, txt in lines:
                if sc in txt:
                    hits.append(f"{fol}.{lno}({loc})")
        special_hits[sc] = hits

    # Test if margin chars match line-initial chars of body lines (34 chars vs 32 lines)
    body_lines = [(lno, ws) for p in paragraphs for lno, ws in p]
    exact_init_matches_offset0 = sum(
        1 for i in range(min(len(margin_chars), len(body_lines)))
        if body_lines[i][1] and body_lines[i][1][0].startswith(margin_chars[i][1])
    )

    # 5. Paragraph-by-paragraph lexical profile & cosine similarity to sections
    para_profiles = []
    top_sections = [k for k, c in sorted(section_counts.items(), key=lambda x: -sum(x[1].values()))[:8]]
    for idx, p in enumerate(paragraphs, 1):
        p_words = [w for _, ws in p for w in ws]
        c_p = Counter(p_words)
        sims = {sec: round(cosine_sim(c_p, section_counts[sec]), 4) for sec in top_sections}
        best_sec = max(sims.items(), key=lambda x: x[1])
        para_profiles.append({
            "paragraph": f"P{idx}",
            "lines": f"{p[0][0]}-{p[-1][0]}",
            "n_lines": len(p),
            "n_words": len(p_words),
            "first_word": p_words[0] if p_words else "",
            "best_section": best_sec[0],
            "best_sim": best_sec[1],
            "sims": sims,
        })

    # Overall f66r cosine similarity & margin words cosine similarity
    c_all = Counter(f66r_all_words)
    c_mw = Counter(mword_flat)
    overall_sims = {sec: round(cosine_sim(c_all, section_counts[sec]), 4) for sec in top_sections}
    margin_sims = {sec: round(cosine_sim(c_mw, section_counts[sec]), 4) for sec in top_sections}

    # 6. Compare f49v and f76r margin columns
    other_margins = {}
    for fol in ["f49v", "f76r"]:
        m_lines = [(lno, loc, clean_word(txt)) for lno, loc, txt in pages[fol] if "L0" in loc or "L" in loc]
        other_margins[fol] = {"total_margin_entries": len(m_lines), "sample": m_lines[:10]}

    report = {
        "f66r_summary": {
            "meta": folio_meta.get("f66r"),
            "n_margin_words": len(mword_flat),
            "n_margin_chars": len(margin_chars),
            "n_paragraphs": len(paragraphs),
            "n_body_lines": len(body_lines),
            "n_body_words": len(f66r_all_words),
            "lx_words": lx_words,
        },
        "margin_words_occurrence": mword_stats,
        "special_signs_in_ms": special_hits,
        "margin_char_vs_body_init_offset0": exact_init_matches_offset0,
        "paragraph_profiles": para_profiles,
        "overall_f66r_section_sims": overall_sims,
        "margin_words_section_sims": margin_sims,
        "other_margin_folios": other_margins,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== f66r SUMMARY ===")
    print(json.dumps(report["f66r_summary"], indent=2))
    print("\n=== MARGIN WORDS (f66r.1-15) IN BODY vs MS ===")
    for r in mword_stats:
        print(f"  L{r['line']:2d} {r['word']:<10} | in_f66r={r['in_f66r_body']} | elsewhere={r['elsewhere_in_ms']:3d} | samples={r['sample_locs'][:3]}")
    print("\n=== SPECIAL SIGNS ACROSS WHOLE MS ===")
    for sc, hits in special_hits.items():
        print(f"  {sc}: {len(hits)} hits -> {hits[:10]}")
    print(f"\n=== MARGIN CHAR vs BODY LINE-INITIAL (offset=0): {exact_init_matches_offset0}/{len(body_lines)} ===")
    print("\n=== PARAGRAPH SECTION AFFINITY (COSINE SIM) ===")
    for pp in para_profiles:
        print(f"  {pp['paragraph']} (L{pp['lines']}, {pp['n_words']}w, init={pp['first_word']}): best={pp['best_section']} ({pp['best_sim']})")
    print("\n=== OVERALL f66r BODY vs SECTIONS ===")
    for k, v in sorted(overall_sims.items(), key=lambda x: -x[1]):
        print(f"  {k:<12}: {v:.4f}")
    print("\n=== MARGIN WORDS (15w) vs SECTIONS ===")
    for k, v in sorted(margin_sims.items(), key=lambda x: -x[1]):
        print(f"  {k:<12}: {v:.4f}")


if __name__ == "__main__":
    main()
