import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
OUT_JSON = BASE_DIR / "margins_comparison.json"


def clean_word(w: str) -> str:
    w = re.sub(r"<![^>]*>", "", w)
    w = re.sub(r"<[^>]*>", "", w)
    w = re.sub(r"\[([^\]:]+):[^\]]+\]", r"\1", w)
    w = w.replace("{", "").replace("}", "")
    w = w.strip(".,!?* \t\r\n")
    return w


def parse_zl(path: Path):
    folio_meta = {}
    pages = defaultdict(list)
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m_page = re.match(r"^<([^.>]+)>\s+<!(.*)>$", line)
        if m_page:
            fol = m_page.group(1)
            meta = dict(re.findall(r"\$([A-Z])=([A-Za-z0-9]+)", m_page.group(2)))
            folio_meta[fol] = meta
            continue
        m_line = re.match(r"^<([^.>]+)\.(\d+)[^,]*,([^>]+)>\s+(.*)$", line)
        if m_line:
            pages[m_line.group(1)].append((int(m_line.group(2)), m_line.group(3), m_line.group(4)))
    return folio_meta, pages


def extract_words(text: str) -> list[str]:
    text = re.sub(r"<![^>]*>", "", text)
    text = re.sub(r"<[^>]*>", "", text)
    out = []
    for t in re.split(r"[.,\s]+", text):
        cw = clean_word(t)
        if cw and cw != "-":
            out.append(cw)
    return out


def shannon_entropy(seq: list[str]) -> float:
    n = len(seq)
    if n <= 1:
        return 0.0
    counts = Counter(seq)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def max_linear_autocorr(seq: list[str]) -> tuple[float, int | None]:
    n = len(seq)
    if n < 4:
        return 0.0, None
    best, best_lag = -1.0, None
    for lag in range(1, n // 2 + 1):
        matches = sum(1 for i in range(n - lag) if seq[i] == seq[i + lag])
        score = matches / (n - lag)
        if score > best:
            best, best_lag = score, lag
    return best, best_lag


def main():
    folio_meta, pages = parse_zl(ZL_PATH)
    targets = ["f49v", "f66r", "f76r"]

    # Collect margin chars & paired body lines for each folio
    results = {}
    all_special_signs = set()

    for fol in targets:
        lines = pages[fol]
        margin_chars = []
        margin_words = []
        body_lines = []
        paired_matches = 0
        paired_total = 0
        last_margin = None

        for lno, loc, txt in lines:
            if loc.endswith("L0"):
                cw = clean_word(txt)
                if fol == "f66r" and lno <= 15:
                    margin_words.extend(extract_words(txt))
                else:
                    margin_chars.append((lno, cw))
                    last_margin = cw
                    if cw.startswith("@"):
                        all_special_signs.add(cw)
            elif loc.endswith("P0"):
                ws = extract_words(txt)
                body_lines.append((lno, ws))
                if last_margin is not None and ws:
                    paired_total += 1
                    if ws[0].startswith(last_margin):
                        paired_matches += 1
                    last_margin = None

        seq = [c for _, c in margin_chars]
        n = len(seq)
        v = len(set(seq))
        ttr = round(v / n, 4) if n else 0.0
        h = shannon_entropy(seq)
        h_norm = round(h / math.log2(n), 4) if n > 1 else 0.0
        max_ac, best_lag = max_linear_autocorr(seq)

        # For f66r, also check offset=0 pairing (34 chars vs 32 body lines)
        if fol == "f66r":
            paired_total = min(len(seq), len(body_lines))
            paired_matches = sum(
                1 for i in range(paired_total)
                if body_lines[i][1] and body_lines[i][1][0].startswith(seq[i])
            )

        results[fol] = {
            "meta": folio_meta.get(fol, {}),
            "n_margin_chars": n,
            "v_unique_chars": v,
            "ttr": ttr,
            "h_norm": h_norm,
            "max_linear_autocorr": round(max_ac, 4),
            "best_lag": best_lag,
            "sequence": seq,
            "n_margin_words": len(margin_words),
            "n_body_lines": len(body_lines),
            "acrostic_matches": f"{paired_matches}/{paired_total}",
        }

    # Pairwise symbol overlap (Jaccard)
    sets = {fol: set(results[fol]["sequence"]) for fol in targets}
    overlaps = {}
    for i in range(len(targets)):
        for j in range(i + 1, len(targets)):
            a, b = targets[i], targets[j]
            inter = sorted(sets[a] & sets[b])
            union = sorted(sets[a] | sets[b])
            overlaps[f"{a}_vs_{b}"] = {
                "shared": inter,
                "n_shared": len(inter),
                "jaccard": round(len(inter) / len(union), 4) if union else 0.0,
            }

    # Check all special @...; signs across whole MS
    special_ms_hits = {}
    for sc in sorted(all_special_signs):
        hits = []
        for fol, lines in pages.items():
            for lno, loc, txt in lines:
                if sc in txt:
                    hits.append(f"{fol}.{lno}({loc})")
        special_ms_hits[sc] = hits

    out = {
        "folios": results,
        "pairwise_overlaps": overlaps,
        "special_signs_in_ms": special_ms_hits,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== SUMMARY TABLE: f49v vs f66r vs f76r ===")
    for fol in targets:
        r = results[fol]
        m = r["meta"]
        print(f"{fol} (Sec={m.get('I')}, Lang={m.get('L')}): N={r['n_margin_chars']}, V={r['v_unique_chars']}, TTR={r['ttr']}, H_norm={r['h_norm']}, MaxAC={r['max_linear_autocorr']} (lag={r['best_lag']}), Acrostic={r['acrostic_matches']}")
        print(f"  seq = {' '.join(r['sequence'])}")
    print("\n=== PAIRWISE OVERLAPS ===")
    for k, v in overlaps.items():
        print(f"  {k}: Jaccard={v['jaccard']} ({v['n_shared']} shared) -> {v['shared']}")
    print("\n=== SPECIAL @-SIGNS ACROSS WHOLE MS ===")
    for sc, hits in special_ms_hits.items():
        print(f"  {sc}: {len(hits)} hits -> {hits[:8]}")


if __name__ == "__main__":
    main()
