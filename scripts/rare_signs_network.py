import json
import re
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ZL_PATH = __import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "ZL3b-n.txt"
OUT_JSON = BASE_DIR / "rare_signs_network.json"


def main():
    lines = ZL_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()

    folio_meta = {}
    sign_hits = defaultdict(list)  # @NNN; -> list of dicts
    non_p0_signs = set()

    for line in lines:
        m_p = re.match(r"^<([^.>]+)>\s+<!(.*)>$", line)
        if m_p:
            fol = m_p.group(1)
            folio_meta[fol] = dict(re.findall(r"\$([A-Z])=([A-Za-z0-9]+)", m_p.group(2)))
            continue
        m_l = re.match(r"^<([^.>]+)\.(\d+)[^,]*,([^>]+)>\s+(.*)$", line)
        if m_l:
            fol, lno, loc, txt = m_l.group(1), int(m_l.group(2)), m_l.group(3), m_l.group(4)
            specs = re.findall(r"@\d+;", txt)
            for s in specs:
                is_p0 = loc.endswith("P0")
                if not is_p0:
                    non_p0_signs.add(s)
                meta = folio_meta.get(fol, {})
                sign_hits[s].append({
                    "folio": fol,
                    "line": lno,
                    "loc": loc,
                    "is_prose_P0": is_p0,
                    "section": meta.get("I", "?"),
                    "lang": meta.get("L", "?"),
                    "quire": meta.get("Q", "?"),
                })

    # Filter to the 26 signs that appear in non-P0 positions
    network = {}
    folio_links = defaultdict(list)  # (fol1, fol2) -> list of shared signs
    multi_folio_signs = []

    for s in sorted(non_p0_signs):
        hits = sign_hits[s]
        folios = sorted(set(h["folio"] for h in hits))
        non_p0_folios = sorted(set(h["folio"] for h in hits if not h["is_prose_P0"]))
        network[s] = {
            "total_hits": len(hits),
            "non_p0_hits": sum(1 for h in hits if not h["is_prose_P0"]),
            "p0_hits": sum(1 for h in hits if h["is_prose_P0"]),
            "folios": folios,
            "non_p0_folios": non_p0_folios,
            "hits": hits,
        }
        if len(folios) > 1:
            multi_folio_signs.append((s, folios, hits))
            for i in range(len(folios)):
                for j in range(i + 1, len(folios)):
                    folio_links[(folios[i], folios[j])].append(s)

    report = {
        "n_non_p0_special_signs": len(non_p0_signs),
        "n_multi_folio_signs": len(multi_folio_signs),
        "folio_pairs": [
            {"f1": f1, "f2": f2, "shared_signs": sorted(set(ss))}
            for (f1, f2), ss in sorted(folio_links.items(), key=lambda x: (-len(x[1]), x[0]))
        ],
        "signs": network,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Total non-P0 special signs: {len(non_p0_signs)}")
    print(f"Signs appearing in >= 2 folios: {len(multi_folio_signs)}\n")
    print("=== MULTI-FOLIO SIGNS (CROSS-FOLIO BRIDGES) ===")
    for s, fols, hits in multi_folio_signs:
        desc = [f"{h['folio']}.{h['line']}({h['loc']},{h['section']}/{h['lang']},Q={h['quire']})" for h in hits]
        print(f"  {s:<6} ({len(hits)} hits, {len(fols)} folios): {' | '.join(desc)}")

    print("\n=== SINGLE-FOLIO NON-P0 SIGNS ===")
    for s in sorted(non_p0_signs):
        if len(network[s]["folios"]) == 1:
            hits = network[s]["hits"]
            desc = [f"{h['folio']}.{h['line']}({h['loc']},{h['section']}/{h['lang']})" for h in hits]
            print(f"  {s:<6} ({len(hits)} hits): {', '.join(desc)}")


if __name__ == "__main__":
    main()
