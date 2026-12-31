import json
import re
from collections import Counter, defaultdict

ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/mod6b_all_marginal_loci_and_X.json"


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    w = w.replace("-", "")
    return w.strip()


def main():
    headers = {}
    folios = defaultdict(list)
    with open(ZL_PATH, "r", encoding="utf-8", errors="replace") as f:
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
                folios[fol].append({"line": lnum, "raw_lt": ltype, "lt": lt, "tokens": toks, "raw_text": text})

    # 1. Inspect f75v L0 lines
    f75v_l0 = [x for x in folios["f75v"] if x["lt"].startswith("L")]

    # 2. All folios with $X header tag
    x_folios = []
    for fol, hdr in sorted(headers.items()):
        if hdr.get("X", ""):
            p_n = sum(1 for x in folios[fol] if x["lt"].startswith("P"))
            l0_s = sum(1 for x in folios[fol] if x["lt"] == "L0" and len(x["tokens"]) == 1 and len(x["tokens"][0]) <= 2)
            x_folios.append({
                "folio": fol, "Q": hdr.get("Q", ""), "H": hdr.get("H", ""), "I": hdr.get("I", ""),
                "X": hdr.get("X", ""), "n_prose_lines": p_n, "n_L0_single": l0_s
            })

    # 3. All folios with n_prose_lines >= 15 and ANY L* locus (L0, L1, L2, etc.)
    prose_with_any_L = []
    for fol, lines in sorted(folios.items()):
        p_n = sum(1 for x in lines if x["lt"].startswith("P"))
        l_lines = [x for x in lines if x["lt"].startswith("L")]
        if p_n >= 15 and l_lines:
            l_single = [x["tokens"][0] for x in l_lines if len(x["tokens"]) == 1 and len(x["tokens"][0]) <= 2]
            lt_counts = Counter(x["lt"] for x in l_lines)
            hdr = headers.get(fol, {})
            prose_with_any_L.append({
                "folio": fol, "Q": hdr.get("Q", ""), "H": hdr.get("H", ""), "I": hdr.get("I", ""), "X": hdr.get("X", ""),
                "n_prose_lines": p_n, "n_L_total": len(l_lines), "n_L_single": len(l_single),
                "lt_counts": dict(lt_counts)
            })

    out = {
        "f75v_L_lines": [{"line": x["line"], "raw_lt": x["raw_lt"], "tokens": x["tokens"]} for x in f75v_l0],
        "all_X_folios": x_folios,
        "all_prose15_with_any_L": prose_with_any_L,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("f75v L lines:", out["f75v_L_lines"])
    print("\nAll $X folios (n=%d):" % len(x_folios))
    for r in x_folios:
        print(" ", r)
    print("\nAll prose>=15 folios with ANY L* locus (n=%d):" % len(prose_with_any_L))
    for r in prose_with_any_L:
        print(" ", r)


if __name__ == "__main__":
    main()
