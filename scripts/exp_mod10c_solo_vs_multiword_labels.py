import json
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod10c_solo_vs_multiword_labels.json")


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


def summarize(toks):
    n = len(toks)
    if not n:
        return {"n_tokens": 0}
    return {
        "n_tokens": n,
        "mean_len": round(sum(len(t) for t in toks) / n, 2),
        "q_pct": round(100.0 * sum(1 for t in toks if t.startswith("q")) / n, 2),
        "no_chsh_pct": round(100.0 * sum(1 for t in toks if "ch" not in t and "sh" not in t) / n, 2),
        "ary_pct": round(100.0 * sum(1 for t in toks if t.endswith(("ary", "aly", "oly"))) / n, 2),
    }


def main():
    random.seed(42)
    headers, folios = parse_zl(ZL_PATH)

    solo_lbl = []
    multi_lbl = []
    prose_all = []
    by_hand = defaultdict(lambda: {"solo": [], "multi": [], "prose": []})
    by_folio_multi = defaultdict(lambda: {"solo": [], "multi": [], "prose": []})

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        h = hdr.get("H", "")
        if h not in ("1", "2", "3", "4", "5"):
            continue
        for ln in lines:
            if ln["lt"].startswith("P"):
                prose_all.extend(ln["tokens"])
                by_hand[f"H{h}"]["prose"].extend(ln["tokens"])
                by_folio_multi[fol]["prose"].extend(ln["tokens"])
            elif ln["lt"].startswith("L"):
                if len(ln["tokens"]) == 1:
                    solo_lbl.extend(ln["tokens"])
                    by_hand[f"H{h}"]["solo"].extend(ln["tokens"])
                    by_folio_multi[fol]["solo"].extend(ln["tokens"])
                else:
                    multi_lbl.extend(ln["tokens"])
                    by_hand[f"H{h}"]["multi"].extend(ln["tokens"])
                    by_folio_multi[fol]["multi"].extend(ln["tokens"])

    # Within-folio paired comparison: folios that have BOTH multi-word labels and prose
    paired_multi_vs_prose = []
    paired_multi_vs_solo = []
    for fol, d in sorted(by_folio_multi.items()):
        if d["multi"] and d["prose"]:
            sm = summarize(d["multi"])
            sp = summarize(d["prose"])
            paired_multi_vs_prose.append({
                "folio": fol,
                "H": headers[fol].get("H"),
                "n_multi": sm["n_tokens"],
                "n_prose": sp["n_tokens"],
                "dq": sm["q_pct"] - sp["q_pct"],
                "dno_chsh": sm["no_chsh_pct"] - sp["no_chsh_pct"],
                "dary": sm["ary_pct"] - sp["ary_pct"],
            })
        if d["multi"] and d["solo"]:
            sm = summarize(d["multi"])
            ss = summarize(d["solo"])
            paired_multi_vs_solo.append({
                "folio": fol,
                "dq": sm["q_pct"] - ss["q_pct"],
                "dno_chsh": sm["no_chsh_pct"] - ss["no_chsh_pct"],
                "dary": sm["ary_pct"] - ss["ary_pct"],
            })

    def boot_paired(lst, key):
        vals = [x[key] for x in lst]
        obs = sum(vals) / len(vals)
        bs = sorted(sum(random.choice(vals) for _ in vals) / len(vals) for _ in range(1000))
        p_two = 2 * min(sum(1 for x in bs if x <= 0) / 1000.0, sum(1 for x in bs if x >= 0) / 1000.0)
        return {"n_folios": len(vals), "mean_diff_pp": round(obs, 2), "ci95": [round(bs[25], 2), round(bs[975], 2)], "p_two": round(min(1.0, p_two), 4)}

    out = {
        "global_comparison": {
            "Solo_1word_labels": summarize(solo_lbl),
            "Multi_word_labels_ge2": summarize(multi_lbl),
            "Prose_all": summarize(prose_all),
        },
        "by_hand": {
            hk: {k: summarize(v) for k, v in d.items() if v}
            for hk, d in sorted(by_hand.items())
        },
        "within_folio_paired_multi_minus_prose": {
            "q": boot_paired(paired_multi_vs_prose, "dq"),
            "no_chsh": boot_paired(paired_multi_vs_prose, "dno_chsh"),
            "ary": boot_paired(paired_multi_vs_prose, "dary"),
        },
        "within_folio_paired_multi_minus_solo": {
            "q": boot_paired(paired_multi_vs_solo, "dq"),
            "no_chsh": boot_paired(paired_multi_vs_solo, "dno_chsh"),
            "ary": boot_paired(paired_multi_vs_solo, "dary"),
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== GLOBAL: SOLO (1-word) vs MULTI-WORD (>=2 words) LABELS vs PROSE ===")
    for k, v in out["global_comparison"].items():
        print(f"  {k:24s}: {v}")
    print("\n=== WITHIN-FOLIO PAIRED: MULTI-WORD LABELS minus PROSE ===")
    print(out["within_folio_paired_multi_minus_prose"])
    print("\n=== WITHIN-FOLIO PAIRED: MULTI-WORD minus SOLO LABELS ===")
    print(out["within_folio_paired_multi_minus_solo"])


if __name__ == "__main__":
    main()
