import json
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "mod11_init_o_and_final_m.json")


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
                is_para_start = ltype.startswith("@") or "<%>" in text
                lt = re.sub(r"^[@+*=#~]", "", ltype)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if toks:
                    folios[fol].append({
                        "line": lnum,
                        "lt": lt,
                        "is_para_start": is_para_start,
                        "tokens": toks,
                    })
    return headers, folios


def classify_o(tok):
    if not tok.startswith("o"):
        return "none"
    if tok.startswith("ok"):
        return "ok"
    if tok.startswith("ot"):
        return "ot"
    if tok.startswith("ol"):
        return "ol"
    return "o_other"


def classify_m(tok):
    if not tok.endswith("m"):
        return "none"
    if tok.endswith("am"):
        return "am"
    if tok.endswith("om"):
        return "om"
    return "m_other"


def summarize_o(items):
    n = len(items)
    if n == 0:
        return {"n": 0}
    c = defaultdict(int)
    for x in items:
        c[x["o_cls"]] += 1
    tot_o = n - c["none"]
    return {
        "n": n,
        "mean_len": round(sum(x["tlen"] for x in items) / n, 2),
        "init_o_pct": round(100 * tot_o / n, 2),
        "ok_pct": round(100 * c["ok"] / n, 2),
        "ot_pct": round(100 * c["ot"] / n, 2),
        "ol_pct": round(100 * c["ol"] / n, 2),
        "o_other_pct": round(100 * c["o_other"] / n, 2),
    }


def summarize_m(items):
    n = len(items)
    if n == 0:
        return {"n": 0}
    c = defaultdict(int)
    for x in items:
        c[x["m_cls"]] += 1
    tot_m = n - c["none"]
    return {
        "n": n,
        "mean_len": round(sum(x["tlen"] for x in items) / n, 2),
        "end_m_pct": round(100 * tot_m / n, 2),
        "am_pct": round(100 * c["am"] / n, 2),
        "om_pct": round(100 * c["om"] / n, 2),
        "m_other_pct": round(100 * c["m_other"] / n, 2),
    }


def len_matched_contrast(pos_items, neg_items, fn, ratio=5, n_perm=1000, n_boot=500, seed=42):
    rng = random.Random(seed)
    neg_by_len = defaultdict(list)
    for x in neg_items:
        neg_by_len[x["tlen"]].append(x)
    for k in neg_by_len:
        rng.shuffle(neg_by_len[k])

    used = set()
    m_pos, m_neg = [], []
    for p in pos_items:
        pool = [x for x in neg_by_len.get(p["tlen"], []) if id(x) not in used]
        if not pool:
            pool = neg_by_len.get(p["tlen"], [])
        if not pool:
            continue
        chosen = pool[:ratio] if len(pool) >= ratio else pool
        for c in chosen:
            used.add(id(c))
            m_neg.append(c)
        m_pos.append(p)

    if not m_pos or not m_neg:
        return None

    pv = [1.0 if fn(x) else 0.0 for x in m_pos]
    nv = [1.0 if fn(x) else 0.0 for x in m_neg]
    p_rate = sum(pv) / len(pv)
    n_rate = sum(nv) / len(nv)
    diff = p_rate - n_rate

    comb = pv + nv
    np_len = len(pv)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(comb)
        d_p = (sum(comb[:np_len]) / np_len) - (sum(comb[np_len:]) / (len(comb) - np_len))
        if abs(d_p) >= abs(diff):
            ge += 1

    # Folio-cluster bootstrap CI for diff
    pos_by_fol = defaultdict(list)
    neg_by_fol = defaultdict(list)
    for x, v in zip(m_pos, pv):
        pos_by_fol[x["folio"]].append(v)
    for x, v in zip(m_neg, nv):
        neg_by_fol[x["folio"]].append(v)
    p_fols = sorted(pos_by_fol.keys())
    n_fols = sorted(neg_by_fol.keys())
    bs = []
    for _ in range(n_boot):
        sp = [v for _ in range(len(p_fols)) for v in pos_by_fol[rng.choice(p_fols)]]
        sn = [v for _ in range(len(n_fols)) for v in neg_by_fol[rng.choice(n_fols)]]
        if sp and sn:
            bs.append(100 * ((sum(sp) / len(sp)) - (sum(sn) / len(sn))))
    bs.sort()
    ci = [round(bs[int(0.025 * len(bs))], 2), round(bs[int(0.975 * len(bs))], 2)] if bs else None

    return {
        "n_pos": len(m_pos),
        "n_neg": len(m_neg),
        "pos_pct": round(100 * p_rate, 2),
        "neg_matched_pct": round(100 * n_rate, 2),
        "diff_pp": round(100 * diff, 2),
        "folio_boot_ci95_pp": ci,
        "perm_p": round((ge + 1) / (n_perm + 1), 4),
    }


def main():
    headers, folios = parse_zl(ZL_PATH)
    buckets = defaultdict(list)
    multi_entries = []

    for fol, lines in sorted(folios.items()):
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue

        # Identify prose lines for para-end detection
        prose_indices = [i for i, ln in enumerate(lines) if ln["lt"].startswith("P")]
        prose_set = set(prose_indices)

        for i, ln in enumerate(lines):
            toks = ln["tokens"]
            nw = len(toks)
            if ln["lt"].startswith("L"):
                if nw == 1:
                    t = toks[0]
                    buckets["Solo_label"].append({
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "tok": t, "tlen": len(t),
                        "o_cls": classify_o(t), "m_cls": classify_m(t),
                    })
                else:
                    multi_entries.append({"folio": fol, "Q": q, "H": h, "I": sec, "tokens": toks})
                    for idx, t in enumerate(toks):
                        rec = {
                            "folio": fol, "Q": q, "H": h, "I": sec,
                            "tok": t, "tlen": len(t),
                            "o_cls": classify_o(t), "m_cls": classify_m(t),
                        }
                        if idx == 0:
                            buckets["Multi_label_init"].append(rec)
                        else:
                            buckets["Multi_label_sub"].append(rec)
                            if idx == nw - 1:
                                buckets["Multi_label_final"].append(rec)
                            else:
                                buckets["Multi_label_medial"].append(rec)
            elif i in prose_set and nw >= 2:
                # Check if next prose line is a paragraph start or end of folio
                next_is_para_start = (i + 1 >= len(lines)) or (not lines[i + 1]["lt"].startswith("P")) or lines[i + 1]["is_para_start"]
                for idx, t in enumerate(toks):
                    rec = {
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "tok": t, "tlen": len(t),
                        "o_cls": classify_o(t), "m_cls": classify_m(t),
                    }
                    if idx == 0:
                        buckets["Prose_init_all"].append(rec)
                        if ln["is_para_start"]:
                            buckets["Prose_para_init"].append(rec)
                        else:
                            buckets["Prose_cont_init"].append(rec)
                    else:
                        buckets["Prose_noninit_all"].append(rec)
                        if idx == nw - 1:
                            buckets["Prose_final_all"].append(rec)
                            if next_is_para_start:
                                buckets["Prose_para_final"].append(rec)
                            else:
                                buckets["Prose_cont_final"].append(rec)
                        else:
                            buckets["Prose_interior"].append(rec)

    is_o = lambda x: x["o_cls"] != "none"
    is_ok = lambda x: x["o_cls"] == "ok"
    is_ot = lambda x: x["o_cls"] == "ot"
    is_ol = lambda x: x["o_cls"] == "ol"
    is_oo = lambda x: x["o_cls"] == "o_other"
    is_m = lambda x: x["m_cls"] != "none"
    is_am = lambda x: x["m_cls"] == "am"
    is_om = lambda x: x["m_cls"] == "om"

    o_summary = {k: summarize_o(buckets[k]) for k in [
        "Solo_label", "Multi_label_init", "Multi_label_sub",
        "Prose_para_init", "Prose_cont_init", "Prose_init_all", "Prose_noninit_all"
    ]}
    m_summary = {k: summarize_m(buckets[k]) for k in [
        "Solo_label", "Multi_label_init", "Multi_label_medial", "Multi_label_final",
        "Prose_para_final", "Prose_cont_final", "Prose_final_all", "Prose_interior"
    ]}

    o_contrasts = {
        "MultiInit_vs_ProseInit": {
            "init_o": len_matched_contrast(buckets["Multi_label_init"], buckets["Prose_init_all"], is_o),
            "ok": len_matched_contrast(buckets["Multi_label_init"], buckets["Prose_init_all"], is_ok),
            "ot": len_matched_contrast(buckets["Multi_label_init"], buckets["Prose_init_all"], is_ot),
            "ol": len_matched_contrast(buckets["Multi_label_init"], buckets["Prose_init_all"], is_ol),
            "o_other": len_matched_contrast(buckets["Multi_label_init"], buckets["Prose_init_all"], is_oo),
        },
        "Solo_vs_ProseInit": {
            "init_o": len_matched_contrast(buckets["Solo_label"], buckets["Prose_init_all"], is_o),
            "ok": len_matched_contrast(buckets["Solo_label"], buckets["Prose_init_all"], is_ok),
            "ot": len_matched_contrast(buckets["Solo_label"], buckets["Prose_init_all"], is_ot),
            "ol": len_matched_contrast(buckets["Solo_label"], buckets["Prose_init_all"], is_ol),
            "o_other": len_matched_contrast(buckets["Solo_label"], buckets["Prose_init_all"], is_oo),
        },
        "MultiInit_vs_MultiSub": {
            "init_o": len_matched_contrast(buckets["Multi_label_init"], buckets["Multi_label_sub"], is_o, ratio=2),
            "ok": len_matched_contrast(buckets["Multi_label_init"], buckets["Multi_label_sub"], is_ok, ratio=2),
            "ot": len_matched_contrast(buckets["Multi_label_init"], buckets["Multi_label_sub"], is_ot, ratio=2),
        },
        "MultiInit_vs_Solo": {
            "init_o": len_matched_contrast(buckets["Multi_label_init"], buckets["Solo_label"], is_o, ratio=3),
            "ok": len_matched_contrast(buckets["Multi_label_init"], buckets["Solo_label"], is_ok, ratio=3),
            "ot": len_matched_contrast(buckets["Multi_label_init"], buckets["Solo_label"], is_ot, ratio=3),
        },
    }

    m_contrasts = {
        "MultiFinal_vs_ProseFinal": {
            "end_m": len_matched_contrast(buckets["Multi_label_final"], buckets["Prose_final_all"], is_m),
            "am": len_matched_contrast(buckets["Multi_label_final"], buckets["Prose_final_all"], is_am),
            "om": len_matched_contrast(buckets["Multi_label_final"], buckets["Prose_final_all"], is_om),
        },
        "MultiFinal_vs_ProseParaFinal": {
            "end_m": len_matched_contrast(buckets["Multi_label_final"], buckets["Prose_para_final"], is_m),
        },
        "MultiFinal_vs_MultiInit": {
            "end_m": len_matched_contrast(buckets["Multi_label_final"], buckets["Multi_label_init"], is_m, ratio=2),
        },
        "MultiFinal_vs_Solo": {
            "end_m": len_matched_contrast(buckets["Multi_label_final"], buckets["Solo_label"], is_m, ratio=3),
        },
        "Solo_vs_ProseFinal": {
            "end_m": len_matched_contrast(buckets["Solo_label"], buckets["Prose_final_all"], is_m),
            "am": len_matched_contrast(buckets["Solo_label"], buckets["Prose_final_all"], is_am),
            "om": len_matched_contrast(buckets["Solo_label"], buckets["Prose_final_all"], is_om),
        },
    }

    # Joint coupling inside the 43 multi-word labels: init_o on slot 1 vs end_m on final slot
    c11 = sum(1 for e in multi_entries if e["tokens"][0].startswith("o") and e["tokens"][-1].endswith("m"))
    c10 = sum(1 for e in multi_entries if e["tokens"][0].startswith("o") and not e["tokens"][-1].endswith("m"))
    c01 = sum(1 for e in multi_entries if not e["tokens"][0].startswith("o") and e["tokens"][-1].endswith("m"))
    c00 = sum(1 for e in multi_entries if not e["tokens"][0].startswith("o") and not e["tokens"][-1].endswith("m"))

    # By hand and section for Solo, MultiInit, MultiFinal
    by_hand = {}
    for h in ("1", "2", "3", "4", "5"):
        by_hand[h] = {
            "Solo_o": summarize_o([x for x in buckets["Solo_label"] if x["H"] == h]),
            "MultiInit_o": summarize_o([x for x in buckets["Multi_label_init"] if x["H"] == h]),
            "Solo_m": summarize_m([x for x in buckets["Solo_label"] if x["H"] == h]),
            "MultiFinal_m": summarize_m([x for x in buckets["Multi_label_final"] if x["H"] == h]),
        }

    by_sec = {}
    for s in sorted({x["I"] for x in buckets["Solo_label"] + buckets["Multi_label_init"]}):
        by_sec[s] = {
            "Solo_o": summarize_o([x for x in buckets["Solo_label"] if x["I"] == s]),
            "MultiInit_o": summarize_o([x for x in buckets["Multi_label_init"] if x["I"] == s]),
            "Solo_m": summarize_m([x for x in buckets["Solo_label"] if x["I"] == s]),
            "MultiFinal_m": summarize_m([x for x in buckets["Multi_label_final"] if x["I"] == s]),
        }

    res = {
        "o_summary": o_summary,
        "m_summary": m_summary,
        "o_contrasts_len_matched": o_contrasts,
        "m_contrasts_len_matched": m_contrasts,
        "joint_initO_finalM_in_43_multiword": {
            "initO_and_finalM": c11,
            "initO_only": c10,
            "finalM_only": c01,
            "neither": c00,
        },
        "by_hand": by_hand,
        "by_section": by_sec,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== O-INITIAL SUMMARY ===")
    print(json.dumps(o_summary, indent=2))
    print("\n=== O-INITIAL LEN-MATCHED CONTRASTS ===")
    print(json.dumps(o_contrasts, indent=2))
    print("\n=== M-FINAL SUMMARY ===")
    print(json.dumps(m_summary, indent=2))
    print("\n=== M-FINAL LEN-MATCHED CONTRASTS ===")
    print(json.dumps(m_contrasts, indent=2))
    print("\n=== JOINT (43 MULTI-WORD) ===")
    print(res["joint_initO_finalM_in_43_multiword"])


if __name__ == "__main__":
    main()
