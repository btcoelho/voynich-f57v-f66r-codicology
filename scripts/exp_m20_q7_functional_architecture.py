import json
import math
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZL_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/016036d6-36f8-4dc1-8e1f-18dc7a4d31d5/scratch/voynich_rings/ZL3b-n.txt"
OUT_JSON = os.path.join(ROOT, "results", "m20_q7_functional_architecture.json")

random.seed(42)


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    return w.replace("-", "").strip()


def parse_zl(path):
    headers = {}
    folios = defaultdict(list)
    folio_order = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                headers[fol] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                if fol not in folio_order:
                    folio_order.append(fol)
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
    return headers, folios, folio_order


def jaccard(s1, s2):
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def cosine_dict(c1, c2):
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    num = sum(c1[k] * c2[k] for k in common)
    n1 = math.sqrt(sum(v * v for v in c1.values()))
    n2 = math.sqrt(sum(v * v for v in c2.values()))
    return num / (n1 * n2) if (n1 > 0 and n2 > 0) else 0.0


def prefix_class(t):
    if t.startswith("qo"):
        return "qo"
    if t.startswith("ot"):
        return "ot"
    if t.startswith("ok"):
        return "ok"
    if t.startswith("o"):
        return "o_other"
    if t.startswith("ch") or t.startswith("sh"):
        return "chsh"
    if t[0] in ("t", "k", "p", "f"):
        return "gallows"
    return t[0]


def suffix_class(t):
    if t.endswith("aiin"):
        return "aiin"
    if t.endswith("iin") or t.endswith("in"):
        return "in"
    if t.endswith("edy") or t.endswith("dy"):
        return "dy"
    if t.endswith("ol") or t.endswith("al"):
        return "ol_al"
    if t.endswith("ar") or t.endswith("or"):
        return "ar_or"
    if t.endswith("m"):
        return "m"
    if t.endswith("y"):
        return "y"
    return "other"


def main():
    headers, folios, folio_order = parse_zl(ZL_PATH)

    # Extract clean entries
    valid_folios = []
    folio_prose_paras = defaultdict(list)
    folio_labels = defaultdict(list)
    folio_rings = defaultdict(list)
    all_prose, all_labels, all_rings = [], [], []

    for fol in folio_order:
        if fol not in folios:
            continue
        hdr = headers.get(fol, {})
        q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
        if not q or not sec or h not in ("1", "2", "3", "4", "5"):
            continue
        valid_folios.append(fol)
        cur_para = None
        for ln in folios[fol]:
            toks = ln["tokens"]
            if ln["lt"].startswith("P"):
                if ln["is_para_start"] or cur_para is None:
                    if cur_para is not None:
                        folio_prose_paras[fol].append(cur_para)
                        all_prose.append(cur_para)
                    cur_para = {
                        "folio": fol, "Q": q, "H": h, "I": sec,
                        "has_ext_marker": int(ln["is_para_start"]), "tokens": list(toks),
                    }
                else:
                    cur_para["tokens"].extend(toks)
            else:
                if cur_para is not None:
                    folio_prose_paras[fol].append(cur_para)
                    all_prose.append(cur_para)
                    cur_para = None
                if ln["lt"].startswith("L"):
                    rec = {"folio": fol, "Q": q, "H": h, "I": sec, "lt": ln["lt"], "tokens": toks}
                    folio_labels[fol].append(rec)
                    all_labels.append(rec)
                elif ln["lt"] in ("Cc", "Cr"):
                    rec = {"folio": fol, "Q": q, "H": h, "I": sec, "lt": ln["lt"], "tokens": toks}
                    folio_rings[fol].append(rec)
                    all_rings.append(rec)
        if cur_para is not None:
            folio_prose_paras[fol].append(cur_para)
            all_prose.append(cur_para)

    # ---------------------------------------------------------
    # Q7.1: Autonomy of Folio Units
    # ---------------------------------------------------------
    # A. Folio-end closing markers vs interior paragraph-end vs prose interior tokens
    folio_end_toks = []
    internal_para_end_toks = []
    interior_toks = []
    for fol in valid_folios:
        ps = folio_prose_paras[fol]
        if not ps:
            continue
        for idx, p in enumerate(ps):
            toks = p["tokens"]
            if len(toks) >= 2:
                interior_toks.extend(toks[:-1])
            if idx == len(ps) - 1:
                folio_end_toks.append(toks[-1])
            else:
                internal_para_end_toks.append(toks[-1])

    def closing_rates(toks):
        n = len(toks)
        return {
            "n": n,
            "end_m_pct": round(100 * sum(1 for t in toks if t.endswith("m")) / n, 2),
            "end_y_pct": round(100 * sum(1 for t in toks if t.endswith("y")) / n, 2),
            "end_dy_pct": round(100 * sum(1 for t in toks if t.endswith("dy")) / n, 2),
        }

    # B. Adjacent folio continuity vs within-section permutation baseline (1000 perms)
    rng = random.Random(42)
    sec_continuity = {}
    for sec in sorted({headers[f]["I"] for f in valid_folios if folio_prose_paras[f]}):
        sec_fols = [f for f in valid_folios if headers[f]["I"] == sec and folio_prose_paras[f]]
        if len(sec_fols) < 4:
            continue
        vocab = {f: {t for p in folio_prose_paras[f] for t in p["tokens"]} for f in sec_fols}
        n_paras = {f: len(folio_prose_paras[f]) for f in sec_fols}

        obs_adj_jacc = sum(jaccard(vocab[sec_fols[i]], vocab[sec_fols[i + 1]]) for i in range(len(sec_fols) - 1)) / (len(sec_fols) - 1)
        obs_struct_diff = sum(abs(n_paras[sec_fols[i]] - n_paras[sec_fols[i + 1]]) for i in range(len(sec_fols) - 1)) / (len(sec_fols) - 1)

        perm_jacc, perm_sdiff = [], []
        shuf = list(sec_fols)
        for _ in range(1000):
            rng.shuffle(shuf)
            pj = sum(jaccard(vocab[shuf[i]], vocab[shuf[i + 1]]) for i in range(len(shuf) - 1)) / (len(shuf) - 1)
            ps = sum(abs(n_paras[shuf[i]] - n_paras[shuf[i + 1]]) for i in range(len(shuf) - 1)) / (len(shuf) - 1)
            perm_jacc.append(pj)
            perm_sdiff.append(ps)

        mean_pj = sum(perm_jacc) / len(perm_jacc)
        mean_ps = sum(perm_sdiff) / len(perm_sdiff)
        p_jacc = (sum(1 for x in perm_jacc if x >= obs_adj_jacc) + 1) / 1001
        p_sdiff = (sum(1 for x in perm_sdiff if x <= obs_struct_diff) + 1) / 1001

        sec_continuity[sec] = {
            "n_folios": len(sec_fols),
            "obs_adj_jaccard": round(obs_adj_jacc, 4),
            "perm_mean_jaccard": round(mean_pj, 4),
            "jaccard_excess_ratio": round(obs_adj_jacc / mean_pj, 3) if mean_pj > 0 else None,
            "jaccard_perm_p_ge": round(p_jacc, 4),
            "obs_adj_para_count_diff": round(obs_struct_diff, 2),
            "perm_mean_para_count_diff": round(mean_ps, 2),
            "struct_perm_p_le": round(p_sdiff, 4),
        }

    q7_1 = {
        "closing_markers": {
            "folio_final_tokens": closing_rates(folio_end_toks),
            "internal_para_final_tokens": closing_rates(internal_para_end_toks),
            "prose_interior_tokens": closing_rates(interior_toks),
        },
        "adjacent_folio_continuity_vs_section_perm": sec_continuity,
    }

    # ---------------------------------------------------------
    # Q7.2: Relations Between Regimes (Prose, Labels, Rings)
    # ---------------------------------------------------------
    # Global prose token frequencies & section prose vocabularies
    prose_vocab_by_sec = defaultdict(set)
    prose_counts_by_sec = defaultdict(Counter)
    prose_global_counts = Counter()
    for p in all_prose:
        prose_vocab_by_sec[p["I"]].update(p["tokens"])
        prose_counts_by_sec[p["I"]].update(p["tokens"])
        prose_global_counts.update(p["tokens"])
    prose_global_vocab = set(prose_global_counts.keys())

    # Rare/medium referential tokens (exclude top-100 global prose tokens to avoid stopword inflation)
    top100_prose = {w for w, _ in prose_global_counts.most_common(100)}

    # A. Within 58 mixed folios: how often do label/ring tokens appear in the SAME folio's prose vs other folios?
    mixed_folios = [f for f in valid_folios if (folio_prose_paras[f] and (folio_labels[f] or folio_rings[f]))]
    same_fol_hits_lbl, other_fol_hits_lbl, n_lbl_toks_nonstop = 0, 0, 0
    same_fol_hits_ring, other_fol_hits_ring, n_ring_toks_nonstop = 0, 0, 0

    for f in mixed_folios:
        f_prose_vocab = {t for p in folio_prose_paras[f] for t in p["tokens"]}
        for rec in folio_labels[f]:
            for t in rec["tokens"]:
                if t not in top100_prose:
                    n_lbl_toks_nonstop += 1
                    if t in f_prose_vocab:
                        same_fol_hits_lbl += 1
                    elif t in prose_global_vocab:
                        other_fol_hits_lbl += 1
        for rec in folio_rings[f]:
            for t in rec["tokens"]:
                if t not in top100_prose:
                    n_ring_toks_nonstop += 1
                    if t in f_prose_vocab:
                        same_fol_hits_ring += 1
                    elif t in prose_global_vocab:
                        other_fol_hits_ring += 1

    # Permutation control: shuffle prose vocabularies across mixed folios (500 perms)
    mixed_prose_vocabs = [{t for p in folio_prose_paras[f] for t in p["tokens"]} for f in mixed_folios]
    perm_same_lbl, perm_same_ring = [], []
    for _ in range(500):
        shuf_v = list(mixed_prose_vocabs)
        rng.shuffle(shuf_v)
        sl, sr = 0, 0
        for f, pv in zip(mixed_folios, shuf_v):
            for rec in folio_labels[f]:
                for t in rec["tokens"]:
                    if t not in top100_prose and t in pv:
                        sl += 1
            for rec in folio_rings[f]:
                for t in rec["tokens"]:
                    if t not in top100_prose and t in pv:
                        sr += 1
        perm_same_lbl.append(sl)
        perm_same_ring.append(sr)

    # B. Cross-section bridge: where do Label/Ring non-top100 tokens reappear in Prose?
    ref_to_prose_sec = {}
    for ref_name, ref_list in [("Labels", all_labels), ("Rings", all_rings)]:
        by_ref_sec = defaultdict(list)
        for r in ref_list:
            by_ref_sec[r["I"]].extend([t for t in r["tokens"] if t not in top100_prose])
        sec_map = {}
        for rsec, rtoks in sorted(by_ref_sec.items()):
            if len(rtoks) < 10:
                continue
            rset = set(rtoks)
            # Hit rate in each prose section
            prose_hits = {}
            for psec in sorted(prose_vocab_by_sec.keys()):
                hits = sum(1 for t in rtoks if t in prose_vocab_by_sec[psec])
                prose_hits[psec] = round(100 * hits / len(rtoks), 1)
            sec_map[rsec] = {
                "n_nonstop_tokens": len(rtoks),
                "n_unique": len(rset),
                "never_in_prose_pct": round(100 * sum(1 for t in rtoks if t not in prose_global_vocab) / len(rtoks), 1),
                "reappears_in_prose_by_sec_pct": prose_hits,
            }
        ref_to_prose_sec[ref_name] = sec_map

    q7_2 = {
        "mixed_folio_nonstop_prose_overlap": {
            "n_mixed_folios": len(mixed_folios),
            "labels": {
                "n_nonstop_tokens": n_lbl_toks_nonstop,
                "same_folio_prose_pct": round(100 * same_fol_hits_lbl / n_lbl_toks_nonstop, 1),
                "perm_same_folio_mean_pct": round(100 * (sum(perm_same_lbl) / len(perm_same_lbl)) / n_lbl_toks_nonstop, 1),
                "perm_p": round((sum(1 for x in perm_same_lbl if x >= same_fol_hits_lbl) + 1) / 501, 4),
                "other_folio_prose_pct": round(100 * other_fol_hits_lbl / n_lbl_toks_nonstop, 1),
                "never_in_prose_pct": round(100 * (n_lbl_toks_nonstop - same_fol_hits_lbl - other_fol_hits_lbl) / n_lbl_toks_nonstop, 1),
            },
            "rings": {
                "n_nonstop_tokens": n_ring_toks_nonstop,
                "same_folio_prose_pct": round(100 * same_fol_hits_ring / n_ring_toks_nonstop, 1),
                "perm_same_folio_mean_pct": round(100 * (sum(perm_same_ring) / len(perm_same_ring)) / n_ring_toks_nonstop, 1),
                "perm_p": round((sum(1 for x in perm_same_ring if x >= same_fol_hits_ring) + 1) / 501, 4),
                "other_folio_prose_pct": round(100 * other_fol_hits_ring / n_ring_toks_nonstop, 1),
                "never_in_prose_pct": round(100 * (n_ring_toks_nonstop - same_fol_hits_ring - other_fol_hits_ring) / n_ring_toks_nonstop, 1),
            },
        },
        "referential_tokens_in_prose_by_section": ref_to_prose_sec,
    }

    # ---------------------------------------------------------
    # Q7.3: Relations Between Sections (A, H, C, S, B, T, P, Z)
    # ---------------------------------------------------------
    sections = ["H", "P", "A", "C", "Z", "B", "S", "T"]
    sec_profiles = {}
    sec_tok_counts = defaultdict(Counter)
    for f in valid_folios:
        sec = headers[f]["I"]
        for p in folio_prose_paras[f]:
            sec_tok_counts[sec].update(p["tokens"])
        for l in folio_labels[f]:
            sec_tok_counts[sec].update(l["tokens"])
        for r in folio_rings[f]:
            sec_tok_counts[sec].update(r["tokens"])

    for sec in sections:
        fols = [f for f in valid_folios if headers[f]["I"] == sec]
        hands = Counter(headers[f]["H"] for f in fols)
        langs = Counter(headers[f].get("L", "?") for f in fols)
        p_ent = [p for f in fols for p in folio_prose_paras[f]]
        l_ent = [l for f in fols for l in folio_labels[f]]
        r_ent = [r for f in fols for r in folio_rings[f]]
        all_t = [t for e in (p_ent + l_ent + r_ent) for t in e["tokens"]]
        nt = max(1, len(all_t))
        sec_profiles[sec] = {
            "n_folios": len(fols),
            "hands": dict(hands),
            "currier_langs": dict(langs),
            "n_prose_entries": len(p_ent),
            "n_label_entries": len(l_ent),
            "n_ring_entries": len(r_ent),
            "q_init_pct": round(100 * sum(1 for t in all_t if t.startswith("q")) / nt, 1),
            "o_init_pct": round(100 * sum(1 for t in all_t if t.startswith("o")) / nt, 1),
            "no_chsh_pct": round(100 * sum(1 for t in all_t if "ch" not in t and "sh" not in t) / nt, 1),
            "end_m_pct": round(100 * sum(1 for t in all_t if t.endswith("m")) / nt, 1),
        }

    # Pairwise lexical cosine between sections
    sec_cosine = {}
    for s1 in sections:
        sec_cosine[s1] = {s2: round(cosine_dict(sec_tok_counts[s1], sec_tok_counts[s2]), 4) for s2 in sections}

    # Nearest neighbor per section
    sec_nn = {}
    for s1 in sections:
        others = [(s2, sec_cosine[s1][s2]) for s2 in sections if s2 != s1]
        others.sort(key=lambda x: -x[1])
        sec_nn[s1] = others[:3]

    q7_3 = {
        "section_profiles": sec_profiles,
        "section_lexical_cosine_matrix": sec_cosine,
        "top3_nearest_sections_by_cosine": sec_nn,
    }

    # ---------------------------------------------------------
    # Q7.4: Function of Rings (Clustering / Grouping / Structure vs Linear Sequence)
    # ---------------------------------------------------------
    rings_ge4 = [r for r in all_rings if len(r["tokens"]) >= 4]
    rings_non_f57v = [r for r in rings_ge4 if r["folio"] != "f57v"]

    def analyze_ring_grouping(rings_list, label):
        obs_same_pref, obs_same_suff, obs_same_o = 0, 0, 0
        total_adj = 0
        for r in rings_list:
            toks = r["tokens"]
            for i in range(len(toks) - 1):
                total_adj += 1
                if prefix_class(toks[i]) == prefix_class(toks[i + 1]):
                    obs_same_pref += 1
                if suffix_class(toks[i]) == suffix_class(toks[i + 1]):
                    obs_same_suff += 1
                if toks[i].startswith("o") == toks[i + 1].startswith("o"):
                    obs_same_o += 1

        # Intra-ring permutation test (1000 perms)
        perm_pref, perm_suff, perm_o = [], [], []
        for _ in range(1000):
            sp, ss, so = 0, 0, 0
            for r in rings_list:
                toks = list(r["tokens"])
                rng.shuffle(toks)
                for i in range(len(toks) - 1):
                    if prefix_class(toks[i]) == prefix_class(toks[i + 1]):
                        sp += 1
                    if suffix_class(toks[i]) == suffix_class(toks[i + 1]):
                        ss += 1
                    if toks[i].startswith("o") == toks[i + 1].startswith("o"):
                        so += 1
            perm_pref.append(sp)
            perm_suff.append(ss)
            perm_o.append(so)

        # Boundary vs interior tokens inside rings (first 2, interior, last 2)
        beg_toks, mid_toks, end_toks = [], [], []
        for r in rings_list:
            toks = r["tokens"]
            if len(toks) >= 6:
                beg_toks.extend(toks[:2])
                mid_toks.extend(toks[2:-2])
                end_toks.extend(toks[-2:])

        def zone_stats(toks):
            n = max(1, len(toks))
            return {
                "n": len(toks),
                "o_init_pct": round(100 * sum(1 for t in toks if t.startswith("o")) / n, 1),
                "ot_ok_pct": round(100 * sum(1 for t in toks if t.startswith("ot") or t.startswith("ok")) / n, 1),
                "q_init_pct": round(100 * sum(1 for t in toks if t.startswith("q")) / n, 1),
                "end_m_pct": round(100 * sum(1 for t in toks if t.endswith("m")) / n, 1),
                "mean_tlen": round(sum(len(t) for t in toks) / n, 2),
            }

        return {
            "label": label,
            "n_rings": len(rings_list),
            "n_adj_pairs": total_adj,
            "same_prefix_adj_pct": round(100 * obs_same_pref / total_adj, 2),
            "perm_prefix_adj_pct": round(100 * (sum(perm_pref) / len(perm_pref)) / total_adj, 2),
            "prefix_perm_p_two_sided": round(min(1.0, 2 * min(
                sum(1 for x in perm_pref if x >= obs_same_pref) + 1,
                sum(1 for x in perm_pref if x <= obs_same_pref) + 1,
            ) / 1001), 4),
            "same_suffix_adj_pct": round(100 * obs_same_suff / total_adj, 2),
            "perm_suffix_adj_pct": round(100 * (sum(perm_suff) / len(perm_suff)) / total_adj, 2),
            "suffix_perm_p_two_sided": round(min(1.0, 2 * min(
                sum(1 for x in perm_suff if x >= obs_same_suff) + 1,
                sum(1 for x in perm_suff if x <= obs_same_suff) + 1,
            ) / 1001), 4),
            "same_o_status_adj_pct": round(100 * obs_same_o / total_adj, 2),
            "perm_o_status_adj_pct": round(100 * (sum(perm_o) / len(perm_o)) / total_adj, 2),
            "o_status_perm_p_two_sided": round(min(1.0, 2 * min(
                sum(1 for x in perm_o if x >= obs_same_o) + 1,
                sum(1 for x in perm_o if x <= obs_same_o) + 1,
            ) / 1001), 4),
            "ring_zones": {
                "first_2_tokens": zone_stats(beg_toks),
                "interior_tokens": zone_stats(mid_toks),
                "last_2_tokens": zone_stats(end_toks),
            },
        }

    # Inter-ring vocabulary sharing: same folio vs same section vs different section
    same_fol_ring_jacc, same_sec_ring_jacc, diff_sec_ring_jacc = [], [], []
    for i in range(len(rings_non_f57v)):
        for j in range(i + 1, len(rings_non_f57v)):
            r1, r2 = rings_non_f57v[i], rings_non_f57v[j]
            jc = jaccard(set(r1["tokens"]), set(r2["tokens"]))
            if r1["folio"] == r2["folio"]:
                same_fol_ring_jacc.append(jc)
            elif r1["I"] == r2["I"]:
                same_sec_ring_jacc.append(jc)
            else:
                diff_sec_ring_jacc.append(jc)

    q7_4 = {
        "all_rings": analyze_ring_grouping(rings_ge4, "all_rings_ge4w"),
        "non_periodic_rings_excl_f57v": analyze_ring_grouping(rings_non_f57v, "non_periodic_excl_f57v"),
        "inter_ring_vocab_sharing_excl_f57v": {
            "same_folio_pairs": len(same_fol_ring_jacc),
            "same_folio_jaccard_mean": round(sum(same_fol_ring_jacc) / len(same_fol_ring_jacc), 4),
            "same_section_diff_folio_pairs": len(same_sec_ring_jacc),
            "same_section_jaccard_mean": round(sum(same_sec_ring_jacc) / len(same_sec_ring_jacc), 4),
            "diff_section_pairs": len(diff_sec_ring_jacc),
            "diff_section_jaccard_mean": round(sum(diff_sec_ring_jacc) / len(diff_sec_ring_jacc), 4),
        },
    }

    out = {
        "experiment": "M20_Q7_Functional_Architecture",
        "Q7_1_unit_autonomy": q7_1,
        "Q7_2_regime_relations": q7_2,
        "Q7_3_section_relations": q7_3,
        "Q7_4_ring_internal_function": q7_4,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {OUT_JSON}")
    print("Q7.1 Closing:", json.dumps(q7_1["closing_markers"], indent=2))
    print("Q7.1 Adj Continuity:", json.dumps(sec_continuity, indent=2))
    print("Q7.2 Mixed Folio Overlap:", json.dumps(q7_2["mixed_folio_nonstop_prose_overlap"], indent=2))
    print("Q7.3 Top3 Nearest Sections:", json.dumps(sec_nn, indent=2))
    print("Q7.4 Rings (excl f57v):", json.dumps(q7_4["non_periodic_rings_excl_f57v"], indent=2))
    print("Q7.4 Ring Sharing:", json.dumps(q7_4["inter_ring_vocab_sharing_excl_f57v"], indent=2))


if __name__ == "__main__":
    main()
