import csv
import json
import math
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAZ_JSONL = os.path.join(ROOT, "data", "lazuri", "dictionary_master.jsonl")
ZL_PATH = os.path.join(ROOT, "data", "ZL3b-n.txt")
CTRL_DIR = "/tmp/voynich_controls"
OUT_JSON = os.path.join(ROOT, "results", "lazuri_independent_audit.json")


def clean_word(w):
    w = re.sub(r"\[([^:\]]+):[^\]]*\]", r"\1", w)
    w = re.sub(r"\{[^}]*\}", "", w)
    w = re.sub(r"[@<>!$%*,?;'\"]", "", w)
    return w.replace("-", "").strip()


def parse_zl_tokens(path):
    headers = {}
    folio_tokens = defaultdict(list)
    all_tokens = []
    f16r_lines = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m_hdr = re.match(r"^<(f\d+[rv]\d*)>\s+<!\s*(.*?)>", line)
            if m_hdr:
                fol = m_hdr.group(1)
                headers[fol] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_hdr.group(2)))
                continue
            m_loc = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", line)
            if m_loc:
                fol, lnum, ltype, text = m_loc.group(1), int(m_loc.group(2)), m_loc.group(3), m_loc.group(4)
                text_nc = re.sub(r"<!.*?>", "", text)
                toks = [clean_word(t) for t in re.split(r"[.\s,]+", text_nc) if t]
                toks = [t for t in toks if t]
                if fol == "f16r" and lnum <= 4:
                    f16r_lines.append({"line": lnum, "ltype": ltype, "raw": text, "tokens": toks})
                if toks:
                    folio_tokens[fol].extend(toks)
                    all_tokens.extend(toks)
    return headers, folio_tokens, all_tokens, f16r_lines


def phase1_audit():
    with open(LAZ_JSONL, "r", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]

    etym_markers = Counter()
    loan_langs = ["Turkish", "Greek", "Pontic", "Ottoman", "Arabic", "Persian", "Russian", "Armenian", "Georgian", "Mingrelian", "Proto-Kartvelian", "Proto-Georgian-Zan", "Proto-Zan"]
    form_of_markers = Counter()
    norm_to_scripts = defaultdict(set)

    for r in recs:
        norm_to_scripts[r["normalized_lemma"]].add(r["script"])
        morph = r.get("morphology") or ""
        for lang in loan_langs:
            if re.search(rf"\b{re.escape(lang)}\b", morph, re.I):
                etym_markers[lang] += 1
        m_low = (r.get("meaning") or "").lower()
        for pat in ["romanization of", "alternative form of", "alt-of", "plural of", "inflection of", "genitive", "dative", "ergative", "participle", "masdar", "verbal noun"]:
            if pat in m_low:
                form_of_markers[pat] += 1

    cross_script_dups = sum(1 for s in norm_to_scripts.values() if len(s) > 1)
    return {
        "total_entries": len(recs),
        "cross_script_normalized_overlaps": cross_script_dups,
        "etymology_language_mentions": dict(etym_markers.most_common()),
        "gloss_form_of_markers": dict(form_of_markers.most_common()),
        "native_vs_loan_distinction_coverage": {
            "entries_with_etymology": sum(1 for r in recs if r.get("morphology")),
            "explicit_turkish_mentions": etym_markers["Turkish"] + etym_markers["Ottoman"],
            "explicit_greek_pontic_mentions": etym_markers["Greek"] + etym_markers["Pontic"],
            "explicit_proto_kartvelian_zan_mentions": etym_markers["Proto-Kartvelian"] + etym_markers["Proto-Georgian-Zan"] + etym_markers["Proto-Zan"],
        },
    }


def strip_diacritics_lower(s):
    s = unicodedata.normalize("NFD", s.strip().lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", s)


def load_vuizur_control(path, is_georgian=False, is_greek=False):
    # Transliterate Georgian Mkhedruli or Greek to simple Latin char count / length for comparable type-level stats
    MKH = {
        "ა": "a", "ბ": "b", "გ": "g", "დ": "d", "ე": "e", "ვ": "v", "ზ": "z",
        "თ": "t", "ი": "i", "კ": "k", "ლ": "l", "მ": "m", "ნ": "n", "ო": "o",
        "პ": "p", "ჟ": "j", "რ": "r", "ს": "s", "ტ": "t", "უ": "u", "ფ": "p",
        "ქ": "k", "ღ": "g", "ყ": "q", "შ": "s", "ჩ": "c", "ც": "c", "ძ": "z",
        "წ": "c", "ჭ": "c", "ხ": "x", "ჯ": "j", "ჰ": "h", "ჶ": "f", "ჲ": "y",
    }
    GRK = {
        "α": "a", "β": "b", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "e",
        "θ": "t", "ι": "i", "κ": "k", "λ": "l", "μ": "m", "ν": "n", "ξ": "x",
        "ο": "o", "π": "p", "ρ": "r", "σ": "s", "ς": "s", "τ": "t", "υ": "u",
        "φ": "f", "χ": "h", "ψ": "p", "ω": "o",
    }
    nouns, verbs, all_w = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if "\t" not in line:
                continue
            raw_col, html = line.rstrip("\n").split("\t", 1)
            w = raw_col.split("|", 1)[0].strip()
            if not w or " " in w or "-" in w:
                continue
            if is_georgian:
                w_norm = "".join(MKH.get(ch, ch) for ch in w.lower())
            elif is_greek:
                w_norm = "".join(GRK.get(ch, ch) for ch in strip_diacritics_lower(w))
            else:
                w_norm = strip_diacritics_lower(w)
            w_norm = re.sub(r"[^a-z']", "", w_norm)
            if len(w_norm) < 2:
                continue
            m_pos = re.search(r"<i>([^<]+)</i>", html)
            pos = m_pos.group(1).strip() if m_pos else ""
            all_w.append(w_norm)
            if pos == "noun":
                nouns.append(w_norm)
            elif pos == "verb":
                verbs.append(w_norm)
    return {"all": list(dict.fromkeys(all_w)), "nouns": list(dict.fromkeys(nouns)), "verbs": list(dict.fromkeys(verbs))}


def char_entropy(words):
    c = Counter(ch for w in words for ch in w)
    tot = sum(c.values())
    return -sum((n / tot) * math.log2(n / tot) for n in c.values()) if tot else 0.0


def bigram_cond_entropy(words):
    bg = Counter()
    uni = Counter()
    for w in words:
        s = "^" + w + "$"
        for a, b in zip(s, s[1:]):
            bg[(a, b)] += 1
            uni[a] += 1
    tot = sum(bg.values())
    return -sum((n / tot) * math.log2(n / uni[a]) for (a, b), n in bg.items()) if tot else 0.0


def js_divergence(p_counts, q_counts):
    keys = set(p_counts) | set(q_counts)
    tp, tq = sum(p_counts.values()), sum(q_counts.values())
    js = 0.0
    for k in keys:
        p = p_counts.get(k, 0) / tp
        q = q_counts.get(k, 0) / tq
        m = 0.5 * (p + q)
        if p > 0:
            js += 0.5 * p * math.log2(p / m)
        if q > 0:
            js += 0.5 * q * math.log2(q / m)
    return js


def length_matched_affix_asymmetry(words, voynich_types, seed=42):
    """Compare prefix-2 entropy minus suffix-2 entropy on length-matched (len 4..9) word types."""
    rng = random.Random(seed)
    by_len_lang = defaultdict(list)
    for w in words:
        if 4 <= len(w) <= 9:
            by_len_lang[len(w)].append(w)
    by_len_v = defaultdict(list)
    for w in voynich_types:
        if 4 <= len(w) <= 9:
            by_len_v[len(w)].append(w)

    # Sample equal counts per length bin (up to min available)
    n_by_len = {L: min(len(by_len_lang[L]), len(by_len_v[L])) for L in range(4, 10)}
    tot_n = sum(n_by_len.values())
    if tot_n < 100:
        return None
    sub_l = []
    sub_v = []
    for L, k in n_by_len.items():
        if k > 0:
            sub_l.extend(rng.sample(by_len_lang[L], k))
            sub_v.extend(rng.sample(by_len_v[L], k))

    def ent2(lst, is_prefix=True):
        c = Counter(w[:2] if is_prefix else w[-2:] for w in lst)
        t = sum(c.values())
        return -sum((n / t) * math.log2(n / t) for n in c.values())

    v_len_dist = Counter(len(w) for w in voynich_types if 2 <= len(w) <= 12)
    l_len_dist = Counter(len(w) for w in words if 2 <= len(w) <= 12)

    vow = set("aeiou")
    vow_final = sum(1 for w in words if w[-1] in vow) / len(words)

    mean_len = sum(len(w) for w in words) / len(words)
    std_len = math.sqrt(sum((len(w) - mean_len) ** 2 for w in words) / len(words))
    return {
        "n_types_total": len(words),
        "n_matched_4_9": tot_n,
        "mean_len_all": round(mean_len, 3),
        "std_len_all": round(std_len, 3),
        "js_len_vs_voynich": round(js_divergence(l_len_dist, v_len_dist), 4),
        "char_h1": round(char_entropy(words), 3),
        "cond_h2": round(bigram_cond_entropy(words), 3),
        "vowel_final_rate": round(vow_final, 4),
        "prefix2_ent_matched": round(ent2(sub_l, True), 3),
        "suffix2_ent_matched": round(ent2(sub_l, False), 3),
        "affix_asym_pref_minus_suf": round(ent2(sub_l, True) - ent2(sub_l, False), 3),
    }


def phase3_cross_linguistic(headers, folio_tokens, all_tokens):
    # Split Voynich folios 50/50 by folio for OOS check
    fols = sorted(folio_tokens.keys())
    train_fols = fols[::2]
    test_fols = fols[1::2]
    v_types_all = list(dict.fromkeys(all_tokens))
    v_types_train = list(dict.fromkeys(t for f in train_fols for t in folio_tokens[f]))
    v_types_test = list(dict.fromkeys(t for f in test_fols for t in folio_tokens[f]))

    # Load Lazuri from our master JSONL (normalized)
    laz_all, laz_nouns, laz_verbs = [], [], []
    with open(LAZ_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            nl = re.sub(r"[^a-z]", "", r["normalized_lemma"])
            if len(nl) < 2:
                continue
            laz_all.append(nl)
            if r.get("part_of_speech") == "noun":
                laz_nouns.append(nl)
            elif r.get("part_of_speech") == "verb":
                laz_verbs.append(nl)
    laz_data = {
        "all": list(dict.fromkeys(laz_all)),
        "nouns": list(dict.fromkeys(laz_nouns)),
        "verbs": list(dict.fromkeys(laz_verbs)),
    }

    langs = {
        "Lazuri_Master": laz_data,
        "Mingrelian_Wikt": load_vuizur_control(os.path.join(CTRL_DIR, "Mingrelian.tsv"), is_georgian=True),
        "Georgian_Wikt": load_vuizur_control(os.path.join(CTRL_DIR, "Georgian.tsv"), is_georgian=True),
        "Turkish_Wikt": load_vuizur_control(os.path.join(CTRL_DIR, "Turkish.tsv")),
        "Greek_Wikt": load_vuizur_control(os.path.join(CTRL_DIR, "Greek.tsv"), is_greek=True),
        "Latin_Wikt": load_vuizur_control(os.path.join(CTRL_DIR, "Latin.tsv")),
        "Italian_Wikt": load_vuizur_control(os.path.join(CTRL_DIR, "Italian.tsv")),
    }

    v_profile_train = length_matched_affix_asymmetry(v_types_train, v_types_train)
    v_profile_test = length_matched_affix_asymmetry(v_types_test, v_types_test)

    results = {
        "Voynich_EVA_Train_Folios": v_profile_train,
        "Voynich_EVA_Test_Folios": v_profile_test,
        "languages_all_types": {},
        "languages_nouns_only": {},
        "languages_verbs_only": {},
    }
    for nm, d in langs.items():
        results["languages_all_types"][nm] = length_matched_affix_asymmetry(d["all"], v_types_test)
        results["languages_nouns_only"][nm] = length_matched_affix_asymmetry(d["nouns"], v_types_test)
        results["languages_verbs_only"][nm] = length_matched_affix_asymmetry(d["verbs"], v_types_test)

    # Folio-cluster bootstrap CI for Voynich EVA mean_len and vowel-like final ('y','n','o','i','e','a') vs cond_h2
    rng = random.Random(42)
    boot_h2 = []
    boot_asym = []
    for _ in range(500):
        sample_fols = [rng.choice(test_fols) for _ in range(len(test_fols))]
        toks = list(dict.fromkeys(t for f in sample_fols for t in folio_tokens[f]))
        p = length_matched_affix_asymmetry(toks, toks)
        if p:
            boot_h2.append(p["cond_h2"])
            boot_asym.append(p["affix_asym_pref_minus_suf"])
    boot_h2.sort()
    boot_asym.sort()
    results["Voynich_Test_Folio_Bootstrap_CI95"] = {
        "cond_h2_ci95": [boot_h2[12], boot_h2[487]],
        "affix_asym_ci95": [boot_asym[12], boot_asym[487]],
    }
    return results


def phase4_f16r_audit(all_tokens, folio_tokens, f16r_lines):
    tok_freq = Counter(all_tokens)
    tok_folios = defaultdict(set)
    for fol, toks in folio_tokens.items():
        for t in toks:
            tok_folios[t].add(fol)

    # Load Lazuri and Turkish lexicons for lookup
    laz_by_norm = defaultdict(list)
    with open(LAZ_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            laz_by_norm[r["normalized_lemma"]].append(r)

    turk_words = set()
    with open(os.path.join(CTRL_DIR, "Turkish.tsv"), "r", encoding="utf-8") as f:
        for line in f:
            if "\t" in line:
                w = strip_diacritics_lower(line.split("\t", 1)[0])
                turk_words.add(w)

    f16r_toks = [t for ln in f16r_lines for t in ln["tokens"]]
    token_audit = []
    for t in f16r_toks:
        exact_laz = len(laz_by_norm.get(t, []))
        in_turk = t in turk_words
        token_audit.append({
            "voynich_token": t,
            "zl_corpus_freq": tok_freq[t],
            "zl_folio_count": len(tok_folios[t]),
            "exact_norm_match_in_lazuri_corpus": exact_laz > 0,
            "exact_norm_match_in_turkish_wikt": in_turk,
        })

    return {
        "zl3b_f16r_lines": f16r_lines,
        "total_tokens_f16r_1_to_4": len(f16r_toks),
        "unique_tokens_f16r_1_to_4": len(set(f16r_toks)),
        "repeated_tokens_in_passage": [t for t, c in Counter(f16r_toks).items() if c > 1],
        "token_audit": token_audit,
    }


def main():
    headers, folio_tokens, all_tokens, f16r_lines = parse_zl_tokens(ZL_PATH)
    out = {
        "phase1_lazuri_corpus_audit": phase1_audit(),
        "phase3_cross_linguistic_comparison": phase3_cross_linguistic(headers, folio_tokens, all_tokens),
        "phase4_f16r_passage_audit": phase4_f16r_audit(all_tokens, folio_tokens, f16r_lines),
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out["phase1_lazuri_corpus_audit"], indent=2))
    print("--- Phase 3 All Types ---")
    print("Voynich Test:", out["phase3_cross_linguistic_comparison"]["Voynich_EVA_Test_Folios"])
    for k, v in out["phase3_cross_linguistic_comparison"]["languages_all_types"].items():
        print(f"  {k:16s}:", v)


if __name__ == "__main__":
    main()
