import csv
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "lazuri", "raw")
OUT_DIR = os.path.join(ROOT, "data", "lazuri")

KAIKKI_PATH = os.path.join(RAW_DIR, "kaikki_laz.jsonl")
VUIZUR_PATH = os.path.join(RAW_DIR, "vuizur_laz_en.tsv")
SWADESH_PATH = os.path.join(RAW_DIR, "swadesh_kartvelian_wikt.json")

# Standard Mkhedruli -> Lazoğlu-Feurstein Latin transliteration for normalization
MKHEDRULI_TO_LATIN = {
    "ა": "a", "ბ": "b", "გ": "g", "დ": "d", "ე": "e", "ვ": "v", "ზ": "z",
    "თ": "t", "ი": "i", "კ": "ǩ", "ლ": "l", "მ": "m", "ნ": "n", "ო": "o",
    "პ": "p̌", "ჟ": "j", "რ": "r", "ს": "s", "ტ": "ť", "უ": "u", "ფ": "p",
    "ქ": "k", "ღ": "ğ", "ყ": "q", "შ": "ş", "ჩ": "ç", "ც": "ʒ", "ძ": "ž",
    "წ": "ǯ", "ჭ": "ç̌", "ხ": "x", "ჯ": "c", "ჰ": "h", "ჶ": "f", "ჲ": "y",
}

DIALECT_PATTERNS = [
    ("Atina (Pazar)", re.compile(r"\b(Atina|Pazar)\b", re.I)),
    ("Ardeşen (Artaşeni)", re.compile(r"\b(Arde[sş]en|Arta[sş]en)\b", re.I)),
    ("Vizha (Çamlıhemşin)", re.compile(r"\b(Vizha|Vija|Çamlıhemşin)\b", re.I)),
    ("Vitse (Fındıklı)", re.compile(r"\b(Vitse|Vi[tţ]ze|F[ıi]nd[ıi]kl[ıi])\b", re.I)),
    ("Arkabi (Arhavi)", re.compile(r"\b(Arkabi|Arhavi)\b", re.I)),
    ("Khopa (Hopa)", re.compile(r"\b(Khopa|Xopa|Hopa)\b", re.I)),
    ("Chkhala (Çxala)", re.compile(r"\b(Chkhala|Çxala)\b", re.I)),
    ("Borçka", re.compile(r"\b(Bor[çc]ka)\b", re.I)),
    ("Batumi / Sarpi", re.compile(r"\b(Batumi|Sarpi)\b", re.I)),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_script(s):
    if any("\u10a0" <= ch <= "\u10ff" for ch in s):
        return "Mkhedruli"
    return "Latin"


def normalize_lazuri(lemma):
    s = unicodedata.normalize("NFC", lemma.strip().lower())
    out = []
    for ch in s:
        if ch in MKHEDRULI_TO_LATIN:
            out.append(MKHEDRULI_TO_LATIN[ch])
        else:
            out.append(ch)
    norm = "".join(out)
    # Strip combining diacritics for ASCII-friendly search key while keeping core letters
    nfd = unicodedata.normalize("NFD", norm)
    ascii_norm = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    ascii_norm = ascii_norm.replace("’", "'").replace("ʼ", "'").replace("`", "'")
    return unicodedata.normalize("NFC", ascii_norm)


def extract_dialects(text):
    found = []
    for name, pat in DIALECT_PATTERNS:
        if pat.search(text):
            found.append(name)
    return found


def strip_html(text):
    text = re.sub(r"<br\s*/?>", "; ", text)
    text = re.sub(r"</?li>", "; ", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s*;\s*(;\s*)+", "; ", text)
    return re.sub(r"\s+", " ", text).strip(" ;")


def parse_kaikki(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            lemma = unicodedata.normalize("NFC", d.get("word", "").strip())
            if not lemma:
                continue
            pos = d.get("pos") or None
            glosses = []
            dialects = set()
            tags_all = set()
            for s in d.get("senses", []):
                for g in s.get("glosses", []):
                    g_clean = g.strip()
                    if g_clean and g_clean not in glosses:
                        glosses.append(g_clean)
                    for dl in extract_dialects(g_clean):
                        dialects.add(dl)
                for t in s.get("tags", []):
                    tags_all.add(t)
            etym = d.get("etymology_text")
            if etym:
                etym = etym.strip()
                for dl in extract_dialects(etym):
                    dialects.add(dl)
            ipas = []
            for snd in d.get("sounds", []):
                if snd.get("ipa"):
                    ipas.append(snd["ipa"].strip())
            variants = []
            romanizations = []
            for fm in d.get("forms", []):
                fw = unicodedata.normalize("NFC", fm.get("form", "").strip())
                ftags = fm.get("tags", [])
                if fw and fw != lemma:
                    if "romanization" in ftags:
                        if fw not in romanizations:
                            romanizations.append(fw)
                    elif fw not in variants:
                        variants.append(fw)
            meaning = "; ".join(glosses) if glosses else None
            # Determine confidence based on whether entry is an alt-of/romanization redirect vs full gloss
            if meaning is None:
                conf = "low_no_gloss"
            elif tags_all and tags_all <= {"alt-of", "romanization", "form-of", "alternative"}:
                conf = "medium_cross_reference"
            else:
                conf = "high_wiktionary_documented"

            records.append({
                "lemma": lemma,
                "normalized_lemma": normalize_lazuri(lemma),
                "meaning": meaning,
                "english_translation": meaning,
                "turkish_translation": None,
                "georgian_translation": None,
                "part_of_speech": pos,
                "dialect": "; ".join(sorted(dialects)) if dialects else None,
                "phonetic_form": "; ".join(dict.fromkeys(ipas)) if ipas else None,
                "morphology": etym if etym else None,
                "variants": "; ".join(dict.fromkeys(romanizations + variants)) if (romanizations or variants) else None,
                "source": "Kaikki.org / English Wiktionary (Wiktextract)",
                "source_url": f"https://en.wiktionary.org/wiki/{lemma}#Laz",
                "confidence": conf,
                "script": detect_script(lemma),
                "independence_group": "wiktionary_en",
            })
    return records


def parse_vuizur(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                continue
            raw_col, raw_html = line.split("\t", 1)
            parts = [unicodedata.normalize("NFC", p.strip()) for p in raw_col.split("|") if p.strip()]
            if not parts:
                continue
            lemma = parts[0]
            extra_vars = [p for p in parts[1:] if p != lemma]
            m_pos = re.search(r"<i>([^<]+)</i>", raw_html)
            pos = m_pos.group(1).strip() if m_pos else None
            meaning = strip_html(re.sub(r"<i>[^<]+</i>", "", raw_html)) or None
            dials = extract_dialects((meaning or "") + " " + " ".join(extra_vars))
            records.append({
                "lemma": lemma,
                "normalized_lemma": normalize_lazuri(lemma),
                "meaning": meaning,
                "english_translation": meaning,
                "turkish_translation": None,
                "georgian_translation": None,
                "part_of_speech": pos,
                "dialect": "; ".join(sorted(set(dials))) if dials else None,
                "phonetic_form": None,
                "morphology": None,
                "variants": "; ".join(dict.fromkeys(extra_vars)) if extra_vars else None,
                "source": "Vuizur/Wiktionary-Dictionaries (Laz-English TSV)",
                "source_url": "https://github.com/Vuizur/Wiktionary-Dictionaries",
                "confidence": "medium_wiktionary_tsv" if meaning else "low_no_gloss",
                "script": detect_script(lemma),
                "independence_group": "wiktionary_en",
            })
    return records


def parse_swadesh(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    wikitext = data["parse"]["wikitext"]["*"]
    rows = []
    blocks = wikitext.split("|-")
    for blk in blocks:
        cells = {}
        for line in blk.splitlines():
            m_no = re.match(r"^\|i=No\|\s*(\d+)", line.strip())
            if m_no:
                cells["no"] = int(m_no.group(1))
            m_col = re.match(r"^\|c=([a-z]+)\|\s*(.*)$", line.strip())
            if m_col:
                cells[m_col.group(1)] = m_col.group(2).strip()
        if "no" not in cells or "lzz" not in cells:
            continue
        num = cells["no"]
        eng = strip_html(re.sub(r"\[\[|\]\]", "", cells.get("en", ""))).strip()
        geo_terms = re.findall(r"\{\{l\|ka\|([^|}]+)", cells.get("ka", ""))
        geo = "; ".join(geo_terms) if geo_terms else None
        xmf_terms = re.findall(r"\{\{l\|xmf\|([^|}]+)", cells.get("xmf", ""))
        xmf = "; ".join(xmf_terms) if xmf_terms else None
        laz_terms = re.findall(r"\{\{l\|lzz\|([^|}]+)", cells.get("lzz", ""))
        for lt in laz_terms:
            lt_clean = unicodedata.normalize("NFC", lt.strip())
            rows.append({
                "lemma": lt_clean,
                "normalized_lemma": normalize_lazuri(lt_clean),
                "meaning": f"Swadesh #{num}: {eng}",
                "english_translation": eng,
                "turkish_translation": None,
                "georgian_translation": geo,
                "part_of_speech": None,
                "dialect": None,
                "phonetic_form": None,
                "morphology": f"Swadesh-207 concept #{num}; Mingrelian cognate: {xmf}" if xmf else f"Swadesh-207 concept #{num}",
                "variants": None,
                "source": "Wiktionary Appendix:Swadesh lists for Kartvelian languages",
                "source_url": "https://en.wiktionary.org/wiki/Appendix:Swadesh_lists_for_Kartvelian_languages",
                "confidence": "high_comparative_swadesh",
                "script": detect_script(lt_clean),
                "independence_group": "wiktionary_en",
                "swadesh_id": num,
                "mingrelian_cognate": xmf,
            })
    return rows


def consolidate(raw_records):
    """Consolidate by (lemma, part_of_speech) while preserving ALL separate witnesses and independence groups."""
    grouped = defaultdict(list)
    for r in raw_records:
        key = (r["lemma"], r.get("part_of_speech") or "")
        grouped[key].append(r)

    master = []
    for (lemma, pos), wits in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        # Pick primary witness (prefer Kaikki > Swadesh > Vuizur)
        prio = {
            "Kaikki.org / English Wiktionary (Wiktextract)": 0,
            "Wiktionary Appendix:Swadesh lists for Kartvelian languages": 1,
            "Vuizur/Wiktionary-Dictionaries (Laz-English TSV)": 2,
        }
        wits_sorted = sorted(wits, key=lambda w: prio.get(w["source"], 9))
        prim = wits_sorted[0]

        # Collect non-null fields across witnesses without inventing missing ones
        meanings = []
        engs = []
        geos = []
        dials = []
        ipas = []
        morphs = []
        vars_list = []
        sources = []
        source_urls = []
        indep_groups = set()
        swadesh_ids = []
        ming_cogs = []

        for w in wits_sorted:
            if w["meaning"] and w["meaning"] not in meanings:
                meanings.append(w["meaning"])
            if w["english_translation"] and w["english_translation"] not in engs:
                engs.append(w["english_translation"])
            if w["georgian_translation"] and w["georgian_translation"] not in geos:
                geos.append(w["georgian_translation"])
            if w["dialect"]:
                for d in w["dialect"].split("; "):
                    if d not in dials:
                        dials.append(d)
            if w["phonetic_form"]:
                for ip in w["phonetic_form"].split("; "):
                    if ip not in ipas:
                        ipas.append(ip)
            if w["morphology"] and w["morphology"] not in morphs:
                morphs.append(w["morphology"])
            if w["variants"]:
                for v in w["variants"].split("; "):
                    if v not in vars_list:
                        vars_list.append(v)
            if w["source"] not in sources:
                sources.append(w["source"])
            if w["source_url"] not in source_urls:
                source_urls.append(w["source_url"])
            indep_groups.add(w["independence_group"])
            if w.get("swadesh_id"):
                swadesh_ids.append(w["swadesh_id"])
            if w.get("mingrelian_cognate"):
                ming_cogs.append(w["mingrelian_cognate"])

        master.append({
            "lemma": lemma,
            "normalized_lemma": prim["normalized_lemma"],
            "meaning": meanings[0] if meanings else None,
            "english_translation": engs[0] if engs else None,
            "turkish_translation": None,
            "georgian_translation": "; ".join(geos) if geos else None,
            "part_of_speech": pos if pos else None,
            "dialect": "; ".join(dials) if dials else None,
            "phonetic_form": "; ".join(ipas) if ipas else None,
            "morphology": " | ".join(morphs) if morphs else None,
            "variants": "; ".join(vars_list) if vars_list else None,
            "source": "; ".join(sources),
            "source_url": source_urls[0],
            "confidence": prim["confidence"],
            "script": prim["script"],
            "witness_count": len(wits),
            "independent_source_count": len(indep_groups),
            "independence_groups": sorted(indep_groups),
            "witnesses": [
                {
                    "source": w["source"],
                    "meaning": w["meaning"],
                    "part_of_speech": w["part_of_speech"],
                    "dialect": w["dialect"],
                    "independence_group": w["independence_group"],
                }
                for w in wits_sorted
            ],
            "swadesh_concept_ids": sorted(set(swadesh_ids)) if swadesh_ids else None,
            "mingrelian_cognate": "; ".join(dict.fromkeys(ming_cogs)) if ming_cogs else None,
        })
    return master


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    kaikki_recs = parse_kaikki(KAIKKI_PATH)
    vuizur_recs = parse_vuizur(VUIZUR_PATH)
    swadesh_recs = parse_swadesh(SWADESH_PATH)

    all_raw = kaikki_recs + vuizur_recs + swadesh_recs
    master = consolidate(all_raw)

    jsonl_path = os.path.join(OUT_DIR, "dictionary_master.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in master:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    csv_path = os.path.join(OUT_DIR, "dictionary_master.csv")
    csv_fields = [
        "lemma", "normalized_lemma", "meaning", "english_translation",
        "turkish_translation", "georgian_translation", "part_of_speech",
        "dialect", "phonetic_form", "morphology", "variants",
        "source", "source_url", "confidence", "script",
        "witness_count", "independent_source_count", "mingrelian_cognate",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for rec in master:
            row = {k: (rec[k] if rec[k] is not None else "null") for k in csv_fields}
            writer.writerow(row)

    stats = {
        "raw_counts": {
            "kaikki_laz": len(kaikki_recs),
            "vuizur_laz_en": len(vuizur_recs),
            "wiktionary_swadesh": len(swadesh_recs),
            "total_raw": len(all_raw),
        },
        "consolidated_unique_entries": len(master),
        "unique_lemmas": len({r["lemma"] for r in master}),
        "unique_normalized_lemmas": len({r["normalized_lemma"] for r in master}),
        "with_meaning": sum(1 for r in master if r["meaning"] is not None),
        "with_english_translation": sum(1 for r in master if r["english_translation"] is not None),
        "with_turkish_translation": sum(1 for r in master if r["turkish_translation"] is not None),
        "with_georgian_translation": sum(1 for r in master if r["georgian_translation"] is not None),
        "with_dialect": sum(1 for r in master if r["dialect"] is not None),
        "with_phonetic_ipa": sum(1 for r in master if r["phonetic_form"] is not None),
        "with_morphology": sum(1 for r in master if r["morphology"] is not None),
        "with_variants": sum(1 for r in master if r["variants"] is not None),
        "by_script": dict(Counter(r["script"] for r in master)),
        "by_confidence": dict(Counter(r["confidence"] for r in master)),
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
