import csv
import json
import os
import unicodedata
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAZ_DIR = os.path.join(ROOT, "data", "lazuri")
JSONL_PATH = os.path.join(LAZ_DIR, "dictionary_master.jsonl")
CSV_PATH = os.path.join(LAZ_DIR, "dictionary_master.csv")
SOURCES_PATH = os.path.join(LAZ_DIR, "sources.json")
OUT_JSON = os.path.join(ROOT, "results", "lazuri_corpus_validation.json")

REQUIRED_FIELDS = [
    "lemma", "normalized_lemma", "meaning", "english_translation",
    "turkish_translation", "georgian_translation", "part_of_speech",
    "dialect", "phonetic_form", "morphology", "variants",
    "source", "source_url", "confidence",
]


def main():
    records = []
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    with open(CSV_PATH, "r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))

    with open(SOURCES_PATH, "r", encoding="utf-8") as f:
        sources_meta = json.load(f)

    # 1. Duplicate (lemma, pos) check
    keys = [(r["lemma"], r.get("part_of_speech") or "") for r in records]
    dup_keys = [k for k, c in Counter(keys).items() if c > 1]

    # 2. Missing meaning & unsourced translations
    missing_meaning = [r["lemma"] for r in records if not r.get("meaning")]
    unsourced_trans = [
        r["lemma"] for r in records
        if (r.get("english_translation") or r.get("turkish_translation") or r.get("georgian_translation"))
        and (not r.get("source") or not r.get("source_url"))
    ]

    # 3. Missing required schema keys
    schema_errors = 0
    for r in records:
        if any(k not in r for k in REQUIRED_FIELDS):
            schema_errors += 1

    # 4. Dialect variants & cross-witness conflicts
    dialect_counts = Counter()
    for r in records:
        if r.get("dialect"):
            for d in r["dialect"].split("; "):
                dialect_counts[d] += 1

    multi_witness = [r for r in records if r.get("witness_count", 1) > 1]
    conflicts = []
    for r in multi_witness:
        w_meanings = {w["meaning"] for w in r["witnesses"] if w.get("meaning")}
        w_dials = {w["dialect"] for w in r["witnesses"] if w.get("dialect")}
        if len(w_meanings) > 1 or len(w_dials) > 1:
            conflicts.append({
                "lemma": r["lemma"],
                "pos": r["part_of_speech"],
                "n_witnesses": r["witness_count"],
                "n_independent_groups": r["independent_source_count"],
                "distinct_meanings": len(w_meanings),
            })

    # 5. Unicode NFC & encoding integrity
    non_nfc = [r["lemma"] for r in records if r["lemma"] != unicodedata.normalize("NFC", r["lemma"])]
    replacement_char = [r["lemma"] for r in records if "\ufffd" in r["lemma"] or "\ufffd" in (r.get("meaning") or "")]

    # 6. File integrity (JSONL == CSV row count) and provenance traceability
    untraced = [r["lemma"] for r in records if not r.get("source") or not r.get("source_url") or not r.get("witnesses")]

    # 7. Required files existence
    expected_files = [
        "data/lazuri/dictionary_master.jsonl",
        "data/lazuri/dictionary_master.csv",
        "data/lazuri/sources.json",
        "data/lazuri/dialects.json",
        "data/lazuri/morphology.json",
        "data/lazuri/historical_forms.json",
    ]
    missing_files = [p for p in expected_files if not os.path.exists(os.path.join(ROOT, p))]

    report = {
        "total_records_jsonl": len(records),
        "total_records_csv": len(csv_rows),
        "jsonl_csv_match": len(records) == len(csv_rows),
        "duplicate_lemma_pos_count": len(dup_keys),
        "schema_errors": schema_errors,
        "missing_meaning_count": len(missing_meaning),
        "missing_meaning_sample": missing_meaning[:10],
        "unsourced_translation_count": len(unsourced_trans),
        "non_nfc_count": len(non_nfc),
        "replacement_char_count": len(replacement_char),
        "untraced_provenance_count": len(untraced),
        "missing_required_data_files": missing_files,
        "multi_witness_entries": len(multi_witness),
        "cross_witness_gloss_or_dialect_differences": len(conflicts),
        "independent_source_groups_extracted": sorted({g for r in records for g in r["independence_groups"]}),
        "dialect_coverage": dict(dialect_counts.most_common()),
        "pos_coverage": dict(Counter(r.get("part_of_speech") or "null" for r in records).most_common()),
        "coverage_summary": {
            "with_english": sum(1 for r in records if r.get("english_translation")),
            "with_turkish": sum(1 for r in records if r.get("turkish_translation")),
            "with_georgian": sum(1 for r in records if r.get("georgian_translation")),
            "with_mingrelian_cognate": sum(1 for r in records if r.get("mingrelian_cognate")),
            "with_ipa": sum(1 for r in records if r.get("phonetic_form")),
            "with_morphology": sum(1 for r in records if r.get("morphology")),
            "with_variants": sum(1 for r in records if r.get("variants")),
            "with_dialect": sum(1 for r in records if r.get("dialect")),
        },
        "audited_sources_count": len(sources_meta["sources"]),
        "status": "PASS" if (
            len(records) == len(csv_rows)
            and len(dup_keys) == 0
            and schema_errors == 0
            and len(unsourced_trans) == 0
            and len(non_nfc) == 0
            and len(replacement_char) == 0
            and len(untraced) == 0
            and len(missing_files) == 0
        ) else "FAIL",
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
