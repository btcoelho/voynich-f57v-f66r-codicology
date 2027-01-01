# Lazuri Lexical Corpus (`data/lazuri/`)

Independent, provenance-tracked Lazuri (Laz, ISO 639-3: `lzz`) lexical resource built to **test (falsify or validate)** the Voynich–Lazuri hypothesis without circular tuning to EVA strings.

## Files
- [`dictionary_master.jsonl`](dictionary_master.jsonl): `3,711` consolidated Lazuri entries (`14` required schema fields + witness provenance & Swadesh/Mingrelian cognates).
- [`dictionary_master.csv`](dictionary_master.csv): Flat UTF-8 CSV mirror (`3,711` rows).
- [`sources.json`](sources.json): Audit of `9` lexicographic/digital sources (author, edition, dialects, copyright/license, URL, consultation date `2027-01-01`, independence group).
- [`dialects.json`](dialects.json): Western & Eastern Lazuri dialect catalog and corpus counts.
- [`morphology.json`](morphology.json): Academic reference of Lazuri verbal/nominal morphology tagged by epistemic status (`directly_documented`, `academic_analysis`, `historical_reconstruction`, `unverified_hypothesis`).
- [`historical_forms.json`](historical_forms.json): Documented history (no written Lazuri attested before `1787`), Kartvelian phylogeny, sound correspondences, and anachronism warnings.
- `raw/`: Open CC BY-SA 4.0 snapshots (`kaikki_laz.jsonl`, `vuizur_laz_en.tsv`, `swadesh_kartvelian_wikt.json`).

## Reproduction & Validation
```bash
python3 scripts/build_lazuri_corpus.py
python3 scripts/validate_lazuri_corpus.py
python3 -m unittest discover -s tests -v
```
