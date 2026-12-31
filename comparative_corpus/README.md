# Voynich comparative corpus — starter package v0.1.0

This is a structured starter corpus, not a fully downloaded image/transcription corpus. It separates verified catalogue metadata, candidate IIIF endpoints, and access restrictions.

## Contents
- `metadata/manuscripts.json`: structured manuscript-level records.
- `metadata/manuscripts.csv`: spreadsheet-friendly metadata.
- `samples/sample_inventory.csv`: proposed folio/item sample.
- `samples/text_excerpts.txt`: catalogue transcriptions/incipits only.
- `protocol/protocol_v0.1.md`: recommended comparison protocol.
- `sources.md`: provenance and source links.

## Status
- Kk.6.33 and O.9.10: Cambridge catalogue and CUDL viewer references verified; IIIF URLs follow CUDL identifier pattern but were not fetched in this session.
- Curious Cures examples: Ee.1.15 has a public witness record and known f.11r canvas reference; Ee.6.41 and Dd.6.9 are user-selected IDs but require full catalogue/TEI extraction.
- Egerton 747: BL catalogue identifies full digital coverage and manifest endpoint, but access is restricted; no images are bundled.
- IPSA: collection and scale confirmed from project description; no stable IIIF manifest or bulk export verified. Marked blocked.
- BnF Latin 6823: open Gallica IIIF manifest explicitly listed by Biblissima; recommended as the immediate open illustrated-herbal substitute. It is not Egerton 747 and not the same codex.

## Important correction
The Kk.6.33 catalogue has its own three-part structure and must not be conflated with Dd.6.9. The 92-leaf extent in the Kk.6.33 catalogue refers to Part 3 of Kk.6.33, not Dd.6.9. Dd.6.9 physical description is deliberately left pending rather than guessed.

## First operational steps
1. Fetch each IIIF manifest and save raw JSON under `iiif/` after verifying HTTP status and IIIF version.
2. Extract canvas IDs, labels, dimensions, and image service IDs; build `canvases.csv`.
3. Extract Curious Cures TEI/XML descriptions and transcriptions; retain original identifiers and folio references.
4. Resolve the 30-unit-per-stratum sample using the protocol.
5. Download only openly licensed/authorized image derivatives and retain source attribution and rights metadata.
