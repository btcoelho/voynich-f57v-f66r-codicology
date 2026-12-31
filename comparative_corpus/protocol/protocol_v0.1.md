# Protocol v0.1 — structural analogues corpus

## Primary question
Do medieval illustrated herbals, medical compilations, and recipe collections share document-organization mechanisms with the Voynich manuscript, especially entry boundaries, rubric/label placement, and text-image layout?

## Primary unit
A *documentary unit* (not a glyph or visual bounding box): one catalogued plant entry, recipe, diagram label, table cell/group, or marginal addition. Each unit receives a stable manuscript_id + folio + item_id.

## Primary variables
1. unit_type: plant_entry | recipe | continuous_treatise | diagram_label | table_entry | marginal_addition | image_only | uncertain
2. boundary_signal: rubric | initial | paragraph_break | blank_space | numbering | colour | none | uncertain
3. opening_position: first_word/line position relative to unit; record actual text, not an assumed equivalent of Voynich o-/ot-/ok-.
4. body_form: prose | verse | recipe_formula | list | table | label_sequence | image_only
5. text_image_relation: integrated | above | below | beside | inside_figure | keyed | unrelated | uncertain
6. image_unit_count: human-annotated count only; no automated pigment segmentation in primary analysis.
7. codicological_context: quire, folio side, hand (if catalogued), support, ruling, column count, additions.
8. confidence: certain | probable | ambiguous; ambiguous cases excluded from primary test and retained for sensitivity analysis.

## Primary comparison (recommended)
Compare the *architecture of entries*, not lexical forms:
- herbarium entries (O.9.10 and BnF Lat.6823; Egerton text metadata as a blocked-image/partial-text case)
- recipe units (Kk.6.33 and Curious Cures controls)
- continuous medical treatises/verse sections as within-manuscript controls.

For each manuscript, sample 30 eligible units per available stratum where possible; if fewer, take all and report the census. Match recipe samples to herbal units by page/column density, folio side, and approximate date where feasible. Do not force a 1:1 match if no common support.

## Main outcomes
A. Entry segmentation: proportion with explicit rubric/initial/blank-space/numbering boundary; number of units per page; distribution of unit lengths.
B. Opening architecture: location and type of first marker (rubric, initial, first lexical item, icon); first-line vs body separation.
C. Text-image relation: proportion of units with unequivocal adjacent/integrated label; position category; distance only where manually measured from page coordinates.
D. Recipe-vs-herbal form: imperative opening, ingredient list, preparation sequence, dosage, indication, closing formula; herbal name + description + image + uses.
E. Codicological accretion: additions by other hands, insertion into gaps, marginal/blank-space use, sequence disruption, quire-level clustering.

## Negative controls
- continuous treatise prose from the same codex;
- non-medical tables/diagrams in the same codex;
- recipes added in margins/blank spaces vs main-text recipes;
- text-image cases with ambiguous association.

## Exclusions / cautions
- No automated segmentation of images by saturation or connected components for text-image association. M13E demonstrated that this pipeline did not yield valid discrete units.
- No semantic equivalence assumed between Voynich o-/ot-/ok- and Latin/English rubric/initial conventions.
- No claim that a nearby label names the adjacent figure unless human audit marks association unequivocal.
- Keep source manuscript, digital surrogate, transcription edition, and later copy distinct.
- Do not treat all contents of a composite codex as one production event.
- Egerton 747 image access is restricted; IPSA exports/manifests are not verified. These remain blocked records, not negative observations.

## Minimum data quality gate
Before statistical analysis: verify IIIF manifest, canvas-to-folio mapping, rights/access, and source transcription; visually audit a random 10% of page images and all image-text links used in the primary outcome. Two independent annotators for text-image links; adjudicate disagreements. Freeze sample selection and codebook before revealing comparative outcomes.
