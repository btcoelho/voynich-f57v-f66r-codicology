# Operational and Codicological Architecture of the `f57v ↔ f66r` Axis in the Voynich Manuscript (Beinecke MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25798964.svg)](https://doi.org/10.5281/zenodo.25798964)

*Versão em Português disponível em [REPORT_PT.md](REPORT_PT.md) · Comparative Synthesis with `alxbouchard/voynich-research` (Two-Level Hypothesis): [docs/SYNTHESIS_BOUCHARD_2026.md](docs/SYNTHESIS_BOUCHARD_2026.md).*

## Executive Summary
This repository provides a reproducible **structural, statistical, palaeographic, and codicological** analysis of the **`f57v ↔ f66r`** axis and the five-scribe workshop structure in the Voynich Manuscript (Beinecke MS 408), without assuming any phonetic mapping or unvalidated translation.

Combining Monte Carlo permutation controls (`2,000–10,000` iterations) with IVTFF 2.0 codicological metadata (bifolia `$B` and Lisa Fagin Davis's scribal hands `$H`) from the Zandbergen–Landini transliteration (`ZL3b-n.txt`), we document **five verified positive findings** and **seven falsified hypotheses** that rule out common dead ends.

---

## 1. Verified Positive Findings

### A. `f57v` Ring 2 (`4 × 17`) clusters with *volvelle/computus* periodic scales, not the Alberti cipher disk
In the metric space `(TTR, H_norm, MaxAC)` ([`scripts/analyze_rings.py`](scripts/analyze_rings.py), [`results/metrics_report.json`](results/metrics_report.json)):
- **`f57v` Ring 2 (`68 = 4 × 17`, with `f → p` shift at slot #9 between Q1–Q2 and Q3–Q4):** `TTR = 0.2647`, `H_norm = 0.6811`, `MaxAC = 0.9706` (`lag = 17`).
- **Euclidean distance to periodic volvelle scales:** `0.0950` (Lunar Calendar Volvelle, LCCN `2007681105`, Ring 4 `0–6–0` wave) and `0.3071` (Petrus Apianus 1524 *Instrument Théorique du Soleil*, Ring 4 decade-days with variable closing `{28, 29?, 30, 31}`).
- **Distance to the alphabetic/taxonomic regime (`TTR = 1.0, MaxAC = 0.0`):** `1.2587` — which includes **Alberti's cipher disk (1467)** (also anachronistic relative to the MS 408 parchment C-14 window of `1404–1438`), Ramon Llull's *Quarta Figura* (1308), and the *Sefer Yetzirah* wheel.

### B. The `f57v ↔ f66r` rare-sign bridge (`@169;`, `@172;`) is palaeographically authentic — and physically a single open diptych
1. **Palaeographic verification (`voynich.nu/transcr.html`, May 2025 revision; Stolfi `f57v.R2` notes):** `@169;` (`L9^`), `@170;`, `@171;` (three-loop gallows), and `@172;` (inverted lambda, explicitly annotated `<!cf f57v?>` at `f66r.38` in ZL3b) are **distinct rare glyphs**, confined exclusively to `f57v` and `f66r`.
2. **Physical diptych in Quire 8 (`$Q=H, $B=1`):** `f57` and `f66` form **the exact same physical bifolium**. When laid open (or prior to the insertion of `f58+f65` and the missing inner leaves `f59–f64`), **`f57v` (Hand 1)** and **`f66r` (Hand 5)** stood **directly facing each other across the gutter**, placing `f66r`'s double left margin (`15` words + `34` isolated signs) immediately adjacent to the right rim of the `f57v` wheel.

### C. The outer marginal column `f66r.1–15` behaves as a nomenclature/label index
From [`scripts/analyze_anchors_and_margin15.py`](scripts/analyze_anchors_and_margin15.py) ([`results/anchors_and_margin15.json`](results/anchors_and_margin15.json)):
- `13/15` words in `f66r.1–15` **never appear in the main body of `f66r`** (`f66r.50–81`), and `6/15` are absolute *hapax legomena* (`rals, salf, fary, qotesy, qolsa, raral`).
- Across the **`7` non-trivial words** attested elsewhere (`rary, qor, dary, ykeol, saly, ykaly, doly`), **`17.14%` (`12/70`) occur in labels/captions**, nearly double the manuscript-wide baseline (**`9.12%`**, `3,442 / 37,726` tokens). These include standalone 1-word labels in **Pharmaceutical** (`dary` `f88r.14`, `doly` `f89r2.2`), **Balneological** (`dary` `f75v.30`), and **Zodiac/Astronomical** (`rary, saly, ykaly`).

### D. Workshop architecture: 5 specialized scribes physically meeting on only `2` sheets of parchment
Cross-tabulating Lisa Fagin Davis's hands (`$H=1..5`) against thematic sections (`$I`) and bifolia (`$B`) ([`scripts/trace_hand5.py`](scripts/trace_hand5.py), [`scripts/analyze_workshop_seams_and_bridges.py`](scripts/analyze_workshop_seams_and_bridges.py)):
- **Hand 1 (`113` pages, `L=A`):** Herbal (`95`) + Pharmaceutical (`16`) + the single wheel `f57v`.
- **Hand 2 (`46` pages, `L=B`):** **100% of Balneological (`19`)** + Herbal (`20`), Text (`4`), Cosmological (`3`).
- **Hand 3 (`33` pages, mostly `L=B`):** **100% of Starred Recipes (`24`)** + Herbal (`8`), Text (`1`).
- **Hand 4 (`27` pages):** **100% of Zodiac (`12`) + 100% of Astronomical (`8`)** + Cosmological (`7`).
- **Hand 5 (`7` pages, `L=B`):** Confined strictly to **outer wrap bifolia (`$B=1`)** in Quire 6 (`f41+f48`, 4 Herbal B pages) and Quire 8 (`f57+f66`: `f57r`, `f66r`, `f66v`).
- **Unique physical seams:** Across the entire codex, only **2 physical sheets** bring together two of the five main hands — and they are precisely the two major diagrammatic hubs:
  1. **Quire 8, Bifolium 1 (`f57+f66`):** Hand 1 (`f57v` wheel) + Hand 5 (`f66r` double-margin index & outer herbals).
  2. **Quire 14, Bifolium 1 (`f85–f86 / fRos`):** Hand 4 (9-Rosettes foldout) + Hand 2 (the remaining 6 panels).

### E. Internal structure of `f57v` and historical horizon (1380–1450)
- **Ring 4 clustering:** Unlike Rings 1 and 3, Ring 4 exhibits statistically significant clustering between isolated signs and multi-character words (`6` circular transitions, **`p = 0.0083`**, `10,000` permutations): `28` isolated signs (containing `@170;` and `@171;`) plus a compact 5-word clause (`dar teodar otodal sheky oteeody`).
- **Historical parallels (1380–1450):** All individual components of this operational compendium are well attested within or before the Voynich C-14 window (`1404–1438`): `Getty MS Ludwig XII 7` (c. 1386, functional medical volvelle at f. 51), `Cambridge, Magdalene College, MS Pepys 911` (volvelle at ff. vi–vii indexing text blocks at ff. 2r–68r), `Oxford, Bodleian MS Ashmole 6` (physician's folding almanacs), *De balneis Puteolanis* + *Trotula*, and **Giovanni Fontana** in Padua (*Bellicorum* c. 1420, *Secretum* c. 1430 `BnF NAL 635`: illustrated technical treatises written in a private mnemonic sign script).

---

## 2. Verified Negative Results (Falsified Hypotheses)

| Hypothesis tested | Metric / Control | Result | Verdict |
| :--- | :--- | :--- | :--- |
| Marginal acrostic (`f66r`, `f49v`, `f76r`) | Match with line-initial glyph of body text | `1/32`, `1/26`, `1/9` | **Falsified** |
| `f66r.16–49` (`34`) = half-cycle copy of Ring 2 (`68`) | `autocorr(lag=17)`, circular window alignment, bigram overlap (`10k` perm.) | `p = 0.663`, `p = 0.861`, `p = 0.242` | **Falsified** |
| `f66r.1–15` extracted from `f57v` | Exact word overlap; char-bigram cosine vs. random `L=B` (`10k` perm.) | `0` exact; `0.5517` (`p = 0.7895`) | **Falsified** |
| Cross-folio bridges via `@140;`, `@192;`, `@133;`, `@196;` | Official EVA definitions (`voynich.nu`) + line-1 distribution | Allographs of `o`, `r`, and ornamental line-1 `ch` ligatures | **Ruled out (false positives)** |
| `f57v+f66r.1–15` *hapax* = bare roots of `f58/f105v–f111r` | Levenshtein = 1 vs. `2,000` random 7-folio `L=B` controls | `19/32` vs. control mean `17.31` (`p = 0.262`) | **Falsified** |
| Exclusive concentration of rare words in Starred Recipes (`$I=S`) | Size-normalized permutation test across 25 `$I=S` folios (`10k` perm.) | `f108r` (`p=0.018`), `f58v` (`p=0.028`), `f107r` (`p=0.060`) | **Does not survive multiple-testing correction (`p < 0.002`)** |
| Regular cell-delimitation by isolated signs in Rings 1 & 3 | Std. dev. of word-block lengths (`10k` perm.) | `p = 0.597` (Ring 1), `p = 0.525` (Ring 3) | **Falsified** (mostly 2-glyph pairs) |

---

## 3. Experimental Discrimination Cycle (Experiments 1–9)
To avoid confirmation bias, we tested three competing explanations for `f57v ↔ f66r`—**H1** (coupled operational system), **H2** (local workshop contagion/shared conventions), and **H3** (exceptional/stylized apparatus)—through four preregistered quantitative checks:

1. **Experiment 1 — Independent reconstruction of the 68-slot ring ([`scripts/exp1_independent_ring2_audit.py`](scripts/exp1_independent_ring2_audit.py), [`results/exp1_ring2_audit.json`](results/exp1_ring2_audit.json)):**
   - Cross-checked 4 independent historical readings (`ZL3b`, John Grove `V`, Jorge Stolfi `U` from Beinecke negative `z3610554.jpg`, and Takahashi `H`) plus direct inspection of the `f57v` facsimile.
   - `ZL3b`, `V`, and `U` unanimously yield `N = 68` (`4 × 17`), `MaxAC = 0.9118–0.9412` at `lag = 17`, `62/68` (`91.2%`) exact slot agreement (6 purely notational differences), and `4/4` agreement across all transcriptions (including `H`) on the `f, f, p, p` shift at slot `#9`. (`H` yields `N=69` only due to a spurious trailing `.n.` absent from the vellum.) **Result:** The `4 × 17` structure is physically real.
2. **Experiment 2 — Functional discrimination between `f57v` and `f66r` ([`scripts/exp2_functional_discrimination.py`](scripts/exp2_functional_discrimination.py), [`results/exp2_discrimination_results.json`](results/exp2_discrimination_results.json)):**
   - **2A (Block partition by `@169;` / `@172;`):** Mean inter-block cosine `0.1601` (`p = 0.0004` vs. shuffled lines), but **`99/299` (`33.1%`)** of contiguous cuts match or exceed this contrast → **abandoned** (artifact of topic contiguity, not the rare signs).
   - **2B (`1:2` alignment of `f66r.1–15` with `f66r.16–49` and adjacent body lines):** `7` glyph hits (`p = 0.3382`) and bigram cosine `0.1223` (`p = 0.7167`) → **abandoned**.
   - **2C (`f66r.16–49` distributional signature):** Cosine to `f57v` Ring 2 (`0.6485`) ties with Hand 5 initial characters (`0.6461`).
   - **Result:** No positional or sequential functional coupling between `f57v` and `f66r` is demonstrated; **H1** (in its direct positional form) is weakened.
3. **Experiment 3 — Discriminating H2 vs. H3 ([`scripts/exp3_h2_vs_h3_controls.py`](scripts/exp3_h2_vs_h3_controls.py), [`results/exp3_h2_vs_h3_results.json`](results/exp3_h2_vs_h3_results.json)):**
   - **Internal control (`87` `@NNN;` signs):** Hand 5 has only `4` `@NNN;` occurrences codex-wide (`3` on `f66r`), and `@169;`/`@172;` (`f57v ↔ f66r`) is the **only** cross-hand `@NNN;` bridge within the same bifolium or quire in the entire manuscript (even `f85–f86 / fRos` has `0`).
   - **Graphic control (`L0 ≥ 4`):** Detached single-glyph marginal columns are not unique to `f66r`; `f49v` (Hand 1, no diagram in bifolium) has the exact same statistical profile (`TTR = 0.4615`, `H_norm = 0.7126` vs. `f66r` `0.4516`, `0.7111`), and `f76r` (Hand 2, no diagram) has `9` detached glyphs.
4. **Experiment 3B — Feature co-occurrence across all `227` folios ([`scripts/exp3b_f66r_rarity_test.py`](scripts/exp3b_f66r_rarity_test.py), [`results/exp3b_f66r_rarity.json`](results/exp3b_f66r_rarity.json)):**
   - Fisher's exact tests show that isolated text pages (`$I=T`, `7` folios) strongly co-occur with multi-hand bifolia (`4/7`, **`p = 9.9e-5`**), marginal/extraneous marks (`$X/Lx`, `4/7`, **`p = 0.0028`**), and detached sign columns (`2/7`, **`p = 0.0048`**).
   - However, even accounting for this syndrome, `f66r` remains the sole **`6/6` outlier** (runner-up `f76r` scores `3/6`), because it adds the `15`-word nomenclature column and the exclusive `@169;/@172;` bridge. Both **H2** (deliberate synthesis of existing workshop conventions) and **H3** (exceptional/opaque composition) remain open.
5. **Experiment 4 & 4B — Decisive H2 vs. H3 & Steelman H2 ([`scripts/exp4_h2_vs_h3_decisive.py`](scripts/exp4_h2_vs_h3_decisive.py), [`scripts/exp4b_steelman_h2.py`](scripts/exp4b_steelman_h2.py), [`results/exp4_decisive_results.json`](results/exp4_decisive_results.json), [`results/exp4b_steelman_h2_results.json`](results/exp4b_steelman_h2_results.json)):**
   - **Exp 4 (independent H2 conventions in `N = 14` favorable `$I=T` / multi-hand folios):** Probability of a codex producing all 4 rare elements on one page is `0.011`, and with spatial integration is **`0.0003`** (`10,000` simulated codices).
   - **Exp 4B (Steelman H2 with latent correlation `rho = 0.0–0.7`):** Even under `rho = 0.7` and generous `50%` integration probability, a codex produces an integrated `f66r`-like page only **`7.37%`** of the time (`1.69%` at `rho = 0.3`, `3.68%` at `rho = 0.5`) → **H3** survives the strongest H2 challenge.
6. **Experiment 5, 5C & 5D — Linguistic & Quire 8 Deep-Dive on `f66r.1–15` ([`scripts/exp5_margin15_morphology_and_q8.py`](scripts/exp5_margin15_morphology_and_q8.py), [`scripts/exp5c_morphology_deep_dive.py`](scripts/exp5c_morphology_deep_dive.py), [`scripts/exp5d_f66r_column_structure_and_context.py`](scripts/exp5d_f66r_column_structure_and_context.py)):**
   - **Exp 5 ([`results/exp5_margin15_results.json`](results/exp5_margin15_results.json)):** `f66r.1–15` has **`0.0%` `ch/sh`** (`p = 0.0001` vs. Hand 5 prose `44.39%`) and **`40.0%` `-ary/-aly/-oly`** (`p = 0.0` in `10,000` draws).
   - **Exp 5C ([`results/exp5c_results.json`](results/exp5c_results.json)):** Across `36` real short label lists (`8–35` tokens), none reaches `40.0%` `-ary/-aly/-oly` + `100%` no-`ch/sh` (max `30.0%` on `f80r`). Positionally, `-ary/-aly/-oly` label tokens (`n = 89`) are **never label-medial (`0/89` vs. `12.0%` for other words)** and are `76.4%` solo 1-word or `19.1%` final. Yet `f66r.1–15` is **hybrid**, mixing label suffixes with prose-like `q-` (`26.67%` vs. `0.29–0.50%` in `Lz/Lf`) and `r-` (`20.00%`), plus the Levenshtein-1 isolate `qolsa`.
   - **Exp 5D ([`results/exp5d_results.json`](results/exp5d_results.json)):** Vertically, `r-` frames the column boundaries (`pos 1, 2, 15`) and **`6/15` (`40%`)** of the tokens are manuscript-wide *hapax legomena* (`rals`, `salf`, `fary`, `qotesy`, `qolsa`, `raral`). Lexically, `f66r.1–15` shares `0` words with adjacent herbal `f65r/v` and `f57v`, and only `1` (`saiin`) with its own verso `f66v`, but shares **`5` words** (`qokal`, `qor`, `saiin`, `ykaly`, `ykeol`) with `f58r/v` immediately preceding the lost bifolios `f59–f64`.
7. **Experiment 6 & 6B (6A–6D) — Lexical Affinity to `f58r/v` vs. Global Controls ([`scripts/exp6_f58_vs_stars_control.py`](scripts/exp6_f58_vs_stars_control.py), [`scripts/exp6b_6A_to_6D_protocol.py`](scripts/exp6b_6A_to_6D_protocol.py), [`results/exp6_results.json`](results/exp6_results.json), [`results/exp6b_results.json`](results/exp6b_results.json)):**
   - **Exp 6 & 6A:** Across all `218` folios (`n ≥ 50`), **`f58r` ranks #1** in both IDF-weighted overlap (**`12.164`**, 2nd `f80v = 9.443`) and length-normalized IDF (**`2.050`**, 2nd `f45r = 1.872`), and `f58r` (`8.99%`) + `f58v` (`7.47%`) are the only continuous-prose folios in the entire manuscript with Zodiac-like `-ary/-aly/-oly` density (`p = 0.0000` vs. `10,000` contiguous blocks of `$I=S` or Hand 3).
   - **Exp 6B & 6C (negative/mixed):** Levenshtein-1 neighborhood of the `10` unshared `M15` words in `f58r` (`6/10`) does not beat comparable folios (`mean = 5.33/10`, `p = 0.4750`), and `f58r/v` lacks `r-` (`0.00%–0.26%` vs. `20.0%` in `f66r.1–15`).
   - **Exp 6D:** In `36` real short label lists, `0/36` match both same-quire and `-ary/-aly/-oly ≥ 7%`; in `500` random 15-word label lists, only **`9/500` (`1.8%`)** match Quire `H` + `ary ≥ 7%` + `idf ≥ 12.164`.
8. **Experiment 7 (7A–7D) — Hand 5 Habit vs. Local Exception ([`scripts/exp7_scribe_vs_source.py`](scripts/exp7_scribe_vs_source.py), [`results/exp7_results.json`](results/exp7_results.json)):**
   - **7A:** Across all `7` Hand 5 folios (`837` prose tokens, `40` other labels, **`823` rolling 15-word windows**), **`0/823`** windows match `f66r.1–15` (`0%` `ch/sh` + `≥ 40%` `-ary/-aly/-oly`; max `-ary/-aly/-oly` = `20.0%`; Hand 5 other labels = `0.0%`). **Result:** `f66r.1–15` is not a general Hand 5 habit.
   - **7B–7D:** Simple morphological prefix/suffix rules (`7/10` hits on `f58r/v`) are non-specific (`3–8/10` in other `$I=S` pairs), and **`0/250`** real 15-word prose slices (`50` per Hand 1–5) reproduce the cross-hand, same-quire, high-`ary` pattern.
9. **Experiment 8 & 9 — Functional Hypotheses (H8a–H8c) & Cross-Correspondence Test ([`scripts/exp8_functional_hypotheses.py`](scripts/exp8_functional_hypotheses.py), [`scripts/exp9_cross_correspondence_test.py`](scripts/exp9_cross_correspondence_test.py), [`results/exp8_results.json`](results/exp8_results.json), [`results/exp9_results.json`](results/exp9_results.json)):**
   - **Exp 8:** Weak sequential indexing (`Spearman rho = 0.50` on `f58r`, **H8a**); `95.0%` (`362/381`) of outside occurrences of the `9` repeated words are in **prose (`P`)**, not labels (`1.6%`, contradicting **H8b** as label nomenclature).
   - **Exp 9 (falsifies `f57v ↔ f58r/v` lexical correspondence):** While `f66r.1–15` has `5/15` Lev-1 neighbors in `f57v`, **`342/500` (`68.4%`)** of random prose slices and **`350/500` (`70.0%`)** of random label lists also reach `≥ 5` Lev-1 neighbors in `f57v` (via common words `dar`, `sal`, `daiin`, `okal`), and the `3` `r-` words have `0` Lev-1 neighbors in `f57v`. Thus **H8c** as an active `f57v ↔ f58r/v` correspondence system is **rejected**, leaving `f66r.1–15` as a Hand 5 anomaly with a specific, rare-word lexical tie to `f58r` (`2/500` in prose) adjacent to the lost `f59–f64` bifolios.

---

## 4. Comparative Structural Catalog & Graphic Grammar (Modules 1–3)
To contextualize `f57v` and `f66r` against the entire manuscript (`226` folios, `18` quires, `52` bifolia), we built a codex-wide structural catalog and tested out-of-distribution generalization of the `P–R–C–L` graphic grammar:

1. **Module 1 — Bifolia & Marginal Columns ([`scripts/build_codex_structural_catalog.py`](scripts/build_codex_structural_catalog.py), [`results/codex_structural_catalog.json`](results/codex_structural_catalog.json)):**
   - Layouts: `166` `Text+Drawing/Labels`, `30` `Pure Prose`, `18` `Diagram/Rings`, `10` `Diagram/Rings+Text`, `2` `Labels Only`.
   - Only **`2`** multi-hand bifolia exist codex-wide (`Q=H, B=1`: `f57/f66` Hands `1,5`, sections `C,H,T`; `Q=T, B=2`: `f104/f115` Hands `3,@`, section `S`).
   - Only **`7`** folios have `L0 ≥ 4` marginal columns (`f66r`, `f49v`, `f76r`, `f67r2`, `f69r`, `f75v`, `f57v`).
2. **Module 2 — Diagram Catalog (`28` diagram folios, `38` `C*/R*` loci) ([`scripts/build_diagram_catalog.py`](scripts/build_diagram_catalog.py), [`results/diagram_catalog.json`](results/diagram_catalog.json)):**
   - **`f57v` (`Cc`, `n=187`) is structurally unique**: the sole short-token/isolated-glyph ring (`mean_len = 2.35`, `57.2%` single-char, `maxAC = 0.2727` at `lag = 17`). All other `37` loci have `mean_len = 4.23–5.40` and `maxAC ≤ 0.0625` for `n ≥ 48`.
   - Geometry vs. writing gradient across the codex: `Prose (P)` → `Radial (R)` → `Circular (C)` → `Labels (L)` shows `q-` dropping (`15.5% → 4.9% → 2.0% → 1.6%`), `no_chsh` rising (`59.7% → 65.7% → 68.4% → 77.6%`), and `-ary/-aly/-oly` rising (`1.2% → 4.6% → 3.3% → 8.2%`).
3. **Module 2B — Four Controls on Geometry vs. Writing ([`scripts/exp_mod2b_geometry_controls.py`](scripts/exp_mod2b_geometry_controls.py), [`results/mod2b_geometry_controls.json`](results/mod2b_geometry_controls.json)):**
   - **Hand 4 alone:** `q-` drops `9×` (`6.39% → 4.93% → 1.61% → 0.71%`).
   - **Equal sample size (`N = 300`, `1,000` draws) & Frequency tiers (`unique types` + `freq ≤ 2`):** all morphological differences persist (`q-`, `-ary/-aly/-oly`, `no_chsh`).
   - **5-fold CV token classification (no geometry metadata):** **`63.73%`** binary (`P` vs. `DIAG`, chance `50%`) and **`36.07%`** 4-way (`P/R/C/L`, chance `25%`).
4. **Module 3 — Out-of-Distribution Generalization ([`scripts/exp_mod3_grammar_generalization.py`](scripts/exp_mod3_grammar_generalization.py), [`results/mod3_generalization.json`](results/mod3_generalization.json)):**
   - **Leave-Folios-Out (5-fold by folio):** **`93.70%`** locus-level `P` vs. `L` accuracy (`n = 270`), ordering unseen loci monotonically: `P (-0.7252) < C (+0.0459) < R (+0.2106) < L (+0.5177)`.
   - **Leave-One-Hand-Out & Leave-One-Family-Out:** Generalizes when excluding **Hand 4** (`P -0.3571 < C +0.0436 < R +0.2381 < L +0.7102`), **Hand 2**, or entire diagram families (`Z`, `A`, `C`). Excluding **Hand 1** places `f57v.Cc` at `+1.7847` (extreme `L`-pole outlier).
5. **Independent Audit of Graphic Grammar ([`scripts/audit_graphic_grammar.py`](scripts/audit_graphic_grammar.py), [`results/audit_graphic_grammar_results.json`](results/audit_graphic_grammar_results.json)):**
   - **Type-disjoint (`0%` vocabulary overlap):** Removing all word types seen during training retains **`91.07%`** locus-level accuracy (`n = 224`) and `P (-0.5648) < C (+0.1336) < R (+0.3324) ≈ L (+0.3346)`.
   - **Elementary baselines:** Just **`2` features (`start_q` + `has_chsh`)** already reach **`90.00%`** locus accuracy (`4` features: `90.74%`; full `17`-feature NB: `93.70%`).
   - **Stability:** Holds across `ZL3b` reading variants (`92.48%–93.70%`) and stricter locus criteria (`95.40%–97.79%`, including `1` locus per folio).
   - **Independent `P–C–R–L` validation:** The relative ordering `P < C < R < L` holds in all independent splits (even-to-odd quires `94.44%`; non-diagrams `H,B,P,S` → diagrams `A,C,Z` **`91.30%`**), though odd-to-even quires (`82.10%`) reveals that the absolute `0` threshold depends on training calibration (`P -1.2181 < C -0.8107 < R -0.7552 < L -0.2538`).
6. **Module 3B — Ordering, Calibration & Ordinal Ridge ([`scripts/exp_mod3b_ordinal_and_calibration.py`](scripts/exp_mod3b_ordinal_and_calibration.py), [`results/mod3b_ordinal_calibration.json`](results/mod3b_ordinal_calibration.json)):**
   - **Ordering consistency:** Across all `8` independent splits, Spearman $\rho$ (`+0.4707` to `+0.7195`, $p \le 0.0020$), Kendall $\tau_b$ (`+0.3782` to `+0.5891`), and `C-index` (`0.7686–0.9742`) confirm `P–C–R–L`.
   - **Calibration (intercept vs. slope):** In `Odd → Even Quires`, both intercept (`alpha = -0.5444`) and slope (`beta = 0.4966`, $R^2 = 0.9958$) shift due to fewer `L` loci in odd quires.
   - **Ordinal Ridge (`y ∈ {0,1,2,3}`):** Eliminates fixed-threshold sensitivity and raises `Odd → Even Quires` from `rho = +0.4707` (`AUC = 0.8123`) to **`rho = +0.6171`** (**`AUC = 0.9117`**, `C = 0.8623`), with `P < {C, R} < L` across all `8` splits (`AUC = 0.8058–1.0000`).
7. **Module 3C — Cumulative Logit, Folio-Cluster Bootstrap & Whole-Folio Prediction ([`scripts/exp_mod3c_proper_ordinal_and_folio_boot.py`](scripts/exp_mod3c_proper_ordinal_and_folio_boot.py), [`results/mod3c_results.json`](results/mod3c_results.json)):**
   - **Cumulative Logit vs. Ordinal Ridge:** Proportional-odds Cumulative Logit outperforms Ordinal Ridge on every split (`5-fold LFO`: $\rho = 0.6797$, $C = 0.9339$, $\text{AUC} = 0.9555$; `Odd → Even`: $\rho = 0.6305$, $\text{AUC} = 0.9150$).
   - **Folio-cluster bootstrap (`1,000` folio resamples):** $\rho = 0.6762$ (`95% CI [0.6023, 0.7387]`), $\tau_b = 0.5538$ (`[0.4927, 0.6048]`), $C = 0.9336$ (`[0.9014, 0.9621]`), with non-overlapping 95% folio CIs for `P` (`[0.7114, 0.7934]`), `C` (`[1.3316, 1.5986]`), and `L` (`[1.7667, 2.1632]`).
   - **Encodings & Whole-folio prediction:** Stroke/glyph-class encoding (no EVA letters) yields $\rho = 0.6836$ (`C = 0.9274`, `AUC = 0.9547`). Whole-folio ordinal prediction achieves `AUC = 0.9910` (`224` folios, $\rho = 0.4668$) and **`AUC = 1.0000`** when excluding all diagram families (`A, C, Z`) from training.
8. **Module 3D — Final Audit: Paired Differences, Quire/Bifolium Dependence & Whole-Folio Confusion Matrix ([`scripts/exp_mod3d_final_audit.py`](scripts/exp_mod3d_final_audit.py), [`results/mod3d_final_audit.json`](results/mod3d_final_audit.json)):**
   - **Paired folio-bootstrap of class differences (`1,000` resamples):** `C - P = +0.7187` (`[0.5799, 0.8675]`, $p = 0.0000$), `L - C = +0.5032` (`[0.2725, 0.7171]`, $p = 0.0000$), and `L - P = +1.2219` (`[1.0133, 1.4211]`, $p = 0.0000$) are all strictly positive, whereas `R - C = +0.2118` (`[-0.1155, +0.5158]`, $p = 0.1030$) is not statistically separated (`P < C < L` is confirmed; `R` overlaps between `C` and `L`).
   - **Dependence structure control (`GroupKFold`):** Performance holds when excluding entire bifolia (`52` groups: $\rho = 0.6761$, `AUC = 0.9588`) and entire quires (`18` groups: $\rho = 0.6616$, $C = 0.9229$, `AUC = 0.9564`).
   - **Whole-folio audit (`N = 224`):** Class counts `{0: 162, 1: 40, 2: 22, 3: 0}`; 4-class exact accuracy `70.98%`, **within-1 class accuracy `100.00%`** (`0/162` pure-prose folios confused with diagrams; `0/22` diagram folios confused with pure prose).
   - **Image-based glyph extraction (0% EVA, `176` Beinecke high-res folio scans) ([`scripts/exp_mod3d_visual_image_audit.py`](scripts/exp_mod3d_visual_image_audit.py), [`results/mod3d_visual_image_results.json`](results/mod3d_visual_image_results.json)):** Script-scale connected ink components (`5–38 × 3–60 px`, shape-only without ink density) separate diagram folios from pure-prose folios at **`AUC = 0.7770`** (`Leave-Folios-Out`) and **`AUC = 0.7378`** (`Leave-Quires-Out`), though raw-pixel components without prior text-box segmentation do not recover the fine ordinal correlation ($\rho = 0.0794–0.1078$; $\rho$ vs. EVA $= 0.0515–0.0685$).
9. **Module 3E — Visual Segmentation Audit (`Full_Page` vs. `Illustration_Mask` vs. `Writing_Mask` vs. `EVA`) ([`scripts/exp_mod3e_visual_segmentation_audit.py`](scripts/exp_mod3e_visual_segmentation_audit.py), [`results/mod3e_visual_segmentation.json`](results/mod3e_visual_segmentation.json)):**
   - Using purely geometric/chromatic masks (0% EVA), **`Writing_Mask`** (text bands outside pigment/large drawing lines) outperforms `Illustration_Mask` and `Full_Page` in ordinal correlation ($\rho = +0.1258$, `AUC = 0.7486` LFO; $\rho = +0.1193$, **`AUC = 0.7365`** `Leave-Quires-Out`) and is the only pure-pixel representation that orders all 3 classes monotonically (`0.3054 < 0.3497 < 0.5355`). `Illustration_Mask` collapses in `Leave-Quires-Out` ($\rho = -0.0421$, `AUC = 0.5716`). Neither adds gain over `EVA_only` (`AUC = 0.9770`).
10. **Module 3F — Glyph-Level Visual Audit: Intrinsic Shape vs. Calligraphy vs. Spatial Density ([`scripts/exp_mod3f_glyph_level_visual_audit.py`](scripts/exp_mod3f_glyph_level_visual_audit.py), [`results/mod3f_glyph_visual_audit.json`](results/mod3f_glyph_visual_audit.json)):**
   - **Intrinsic glyph shape (`A`) dominates** (solidity, H/V symmetry, circularity, curvature, enclosed loops — 0% size, thickness, or density): **`AUC = 0.8027`** (`Leave-Folios-Out`) and **`AUC = 0.7905`** (`Leave-Quires-Out`), outperforming spatial density (`C`: `0.7527` / `0.6986`), while **calligraphy/stroke thickness (`B`) is near chance** (`AUC = 0.5797` / `0.4554`; stroke thickness is constant `1.25` vs. `1.23`).
   - Diagram glyphs show lower solidity (`0.4277` vs. `0.4827`) and lower H/V symmetry (`0.4695 / 0.4677` vs. `0.5551 / 0.5376`), and within **Hand 2** alone, moving from prose to mixed pages lowers solidity (`0.4927 → 0.4675`) and circularity (`0.6069 → 0.5020`).
11. **Module 3F.1 — Component-Level Line Segmentation & Strict Controls ([`scripts/exp_mod3f1_line_seg_and_extract.py`](scripts/exp_mod3f1_line_seg_and_extract.py), [`scripts/exp_mod3f1_statistical_audit.py`](scripts/exp_mod3f1_statistical_audit.py), [`results/mod3f1_results.json`](results/mod3f1_results.json)):**
   - **Independent line-structure segmentation (0% EVA):** Extracted **`119,412` individual components** across `176` folios (`95,568` prose, `21,162` mixed, `2,682` diagram) using local blue-channel/saturation parchment normalization and curve/line chaining (~90–95% visual recall on `f1v`, `f66r`, `f71r`, `f75r`).
   - **Blind `Leave-Quires-Out` (`18` quires) & size-matched controls:** Using only `7` intrinsic shape features (`aspect`, `solidity`, `circularity`, `curvature`, `hole`, `h_sym`, `v_sym`) with hierarchical folio weights, **pure prose vs. diagram** achieves `AUC = 0.9203` (all `119,412` components, `95% CI [0.7315, 1.0000]`), **`AUC = 0.9149`** (size-matched `bh 8–16, bw 6–16`, `41,425` components, `95% CI [0.7044, 1.0000]`), and `AUC = 0.9203` (`seg_conf ≥ 0.75`). In a `1,000`-iteration **quire-cluster bootstrap** (resampling the `18` quires with replacement while keeping all folios of each quire grouped together), `0/1,000` resamples yielded `Diagram − Prose ≤ 0` (**`p < 0.001`**).
   - **Methodological scope & caveats:** (a) The independent unit is the folio/quire, and only **`5`** single-folio diagram pages exist in this PDF subset, explaining the wide CIs and precluding generalization to all manuscript diagrams (many are multi-folio foldouts); (b) all three `rho` 95% CIs include zero (`[-0.123, +0.296]`, `[-0.077, +0.449]`, `[-0.078, +0.315]`), so **visual component shapes do NOT confirm a monotonic 3-class ordinal gradient**—they distinguish the extremes (pure prose vs. diagram); (c) the size-matched **Hand 2** comparison (`28` prose vs. `12` mixed folios) is complementary evidence (`prose vs. mixed`), not a full within-hand validation of `prose vs. diagram`.
12. **Modules 4 & 4B — Variance Decomposition & Audit: Sign Design vs. Scribe Execution vs. Graphic Function ([`scripts/exp_mod4_variance_decomposition.py`](scripts/exp_mod4_variance_decomposition.py), [`scripts/exp_mod4b_audit.py`](scripts/exp_mod4b_audit.py), [`results/mod4_variance_decomposition.json`](results/mod4_variance_decomposition.json), [`results/mod4b_audit.json`](results/mod4b_audit.json)):**
   - **EVA Morphology (`307` loci):** Graphic Function accounts for larger unique out-of-sample $R^2$ than Hand on `start_q` (`+0.1563` vs. `+0.0708`), `has_chsh` (`+0.1075` vs. `+0.0388`), and `end_ary` (`+0.1514` vs. `-0.0111`). However, **class-exclusion sensitivity** shows this effect is **not transversal across all 4 classes**: excluding `C` or `R` preserves/increases $\Delta R^2$ (`+0.147` to `+0.212`), whereas excluding `P` (`n = 76`) or `L` (`n = 269`) collapses $\Delta R^2$ to `~0` (`-0.062` to `+0.018`), proving it is driven specifically by the **`Prose (P) ↔ Labels (L)`** polarity.
   - **Visual Glyphs (`175` folios):** Scribe Hand dominates closed loops (`hole`: unique Hand `+0.2947` LFO, `+0.1654` after `EVA+Func`) and glyph height (`bh`: `+0.0816`), while stroke `thickness` is invariant (`1.21–1.28` px, $R^2 \le 0$).
   - **No significant visual residual after `EVA + Hand`:** The apparent `+2.35%–3.15%` visual residual of Graphic Function (`4C`) **crosses zero in `1,000` folio/quire bootstraps** (`solidity`: `[-0.0351, +0.0996]`, $p = 0.187$ LFO; `LQO` $p = 0.094–0.583$) and drops by half (`0.0315 → 0.0152`) when dropping the single influential folio `f57v`. Observation levels (`307` loci, `175` folios, `18` quires, `1` folio `f57v` in Hand 1) are kept strictly distinct.
13. **Module 5 — Manuscript Functional Map & Cross-Section Anomalies ([`scripts/exp_mod5_functional_map_and_anomalies.py`](scripts/exp_mod5_functional_map_and_anomalies.py), [`results/mod5_functional_map.json`](results/mod5_functional_map.json)):**
   - **Cross-section functional gradient (`224` folios, zero new metrics):** Mean EVA ordinal score progresses smoothly from Prose sections (`H` `0.664`, `T` `0.752`, `B` `0.754`, `S` `0.808`) through Pharmaceutical (`P` `0.921`, `true_ord = 0.297`) to Diagrams (`C` `1.269`, `A` `1.319`, `Z` `1.480`).
   - **Two opposite recurring anomaly families:** (a) *Label-like non-diagram pages*, led by **`f99v`** (`Q=S, H=1, I=P`, `pred = 1.701`, `resid = +0.859`) and pure-prose outliers (`f24v` `1.280`, `f48r` `1.261`, `f23v` `1.235`, `f105v` `1.195`, `f40r` `1.193`, `f84v` `1.110`); (b) *Prose-body + marginal-column apparatus pages* (`f49v` `pred = 0.451`, `L0=26, X=S`; `f76r` `0.545`, `L0=9, X=S`; `f66r` `0.766`, `L0=49, X=O`) recurring across 3 quires and 3 hands (`H1, H2, H5`).
   - **Production seams:** While `65` special folios overall show only modest enrichment at quire boundaries (`16.9%` vs. `15.6%`) and section transitions (`23.1%` vs. `18.8%`), `6/8` key marginal-bridge folios (`f57v`, `f58r/v`, `f66r`, `f75v`, `f76r`) sit directly at section transitions.
14. **Module 5B — Targeted Verification Checks ([`scripts/exp_mod5b_targeted_checks.py`](scripts/exp_mod5b_targeted_checks.py), [`results/mod5b_targeted_checks.json`](results/mod5b_targeted_checks.json)):**
   - **Pharmaceutical (`I=P`) quire split:** Dropping `f99v` (`0.9211 → 0.8691`) and top-3 (`0.8214`) preserves `I=P`'s intermediate position, which is driven by `Q=S` (`n=10`, `1.0040`) vs. `Q=O` (`n=6`, `0.7828`). Even **within `I=P` prose-only tokens** (`n=2,314`), `no_chsh` (`65.64%` vs. `53.47%` in `I=H`) and `q-` (`12.75%` vs. `9.66%`) remain shifted.
   - **Marginal apparatus (`f49v`, `f76r`, `f66r`):** All three exhibit unusually long/dense prose bodies relative to their own hand's baseline (`f49v`: `26` vs. `12.8` lines; `f76r`: `11.94` vs. `8.41` words/line; `f66r`: `32` vs. `10.3` lines & `5` vs. `1.83` paragraphs), carry `$X` marks + `@NNN;` rare signs, show lower `pred_ord` than their hand baseline, and share a core `L0` glyph set `['d', 'o', 'r', 's']` (`cosine(f49v, f66r) = 0.6158`).
   - **Pure-prose outliers (Top-8):** Do **not** form a shared lexical family (mean pairwise Jaccard `0.0752` vs. random `0.0651`, `p = 0.136`), but share higher text density (`162.5` tokens, `8.36` words/line vs. normal `119.1` tokens, `6.83` words/line).
15. **Module 6 — Marginal Conventions & Pre-Registered Out-of-Sample Validation ([`scripts/exp_mod6_marginal_conventions.py`](scripts/exp_mod6_marginal_conventions.py), [`scripts/exp_mod6b_all_marginal_loci_and_X.py`](scripts/exp_mod6b_all_marginal_loci_and_X.py), [`results/mod6_marginal_conventions.json`](results/mod6_marginal_conventions.json), [`results/mod6b_all_marginal_loci_and_X.json`](results/mod6b_all_marginal_loci_and_X.json)):**
   - **Matched controls (same Quire + Hand + prose):** `Tier 1` controls for `f49v` (`n=9`), `f76r` (`n=19`), and `f66r` (`n=2`) have `0.0%` `$X` marks and `0.0` `L0_single` glyphs (except `f75v` facing `f76r`).
   - **Pre-registered out-of-sample scan (`221` remaining folios; criteria `n_prose_lines >= 15` AND `n_L0_single >= 5`):** Only **`1`** folio passes—**`f75v`** (`Q=M, H=2, I=B`, `6` `L0_single` glyphs `['s','l','l','o','r','s']`, `cosine = 0.4912`), which directly faces `f76r` across the `f75v–f76r` opening. **Zero** near-miss folios (`1–4` `L0_single` glyphs) exist across all prose-rich pages, and a codex-wide scan of all `L*` loci and `$X` marks confirms that `f49v`, `f66r`, and `f76r` form a discrete cross-hand, cross-quire presentation convention.
16. **Module 6B — Isolated-Sign Organization Across All `100` Codex Openings ([`scripts/exp_mod6b_opening_organization.py`](scripts/exp_mod6b_opening_organization.py), [`results/mod6b_opening_organization.json`](results/mod6b_opening_organization.json)):**
   - **Co-occurrence across facing pages:** Across all `100` consecutive `(verso–recto)` openings (`83` same-quire, `17` cross-quire), `L0_single >= 5` appears on both sides only on `f75v–f76r` (`p = 0.0623` codex-wide; `p = 1/9 = 0.1111` within `Q=M`), whereas any non-prose isolated signs (`nonp_single >= 5`) co-occur on `6` openings (`p = 0.0000`: `5` Astronomical/Zodiac openings + `f75v–f76r`).
   - **Two contrasting opening regimes:** On **`f75v–f76r`**, `L0_single` repertoires are strongly aligned (`cosine = 0.8165`, `Jaccard = 0.5714` vs. global `nonp_single >= 5` baseline `0.4174`) and prose is continuous (`cosine = 0.5697` vs. `H=2` controls `0.4812–0.5680`), yet the columns are **not** vertically aligned (`f75v` `y = 0.029–0.157` vs. `f76r` `y = 0.071–0.661`, overlap `0.086`). Conversely, **`f49v–f50r`** (`G/G, H1/H2`) marks a sharp **codicological discontinuity** (`prose cosine = 0.0548` vs. `H1/H2` controls `0.2254`, `pred_ord` jump `0.4511 → 0.8688`), similar to **`f65v–f66r`** (`H3/H5`, `prose cosine = 0.1304`). The Quire 8 outer diptych **`f57v–f66r`** shares a high isolated-sign repertoire cosine (`0.7468`) without positional alignment.
17. **Module 6C — Comparative Repertoires & Documentary Context ([`scripts/exp_mod6c_repertoire_and_context.py`](scripts/exp_mod6c_repertoire_and_context.py), [`results/mod6c_repertoire_and_context.json`](results/mod6c_repertoire_and_context.json)):**
   - **`f75v–f76r` `L0` vs. prose:** No line-level or character-rate association (`line_initial` `1/6` `p = 0.4992` on `f75v`, `1/9` `p = 0.7948` on `f76r`; shared `['l','o','r','s']` prose rates match `18` `Q=M, H=2` controls: `43.45–45.99%` vs. `43.93%` initial, `25.04–28.21%` vs. `25.81%` char).
   - **`f57v–f66r` vs. all `27` diagram folios:** **`f57v` ranks `#1`** in cosine similarity to `f66r` (`0.7468` vs. Cosmological `I=C` mean `0.2611`, Astronomical `I=A` `0.3430`, Zodiac `I=Z` `0.2368`)—specific to this bifolium rather than a general `I=C` family property.
   - **Extensive-prose core (`f49v, f76r, f66r`) vs. `24` low-prose/diagram folios:** Within-group cosines (`0.4624` and `0.4930`) exceed between-group cosine (`0.2710`), driven by a **1-char vs. 2-char polarity**: extensive-prose margins are enriched in single glyphs **`d`** (`9.81%` vs. `1.69%`, `p = 0.006`), **`k`** (`7.04%` vs. `0.28%`, `p = 0.013`), **`f`** (`6.11%` vs. `0.16%`, `p = 0.011`), **`p`** (`4.44%` vs. `0.08%`, `p = 0.012`) alongside core `d, o, r, s`, whereas diagrams use 2-char labels **`ar`** (`19.47%` vs. `0.0%`, `p = 0.0105`), **`al`** (`14.84%` vs. `0.0%`, `p = 0.046`), `dy`, `ol`, `am`, `or`.
18. **Module 6D — Robustness Controls & Hybrid Status of `f75v` ([`scripts/exp_mod6d_robustness_checks.py`](scripts/exp_mod6d_robustness_checks.py), [`results/mod6d_robustness_checks.json`](results/mod6d_robustness_checks.json)):**
   - **Length (`N=9`, `500` draws) & `IDF` frequency controls:** The `~2×` separation between extensive-prose margins and diagrams persists under equal-length downsampling (`0.3548` / `0.4357` vs. `0.1969` between) and IDF weighting (`0.3107` / `0.3716` vs. `0.1762`).
   - **Matched by Hand & size:** Within **Hand 2**, `f76r` (`100.0%` 1-char) contrasts sharply with Hand 2's cosmological diagram `f86v4` (`13.3%` 1-char); across `14` size-matched diagrams (`9–30` tokens), mean 1-char is `28.0%` (vs. `93.3–100.0%`).
   - **Held-out folios (`n=16` with `1–4` tokens):** `prose >= 15` (`50.6%`) exceeds `prose < 15` (`22.6%`) by `+28.0 pp`, though underpowered (`p = 0.1234`).
   - **`f76r` vs. `f75v`:** `f76r` shares all 5 markers of the `f49v/f66r` apparatus (`$X`, `@NNN;`, no figurative labels, `k,t,p,f` gallows in `L0`, depressed `pred_ord`), whereas **`f75v` is a hybrid bridge** (`100%` 1-char `L0` + `66.7%` `d,o,r,s`, but no `$X`, no `@NNN;`, `0%` gallows, normal `pred_ord = 0.7835`, and `27` `Ln/Lt` nymph labels).
19. **Module 7 — Integrated Final Test: Blind Prediction, Function Controls & Spatial Analysis ([`scripts/exp_mod7_integrated_documentary_test.py`](scripts/exp_mod7_integrated_documentary_test.py), [`results/mod7_integrated_documentary_test.json`](results/mod7_integrated_documentary_test.json)):**
   - **Blind out-of-sample prediction (trained strictly on `{f49v, f66r, f76r}`, no threshold retuning):** **Fails** both forward (`documentary layout → 1-char regime`: `AUC = 0.5385`, `n=38`; `doc_score >= 3` selects `24` folios of which `23/24` have `0` `L0` signs) and reverse (`pct_1char >= 80% → extensive prose`: `AUC = 0.6333`, precision `0.50` = `f75v` hit, `f57v` false positive).
   - **4-class function controls:** Descriptively, Marginal Apparatus (`n=3`: `97.8%` 1-char, `mean_nonp_len = 1.65`, `100%` `$X`, `pred_ord = 0.5873`) separates cleanly from Diagrammatic Rings/Labels (`n=28`: `35.1%` 1-char, `5.14`, `pred_ord = 1.3998`), Balneological Labels (`n=10`: `5.84`, `0.0%` `$X`), and Pure Extensive Prose (`n=48`: `2.1%` `$X`, `0` `nonp_12`).
   - **Spatial & sequential organization:** `f66r` (`n=30`) is a contiguous vertical block (`step1_frac = 0.862`, `mean_step = 1.14`), whereas `f49v` (`20`), `f76r` (`9`), and `f75v` (`6`) are spaced marginal entries (`step1_frac = 0.0–0.20`, `mean_step = 1.80–4.12`). None of the four sequences exhibits above-chance adjacent repeats or lag `1–3` periodicity (`p = 0.0896–0.5226`).
20. **Modules 8 & 8B — Physics of the Line & Complementary Audit ([`scripts/exp_mod8_physics_of_the_line.py`](scripts/exp_mod8_physics_of_the_line.py), [`scripts/exp_mod8b_audit.py`](scripts/exp_mod8b_audit.py), [`results/mod8_physics_of_the_line.json`](results/mod8_physics_of_the_line.json), [`results/mod8b_audit.json`](results/mod8b_audit.json)):**
   - **Joint EVA + Visual calibration (`500` simulated books, `5` scenarios):** Module 8's initial 400-book gate calibrated EVA indicators only (`99%–100%`). Module 8B adds a joint EVA + visual (`bh`, `bw`, `aspect`) calibration gate including `S4_visual_only_no_eva`, achieving **`98%–100%`** accuracy across all `5` scenarios (`S0`: `98%`, `S1–S4`: `100%`).
   - **Double dissociation (`m/g` effect × Hand × Function):** Replicates `alxbouchard`'s Round 7 Currier B gap (`+16.59 pp`, `72/82` folios), but proves the paragraph-continuation gap is **hand-specific (`H2` `+11.69 pp`, `H3` `+21.01 pp`)** and absent in `H1` (`+0.66 pp`), `H4` (`-1.38 pp`), and `H5` (`+0.74 pp`, despite `H5` being Currier B) — `H3 − H1 = +22.00 pp` (`[13.50, 33.28]`, `p < 0.001`), `H2 − H1 = +11.87 pp` (`[1.11, 27.52]`, `p = 0.013`). Conversely, the drop from `Prose` to `Labels/Rings` is **transversal across all hands** (`H1` `13.36% → 8.55%`, `H2` `15.95% → 0.00%`, `H4` `23.81% → 8.06–10.83%`, `H5` `24.36% → 1.96%`).
   - **Visual realization (0%-EVA features; sample selection partially uses EVA `true_class`, audited without the `0.55–1.45` count filter across all `148` pure-prose folios with `1,000` quire-cluster bootstraps):**
     - **Full-width line end vs. interior:** Both **`H1`** (`n=87`, `9` quires: `d_bh = +1.342 px`, quire CI `[+0.424, +2.146]`, `p = 0.004`; `d_bw = -0.344 px`, `p = 0.600`) and **`H2`** (`n=28`, `5` quires: `d_bh = +1.462 px`, quire CI `[+0.582, +2.049]`, `p = 0.000`; `d_aspect = -0.192`, `[-0.310, -0.081]`) show vertical height increases at full-width line ends. **`H3`** (`n=26`, `3` quires) shows strong horizontal narrowing (`d_bw = -3.573 px`, `d_aspect = -0.410`), but under quire-cluster bootstrap the CI touches zero (`[-3.921, +2.141]`, `p = 0.066`) because the effect is concentrated in Quire `T` (`drop_Q_T` reduces `d_bw` from `-3.573` to `-1.660 px`).
     - **Paired `Full-width − Short-line` contrast:** **`H1`** (`n=32`, `9` quires) is null (`d_bh = +0.559 px`, quire CI `[-0.849, +2.150]`, `p = 0.444`), whereas **`H2`** (`n=14`, `5` quires) shows a robust height jump (**`d_bh = +3.334 px`**, quire CI **`[+1.704, +5.351]`**, `p = 0.000`) that survives dropping every single quire (`+2.398` to `+4.032 px`).
21. **Module 8C — Confirmatory Two-Test Audit of the Two-Level Hypothesis ([`scripts/exp_mod8c_confirmatory_two_tests.py`](scripts/exp_mod8c_confirmatory_two_tests.py), [`results/mod8c_confirmatory_two_tests.json`](results/mod8c_confirmatory_two_tests.json)):**
   - **Test 1 (`H2` `Full − Short` height jump with vs. without `m/g`):** Holds on the **median** (`+3.411 px`, `CI [+0.069, +6.437]`, `p = 0.046`) as well as the mean (`+3.334 px`, `p = 0.018`), with weak correlation to folio `m/g` rate (`r = 0.289`). Because `m/g` occurs on only `15.95%` of `H2` continuing lines, shifting the median proves non-`m/g` full-width lines in `H2` are also taller at the right margin.
   - **Test 2 (`H3` outside `Q=T` + Study 146 overhead-space proxy across `H1–H3`):** `H3`'s `m/g` gap survives 100% outside Quire `T` (`+27.93 pp`, `8/9` folios, `29.60%` vs. `0.00%`). Study 146's overhead-space `p/f` shift (`prev_line ≤ 4` vs. `≥ 7` tokens on `<%>` lines) is **null in `H1` (`-1.2 pp`)**, **strong in `H2` (`+16.3 pp`)** and **`H3` in `Q=T` (`+13.0 pp`)**, and positive in **`H3` outside `Q=T` (`+10.0 pp`)**, confirming Level 2 (scribe-dependent adaptation).
   - **Direct physical line-aligned checks ([`scripts/exp_mod8e_fast_physical_checks.py`](scripts/exp_mod8e_fast_physical_checks.py), [`results/mod8e_direct_physical_checks.json`](results/mod8e_direct_physical_checks.json)):** Across `41` DP-aligned folios (`r >= 0.65`), `H2` `non-m/g` full-width lines (`n=38`, `+1.479 px`) match `m/g` lines (`n=8`, `+1.419 px`) and both paired folios (`f39v`, `f46r`) are positive (`+1.637 px`), while Study 146's `±60 px` physical test yields `+23.7 pp` in `H3_in_QT` vs. `+7.3 pp` in `H1` (`n=9` open sites; `H2` `n=3` and `H3_out_QT` `n=1` underpowered).
22. **Hand × Function × Quire × Section Matrix ([`scripts/build_hand_function_matrix.py`](scripts/build_hand_function_matrix.py), [`results/hand_function_matrix.json`](results/hand_function_matrix.json)):**
   - **Cross-hand functional invariance (Level 1):** Despite different prose baselines across `H1–H5`, shifting from `Prosa` to `Rotulos/Diagramas` moves in the same direction across all hands with sufficient non-prose: `q-` drops (`H1`: `10.05% → 0.40%`, `H2`: `19.70% → 2.50%`, `H4`: `6.39% → 0.87%`/`2.18%`), `-ary/-aly/-oly` rises in labels (`H1`: `0.92% → 9.27%`, `H2`: `1.32% → 10.00%`, `H4`: `2.40% → 7.83%`; `H5` annotations `f66r`: `11.11%`), `no_chsh` rises (`+3.50` to `+29.57 pp`), and `m/g` line-end drops (`H1`, `H2`, `H4`, `H5`). (`H3` has `11,739` prose tokens vs. only `3` label and `2` annotation tokens.)

---

## 5. Reproducing the Analysis
All precomputed JSON outputs are stored in [`results/`](results/). To re-run the Python scripts from scratch:
1. Download the official Zandbergen–Landini transliteration (`ZL3b-n.txt`) from [voynich.nu](https://www.voynich.nu/transcr.html) and place it in `scripts/` alongside copies of `results/reference_rings.json`, `results/f57v_all_rings.json`, and `results/stolfi_f57v_R2.txt`.
2. Run any script with Python 3.10+ (standard library only, no external dependencies):
   ```bash
   python3 scripts/analyze_rings.py
   python3 scripts/test_pepys_indexing.py
   python3 scripts/analyze_anchors_and_margin15.py
   python3 scripts/test_triangle_and_roots.py
   python3 scripts/trace_hand5.py
   python3 scripts/analyze_workshop_seams_and_bridges.py
   python3 scripts/exp1_independent_ring2_audit.py
   python3 scripts/exp2_functional_discrimination.py
   python3 scripts/exp3_h2_vs_h3_controls.py
   python3 scripts/exp3b_f66r_rarity_test.py
   python3 scripts/exp4_h2_vs_h3_decisive.py
   python3 scripts/exp4b_steelman_h2.py
   python3 scripts/exp5_margin15_morphology_and_q8.py
   python3 scripts/exp5c_morphology_deep_dive.py
   python3 scripts/exp5d_f66r_column_structure_and_context.py
   python3 scripts/exp6_f58_vs_stars_control.py
   python3 scripts/exp6b_6A_to_6D_protocol.py
   python3 scripts/exp7_scribe_vs_source.py
   python3 scripts/exp8_functional_hypotheses.py
   python3 scripts/exp9_cross_correspondence_test.py
   python3 scripts/build_codex_structural_catalog.py
   python3 scripts/build_diagram_catalog.py
   python3 scripts/exp_mod2b_geometry_controls.py
   python3 scripts/exp_mod3_grammar_generalization.py
   python3 scripts/audit_graphic_grammar.py
   python3 scripts/exp_mod3b_ordinal_and_calibration.py
   python3 scripts/exp_mod3c_proper_ordinal_and_folio_boot.py
   python3 scripts/exp_mod3d_final_audit.py
   python3 scripts/exp_mod3d_visual_image_audit.py
   python3 scripts/exp_mod3e_visual_segmentation_audit.py
   python3 scripts/exp_mod3f_glyph_level_visual_audit.py
   python3 scripts/exp_mod3f1_line_seg_and_extract.py
   python3 scripts/exp_mod3f1_statistical_audit.py
   python3 scripts/exp_mod4_variance_decomposition.py
   python3 scripts/exp_mod4b_audit.py
   python3 scripts/exp_mod5_functional_map_and_anomalies.py
   python3 scripts/exp_mod5b_targeted_checks.py
   python3 scripts/exp_mod6_marginal_conventions.py
   python3 scripts/exp_mod6b_all_marginal_loci_and_X.py
   python3 scripts/exp_mod6b_opening_organization.py
   python3 scripts/exp_mod6c_repertoire_and_context.py
   python3 scripts/exp_mod6d_robustness_checks.py
   python3 scripts/exp_mod7_integrated_documentary_test.py
   python3 scripts/exp_mod8_physics_of_the_line.py
   python3 scripts/exp_mod8b_audit.py
   python3 scripts/exp_mod8c_confirmatory_two_tests.py
   python3 scripts/exp_mod8e_fast_physical_checks.py
   python3 scripts/reproduce_two_level_consolidation.py
   python3 scripts/build_hand_function_matrix.py
   ```

## Author & Acknowledgments
- **Author:** Bruno Telmo Figueiredo Coelho ([@btcoelho](https://github.com/btcoelho))
- **AI Research & Technical Assistance:** Antigravity (Google DeepMind) — statistical scripting, Monte Carlo permutation controls, comparative literature survey, and technical drafting.

## License & Citation
Code and analysis are released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
