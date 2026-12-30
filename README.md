# Operational and Codicological Architecture of the `f57v ↔ f66r` Axis in the Voynich Manuscript (Beinecke MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25798964.svg)](https://doi.org/10.5281/zenodo.25798964)

*Versão em Português disponível em [REPORT_PT.md](REPORT_PT.md).*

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

## 3. Reproducing the Analysis
All precomputed JSON outputs are stored in [`results/`](results/). To re-run the Python scripts from scratch:
1. Download the official Zandbergen–Landini transliteration (`ZL3b-n.txt`) from [voynich.nu](https://www.voynich.nu/transcr.html) and place it in `scripts/` alongside copies of `results/reference_rings.json` and `results/f57v_all_rings.json`.
2. Run any script with Python 3.10+ (standard library only, no external dependencies):
   ```bash
   python3 scripts/analyze_rings.py
   python3 scripts/test_pepys_indexing.py
   python3 scripts/analyze_anchors_and_margin15.py
   python3 scripts/test_triangle_and_roots.py
   python3 scripts/trace_hand5.py
   python3 scripts/analyze_workshop_seams_and_bridges.py
   ```

## Author & Acknowledgments
- **Author:** Bruno Telmo Figueiredo Coelho ([@btcoelho](https://github.com/btcoelho))
- **AI Research & Technical Assistance:** Antigravity (Google DeepMind) — statistical scripting, Monte Carlo permutation controls, comparative literature survey, and technical drafting.

## License & Citation
Code and analysis are released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
