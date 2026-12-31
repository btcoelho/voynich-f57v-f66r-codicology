# Comparative Synthesis: Codicological & Graphic Architecture (`btcoelho`) vs. Line-Physics & Empirical Audits (`alxbouchard/voynich-research`)

**Date:** 2026-12-31  
**Repositories:**  
- [`btcoelho/voynich-f57v-f66r-codicology`](https://github.com/btcoelho/voynich-f57v-f66r-codicology) (`v1.9.1`, Modules 1–8B)  
- [`alxbouchard/voynich-research`](https://github.com/alxbouchard/voynich-research) (`51` phases, `161` studies, Rounds `7`, `8`, `8 bis`)

---

## 1. Core Thesis: Two-Level Hypothesis of Writing Organization

> **Nível 1 — Organização funcional transversal (Transversal Functional Organization)**  
> Textual production exhibits morphological and terminal-distribution differences associated with documentary function (`Prose` ↔ `Rings/Radial` ↔ `Labels`). These differences are observable across different hands (`H1–H5`) and cannot be reduced exclusively to individual scribal habits.
>
> **Nível 2 — Adaptação física dependente do escriba (Scribe-Dependent Physical Adaptation)**  
> Graphic realization near line and paragraph boundaries varies across hands. Some scribes exhibit morphological and visual shifts associated with terminal position and available space (`H2`, `H3`), while others show different patterns or absence of specific effects (`H1`, `H4`, `H5`), without presupposing that all scribes follow a single uniform rule or that the adaptation is necessarily conscious.

---

## 2. Independent Convergences (Pre-Module 8)
Before comparing line-level phenomena, both projects independently converged on the same structural and negative findings:
1. **`f57v` (`4 × 17`) & `f66r`:** Both confirm `4 × 17` is physically real on `f57v`, while falsifying mechanical rotation from the center flower (`alxbouchard` Studies `98–100`) and positional/acrostic `1:2` coupling to `f66r` (`btcoelho` Exp. `1, 2, 5, 8, 9`).
2. **`f75v–f76r`:** Both find no line-to-line or positional correspondence between the marginal entries and the body prose (`alxbouchard` Studies `152–154`; `btcoelho` Modules `6–7`).
3. **`Prose ↔ Labels` Separation:** Both establish that label morphology differs from running prose even under panel/length controls (`alxbouchard` Phase `23`, Study `156`; `btcoelho` Modules `2B–4B`, `AUC = 0.956–0.991`).

---

## 3. Direct Replication of Round 7 (`m/g` Line-End Effect)
* **Bouchard (Round 7, Currier B):** `1,438` continuing lines vs. `399` paragraph endings (`24.64%` vs. `8.37%`), panel-matched gap = **`+16.26 pp`** (`ZL`), `17/19` positive bifolia; omitting Quire `T` drops the gap to `9.46 pp` (`ZL`) / `10.45 pp` (`IT`).
* **Our Replication (`results/mod8_physics_of_the_line.json`, Currier B):** `1,991` continuing lines vs. `476` paragraph endings across `82` folios (`22.25%` vs. `8.40%`), folio-matched gap = **`+16.59 pp`**, `72/82` positive folios; omitting Quire `T` drops the global gap from `+11.12 pp` to **`+5.94 pp`**.

---

## 4. New Findings: Double Dissociation by Hand and by Function

| Dimension | Hand `H1` | Hand `H2` | Hand `H3` | Hand `H4` | Hand `H5` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Paragraph-end `m/g` gap (`P_cont − P_end`)** | `+0.66 pp` *(null)* | **`+11.69 pp`** | **`+21.01 pp`** | `-1.38 pp` *(null)* | `+0.74 pp` *(null, Currier B)* |
| **Function drop (`Prose → Labels/Rings`, `m/g %`)** | `13.36% → 8.55%` | `15.95% → 0.00%` | *(n=2 labels)* | `23.81% → 8.06–10.83%` | `24.36% → 1.96%` |
| **0%-EVA Visual: `Full-width (end − interior)`** | `d_bh = +1.342 px` (`p=0.004`), `d_bw = -0.344 px` | `d_bh = +1.462 px` (`p=0.000`), `d_asp = -0.192` | `d_bw = -3.573 px`, `d_asp = -0.410` *(quire `p=0.066`, Q=T)* | *(n/a)* | *(n/a)* |
| **0%-EVA Visual: Paired `Full-width − Short-line`** | `d_bh = +0.559 px` (`p=0.444`, *null*) | **`d_bh = +3.334 px`** (`CI [+1.704, +5.351]`, `p=0.000`, LOQO `+2.40–4.03`) | *(n=1 short)* | *(n/a)* | *(n/a)* |

* **Quire-cluster bootstraps (`1,000` draws) on EVA `m/g`:** `H3 − H1 = +22.00 pp` (`[13.50, 33.28]`, `p < 0.001`); `H2 − H1 = +11.87 pp` (`[1.11, 27.52]`, `p = 0.013`).
* **Joint EVA + Visual calibration (`500` simulated books, `5` scenarios):** `98%–100%` accuracy (`S0_none`: `98%`, `S1–S4`: `100%`, including visual-only `S4_visual_only_no_eva`).

---

## 5. Compatibility with Study 146 (*Le blanc au-dessus*)
* **Study 146 (`alxbouchard`):** Conducted on `21` pages of Quire `20` (`Q=T`, **Hand `3`**). When the preceding line ends early and leaves open space above, `p/f` rises from `13.7%` to `30.9%` (`p = 0.00020`), gallows height rises (`62 → 72 px`, `p = 0.00005`), and crossbars rise (`61/72` for `k`, `27/38` for `t`).
* **Compatibility:** `H3` (`Q=T`) is the exact locus where both Study 146's overhead-space adaptation and Module 8's strongest `m/g` gap (`+21.01 pp`) and full-width horizontal narrowing (`-3.573 px`) occur. Meanwhile, `H2` exhibits a distinct vertical realization (`Full − Short d_bh = +3.334 px`, surviving all `5` quires in LOQO), and `H1` shows no `m/g` gap and no `Full − Short` shift (`+0.559 px`), yet still shows a `Full-width` end-vs-interior height increase (`+1.342 px`). This supports **Level 2** (scribe-dependent physical adaptation) rather than a single uniform rule.

---

## 6. Falsifiable Predictions for Unexamined Folios
1. **Cross-Hand test of Study 146 outside Quire `T`:** Applying Study 146's overhead-space protocol to **`H1`** (Quires `A–G`) and **`H2`** (`Q=M`, Balneological) should yield **null or substantially weaker `p/f` shifts in `H1`** than in `H3`, and test whether `H3` outside `Q=T` (`f58r/v`, Herbal `H3`) retains the effect.
2. **Separating `m/g` vs. non-`m/g` line-ends in `H2` (and `IT` replication):** If `H2`'s `Full − Short` height jump (`+3.334 px`) persists on `H2` lines that **do not** end in `m/g`, it reflects general right-margin physical adaptation; if it vanishes outside `m/g`, it directly reflects the physical execution of `m/g`.

---

## 7. Confirmatory Execution of Both Predictions ([`scripts/exp_mod8c_confirmatory_two_tests.py`](../scripts/exp_mod8c_confirmatory_two_tests.py), [`results/mod8c_confirmatory_two_tests.json`](../results/mod8c_confirmatory_two_tests.json))
Both predictions were tested directly:
1. **Test 1 (`H2` `Full − Short` height jump `d_bh` with vs. without `m/g`):**
   - Across all `14` paired `H2` folios, the `Full − Short` height jump holds on the **median** (`+3.411 px`, `CI [+0.069, +6.437]`, `p = 0.046`) just as strongly as on the **mean** (`+3.334 px`, `CI [+0.522, +6.536]`, `p = 0.018`), while `corr(d_bh, folio m/g rate) = 0.289`. Because `m/g` occurs on only `15.95%` of `H2` continuing lines, shifting the **50th percentile (median)** by `+3.411 px` cannot be explained by `m/g` alone: **non-`m/g` full-width lines in `H2` are also physically taller at the right margin**. *(Note: direct 1:1 `mod3f1`–`ZL3b` line matching yielded `0` folios meeting `r >= 0.50` and `|Δlines| <= 2`.)*
2. **Test 2 (`H3` outside `Q=T` + Study 146 overhead-space proxy across `H1`, `H2`, `H3`):**
   - **`H3` outside `Q=T` (`n=9` folios in `Q=H, Q=Q`):** `H3`'s `m/g` gap **survives 100% outside Quire `T`** (`+27.93 pp`, `8/9` positive folios, `29.60%` vs. `0.00%` at paragraph ends), matching `H3` inside `Q=T` (`+20.38 pp`, `21/22` folios).
   - **Study 146 overhead-space proxy (`p/f` share among `k,t,p,f` on `<%>` lines when previous line has `≤4` vs. `≥7` tokens):** Replicates the exact Two-Level prediction: **`H1`** is null (**`-1.2 pp`**, `33.0%` vs. `34.2%`), **`H2`** is strongly positive (**`+16.3 pp`**, `43.9%` vs. `27.6%`), **`H3` in `Q=T`** is **`+13.0 pp`** (`32.6%` vs. `19.6%`), and **`H3` outside `Q=T`** is **`+10.0 pp`** (`35.0%` vs. `25.0%`, `n=4/4` lines).
3. **Direct Physical Line-Aligned Verifications ([`scripts/exp_mod8e_fast_physical_checks.py`](../scripts/exp_mod8e_fast_physical_checks.py), [`results/mod8e_direct_physical_checks.json`](../results/mod8e_direct_physical_checks.json)):**
   - Using peak-projection on `mod3f1` components + DP alignment (`r >= 0.65`, yielding `41` aligned folios: `32` `H1`, `5` `H2`, `2` `H3_in_QT`, `2` `H3_out_QT`):
   - **Verification A (`H2` without `m/g` directly):** Within aligned `H2` lines, `non-m/g` full-width lines (`n=38`, `mean = +1.479 px`, `se = 0.652`) show the exact same right-end height shift as `m/g` full-width lines (`n=8`, `mean = +1.419 px`, `se = 0.763`), and the `2` paired `H2` folios (`f39v`, `f46r`) both show positive `non-m/g Full − Short` differences (`+1.589`, `+1.686`, mean `+1.637 px`), though `non-m/g` short lines are sparse (`n=3`).
   - **Verification B (Study 146 physical `±60 px @ 2000 px` threshold):** **`H3_in_QT`** (`23` `<%>` lines) replicates Study 146's gap (`20.7%` under vs. `44.4%` open, **`+23.7 pp`**), whereas **`H1`** (`32` folios, `27` `<%>` lines) shows a smaller, non-decisive difference (`37.1%` vs. `44.4%`, `+7.3 pp`, `n=9` open sites). `H2` (`n=3` open sites) and `H3_out_QT` (`n=1` open site) remain underpowered in direct `mod3f1` alignment due to dropped illustration/margin lines.


