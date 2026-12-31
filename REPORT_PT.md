# Arquitetura Operacional e Codicológica do Eixo `f57v ↔ f66r` no Manuscrito Voynich (Beinecke MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25798964.svg)](https://doi.org/10.5281/zenodo.25798964)

*English version available in [README.md](README.md).*

## Resumo Executivo
Este repositório apresenta uma análise reprodutível **estrutural, estatística, paleográfica e codicológica** do eixo **`f57v ↔ f66r`** e da estrutura de oficina das 5 mãos no Manuscrito Voynich (Beinecke MS 408), sem assumir mapeamentos fonéticos nem traduções não validadas.

Combinando controlos de permutação de Monte Carlo (`2 000–10 000` iterações) com metadados codicológicos IVTFF 2.0 (bifólios `$B` e mãos de Lisa Fagin Davis `$H`) da transliteração Zandbergen–Landini (`ZL3b-n.txt`), documentamos **cinco resultados positivos verificados** e **sete hipóteses falsificadas** que eliminam becos sem saída comuns.

---

## 1. Resultados Positivos Verificados

### A. `f57v` Anel 2 (`4 × 17`) pertence ao regime de escalas de *volvelle/computus*, não ao Disco de Alberti
No espaço métrico `(TTR, H_norm, MaxAC)` ([`scripts/analyze_rings.py`](scripts/analyze_rings.py), [`results/metrics_report.json`](results/metrics_report.json)):
- **`f57v` Anel 2 (`68 = 4 × 17`, com mutação `f → p` na pos. #9 entre Q1–Q2 e Q3–Q4):** `TTR = 0.2647`, `H_norm = 0.6811`, `MaxAC = 0.9706` (`lag = 17`).
- **Distância euclidiana a escalas periódicas de volvéis:** `0.0950` (Volvelle Lunar LCCN `2007681105`, Anel 4 `0–6–0`) e `0.3071` (Petrus Apianus 1524, Anel 4 dias/décadas com fecho variável `{28, 29?, 30, 31}`).
- **Distância ao regime alfabético/taxonômico (`TTR = 1.0, MaxAC = 0.0`):** `1.2587` — inclui o **Disco de Alberti (1467)** (também anacrónico face ao C-14 do pergaminho, `1404–1438`), a *Quarta Figura* de Ramon Llull (1308) e a roda do *Sefer Yetzirah*.

### B. A ponte `f57v ↔ f66r` (`@169;`, `@172;`) é paleograficamente autêntica — e fisicamente um díptico aberto
1. **Verificação paleográfica (`voynich.nu/transcr.html`, rev. Maio 2025; notas de Stolfi `f57v.R2`):** `@169;` (`L9^`), `@170;`, `@171;` (*gallows* de 3 laços) e `@172;` (*lambda* invertido, anotado `<!cf f57v?>` em `f66r.38` no ZL3b) são **glifos raros distintos**, exclusivos de `f57v` e `f66r`.
2. **Díptico físico no Caderno 8 (`$Q=H, $B=1`):** `f57` e `f66` formam **a mesma folha física de pergaminho**. Na folha aberta (ou antes da inserção de `f58+f65` e dos fólios perdidos `f59–f64`), **`f57v` (Mão 1)** e **`f66r` (Mão 5)** ficavam **frente a frente**, com a margem dupla esquerda de `f66r` (`15` palavras + `34` signos isolados) encostada à dobra central, ao lado da borda direita da roda `f57v`.

### C. A coluna marginal exterior `f66r.1–15` comporta-se como índice de nomenclatura/rótulos
Em [`scripts/analyze_anchors_and_margin15.py`](scripts/analyze_anchors_and_margin15.py) ([`results/anchors_and_margin15.json`](results/anchors_and_margin15.json)):
- `13/15` palavras de `f66r.1–15` **nunca ocorrem no corpo de `f66r`** (`f66r.50–81`) e `6/15` são *hapax* absolutos (`rals, salf, fary, qotesy, qolsa, raral`).
- Nas **`7` palavras não-triviais** atestadas fora de `f66r` (`rary, qor, dary, ykeol, saly, ykaly, doly`), **`17,14%` (`12/70`) ocorrem em rótulos/legendas**, quase o dobro da taxa base do manuscrito (**`9,12%`**, `3 442 / 37 726`), incluindo rótulos isolados de 1 palavra em **Farmacêutica** (`dary` `f88r.14`, `doly` `f89r2.2`), **Balneológica** (`dary` `f75v.30`) e **Zodíaco/Astronómica** (`rary, saly, ykaly`).

### D. Arquitetura de oficina: 5 escribas especializados ligados em apenas `2` folhas físicas
Cruzando as mãos de Lisa Fagin Davis (`$H=1..5`) com secções (`$I`) e bifólios (`$B`) ([`scripts/trace_hand5.py`](scripts/trace_hand5.py), [`scripts/analyze_workshop_seams_and_bridges.py`](scripts/analyze_workshop_seams_and_bridges.py)):
- **Mão 1 (`113` pp., `L=A`):** Herbal (`95`) + Farmacêutica (`16`) + a roda única `f57v`.
- **Mão 2 (`46` pp., `L=B`):** **100% da Balneológica (`19`)** + Herbal (`20`), Texto (`4`), Cosmológica (`3`).
- **Mão 3 (`33` pp., quase toda `L=B`):** **100% das Receitas/Estrelas (`24`)** + Herbal (`8`), Texto (`1`).
- **Mão 4 (`27` pp.):** **100% do Zodíaco (`12`) + 100% da Astronómica (`8`)** + Cosmológica (`7`).
- **Mão 5 (`7` pp., `L=B`):** Restrita a **bifólios exteriores (`$B=1`)** no Caderno 6 (`f41+f48`, 4 Herbal B) e no Caderno 8 (`f57+f66`: `f57r`, `f66r`, `f66v`).
- **Apenas `2` folhas físicas** juntam duas das 5 mãos principais — exatamente os dois grandes polos diagramáticos: **`f57+f66`** (`Mão 1` + `Mão 5`) e **`f85–f86 / fRos`** (`Mão 4` + `Mão 2`).

### E. Estrutura interna de `f57v` e horizonte histórico (1380–1450)
- **Agrupamento no Anel 4:** agrupamento estatisticamente significativo (`6` transições circulares, **`p = 0.0083`**, `10 000` permutações): `28` signos isolados (com `@170;` e `@171;`) + cláusula compacta de `5` palavras (`dar teodar otodal sheky oteeody`).
- **Paralelos históricos (1380–1450):** `Getty MS Ludwig XII 7` (c. 1386), `Cambridge MS Pepys 911` (volvelle → blocos de texto), `Oxford MS Ashmole 6` (almanaques médicos dobráveis), *De balneis Puteolanis* + *Trotula*, e **Giovanni Fontana** em Pádua (*Bellicorum* c. 1420, *Secretum* c. 1430 `BnF NAL 635`).

---

## 2. Resultados Negativos Verificados (Hipóteses Falsificadas)

| Hipótese testada | Métrica / Controlo | Resultado | Conclusão |
| :--- | :--- | :--- | :--- |
| Acróstico marginal (`f66r`, `f49v`, `f76r`) | Coincidência com inicial da linha ao lado | `1/32`, `1/26`, `1/9` | **Falsificada** |
| `f66r.16–49` (`34`) = meia-volta do Anel 2 (`68`) | `autocorr(lag=17)`, janela circular, bigramas (`10k` perm.) | `p = 0.663`, `p = 0.861`, `p = 0.242` | **Falsificada** |
| `f66r.1–15` extraído de `f57v` | Palavras exatas; cosseno bigramas vs. `L=B` aleatório | `0` exatas; `0.5517` (`p = 0.7895`) | **Falsificada** |
| Pontes `@140;`, `@192;`, `@133;`, `@196;` | Definições EVA (`voynich.nu`) + posição linha 1 | Alógrafos de `o`, `r` e ligaduras ornamentais de `ch` | **Descartadas (falsos positivos)** |
| *Hapax* de `f57v+f66r.1–15` = "raízes nuas" de `f58/f105v–f111r` | Levenshtein = 1 vs. `2 000` amostras de 7 fólios `L=B` | `19/32` vs. média `17.31` (`p = 0.262`) | **Falsificada** |
| Concentração exclusiva de raras em Receitas (`$I=S`) | Permutação normalizada (`10k` it.) em 25 fólios | `f108r` (`p=0.018`), `f58v` (`p=0.028`), `f107r` (`p=0.060`) | **Não passa correção múltipla (`p < 0.002`)** |
| Delimitadores regulares nos Anéis 1 e 3 | Desvio-padrão dos blocos `W` (`10k` perm.) | `p = 0.597` (Anel 1), `p = 0.525` (Anel 3) | **Falsificada** |

---

## 3. Ciclo Experimental de Discriminação (Experiências 1–9)
Para evitar viés de confirmação, testámos três explicações concorrentes para `f57v ↔ f66r` — **H1** (sistema operacional acoplado), **H2** (contágio de oficina / convenções partilhadas) e **H3** (aparato excecional/estilizado) — através de quatro experiências quantitativas:

1. **Experiência 1 — Reconstrução independente do anel de 68 posições ([`scripts/exp1_independent_ring2_audit.py`](scripts/exp1_independent_ring2_audit.py), [`results/exp1_ring2_audit.json`](results/exp1_ring2_audit.json)):**
   - Cruzamento de 4 leituras históricas independentes (`ZL3b`, John Grove `V`, Jorge Stolfi `U` do negativo Beinecke `z3610554.jpg`, e Takahashi `H`) + inspeção visual do fac-símile `f57v`.
   - `ZL3b`, `V` e `U` dão unanimemente `N = 68` (`4 × 17`), `MaxAC = 0.9118–0.9412` em `lag = 17`, `62/68` (`91.2%`) de consenso exato e `4/4` na mutação `f, f, p, p` na posição `#9`. **Resultado:** a estrutura `4 × 17` é fisicamente real.
2. **Experiência 2 — Teste funcional discriminante (`f57v ↔ f66r`) ([`scripts/exp2_functional_discrimination.py`](scripts/exp2_functional_discrimination.py), [`results/exp2_discrimination_results.json`](results/exp2_discrimination_results.json)):**
   - **2A (Corte do corpo por `@169;` / `@172;`):** cosseno `0.1601` (`p = 0.0004` vs. linhas baralhadas), mas **`99/299` (`33.1%`)** dos cortes contíguos igualam ou superam o contraste → **abandonada** (efeito de contiguidade).
   - **2B (Alinhamento `1:2` `f66r.1–15` ↔ `f66r.16–49` e corpo):** `7` acertos (`p = 0.3382`) e cosseno `0.1223` (`p = 0.7167`) → **abandonada**.
   - **2C (Assinatura de `f66r.16–49`):** cosseno para o Anel 2 (`0.6485`) empata com iniciais da Mão 5 (`0.6461`).
   - **Resultado:** não há prova de acoplamento funcional posicional entre `f57v` e `f66r` (**H1** enfraquecida nessa versão).
3. **Experiência 3 — Discriminação H2 vs. H3 ([`scripts/exp3_h2_vs_h3_controls.py`](scripts/exp3_h2_vs_h3_controls.py), [`results/exp3_h2_vs_h3_results.json`](results/exp3_h2_vs_h3_results.json)):**
   - **Controlo interno (`87` `@NNN;`):** a Mão 5 tem apenas `4` ocorrências `@NNN;` no códice (`3` em `f66r`), e `@169;/@172;` é a **única** ponte `@NNN;` entre mãos diferentes no mesmo bifólio ou caderno em todo o livro.
   - **Controlo gráfico (`L0 ≥ 4`):** a coluna de signos isolados não é única de `f66r`; `f49v` (Mão 1, sem diagrama) tem o mesmo perfil (`TTR = 0.4615`, `H_norm = 0.7126` vs. `f66r` `0.4516`, `0.7111`), e `f76r` (Mão 2, sem diagrama) tem `9` signos.
4. **Experiência 3B — Coocorrência nos `227` fólios ([`scripts/exp3b_f66r_rarity_test.py`](scripts/exp3b_f66r_rarity_test.py), [`results/exp3b_f66r_rarity.json`](results/exp3b_f66r_rarity.json)):**
   - Testes exatos de Fisher mostram que páginas `$I=T` (`7` fólios) coocorrem fortemente com bifólios multi-mão (`4/7`, **`p = 9.9e-5`**), marginalia `$X/Lx` (`4/7`, **`p = 0.0028`**) e colunas de signos (`2/7`, **`p = 0.0048`**).
   - Mesmo assim, `f66r` é o único *outlier* **`6/6`** (2.º lugar `f76r` = `3/6`), mantendo **H2** e **H3** em aberto.
5. **Experiência 4 e 4B — Teste decisivo H2 vs. H3 e *Steelman* H2 ([`scripts/exp4_h2_vs_h3_decisive.py`](scripts/exp4_h2_vs_h3_decisive.py), [`scripts/exp4b_steelman_h2.py`](scripts/exp4b_steelman_h2.py), [`results/exp4_decisive_results.json`](results/exp4_decisive_results.json), [`results/exp4b_steelman_h2_results.json`](results/exp4b_steelman_h2_results.json)):**
   - **Exp 4 (convenções H2 independentes em `N = 14` fólios favoráveis `$I=T` / multi-mão):** probabilidade de um códice gerar os 4 elementos numa página é `0.011` e com integração espacial é **`0.0003`** (`10 000` códices simulados).
   - **Exp 4B (*Steelman* H2 com correlação latente `rho = 0.0–0.7`):** mesmo com `rho = 0.7` e `50%` de probabilidade de integração, um códice gera uma página integrada como `f66r` apenas em **`7.37%`** dos casos (`1.69%` em `rho = 0.3`, `3.68%` em `rho = 0.5`) → **H3** sobrevive ao modelo H2 mais forte.
6. **Experiência 5, 5C e 5D — Morfologia e contexto do Caderno 8 em `f66r.1–15` ([`scripts/exp5_margin15_morphology_and_q8.py`](scripts/exp5_margin15_morphology_and_q8.py), [`scripts/exp5c_morphology_deep_dive.py`](scripts/exp5c_morphology_deep_dive.py), [`scripts/exp5d_f66r_column_structure_and_context.py`](scripts/exp5d_f66r_column_structure_and_context.py)):**
   - **Exp 5 ([`results/exp5_margin15_results.json`](results/exp5_margin15_results.json)):** `f66r.1–15` tem **`0.0%` `ch/sh`** (`p = 0.0001` vs. prosa da Mão 5 `44.39%`) e **`40.0%` `-ary/-aly/-oly`** (`p = 0.0` em `10 000` amostras).
   - **Exp 5C ([`results/exp5c_results.json`](results/exp5c_results.json)):** entre `36` listas reais de rótulos curtos (`8–35` tokens), nenhuma atinge `40.0%` `-ary/-aly/-oly` + `100%` sem `ch/sh` (máx. `30.0%` em `f80r`). Nos rótulos do códice, `-ary/-aly/-oly` (`n = 89`) **nunca é medial (`0/89` vs. `12.0%` noutras palavras)**, sendo `76.4%` isolado de 1 palavra e `19.1%` final. Ainda assim, `f66r.1–15` é **híbrido**, juntando sufixos de rótulo com `q-` (`26.67%` vs. `0.29–0.50%` em `Lz/Lf`), `r-` (`20.00%`) e o isolado `qolsa`.
   - **Exp 5D ([`results/exp5d_results.json`](results/exp5d_results.json)):** `r-` enquadra as extremidades (`pos 1, 2, 15`) e **`6/15` (`40%`)** são *hapax legomena* (`rals`, `salf`, `fary`, `qotesy`, `qolsa`, `raral`). A coluna partilha `0` palavras com `f65r/v` e `f57v` e apenas `1` (`saiin`) com `f66v`, mas partilha **`5` palavras** (`qokal`, `qor`, `saiin`, `ykaly`, `ykeol`) com `f58r/v`, imediatamente antes dos fólios perdidos `f59–f64`.
7. **Experiência 6 e 6B (6A–6D) — Afinidade lexical com `f58r/v` vs. controlos globais ([`scripts/exp6_f58_vs_stars_control.py`](scripts/exp6_f58_vs_stars_control.py), [`scripts/exp6b_6A_to_6D_protocol.py`](scripts/exp6b_6A_to_6D_protocol.py), [`results/exp6_results.json`](results/exp6_results.json), [`results/exp6b_results.json`](results/exp6b_results.json)):**
   - **Exp 6 e 6A:** Entre `218` fólios (`n ≥ 50`), **`f58r` é 1.º** em sobreposição ponderada por IDF (**`12.164`**, 2.º `f80v = 9.443`) e normalizada (**`2.050`**, 2.º `f45r = 1.872`); `f58r` (`8.99%`) e `f58v` (`7.47%`) são os únicos fólios de prosa contínua com densidade zodiacal de `-ary/-aly/-oly` (`p = 0.0000` em `10 000` blocos de `$I=S` ou Mão 3).
   - **Exp 6B e 6C (nulo/misto):** a vizinhança Levenshtein-1 das `10` palavras não partilhadas em `f58r` (`6/10`) não supera fólios comparáveis (`média = 5.33/10`, `p = 0.4750`), e `f58r/v` não tem `r-` (`0.00%–0.26%`).
   - **Exp 6D:** `0/36` listas curtas reais e apenas **`9/500` (`1.8%`)** de listas aleatórias atingem simultaneamente Caderno `H` + `ary ≥ 7%` + `idf ≥ 12.164`.
8. **Experiência 7 (7A–7D) — Hábito da Mão 5 vs. exceção local ([`scripts/exp7_scribe_vs_source.py`](scripts/exp7_scribe_vs_source.py), [`results/exp7_results.json`](results/exp7_results.json)):**
   - **7A:** Nos `7` fólios da Mão 5 (`837` tokens de prosa, `40` outros rótulos, **`823` janelas de 15 palavras**), **`0/823`** igualam `f66r.1–15` (máx. `-ary/-aly/-oly` = `20.0%`; outros rótulos Mão 5 = `0.0%`). **Resultado:** não é um hábito da Mão 5.
   - **7B–7D:** Transformações simples (`7/10` em `f58r/v`) não são específicas (`3–8/10` noutros pares `$I=S`), e **`0/250`** fatias reais de 15 palavras (`50` por cada Mão 1–5) reproduzem o padrão intra-caderno entre mãos diferentes.
9. **Experiência 8 e 9 — Hipóteses funcionais (H8a–H8c) e correspondências cruzadas ([`scripts/exp8_functional_hypotheses.py`](scripts/exp8_functional_hypotheses.py), [`scripts/exp9_cross_correspondence_test.py`](scripts/exp9_cross_correspondence_test.py), [`results/exp8_results.json`](results/exp8_results.json), [`results/exp9_results.json`](results/exp9_results.json)):**
   - **Exp 8:** Indexação sequencial fraca (`Spearman rho = 0.50`, **H8a**); `95.0%` (`362/381`) das ocorrências externas das `9` palavras repetidas estão em **prosa (`P`)** e só `1.6%` em rótulos (contradizendo **H8b** como nomenclatura de rótulos).
   - **Exp 9 (falsifica correspondência `f57v ↔ f58r/v`):** Embora `f66r.1–15` tenha `5/15` vizinhos Lev-1 em `f57v`, **`342/500` (`68.4%`)** da prosa aleatória e **`350/500` (`70.0%`)** das listas aleatórias também atingem `≥ 5` em `f57v` (via `dar`, `sal`, `daiin`, `okal`), e as `3` palavras em `r-` têm `0` vizinhos em `f57v`. **H8c** como correspondência lexical `f57v ↔ f58r/v` é **rejeitada**, restando uma anomalia exclusiva da Mão 5 em `f66r` com ligação lexical específica por raridade a `f58r` (`2/500` na prosa) junto à lacuna `f59–f64`.

---

## 4. Catálogo Comparativo de Estruturas e Gramática Gráfica (Módulos 1–3)
Para enquadrar `f57v` e `f66r` no códice completo (`226` fólios, `18` cadernos, `52` bifólios), construímos um catálogo estrutural global e testámos a generalização da gramática `P–R–C–L`:

1. **Módulo 1 — Bifólios e Colunas Marginais ([`scripts/build_codex_structural_catalog.py`](scripts/build_codex_structural_catalog.py), [`results/codex_structural_catalog.json`](results/codex_structural_catalog.json)):**
   - *Layouts*: `166` `Texto+Desenho/Rótulos`, `30` `Prosa Pura`, `18` `Diagrama/Anéis`, `10` `Diagrama/Anéis+Texto`, `2` `Rótulos sem Prosa`.
   - Apenas **`2`** bifólios multi-mão (`Q=H, B=1`: `f57/f66` Mãos `1,5`, secções `C,H,T`; `Q=T, B=2`: `f104/f115` Mãos `3,@`, secção `S`) e **`7`** fólios com `L0 ≥ 4` (`f66r`, `f49v`, `f76r`, `f67r2`, `f69r`, `f75v`, `f57v`).
2. **Módulo 2 — Catálogo de Diagramas (`28` fólios, `38` *loci* `C*/R*`) ([`scripts/build_diagram_catalog.py`](scripts/build_diagram_catalog.py), [`results/diagram_catalog.json`](results/diagram_catalog.json)):**
   - **`f57v` (`Cc`, `n=187`) é estruturalmente único**: único anel de tokens curtos/glifos isolados (`mean_len = 2.35`, `57.2%` carater isolado, `maxAC = 0.2727` em `lag = 17`). Todos os outros `37` *loci* têm `mean_len = 4.23–5.40` e `maxAC ≤ 0.0625` para `n ≥ 48`.
   - Gradiente `Prosa (P) → Raios (R) → Anéis (C) → Rótulos (L)`: `q-` cai (`15.5% → 4.9% → 2.0% → 1.6%`), sem `ch/sh` sobe (`59.7% → 65.7% → 68.4% → 77.6%`) e `-ary/-aly/-oly` sobe (`1.2% → 4.6% → 3.3% → 8.2%`).
3. **Módulo 2B — Quatro Controlos sobre Geometria vs. Escrita ([`scripts/exp_mod2b_geometry_controls.py`](scripts/exp_mod2b_geometry_controls.py), [`results/mod2b_geometry_controls.json`](results/mod2b_geometry_controls.json)):**
   - **Só Mão 4:** `q-` cai `9×` (`6.39% → 4.93% → 1.61% → 0.71%`).
   - **Amostras de igual dimensão (`N = 300`, `1 000` iterações) e controlo por frequência (`tipos únicos` + `freq ≤ 2`):** o gradiente persiste integralmente.
   - **Predição cruzada (*5-fold CV*):** **`63.73%`** binário (`P` vs. `DIAG`, acaso `50%`) e **`36.07%`** em 4 classes (`P/R/C/L`, acaso `25%`).
4. **Módulo 3 — Generalização Fora da Amostra ([`scripts/exp_mod3_grammar_generalization.py`](scripts/exp_mod3_grammar_generalization.py), [`results/mod3_generalization.json`](results/mod3_generalization.json)):**
   - ***Leave-Folios-Out* (`5-fold` por fólio):** **`93.70%`** de exatidão por *locus* (`P` vs. `L`, `n = 270`), ordenando *loci* nunca vistos ao longo de `P (-0.7252) < C (+0.0459) < R (+0.2106) < L (+0.5177)`.
   - ***Leave-One-Hand-Out* e *Leave-One-Family-Out*:** generaliza ao excluir a **Mão 4** (`P -0.3571 < C +0.0436 < R +0.2381 < L +0.7102`), a **Mão 2**, ou famílias inteiras (`Z`, `A`, `C`). Ao excluir a **Mão 1**, `f57v.Cc` dispara para `+1.7847` (extremo do polo `L`).
5. **Auditoria Independente da Gramática Gráfica ([`scripts/audit_graphic_grammar.py`](scripts/audit_graphic_grammar.py), [`results/audit_graphic_grammar_results.json`](results/audit_graphic_grammar_results.json)):**
   - ***Type-disjoint* (`0%` sobreposição lexical):** removendo todas as palavras vistas no treino, a exatidão por *locus* mantém-se em **`91.07%`** (`n = 224`) e `P (-0.5648) < C (+0.1336) < R (+0.3324) ≈ L (+0.3346)`.
   - **Classificadores elementares:** apenas **`2` características (`start_q` + `has_chsh`)** atingem **`90.00%`** (`4` características: `90.74%`; NB completo de `17`: `93.70%`).
   - **Estabilidade:** mantém-se nas variantes de leitura `ZL3b` (`92.48%–93.70%`) e em critérios mais estritos (`95.40%–97.79%`, incluindo `1` *locus* por fólio).
   - **Validação independente `P–C–R–L`:** a ordenação relativa `P < C < R < L` mantém-se em todos os *splits* independentes (pares → ímpares `94.44%`; não-diagramas `H,B,P,S` → diagramas `A,C,Z` **`91.30%`**), mas ímpares → pares (`82.10%`) mostra que o limiar absoluto `0` depende da calibração do treino (`P -1.2181 < C -0.8107 < R -0.7552 < L -0.2538`).
6. **Módulo 3B — Ordenação, Calibração e *Ordinal Ridge* ([`scripts/exp_mod3b_ordinal_and_calibration.py`](scripts/exp_mod3b_ordinal_and_calibration.py), [`results/mod3b_ordinal_calibration.json`](results/mod3b_ordinal_calibration.json)):**
   - **Consistência ordinal:** em todos os `8` *splits* independentes, Spearman $\rho$ (`+0.4707` a `+0.7195`, $p \le 0.0020$), Kendall $\tau_b$ (`+0.3782` a `+0.5891`) e `C-index` (`0.7686–0.9742`) confirmam `P–C–R–L`.
   - **Calibração (intercepto vs. inclinação):** em `Odd → Even Quires`, alteram-se tanto o intercepto ($\alpha = -0.5444$) como a inclinação ($\beta = 0.4966$, $R^2 = 0.9958$), devido ao menor número de rótulos `L` nos cadernos ímpares.
   - ***Ordinal Ridge* (`y ∈ {0,1,2,3}`):** elimina a dependência do limiar `0` e sobe `Odd → Even Quires` de $\rho = +0.4707$ (`AUC = 0.8123`) para **$\rho = +0.6171$** (**`AUC = 0.9117`**, `C = 0.8623`), mantendo `P < {C, R} < L` nos `8` *splits* (`AUC = 0.8058–1.0000`).
7. **Módulo 3C — *Cumulative Logit*, *Bootstrap* por Fólios e Predição de Fólios Inteiros ([`scripts/exp_mod3c_proper_ordinal_and_folio_boot.py`](scripts/exp_mod3c_proper_ordinal_and_folio_boot.py), [`results/mod3c_results.json`](results/mod3c_results.json)):**
   - ***Cumulative Logit* vs. *Ordinal Ridge*:** o modelo ordinal de *odds* proporcionais supera o *Ordinal Ridge* em todos os *splits* (`5-fold LFO`: $\rho = 0.6797$, $C = 0.9339$, $\text{AUC} = 0.9555$; `Odd → Even`: $\rho = 0.6305$, $\text{AUC} = 0.9150$).
   - ***Bootstrap* por fólios (`1 000` reamostragens):** $\rho = 0.6762$ (`IC95% [0.6023, 0.7387]`), $\tau_b = 0.5538$ (`[0.4927, 0.6048]`), $C = 0.9336$ (`[0.9014, 0.9621]`), com intervalos a 95% sem sobreposição entre `P` (`[0.7114, 0.7934]`), `C` (`[1.3316, 1.5986]`) e `L` (`[1.7667, 2.1632]`).
   - **Codificações e fólios inteiros:** a codificação por classes de traços/glifos (sem letras EVA) obtém $\rho = 0.6836$ (`C = 0.9274`, `AUC = 0.9547`). A predição ordinal de fólios inteiros obtém `AUC = 0.9910` (`224` fólios, $\rho = 0.4668$) e **`AUC = 1.0000`** ao excluir todas as famílias diagramáticas (`A, C, Z`) do treino.
8. **Módulo 3D — Auditoria Final: Diferenças Emparelhadas, Dependência por Caderno/Bifólio e Matriz de Fólios ([`scripts/exp_mod3d_final_audit.py`](scripts/exp_mod3d_final_audit.py), [`results/mod3d_final_audit.json`](results/mod3d_final_audit.json)):**
   - ***Bootstrap* emparelhado das diferenças (`1 000` reamostragens de fólios):** `C − P = +0.7187` (`[0.5799, 0.8675]`, $p = 0.0000$), `L − C = +0.5032` (`[0.2725, 0.7171]`, $p = 0.0000$) e `L − P = +1.2219` (`[1.0133, 1.4211]`, $p = 0.0000$) são estritamente positivos, mas `R − C = +0.2118` (`[-0.1155, +0.5158]`, $p = 0.1030$) não separa `R` de `C` (`P < C < L` confirmado; `R` sobrepõe-se entre `C` e `L`).
   - **Controlo da estrutura de dependência (`GroupKFold`):** mantém-se ao excluir bifólios inteiros (`52` grupos: $\rho = 0.6761$, `AUC = 0.9588`) e cadernos inteiros (`18` grupos: $\rho = 0.6616$, $C = 0.9229$, `AUC = 0.9564`).
   - **Auditoria de fólios inteiros (`N = 224`):** contagens `{0: 162, 1: 40, 2: 22, 3: 0}`; exatidão exata `70.98%`, **exatidão a ±1 classe `100.00%`** (`0/162` fólios de prosa pura confundidos com diagrama; `0/22` diagramas confundidos com prosa pura).
   - **Extração visual em imagens (0% EVA, `176` fólios Beinecke de alta resolução) ([`scripts/exp_mod3d_visual_image_audit.py`](scripts/exp_mod3d_visual_image_audit.py), [`results/mod3d_visual_image_results.json`](results/mod3d_visual_image_results.json)):** componentes conectados de tinta à escala da escrita (`5–38 × 3–60 px`, mesmo só por forma sem densidade) separam diagramas de prosa pura com **`AUC = 0.7770`** (*Leave-Folios-Out*) e **`AUC = 0.7378`** (*Leave-Quires-Out*), mas em píxeis brutos sem segmentação prévia de texto vs. linhas finas de ilustração não recuperam a correlação ordinal fina ($\rho = 0.0794–0.1078$; $\rho$ vs. EVA $= 0.0515–0.0685$).
9. **Módulo 3E — Auditoria de Segmentação Visual (`Full_Page` vs. `Illustration_Mask` vs. `Writing_Mask` vs. `EVA`) ([`scripts/exp_mod3e_visual_segmentation_audit.py`](scripts/exp_mod3e_visual_segmentation_audit.py), [`results/mod3e_visual_segmentation.json`](results/mod3e_visual_segmentation.json)):**
   - Com máscaras puramente geométricas/cromáticas (0% EVA), a **`Writing_Mask`** (bandas de texto fora dos pigmentos/linhas grandes de desenho) supera a `Illustration_Mask` e a `Full_Page` em ordenação ($\rho = +0.1258$, `AUC = 0.7486` LFO; $\rho = +0.1193$, **`AUC = 0.7365`** *Leave-Quires-Out*) e é a única representação visual pura que ordena as 3 classes (`0.3054 < 0.3497 < 0.5355`). A `Illustration_Mask` colapsa em *Leave-Quires-Out* ($\rho = -0.0421$, `AUC = 0.5716`). Nenhuma acrescenta ganho sobre `EVA_only` (`AUC = 0.9770`).
10. **Módulo 3F — Auditoria Visual ao Nível do Glifo Individual: Forma vs. Caligrafia vs. Densidade ([`scripts/exp_mod3f_glyph_level_visual_audit.py`](scripts/exp_mod3f_glyph_level_visual_audit.py), [`results/mod3f_glyph_visual_audit.json`](results/mod3f_glyph_visual_audit.json)):**
   - **A forma intrínseca dos glifos (`A`) domina** (solidez, simetria H/V, circularidade, curvatura, furos fechados — 0% tamanho, espessura ou densidade): **`AUC = 0.8027`** (*Leave-Folios-Out*) e **`AUC = 0.7905`** (*Leave-Quires-Out*), superando a densidade espacial (`C`: `0.7527` / `0.6986`), enquanto **a caligrafia/espessura (`B`) fica perto do acaso** (`AUC = 0.5797` / `0.4554`; espessura constante `1.25` vs. `1.23`).
   - Os glifos dos diagramas apresentam menor solidez (`0.4277` vs. `0.4827`) e menor simetria H/V (`0.4695 / 0.4677` vs. `0.5551 / 0.5376`), e dentro da própria **Mão 2** a passagem de prosa para páginas mistas reduz a solidez (`0.4927 → 0.4675`) e a circularidade (`0.6069 → 0.5020`).
11. **Módulo 3F.1 — Segmentação por Linhas, Unidade Individual e Controlos Estritos ([`scripts/exp_mod3f1_line_seg_and_extract.py`](scripts/exp_mod3f1_line_seg_and_extract.py), [`scripts/exp_mod3f1_statistical_audit.py`](scripts/exp_mod3f1_statistical_audit.py), [`results/mod3f1_results.json`](results/mod3f1_results.json)):**
   - **Segmentação independente por linhas (0% EVA):** extraídos **`119 412` componentes individuais** em `176` fólios (`95 568` prosa, `21 162` misto, `2 682` diagrama), com ~90–95% de cobertura visual na escrita (`f1v`, `f66r`, `f71r`, `f75r`).
   - **Validação cega (`Leave-Quires-Out`, `18` cadernos) e controlo de dimensão:** usando apenas `7` métricas de forma intrínseca com pesos hierárquicos por fólio, o contraste **prosa pura vs. diagrama** obtém `AUC = 0.9203` (todos os `119 412` comp., `IC95% [0.7315, 1.0000]`), **`AUC = 0.9149`** (dimensão equivalente `bh 8–16, bw 6–16`, `41 425` comp., `IC95% [0.7044, 1.0000]`) e `AUC = 0.9203` (`seg_conf ≥ 0.75`). No *bootstrap* por caderno (`1 000` reamostragens dos `18` cadernos mantendo todos os fólios de cada caderno agrupados), `0/1 000` amostras deram `Diagrama − Prosa ≤ 0` (**`p < 0.001`**).
   - **Limites metodológicos explícitos:** (a) a unidade independente é o fólio/caderno, e existem apenas **`5`** fólios individuais de diagrama neste subconjunto do PDF, impedindo generalizar para toda a população de diagramas (muitos são desdobráveis multi-fólio); (b) os três ICs 95% de `rho` incluem zero (`[-0.123, +0.296]`, `[-0.077, +0.449]`, `[-0.078, +0.315]`), pelo que **os componentes visuais não confirmam um gradiente ordinal monótono nas 3 classes**, restringindo a conclusão à distinção dos extremos (prosa pura vs. diagrama); (c) o controlo na **Mão 2** (`28` fólios prosa vs. `12` mistos em dimensão equivalente) é evidência complementar, não validação completa do contraste `prosa vs. diagrama`.
12. **Módulos 4 e 4B — Decomposição de Variância e Auditoria: Desenho dos Sinais vs. Escriba vs. Função Gráfica ([`scripts/exp_mod4_variance_decomposition.py`](scripts/exp_mod4_variance_decomposition.py), [`scripts/exp_mod4b_audit.py`](scripts/exp_mod4b_audit.py), [`results/mod4_variance_decomposition.json`](results/mod4_variance_decomposition.json), [`results/mod4b_audit.json`](results/mod4b_audit.json)):**
   - **Morfologia EVA (`307` *loci*):** a Função Gráfica explica maior $R^2$ único fora da amostra do que a Mão em `start_q` (`+0.1563` vs. `+0.0708`), `has_chsh` (`+0.1075` vs. `+0.0388`) e `end_ary` (`+0.1514` vs. `-0.0111`). Contudo, a **exclusão sucessiva de classes** mostra que o efeito **não é transversal às 4 classes**: excluir `C` ou `R` mantém/aumenta $\Delta R^2$ (`+0.147` a `+0.212`), mas excluir `P` (`n = 76`) ou `L` (`n = 269`) faz $\Delta R^2$ cair para `~0` (`-0.062` a `+0.018`), provando que resulta especificamente da polaridade **`Prosa (P) ↔ Rótulos (L)`**.
   - **Glifos visuais (`175` fólios):** a Mão domina os laços fechados (`hole`: único da Mão `+0.2947` LFO, `+0.1654` após `EVA+Função`) e a altura (`bh`: `+0.0816`), enquanto a espessura do traço (`thickness`) é invariante (`1.21–1.28` px, $R^2 \le 0$).
   - **Sem resíduo visual significativo após `EVA + Mão`:** os aparentes `+2.35%–3.15%` de resíduo visual da Função Gráfica (`4C`) **cruzam zero em `1 000` *bootstraps* por fólio e por caderno** (`solidity`: `[-0.0351, +0.0996]`, $p = 0.187$ LFO; `LQO` $p = 0.094–0.583$) e caem para metade (`0.0315 → 0.0152`) ao retirar o único fólio influente `f57v`. Os níveis de observação (`307` *loci*, `175` fólios, `18` cadernos, `1` fólio `f57v` na Mão 1) são mantidos estritamente separados.
13. **Módulo 5 — Mapa Funcional e Anomalias do Manuscrito ([`scripts/exp_mod5_functional_map_and_anomalies.py`](scripts/exp_mod5_functional_map_and_anomalies.py), [`results/mod5_functional_map.json`](results/mod5_functional_map.json)):**
   - **Gradiente funcional entre secções (`224` fólios, sem métricas novas):** o *score* ordinal EVA médio progride das secções de Prosa (`H` `0.664`, `T` `0.752`, `B` `0.754`, `S` `0.808`) pela Farmacêutica (`P` `0.921`, `true_ord = 0.297`) até aos Diagramas (`C` `1.269`, `A` `1.319`, `Z` `1.480`).
   - **Duas famílias anómalas recorrentes:** (a) *Páginas não-diagramáticas em "modo de rótulo"*, lideradas por **`f99v`** (`Q=S, H=1, I=P`, `pred = 1.701`, `resid = +0.859`) e *outliers* de prosa pura (`f24v` `1.280`, `f48r` `1.261`, `f23v` `1.235`, `f105v` `1.195`, `f40r` `1.193`, `f84v` `1.110`); (b) *Páginas de corpo prosaico + coluna marginal* (`f49v` `pred = 0.451`, `L0=26, X=S`; `f76r` `0.545`, `L0=9, X=S`; `f66r` `0.766`, `L0=49, X=O`) repetindo-se em 3 cadernos e 3 mãos (`H1, H2, H5`).
   - **Costuras de produção:** embora os `65` fólios especiais no conjunto tenham enriquecimento modesto em fronteiras de caderno (`16.9%` vs. `15.6%`) e transições de secção (`23.1%` vs. `18.8%`), `6/8` fólios-ponte marginais (`f57v`, `f58r/v`, `f66r`, `f75v`, `f76r`) situam-se diretamente em transições de secção.

---

## 5. Autoria e Créditos
- **Autor:** Bruno Telmo Figueiredo Coelho ([@btcoelho](https://github.com/btcoelho))
- **Assistência Técnica e de Investigação (IA):** Antigravity (Google DeepMind) — desenvolvimento dos scripts estatísticos, controlos de permutação de Monte Carlo, levantamento comparativo e redação técnica.
