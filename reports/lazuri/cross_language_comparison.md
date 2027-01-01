# Fase 3 — Comparação Linguística Independente (Voynich EVA vs. 7 Línguas)

**Script:** [audit_lazuri_hypothesis.py](../../scripts/audit_lazuri_hypothesis.py) → [lazuri_independent_audit.json](../../results/lazuri_independent_audit.json)  
**Regra metodológica:** Nenhuma grafia EVA foi convertida em fonemas Lazuri. As dimensões **ortográfica/superficial**, **fonotática (terminações vocálicas)**, **morfológica (assimetria prefixo/sufixo emparelhada por comprimento `4–9`)**, **sintática** e **histórica** são mantidas estritamente separadas.

## 1. Comparação Global (Tipos Lexicais Únicos)
| Corpus / Língua | `n_types` | `mean_len` (`std`) | `JS_len` vs. Voynich | `H1` | `H2` (cond.) | `vowel_final` | `pref2_H` (`4–9`) | `suf2_H` (`4–9`) | `Asym (pref−suf)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Voynich EVA (Test folios)** | `4 851` | `6.408 (2.093)` | `0.0000` | `3.924` | **`2.551`** | `0.0559` | `5.408` | `4.809` | **`+0.599`** |
| **Lazuri (`data/lazuri/`)** | `2 609` | `6.332 (2.117)` | **`0.0063`** | `4.157` | `3.329` | **`0.7624`** | `6.991` | `5.649` | `+1.342` |
| **Mingreliano (Wikt)** | `584` | `5.435 (1.592)` | `0.0586` | `4.101` | `2.998` | `0.9949` | `6.594` | `5.288` | `+1.306` |
| **Georgiano (Wikt)** | `14 090` | `7.969 (2.523)` | `0.0924` | `4.092` | `3.433` | `0.8405` | `7.258` | `5.479` | `+1.779` |
| **Turco (Wikt)** | `11 904` | `6.639 (2.350)` | `0.0107` | `4.185` | `3.636` | `0.2811` | `6.938` | `6.750` | `+0.188` |
| **Grego (Wikt)** | `29 004` | `9.039 (2.793)` | `0.1698` | `3.873` | `3.245` | `0.5983` | `6.826` | `5.502` | `+1.324` |
| **Latim (Wikt)** | `36 117` | `8.314 (2.381)` | `0.1270` | `4.047` | `3.361` | `0.3911` | `6.996` | `5.376` | `+1.620` |
| **Italiano (Wikt)** | `105 061` | `10.125 (2.882)` | `0.2865` | `3.957` | `3.283` | `0.9798` | `7.020` | `5.719` | `+1.302` |

*Bootstrap por fólio (`500` reamostragens dos fólios de teste do Voynich):* `H2 IC95% = [2.498, 2.538]`; `Asym IC95% = [+0.536, +0.705]`.

## 2. Separação Nomes vs. Verbos (Lemas Limpos)
- **Nomes:** Em Lazuri (`n=1 611`), **`99,01%`** terminam em vogal (idêntico ao Mingreliano `100,0%`, Georgiano `99,76%` e Italiano `97,62%`), com `H2 = 3.233` e `Asym = +1.331`.
- **Verbos:** Em Lazuri (`n=556`), apenas **`1,26%`** terminam em vogal, `H2 = 2.830` e `Asym = +3.464` (semelhante ao Georgiano `+3.358` e menor que Turco `+5.367` / Italiano `+4.152`).

## 3. Interpretação por Dimensão
1. **Ortográfica/superficial:** O comprimento médio do léxico Lazuri (`6,332`) aproxima-se do Voynich (`6,408`, `JS = 0,0063`), tal como o Turco (`6,639`, `JS = 0,0107`). Esta semelhança métrica superficial é sensível à definição de lema vs. forma flexionada.
2. **Fonológica/Fonotática:** Todas as 7 línguas naturais têm `H2` (`2,998–3,636`) muito acima do Voynich (`2,551`, `IC95% [2.498, 2.538]`). O Lazuri (`3,329`) não se distingue do Latim (`3,361`) nem do Italiano (`3,283`).
3. **Morfológica:** A assimetria prefixo–sufixo emparelhada por comprimento no Voynich (`+0,599`, `IC95% [+0.536, +0.705]`) é inferior à de **todas** as línguas Kartvelianas (`+1,306` a `+1,779`) e indo-europeias (`+1,302` a `+1,620`), refletindo a gramática posicional rígida já caracterizada nos módulos M1–M24.
4. **Sintática:** Os léxicos Wiktionary não contêm texto corrido sintático (`NOT_TESTABLE` com léxicos).
5. **Histórica:** Sem atestação escrita Lazuri anterior a `1787` (contra `1404–1438` do pergaminho Voynich).

**Conclusão:** Não existe qualquer assinatura estrutural distintiva do Lazuri face aos controlos Kartvelianos (Mingreliano, Georgiano) ou mediterrânicos/europeus (Turco, Grego, Latim, Italiano).
