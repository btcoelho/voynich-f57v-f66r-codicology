# Cobertura Lexical e Qualidade do Corpus Lazuri

- **Registos brutos extraídos:** `4 289` (`3 179` Kaikki + `1 025` Vuizur TSV + `85` Swadesh-207).
- **Entradas únicas consolidadas (`(lemma, part_of_speech)`):** **`3 711`** (`3 544` lemas únicos; `3 112` lemas normalizados únicos).
- **Escrita:** `2 808` Mkhedruli (`75,7%`), `903` Latina (`24,3%`).

## Cobertura de Campos (`3 711` entradas)
| Campo | Entradas preenchidas | Percentagem |
| :--- | ---: | ---: |
| `meaning` / `english_translation` | `3 693` | `99,5%` |
| `turkish_translation` | `0` | `0,0%` (`null` — sem fonte turca aberta) |
| `georgian_translation` | `81` | `2,2%` (via Swadesh-207) |
| `mingrelian_cognate` | `81` | `2,2%` (controlo Zan via Swadesh-207) |
| `phonetic_form` (IPA) | `293` | `7,9%` |
| `morphology` / etimologia | `1 938` | `52,2%` |
| `variants` (romanização / alomorfos) | `2 345` | `63,2%` |
| `dialect` explícito | `213` | `5,7%` |

## Cobertura por Dialeto (entradas explicitamente marcadas)
- `Atina (Pazar)`: `60` | `Khopa (Hopa)`: `58` | `Vizha (Çamlıhemşin)`: `49` | `Batumi / Sarpi`: `42` | `Arkabi (Arhavi)`: `38` | `Chkhala (Çxala)`: `37` | `Vitse (Fındıklı)`: `33` | `Ardeşen (Artaşeni)`: `6` | `Borçka`: `1`.

## Verificações de Qualidade (`results/lazuri_corpus_validation.json`)
- Estado global: **`PASS`** (`jsonl == csv == 3 711` linhas).
- Duplicados `(lemma, pos)`: `0` | Erros de esquema: `0` | Traduções sem fonte: `0` | Não-NFC: `0` | Carateres `\ufffd`: `0` | Sem proveniência: `0`.
- Entradas sem glosa (`low_no_gloss`): `18` (preservadas com `meaning = null`, sem invenção).
