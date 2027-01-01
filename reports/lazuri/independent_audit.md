# Fase 1 — Auditoria Independente do Corpus Lazuri (`data/lazuri/` e `reports/lazuri/`)

**Data da auditoria:** `2027-01-01`  
**Script de verificação:** [audit_lazuri_hypothesis.py](../../scripts/audit_lazuri_hypothesis.py) → [lazuri_independent_audit.json](../../results/lazuri_independent_audit.json)

## 1. Problemas Confirmados e Corrigidos Durante a Auditoria
1. **Registos concatenados por `|` no TSV do Vuizur (CORRIGIDO):** Na versão inicial (`4b0233c`), `468` entradas de `vuizur_laz_en.tsv` continham múltiplos lemas/variantes separados por `|` na coluna `lemma` (ex.: `ა|a`), inflacionando artificialmente o total para `3 711` entradas e o comprimento médio para `8,163` carateres. Após correção em [build_lazuri_corpus.py](../../scripts/build_lazuri_corpus.py), o corpus consolidado tem **`3 256`** entradas (`3 083` lemas únicos, `2 651` lemas normalizados únicos, `mean_len = 6,332`).
2. **Falsa independência entre exportações:** As `3` fontes extraídas (`Kaikki.org` `3 179`, `Vuizur TSV` `1 025`, `Wiktionary Swadesh` `85`) pertencem **todas ao mesmo grupo `wiktionary_en`**. Todas as entradas têm `independent_source_count = 1`.

## 2. Avaliação Qualitativa e Quantitativa
- **Duplicação inter-alfabeto:** `376` lemas normalizados aparecem simultaneamente em escrita **Mkhedruli** (`2 353` entradas) e **Latina** (`903` entradas).
- **Traduções:** `3 238/3 256` (`99,4%`) têm tradução inglesa; `81` (`2,5%`) têm equivalentes georgianos e cognatos mingrelianos (via Swadesh-207); **`0` (`0,0%`) têm tradução turca**; `18` entradas não têm glosa (`low_no_gloss`).
- **Variantes dialetais e IPA:** Apenas `231` entradas (`7,1%`) têm marcação dialetal explícita e `293` (`9,0%`) têm transcrição fonológica IPA.
- **Nativos vs. Empréstimos (`1 938` entradas com etimologia):**
  - Menções explícitas a empréstimos **Turcos/Otomanos**: `713` (`414` Turkish + `299` Ottoman), além de `110` Árabe e `54` Persa (frequentemente via Turco).
  - Menções a **Grego/Pôntico**: `145` (`98` Greek + `47` Pontic).
  - Menções a **Proto-Kartveliano / Proto-Georgiano-Zan**: `701` (`378` + `323`).
- **Formas flexionadas e afixos:** `119` entradas são remissões de formas alternativas (`alternative form of`), `16` particípios, `14` nomes verbais, `12` plurais, `11` formas casuais (`genitive`/`dative`/`ergative`); `59` entradas são morfemas (`37` sufixos, `11` prevérbios, `6` prefixos, `4` circunfixos, `1` interfixo).
- **Formas históricas:** **Não existem formas Lazuri documentadas anteriores a 1787** (`NO_WRITTEN_LAZURI_ATTESTED_BEFORE_1787`). Qualquer forma atribuída ao século XV é reconstrução ou anacronismo, marcada como desconhecida.

## 3. Fontes Adicionais Necessárias (Indisponíveis para Extração Aberta)
1. *Didi Lazuri Nenapuna* (Bucaklişi et al., 2007) — referência lexical mais extensa Laz–Turco (`1 162` pp., copyright).
2. *Lazuri Leksikoni* (Ali Tandilava, 2013) — referência Laz Oriental–Georgiano (copyright).
3. *Yaşayan Lazca* (`lazcasozluk.org`, Laz Enstitüsü, 2016–2018) — consulta web sem *dump* aberto.
4. *Laz Living Dictionary* (Living Tongues) — requer permissão explícita para reutilização.
5. Dicionários etimológicos impressos (Klimov 1998; Fähnrich & Sarjveladze 2000) para filtragem sistemática de empréstimos pós-medievais.
