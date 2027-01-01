# Fase 2 — Auditoria de Reprodutibilidade da Análise dos 33 407 Tokens

## Afirmação sob Auditoria
> *«Lazuri is structurally closer to Voynichese.»* (alegadamente baseada numa análise computacional de `33 407` tokens do Manuscrito Voynich).

## Resultado da Pesquisa
Foram inspecionados:
1. O histórico completo de *commits* do repositório `btcoelho/voynich-f57v-f66r-codicology` (`git log --all`, `git grep` em `scripts/`, `results/`, `docs/`, `README.md`, `REPORT_PT.md`).
2. Os ficheiros carregados no ambiente (`/home/antigravity/upload/`).
3. Índices públicos da web (`google_search`).

**Resultado:** Não foi encontrado **nenhum** código, conjunto de dados, tabela de resultados ou documento metodológico correspondente a essa análise.

## Material em Falta (11 Elementos Obrigatórios)
1. Lista exata dos `33 407` tokens Voynich (por comparação, `data/ZL3b-n.txt` completo tem `37 706` tokens limpos após remoção de marcadores; desconhece-se que fólios/loci foram excluídos para obter `33 407`).
2. Versão exata da transcrição EVA utilizada (ZL, Takahashi, Currier, Landini-Stolfi, etc.).
3. Regras de normalização e tratamento de variantes incertas (`[a:b]`, `{...}`, `<->`).
4. Corpus Lazuri específico utilizado na comparação.
5. Lista completa das línguas de comparação e respetivos corpora.
6. Definição matemática das métricas ("proximidade estrutural").
7. Código-fonte executável.
8. Resultados numéricos por língua.
9. Testes estatísticos, intervalos de confiança e correção para comparações múltiplas.
10. Controlos negativos e por comprimento/frequência.
11. Critério pré-registado de seleção da língua vencedora.

## Veredicto da Fase 2
**NÃO REPRODUTÍVEL COM OS DADOS DISPONÍVEIS.** A afirmação não pode ser verificada nem usada como evidência a favor do Lazuri.
