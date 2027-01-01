# Fase 5 e 6 — Critérios de Falsificação e Decisão Final

## 1. Avaliação nos 7 Critérios de Falsificação
| Critério | Resultado | Evidência |
| :--- | :--- | :--- |
| 1. Correspondências fonéticas regulares | **Falhou** | Nenhuma tabela EVA→Lazuri regular foi fornecida ou validada. |
| 2. Vocabulário documentado independentemente | **Falhou** | `0/24` correspondências exatas em `f16r.1–f16r.4`; `0` fontes independentes externas à Wiktionary no corpus digital aberto. |
| 3. Morfologia Lazuri explica estruturas Voynich | **Falhou** | `99,01%` dos nomes Lazuri terminam em vogal e `Asym = +1,342` vs. Voynich `0,0559` (vogais latinas) e `Asym = +0,599` (`IC95% [0.536, 0.705]`). |
| 4. Sintaxe consistente | **Não testável / Falhou** | Ausência de análises sintáticas consistentes; `qoy` tratado de forma inconsistente em `f16r`. |
| 5. Generalização fora da amostra | **Falhou** | Não testada pelos proponentes; `f16r` depende de *hapax legomena*. |
| 6. Superar controlos linguísticos | **Falhou** | Lazuri (`H2 = 3,329`, `Asym = +1,342`) não se distingue do Georgiano, Mingreliano, Grego, Latim ou Italiano face ao Voynich (`H2 = 2,551`). |
| 7. Reprodutibilidade | **Falhou** | A alegação dos `33 407` tokens não é reproduzível (`0` código/dados encontrados). |

## 2. Classificação Final Inequívoca
**D. A alegação original não pode ser reproduzida com os dados disponíveis** — e, nos testes independentes reproduzíveis realizados sobre `ZL3b-n.txt` e sobre o corpus Lazuri auditado, **C. A semelhança superficial (comprimento médio `6,332` vs. `6,408`) é explicável por características genéricas e enviesamento metodológico**, não existindo evidência linguística específica a favor do Lazuri.

## 3. Síntese Obrigatória
- **O que foi efetivamente verificado:** Integridade e auditoria do corpus Lazuri (`3 256` entradas limpas após correção de `468` registos com `|`); ausência de textos Lazuri pré-1787; comparação controlada em 7 línguas por comprimento, entropia `H1/H2`, terminações vocálicas e assimetria prefixo/sufixo; inspeção filológica e lexical dos 24 tokens de `f16r.1–f16r.4`.
- **O que não foi possível verificar:** O código, métricas e lista exata da análise dos `33 407` tokens; entradas proprietárias de *Didi Lazuri Nenapuna* (2007), *Lazuri Leksikoni* (2013), *Yaşayan Lazca* e *Living Tongues*.
- **Resultados novos:** Correção dos `468` registos concatenados em `data/lazuri/`; demonstração empírica de que o Voynich (`H2 = 2,551`, `Asym = +0,599`) diverge igualmente do Lazuri (`H2 = 3,329`, `Asym = +1,342`) e dos 6 controlos; refutação documental da tradução de `f16r.1–f16r.4`.
- **Resultados que apenas reproduzem trabalhos anteriores:** As propriedades posicionais e morfológicas internas do Voynich (`M1–M24`, não repetidas).
- **Vale a pena continuar esta linha?** **Não** como hipótese de decifração direta (enquanto não surgirem regras fonológicas formais, um mapeamento reproduzível e código da análise de 33 407 tokens).
- **Próxima pergunta verdadeiramente nova (se houver interesse histórico-linguístico):** Sem alterar grafias Voynich, testar se o modelo generativo/posicional interno do Voynich (`q-`, `o-`, `-y/-dy/-aiin`) é compatível com qualquer sistema de abreviação ou cifra silábica/posicional do século XV europeu, em vez de línguas caucásicas sem atestação medieval escrita.
