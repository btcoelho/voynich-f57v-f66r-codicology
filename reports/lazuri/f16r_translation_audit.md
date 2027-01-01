# Fase 4 — Auditoria da Proposta de Tradução de `f16r.1–f16r.4` (Yılmaz Erdoğan & Arzu Barské)

## 1. Testemunho Filológico em `data/ZL3b-n.txt` (Fólio `f16r`, Secção `H`, Mão `1`, Língua `A`)
```text
<f16r.1,@P0>      <%>pocheody.qopchey.sykaiin.opchy,dor.ychy<->daiin.dy<->chor.orom
<f16r.2,+P0>      ychykchy.otey<!corr?>.kol.shor.ody.otody.qoy<->oeesordy
<f16r.3,+P0>      ydor.sheal.okchy.qoy,koiin.choky.ykair
<f16r.4,+Pc>      dainod.ychealod<$>
```

### Problemas Documentais e de Segmentação
1. **Incerteza paleográfica em `f16r.2`:** `otey<!corr?>` traz marcador explícito de correção/incerteza na transcrição Zandbergen–Landini (com leituras concorrentes `otly` / `otqy` noutras transcrições). Construir uma etimologia sem resolver a leitura paleográfica é metodologicamente inválido.
2. **Intrusões do desenho (`<->`) e espaços incertos (`,`):** Em `f16r.1` (`ychy<->daiin`, `dy<->chor`) e `f16r.2` (`qoy<->oeesordy`), a proposta separa ou junta tokens de forma seletiva.
3. **Estatuto de `f16r.4` (`+Pc`):** `f16r.4` é uma linha curta final centrada (`+Pc`) que termina o parágrafo com `<$>` (seguida de `<f16r.5,*P0>`), e não uma frase independente separada por mudança de unidade codicológica; contudo, em algumas codificações de *layout* `+Pc` funciona como legenda/fecho curto. Não existe base documental para forçar uma frase contínua se a segmentação for ambígua.

## 2. Verificação Lexical dos Tokens de `f16r.1–f16r.4`
Todos os **`24` tokens** (`24` únicos após limpeza ZL) foram testados contra `data/lazuri/dictionary_master.jsonl` (`3 256` entradas) e contra `Turkish.tsv` (`11 904` lemas) em [lazuri_independent_audit.json](../../results/lazuri_independent_audit.json):
- **Correspondências exatas normalizadas no corpus Lazuri:** **`0 / 24` (`0,0%`)**.
- **Correspondências exatas no corpus Turco:** **`0 / 24` (`0,0%`)**.
- **Dependência de *hapax legomena* vs. tokens genéricos de alta frequência:**
  - *Hapax* (`freq = 1` em todo o manuscrito): `pocheody`, `sykaiin`, `ychydaiin`, `dychor`, `ychykchy`, `qoyoeesordy`, `ydor`, `dainod`, `ychealod` — não podem ser falsificados fora da amostra.
  - Tokens genéricos de alta frequência noutras secções: `shor` (`90` ocorrências em `66` fólios), `dor` (`64` em `45` fólios), `otey` (`60` em `42` fólios), `ody` (`44` em `35` fólios), `kol` (`38` em `35` fólios), `okchy` (`25` em `23` fólios), `sheal` (`18` em `16` fólios), `otody` (`15` em `14` fólios), `choky` (`14` em `13` fólios).
- **Falha de consistência em `qoy` (ocorre 2× em `f16r.2` e `f16r.3`):** Atribuir significados distintos a `qoy → qoy/koy` sem regra morfossintática documentada (ou confundindo com o turco *koy-* «pôr») viola a consistência gramatical básica. Além disso, a regra de conversão EVA→Lazuri não foi formalizada nem testada fora de `f16r`.

## 3. Veredicto da Fase 4
**REJEITADA.** A tradução proposta para `f16r.1–f16r.4` não possui correspondências lexicais documentadas independentemente (`0/24`), ignora incertezas paleográficas (`otey<!corr?>`), mistura *hapax* infalsificáveis com tokens genéricos do códice e carece de regras fonológicas e morfológicas explícitas.
