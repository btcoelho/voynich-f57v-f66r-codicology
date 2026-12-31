# Consolidação Reproduzível: A Hipótese dos Dois Níveis de Organização da Escrita (Voynich MS 408)

**Versão:** `v2.2.0` · **Data:** 2026-12-31  
**Script de reprodução única:** [`scripts/reproduce_two_level_consolidation.py`](../scripts/reproduce_two_level_consolidation.py)  
**Artefacto JSON consolidado:** [`results/two_level_consolidated_v2_2.json`](../results/two_level_consolidated_v2_2.json)  
**Trabalho de referência comparado:** [`alxbouchard/voynich-research`](https://github.com/alxbouchard/voynich-research) (Round 7 e Study 146)

---

## Quadro Síntese dos Três Níveis de Evidência

| Resultado | Estado |
| :--- | :--- |
| **Assimetria `m/g` em Currier B** | **Replicada** |
| **Adaptação física de `H3` em `Q=T`** | **Confirmada por medição física alinhada** |
| **Adaptação física em `H2` e `H3` fora de `Q=T`** | **Promissora, ainda dependente sobretudo do *proxy*** |

---

## 1. Replicação do Round 7 (`m/g` em fim de linha contínua vs. fim de parágrafo)
* **Bouchard (Round 7, Currier B):** `1 438` linhas contínuas vs. `399` fins de parágrafo (`24.64%` vs. `8.37%`), diferença emparelhada = **`+16.26 pp`** (`ZL`), `17/19` bifólios positivos; retirar `Q=T` reduz para `9.46 pp` (`ZL`) / `10.45 pp` (`IT`).
* **Nossa replicação ([`mod8_physics_of_the_line.json`](../results/mod8_physics_of_the_line.json)):**
  * **Currier B (`82` fólios):** `1 991` linhas contínuas vs. `476` fins de parágrafo (`22.25%` vs. `8.40%`), diferença emparelhada = **`+16.59 pp`** (`72/82` fólios positivos).
  * **Currier A (`114` fólios):** `14.44%` vs. `12.82%`, diferença emparelhada = **`+1.72 pp`**.
  * **Global (`206` fólios):** **`+11.12 pp`** (`19.23%` vs. `10.30%`); retirar o Caderno `T` reduz o efeito global para **`+5.94 pp`**.

---

## 2. Dupla Dissociação entre Mão e Função
1. **Eixo do Escriba (efeito de fim de parágrafo `P_cont − P_end` dependente da Mão):**
   * **`H1`** (`112` fólios): **`+0.66 pp`** (`13.36%` vs. `13.22%`) — nulo.
   * **`H2`** (`46` fólios): **`+11.69 pp`** (`15.95%` vs. `6.79%`).
   * **`H3`** (`31` fólios): **`+21.01 pp`** (`30.49%` vs. `8.50%`).
   * **`H4`** (`9` fólios): **`-1.38 pp`** (`23.81%` vs. `23.08%`) — nulo.
   * **`H5`** (`7` fólios, Currier B): **`+0.74 pp`** (`24.36%` vs. `25.00%`) — nulo.
   * *Bootstrap* por caderno (`1 000` reamostragens): **`H3 − H1 = +22.00 pp`** (`IC95% [+13.50, +33.28]`, `p < 0.001`); **`H2 − H1 = +11.87 pp`** (`IC95% [+1.11, +27.52]`, `p = 0.013`).
2. **Eixo Funcional (supressão transversal em Rótulos e Diagramas):**
   * Global (`m/g %`): `P_cont` (**`19.23%`**) > `C_ring` (`11.11%`) ≈ `P_end` (`10.30%`) ≈ `R_radial` (`9.86%`) > **`L_label` (`6.70%`)**.
   * Dentro de cada mão: `H1` (`13.36% → 8.55%` em rótulos), `H2` (`15.95% → 0.00%`), `H4` (`23.81% → 8.06% C / 10.14% R / 10.83% L`), `H5` (`24.36% → 1.96%`).

---

## 3. Contrastes Visuais de `H1`, `H2` e `H3` (*Bootstrap* por Caderno e `H2` sem `m/g`)
Calibração conjunta EVA + Visual (`500` livros simulados, `5` cenários incluindo `S4_visual_only_no_eva`): **`98%–100%`** de exatidão ([`mod8b_audit.json`](../results/mod8b_audit.json)).

* **Fim de linha larga (`≥85%`) vs. interior (`148` fólios de prosa pura, sem filtro `0.55–1.45`):**
  * **`H1`** (`n=87`, `9` cadernos): `d_bh = +1.342 px` (IC caderno `[+0.424, +2.146]`, `p = 0.004`); `d_bw = -0.344 px` (`p = 0.600`).
  * **`H2`** (`n=28`, `5` cadernos): `d_bh = +1.462 px` (IC caderno `[+0.582, +2.049]`, `p = 0.000`); `d_aspect = -0.192` (`[-0.310, -0.081]`).
  * **`H3`** (`n=26`, `3` cadernos): `d_bw = -3.573 px`, `d_aspect = -0.410`, mas no *bootstrap* por caderno o IC cruza zero (`[-3.921, +2.141]`, `p = 0.066`) porque `22/26` fólios estão em `Q=T` (`drop_Q_T` reduz `d_bw` para `-1.660 px`).
* **Contraste emparelhado `Linha Larga − Linha Curta`:**
  * **`H1`** (`n=32`, `9` cadernos): **`d_bh = +0.559 px`** (IC `[-0.849, +2.150]`, `p = 0.444`) — nulo.
  * **`H2`** (`n=14`, `5` cadernos): **`d_bh = +3.334 px`** (IC **`[+1.704, +5.351]`**, `p = 0.000`); sobrevive em `LOQO` ao retirar qualquer dos `5` cadernos (`+2.398` a `+4.032 px`).
* **`H2` sem `m/g` ([`mod8c`](../results/mod8c_confirmatory_two_tests.json), [`mod8e`](../results/mod8e_direct_physical_checks.json)):**
  * Nos `14` fólios emparelhados, o salto mantém-se na **mediana** (**`+3.411 px`**, IC `[+0.069, +6.437]`, `p = 0.046`), o que não pode ser explicado por `15.95%` de linhas `m/g` (`corr = 0.289`).
  * Nos `5` fólios de `H2` alinhados por DP (`r >= 0.65`), `non-m/g` largas (`n=38`, `+1.479 px`) igualam `m/g` largas (`n=8`, `+1.419 px`) e os `2` fólios emparelhados (`f39v`, `f46r`) são positivos (`+1.637 px`), embora apenas com `n=3` linhas curtas.

---

## 4. `H3` fora de `Q=T`
* **`H3` dentro de `Q=T` (`22` fólios):** `30.64%` (`n=767`) vs. `9.19%` (`n=272`) → **`+20.38 pp`** (`21/22` fólios positivos).
* **`H3` fora de `Q=T` (`9` fólios em `Q=H, Q=Q`):** `29.60%` (`n=125`) vs. **`0.00%`** (`0/22` fins de parágrafo) → **`+27.93 pp`** (`8/9` fólios positivos).
* A assimetria `m/g` de `H3` **sobrevive integralmente fora do Caderno `T`**.

---

## 5. Espaço Livre Acima: *Proxy* vs. Replicação Física (`±60 px @ 2000 px`)

| Grupo | *Proxy* (`≤4` vs. `≥7` palavras na linha ant.) | Replicação física (`±60 px @ 2000 px`, `41` fólios DP) |
| :--- | :--- | :--- |
| **`H1`** | `33.0%` vs. `34.2%` → **`-1.2 pp`** (`50` / `33` linhas) | `37.1%` vs. `44.4%` → **`+7.3 pp`** (`32` fólios, `n=9` abertos) |
| **`H2`** | `43.9%` vs. `27.6%` → **`+16.3 pp`** (`24` / `49` linhas) | `40.0%` vs. `33.3%` → `-6.7 pp` (`5` fólios, **`n=3` abertos — subamostrado**) |
| **`H3` em `Q=T`** | `32.6%` vs. `19.6%` → **`+13.0 pp`** (`38` / `131` linhas) | `20.7%` vs. `44.4%` → **`+23.7 pp`** (`2` fólios, `23` linhas `<%>`) |
| **`H3` fora de `Q=T`** | `35.0%` vs. `25.0%` → **`+10.0 pp`** (`4` / `4` linhas) | `55.6%` vs. `100.0%` → `+44.4 pp` (`2` fólios, **`n=1` aberto — subamostrado**) |

---

## 6. Limitações de Alinhamento, Segmentação e Tamanho Amostral
1. **Alinhamento DP (`r >= 0.65`):** reteve `41` fólios (`32` `H1`, `5` `H2`, `2` `H3_in_QT`, `2` `H3_out_QT`), deixando subamostrados `H2` linhas curtas sem `m/g` (`n=3`), `H2` sítios abertos (`n=3`) e `H3_out_QT` sítios abertos (`n=1`).
2. **Segmentação visual (`mod3f1`):** os componentes (`seg_conf >= 0.75`) apresentam rácio mediano de `0.863` componentes/carácter EVA em `144/148` fólios — compatibilidade aproximada de contagens, **não** correspondência exata 1:1 com glifos (coexistem fusões e fragmentações).
3. **Dependência parcial da transcrição na seleção:** as características visuais são extraídas com `0%` EVA, mas a seleção de prosa pura (`true_class == 0`) e o filtro de alinhamento usam metadados de `ZL3b`.
4. **Concentração de `H3` em `Q=T`:** como `22/26` fólios visuais de `H3` estão em `Q=T`, o estreitamento horizontal (`-3.573 px`) cruza zero no *bootstrap* por `3` cadernos (`p = 0.066`).
