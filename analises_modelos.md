# Análises de Modelos — Detetor de EPI

**Ficheiro:** `analises_modelos.md`  
**Propósito:** Diário de desenvolvimento e análise comparativa dos três modelos treinados. Regista métricas, observações qualitativas, modos de falha identificados e as alterações feitas ao dataset e ao código entre iterações. 

Arquitetura base: **YOLOv8s** | Classes: bare-hand, cutter, drill, glasses, glove, hammer, helmet, person, vest

---

## Índice de Treinos

| ID | Ficheiro do modelo | Dataset | Data | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| [Treino 1](#treino-1) | `primeiro_modelo.pt` | ppe-detector-9 | 2026-05-07 | 0.803 | 0.533 |
| [Treino 2](#treino-2) | `segundo_modelo.pt` | ppe-detector-10 | — | 0.814 | 0.566 |
| [Treino 3](#treino-3) | `terceiro_modelo.pt` | ppe-detector-11 | 2026-05-09 | 0.798 | 0.565 |

---

## Treino 1

**Ficheiro:** `modelos/epi-detector-v1/primeiro_modelo.pt`  
**Dataset:** `ppe-detector-9`  
**Epochs:** 50 | **Batch:** 8 | **Imagem:** 640×640 | **Tempo:** ~42 min

### Métricas Finais (Epoch 50)

| Precision | Recall | mAP@50 | mAP@50-95 | F1 (pico) |
|---|---|---|---|---|
| 0.871 | 0.739 | 0.803 | 0.533 | 0.79 @ conf 0.565 |

### Losses de Validação

| val/box_loss | val/cls_loss | val/dfl_loss |
|---|---|---|
| 1.120 | 0.882 | 1.484 |

### Desempenho por Classe (mAP@0.5)

| Classe | mAP@0.5 | Diagonal (Conf. Matrix) |
|---|---|---|
| bare-hand | 0.496 | 0.41 |
| cutter | 0.938 | 0.94 |
| drill | 0.811 | 0.79 |
| glasses | 0.798 | 0.84 |
| glove | 0.501 | 0.43 |
| hammer | 0.841 | 0.72 |
| helmet | 0.925 | 0.91 |
| person | 0.948 | 0.92 |
| vest | 0.965 | 0.93 |
| **All classes** | **0.802** | — |

### Notas
- Modelo inicial. Bom desempenho em cutter, helmet, person e vest.
- Classes mais fracas: bare-hand (0.496) e glove (0.501) — objetos pequenos e com grande variabilidade visual.

---

## Treino 2

**Ficheiro:** `modelos/epi-detector-v2/segundo_modelo.pt`  
**Dataset:** `ppe-detector-10`  
**Epochs:** 50 | **Batch:** 8 | **Imagem:** 640×640 | **Tempo:** ~64 min (+53% vs Treino 1 — dataset maior)

### Métricas Finais (Epoch 50)

| Precision | Recall | mAP@50 | mAP@50-95 | F1 (pico) |
|---|---|---|---|---|
| 0.867 | 0.764 | 0.814 | 0.566 | 0.80 @ conf 0.420 |

### Losses de Validação

| val/box_loss | val/cls_loss | val/dfl_loss |
|---|---|---|
| 1.026 | 0.818 | 1.388 |

### Desempenho por Classe (mAP@0.5)

| Classe | mAP@0.5 | Diagonal (Conf. Matrix) |
|---|---|---|
| bare-hand | 0.522 | 0.47 |
| cutter | 0.952 | 0.95 |
| drill | 0.864 | 0.81 |
| glasses | 0.861 | 0.88 |
| glove | 0.495 | 0.50 |
| hammer | 0.844 | 0.75 |
| helmet | 0.923 | 0.91 |
| person | 0.944 | 0.94 |
| vest | 0.916 | 0.82 |
| **All classes** | **0.813** | — |

### Notas
- Dataset v10 maior explica o tempo de treino superior e a melhor generalização (todas as val losses são mais baixas).
- Melhoras relevantes em drill (+5.3pp), glasses (+6.3pp) e glove (+7pp na matriz de confusão).
- **Regressão no vest**: -4.9pp na PR curve, -11pp na matriz de confusão. Possível causa: dataset v10 com exemplos de colete mais difíceis
- Threshold ótimo mais baixo (0.42 vs 0.57), em produção, usar confiança mais baixa para maximizar recall.

---

## Comparação Treino 1 vs Treino 2

| Métrica | Treino 1 | Treino 2 | Delta |
|---|---|---|---|
| Precision | 0.871 | 0.867 | -0.004 |
| Recall | 0.739 | 0.764 | **+0.025** |
| mAP@50 | 0.803 | 0.814 | **+0.011** |
| mAP@50-95 | 0.533 | 0.566 | **+0.033** |
| F1 (pico) | 0.79 | 0.80 | +0.01 |
| val/box_loss | 1.120 | 1.026 | -0.094 |
| val/cls_loss | 0.882 | 0.818 | -0.064 |
| val/dfl_loss | 1.484 | 1.388 | -0.096 |

### Delta por Classe (mAP@0.5, T2 − T1)

| Classe | Delta | Tendência |
|---|---|---|
| drill | +0.053 | melhora |
| glasses | +0.063 | melhora |
| bare-hand | +0.026 | melhora |
| cutter | +0.014 | melhora |
| hammer | +0.003 | melhora |
| helmet | -0.002 | estável |
| person | -0.004 | estável |
| glove | -0.006 | estável |
| vest | **-0.049** | **regride** |

### Conclusão
O **Treino 2 é o modelo superior** — melhor mAP global, melhor recall e melhor generalização.  
Ponto de atenção: investigar a regressão no vest antes de avançar para o próximo treino.  
**Modelo recomendado para produção:** `segundo_modelo.pt`

---

## Treino 3

**Ficheiro:** `modelos/epi-detector-v3/terceiro_modelo.pt`  
**Dataset:** `ppe-detector-11`  
**Epochs:** 50 | **Batch:** 8 | **Imagem:** 640×640 | **Tempo:** ~106 min (+66% vs Treino 2 — dataset maior)

### Métricas do Melhor Epoch de Validação (Epoch 43)

| Precision | Recall | mAP@50 | mAP@50-95 | F1 (pico) |
|---|---|---|---|---|
| 0.854 | 0.739 | 0.798 | 0.565 | 0.78 @ conf 0.515 |

### Losses de Validação (Epoch 43)

| val/box_loss | val/cls_loss | val/dfl_loss |
|---|---|---|
| 1.040 | 0.854 | 1.383 |

### Desempenho por Classe — Diagonal da Matriz de Confusão (Validação)

| Classe | Diagonal | Fuga principal |
|---|---|---|
| bare-hand | 0.50 | 47% → background |
| cutter | 0.90 | 15% → background |
| drill | 0.85 | 15% → background |
| glasses | **0.92** | 8% → background |
| glove | 0.50 | 50% → background |
| hammer | 0.67 | 27% → background; 3% → bare-hand; 3% → cutter |
| helmet | **0.93** | 7% → background |
| person | **0.94** | 6% → background |
| vest | 0.80 | 20% → background |

### Desempenho por Classe — Conjunto de Teste (ppe-detector-11, `eval.json`)

| Classe | mAP@0.5 | vs T1 | vs T2 |
|---|---|---|---|
| bare-hand | **0.542** | +0.120 | +0.091 |
| cutter | **0.788** | +0.015 | +0.030 |
| drill | **0.849** | +0.035 | +0.051 |
| glasses | 0.705 | -0.090 | -0.067 |
| glove | 0.204 | -0.032 | +0.099 |
| hammer | 0.776 | -0.067 | +0.042 |
| helmet | 0.843 | -0.037 | -0.018 |
| person | **0.859** | +0.011 | +0.025 |
| vest | 0.846 | -0.038 | -0.030 |
| **All classes** | **0.713** | -0.009 | +0.025 |

**Métricas globais no teste:** Precision=0.759 | Recall=0.650 | mAP@50=0.713 | mAP@50-95=0.473

### Notas
- **bare-hand melhorou progressivamente** (T1=0.41→T2=0.47→T3=0.50 diagonal; **0.542** no teste): maior dataset ajudou a distinguir mãos expostas — melhor das 3 versões.
- **glasses excelente na validação (0.92) mas cai no teste (0.705)**: diferença de distribuição entre val e test no v11 — exemplos de teste mais desafiantes.
- **Hammer com novas confusões**: 3% das instâncias confundidas com bare-hand e 3% com cutter — problema novo em T3, possivelmente por exemplos de martelo com cabo parcialmente visível em ambas as classes.
- **Glove continua problemático** (0.204 no teste): a diagonal de validação (0.50) não reflete a dificuldade real; o v11 tem exemplos de luva mais variados que mascaram o problema.
- **Vest em declínio progressivo** (T1=0.93→T2=0.82→T3=0.80 diagonal): tendência de regressão ao longo dos datasets — possível deriva de anotações.
- **val_dfl_loss mais baixa das 3 versões** (1.383): modelo aprende melhor a localização dos bounding boxes com dataset maior.

---

## Comparação Treino 1 vs Treino 2 vs Treino 3

### Métricas de Validação (cada modelo no seu próprio dataset de validação)

| Métrica | Treino 1 | Treino 2 | Treino 3 |
|---|---|---|---|
| Precision | 0.871 | 0.867 | 0.854 |
| Recall | 0.739 | 0.764 | 0.739 |
| mAP@50 | 0.803 | **0.814** | 0.798 |
| mAP@50-95 | 0.533 | **0.566** | 0.565 |
| F1 (pico) | 0.79 @ 0.565 | **0.80** @ 0.420 | 0.78 @ 0.515 |
| val/box_loss | 1.120 | 1.026 | 1.040 |
| val/cls_loss | 0.882 | 0.818 | 0.854 |
| val/dfl_loss | 1.484 | 1.388 | **1.383** |
| Dataset | v9 (~872) | v10 (~893) | v11 (~1 056) |
| Tempo treino | ~42 min | ~64 min | ~106 min |

### Métricas no Conjunto de Teste Comum (ppe-detector-11, `eval.json`)

Todos os modelos avaliados no mesmo conjunto de teste para comparação direta de capacidade de generalização.

| Métrica | Treino 1 | Treino 2 | Treino 3 |
|---|---|---|---|
| mAP@50 | **0.722** | 0.688 | 0.713 |
| mAP@50-95 | **0.495** | 0.462 | 0.473 |
| Precision | **0.778** | 0.761 | 0.759 |
| Recall | **0.683** | 0.614 | 0.650 |

### Por Classe — mAP@0.5 no Teste Comum (ppe-detector-11)

| Classe | T1 | T2 | T3 | Melhor |
|---|---|---|---|---|
| bare-hand | 0.422 | 0.451 | **0.542** | T3 |
| cutter | 0.773 | 0.758 | **0.788** | T3 |
| drill | 0.814 | 0.798 | **0.849** | T3 |
| glasses | **0.795** | 0.772 | 0.705 | T1 |
| glove | **0.236** | 0.105 | 0.204 | T1 |
| hammer | **0.843** | 0.734 | 0.776 | T1 |
| helmet | **0.880** | 0.861 | 0.843 | T1 |
| person | 0.848 | 0.834 | **0.859** | T3 |
| vest | **0.884** | 0.876 | 0.846 | T1 |

### Diagonal da Matriz de Confusão (Validação)

| Classe | T1 | T2 | T3 | Melhor |
|---|---|---|---|---|
| bare-hand | 0.41 | 0.47 | **0.50** | T3 |
| cutter | 0.94 | **0.95** | 0.90 | T2 |
| drill | 0.79 | 0.81 | **0.85** | T3 |
| glasses | 0.84 | 0.88 | **0.92** | T3 |
| glove | 0.43 | **0.50** | **0.50** | T2=T3 |
| hammer | 0.72 | **0.75** | 0.67 | T2 |
| helmet | 0.91 | 0.91 | **0.93** | T3 |
| person | 0.92 | **0.94** | **0.94** | T2=T3 |
| vest | **0.93** | 0.82 | 0.80 | T1 |

### Conclusões

- **Melhor mAP@50 no teste comum: T1 (0.722)** — modelo treinado no dataset mais pequeno generaliza melhor para o conjunto de teste final. Sugere que v9 tinha distribuição mais próxima do v11 test, ou que o modelo mais simples tem menos overfitting.
- **T3 lidera em 5/9 classes** no teste (bare-hand, cutter, drill, person; recupera glove face a T2): dataset maior beneficiou as classes com mais variabilidade.
- **T1 lidera em 4/9 classes** (glasses, glove, hammer, helmet, vest): dataset v9 mais focado produziu representações mais limpas para estas classes.
- **Glove** — classe mais difícil em todos os modelos (mAP@50 ≤ 0.24 no teste). Requer mais dados com luvas em posições e condições diversas.
- **Vest em declínio progressivo** ao longo dos datasets: possível deriva de anotações entre v9→v10→v11.
- **Para produção:** T3 para ambientes com maior variabilidade de mãos/ferramentas; T1 para ambientes controlados com ênfase em vest/helmet/glasses.

---

## Análise por Caso de Uso e Recomendação de Modelo

### O que importa para este sistema

O sistema verifica conformidade de segurança com base na ferramenta ativa do trabalhador. A cadeia de decisão é:

1. **Ferramenta detetada** → determina quais EPIs são obrigatórios
2. **`bare-hand` detetada** → confirma ausência de luva → alerta de incumprimento
3. **`glove` detetada** → confirma presença de luva → sem alerta de mão

Por isso, **`bare-hand` é a classe mais crítica para segurança**: uma falsa negativa significa que o sistema vê a pessoa, vê a ferramenta, mas não deteta a mão exposta — classifica erroneamente como "sem informação" em vez de "não conforme". As classes de EPI estático (helmet, vest, glasses) são importantes mas têm maior tolerância, pois são visíveis, grandes e estáticas na imagem.

### Qual o melhor modelo por critério

| Critério | Melhor | Valores (teste comum) |
|---|---|---|
| mAP@50 global — validação no próprio dataset | **v2** | 0.814 vs 0.803/0.798 |
| mAP@50 global — teste comum (ppe-detector-11) | **v1** | 0.722 vs 0.713/0.688 |
| `bare-hand` — classe mais crítica para segurança | **v3** | 0.542 vs 0.451/0.422 |
| `glove` | **v1** | 0.236 — v2 colapsa a 0.105 |
| Ferramentas elétricas (`drill`, `cutter`) | **v3** | 0.849/0.788 — melhor nas duas |
| `hammer` | **v1** | 0.843 vs 0.776/0.734 |
| EPIs estáticos (`helmet`, `vest`, `glasses`) | **v1** | Melhor nas três |
| Generalização (menor queda validação→teste) | **v1** | — |

### Por que o v2 não é recomendado para produção

Apesar de ter o melhor mAP@50 de validação (0.814), o v2 **colapsa na classe `glove` no teste** (0.105 vs 0.236 em v1 e 0.204 em v3). Em produção, o modelo raramente deteta luvas, torna impossível a verificação positiva de conformidade. Este colapso **não é visível na validação** (diagonal 0.50 na confusão matrix) — é um caso de overfitting ao conjunto de validação do ppe-detector-10 que só se revela num conjunto de teste independente.

### Recomendação principal: v3 para monitorização de segurança

**O v3 é o modelo mais adequado para o propósito deste sistema.**

**Argumento principal — `bare-hand`:**
- v3 deteta mãos expostas com mAP@50=0.542 no teste (+12pp vs v1, +9pp vs v2)
- A progressão é consistente em validação e teste: T1=0.41 → T2=0.47 → T3=0.50 (diagonal); T1=0.422 → T2=0.451 → T3=0.542 (teste)
- Falhar `bare-hand` é o erro mais grave do sistema — passa um trabalhador desprotegido como "sem informação"

**Argumento secundário — ferramentas elétricas:**
- v3 tem o melhor `drill` (0.849) e `cutter` (0.788) — precisamente as ferramentas que impõem mais EPIs obrigatórios
- Não detetar a ferramenta impede *toda* a verificação de conformidade para esse trabalhador

### Tabela de decisão

| Prioridade | Modelo recomendado |
|---|---|
| Segurança de mãos — detetar mão exposta + ferramentas elétricas | **v3** |
| Conformidade de EPIs estáticos (capacete, colete, óculos) | **v1** |
| Ambiente controlado, máxima precisão de validação | **v2** (glove fraco em produção) |
| Demonstração com comparação entre modelos | ciclar com tecla `S` |

---

## Observações em Produção (Teste em Tempo Real)

### Luvas e Mãos

Os três modelos têm dificuldade com luvas e mãos em posições incomuns ou fundo complexo. Comparação em condições reais:

- **v3** tem a melhor deteção de `bare-hand` (0.542 no teste; diagonal 0.50) — progressão clara ao longo dos três treinos (T1=0.41 → T2=0.47 → T3=0.50).
- **v2** melhora `glove` na diagonal de validação (+7pp vs v1) mas **colapsa no conjunto de teste** (0.105) — pouco fiável para verificação de luvas em ambientes reais.
- **v1** tem o melhor `glove` no teste (0.236) apesar da menor diagonal de validação (0.43).

### Ferramentas: Limitações Identificadas

Apesar de as métricas de validação do v2 serem boas para `cutter` (0.95) e `drill` (0.81), em condições reais estas ferramentas **não são detetadas de forma fiável** quando seguradas junto ao corpo. O v3 melhora `drill` (0.849 no teste) e `cutter` (0.788), mas o problema de deteção em oclusão parcial é estrutural — requer mais dados de treino nessas condições (ferramentas à frente do peito/tronco).

O `hammer` tem melhor comportamento geral, com v1 a liderar no teste (0.843). Em v3 surgem confusões novas com `bare-hand` e `cutter` (3% cada na matriz de confusão de validação) que podem causar falsos positivos ocasionais em produção.

---

## Experiências de Ajuste em `epi_detector.py`

### 1. Threshold de Confiança por Classe

**Situação inicial:** `TOOL_CONF = 0.25` estava definido no código mas **nunca era aplicado** — o `model.predict()` usava sempre o threshold global (`DEFAULT_CONF = 0.40`) para todas as classes, incluindo ferramentas.

**Alteração feita:** O predict passa agora a correr com `conf=min(CONF, TOOL_CONF)` para garantir que o YOLO não descarta ferramentas antes do filtro por classe. Após o predict, aplica-se um filtro por classe:
- Ferramentas (`hammer`, `drill`, `cutter`): threshold `TOOL_CONF = 0.30`
- Todos os outros objetos (EPI, person): threshold `CONF` (0.40 por defeito)

**Resultado esperado:** Mais deteções de ferramentas em condições de baixa confiança, sem aumentar falsos positivos nos EPIs.

---

### 2. Associação de Ferramentas Abaixo da Cintura

**Situação inicial:** A função `assoc()` usava `pin(*ctr(bbox), exp)` para todos os objetos — verificava se o **centro** da deteção estava dentro de uma caixa expandida em torno da pessoa (`pb[3]+300` abaixo, `±180` nos lados). Funcionava bem para objetos ao nível do tronco, mas uma ferramenta segurada ao nível da cintura ou mais abaixo podia ter o seu centro fora da caixa expandida, especialmente se a bounding box da pessoa não incluísse os membros inferiores.

Adicionalmente, `active_tool()` tinha um fallback que procurava a ferramenta mais próxima em todo o frame — mas esse fallback nunca era acionado porque `compliance()` não lhe passava `all_dets`.

**Testes confirmaram o problema:** Com o martelo levantado acima da cintura, o sistema reconhecia-o corretamente. Com o martelo ao nível da cintura ou mais abaixo, não havia reconhecimento, confirmando que o YOLO detetava a ferramenta mas a associação falhava.

**Alterações feitas:**

1. **`assoc()`** — para ferramentas, a associação passou a ser feita apenas por **alinhamento horizontal** (`pb[0]-180 <= cx <= pb[2]+180`), sem qualquer restrição vertical. Para EPI e outros objetos, mantém-se o comportamento anterior com `pin`.

2. **`compliance()`** — passou a receber `all_dets` e a passá-lo a `active_tool()`, ativando o fallback de pesquisa global no frame como segunda linha de defesa (útil quando a ferramenta está fora do alinhamento horizontal da pessoa).

**Resultado esperado:** Ferramentas seguradas ao nível da cintura, pernas ou junto ao corpo são corretamente associadas à pessoa, independentemente da sua posição vertical.

---

### 3. Segundo Passe de Inferência em Crop da Pessoa

**Problema identificado:** Mesmo após as correções de threshold e associação, as ferramentas **só eram reconhecidas quando levantadas no ar** (acima do peito). Quando seguradas junto ao corpo (peito para baixo), não havia deteção. Isto não é um problema de associação — é um problema de deteção: quando a ferramenta está junto ao corpo, está parcialmente ocultada, o fundo é a roupa da pessoa, e a confiança gerada pelo modelo cai abaixo de qualquer threshold razoável.

**Limitação de fundo:** O dataset de treino provavelmente não representa bem ferramentas parcialmente ocultadas ou seguradas em posição natural junto ao corpo. Este é um problema que só pode ser totalmente resolvido com mais dados de treino nessas condições.

**Solução a nível de código:** Adição de um segundo passe de inferência focado na região de cada pessoa detetada:

- Quando o frame completo não produz nenhuma deteção de ferramenta, o sistema recorta o bounding box de cada pessoa (com 80px de padding) e corre uma nova inferência YOLO sobre esse crop.
- Nesse crop, a ferramenta ocupa uma proporção muito maior dos 640×640 de input do modelo, o que aumenta a probabilidade de deteção em situações de oclusão parcial.
- O threshold neste segundo passe é `TOOL_CROP_CONF = 0.20`, mais agressivo que o passe principal (`TOOL_CONF = 0.30`).
- O segundo passe **só corre quando não há ferramentas no passe principal**, pelo que o custo de performance é nulo nos frames em que a ferramenta já foi detetada normalmente.
- Os valores finais de threshold após todos os ajustes: `DEFAULT_CONF = 0.40` (EPI/person), `TOOL_CONF = 0.30` (ferramentas no passe principal), `TOOL_CROP_CONF = 0.20` (ferramentas no passe de crop).

**Resultado esperado:** Ferramentas seguradas junto ao corpo, ao nível do peito ou abaixo, passam a ser detetadas através do crop mesmo quando o passe no frame completo falha.

---

### 4. Ferramenta à Frente do Peito / Tronco Não Reconhecida

**Problema identificado após a secção 3:** Mesmo com o segundo passe de crop, as ferramentas só eram reconhecidas nas laterais da bounding box da pessoa. Quando o martelo era segurado **à frente do peito ou tronco**, continuava sem ser detetado. A causa é que nessa posição a ferramenta se confunde com o fundo (a roupa da pessoa), e o contraste local é demasiado baixo para o modelo gerar uma confiança acima de qualquer threshold razoável.

**Limitação de fundo (reforço):** Este é um problema de distribuição do dataset — o modelo foi treinado predominantemente com ferramentas em posição levantada ou isoladas do corpo, não com ferramentas em contacto ou sobrepostas com o tronco. Sem dados de treino nessas condições, a solução a nível de código tem um teto.

**Alterações feitas:**

1. **`TOOL_CROP_CONF` ajustado para 0.20** (explorado 0.15 → 0.10 → 0.20 final) — o valor final equilibra recall e falsos positivos no passe de crop.

2. **CLAHE no crop antes da inferência** — antes de passar o crop ao YOLO, aplica-se *Contrast Limited Adaptive Histogram Equalization* (CLAHE) no canal L do espaço LAB. Isto aumenta o contraste local dentro do crop, tornando a ferramenta mais distinta da roupa mesmo quando as cores são semelhantes. Parâmetros: `clipLimit=3.0`, `tileGridSize=(8×8)`.

**Valores finais de threshold após todos os ajustes:**

| Variável | Valor | Onde se aplica |
|---|---|---|
| `DEFAULT_CONF` | 0.40 | EPI e person no passe principal |
| `TOOL_CONF` | 0.30 | Ferramentas no passe principal |
| `TOOL_CROP_CONF` | 0.20 | Ferramentas no passe de crop (com CLAHE) |

**Conclusão sobre limitações de código:** A deteção de ferramentas junto ao tronco é fundamentalmente um problema de dados de treino. As técnicas de código (threshold baixo, crop, CLAHE) aproximam-nos do limite do que o modelo atual consegue fazer. Para resolver completamente, o próximo dataset deve incluir exemplos anotados de ferramentas seguradas à frente do peito, parcialmente ocultadas pelo corpo do trabalhador.

---

### 5. Zona de Associação de Ferramentas com Margem Fixa

**Problema identificado:** O sistema só associava ferramentas à pessoa quando o centro do bounding box da ferramenta estava dentro de ±180px do bounding box da pessoa no eixo X. Com margem fixa, um trabalhador próximo da câmara (bbox larga, e.g. 400px) que estendesse o braço lateralmente facilmente colocava a ferramenta fora dessa zona — a ferramenta era detetada pelo modelo mas não era atribuída à pessoa, resultando em "Sem ferramenta" mesmo com ela na mão.

**Causa raiz:** A margem de 180px é adequada para pessoas a média distância, mas não escala com a distância à câmara. Uma pessoa mais próxima tem um bbox maior (braço = mais píxeis), mas a margem mantinha-se constante.

**Alteração feita em `assoc()`:**

```python
# Antes — margem horizontal fixa, sem restrição vertical
if pb[0]-180 <= cx <= pb[2]+180:
    result.append(d)

# Depois — margem proporcional ao tamanho da pessoa
mx = max(pw * 0.85, 180)   # ~85% da largura da pessoa em cada lado
my = max(ph * 0.55, 120)   # 55% da altura em cima/baixo (braço levantado ou baixo)
if tool_zone[0] <= cx <= tool_zone[2] and tool_zone[1] <= cy <= tool_zone[3]:
    result.append(d)
```

A zona para EPI (helmet, vest, glasses, glove) mantém-se inalterada, colada ao corpo da pessoa.

**Resultado esperado:** Ferramenta reconhecida independentemente da distância à câmara, incluindo braço estendido lateralmente, ferramenta levantada acima da cabeça, ou ferramenta baixa junto às pernas.

**Limitação remanescente:** Em cenários com múltiplas pessoas próximas (< 1 metro), a zona proporcional pode associar a ferramenta de uma pessoa à outra. Aceitável no contexto de postos de trabalho individuais (câmara fixa por posto).

---

### 6. Segundo Passe de Crop por Pessoa Sem Ferramenta Associada

**Problema identificado:** O segundo passe de inferência em crop (secção 3) só corria quando **nenhuma ferramenta era detetada em todo o frame**. Se outra ferramenta estava visível no fundo (numa bancada, prateleira ou com outro trabalhador), o segundo passe não corria — e o trabalhador que segurava a ferramenta próximo ao corpo ficava sem deteção, mesmo que o crop pudesse detectar a ferramenta.

**Alteração feita no ciclo principal:**

```python
# Antes — crop só quando nenhuma ferramenta no frame inteiro
if persons and not any(d["class"] in TOOL_CLASSES for d in dets):
    crop_tools = detect_tools_in_crops(frame, model, persons)

# Depois — crop por cada pessoa que não tem ferramenta na sua zona
persons_no_tool = [p for p in persons
                   if not any(d["class"] in TOOL_CLASSES
                              for d in assoc(p["bbox"], dets))]
if persons_no_tool:
    crop_tools = detect_tools_in_crops(frame, model, persons_no_tool)
```

**Resultado esperado:** O crop corre especificamente para as pessoas sem ferramenta associada, mesmo que o modelo tenha detetado outras ferramentas visíveis no frame. Custo de performance: proporcional ao número de pessoas sem ferramenta, não ao estado global do frame.

**Limitação:** Aumenta levemente o tempo de processamento quando há múltiplas pessoas, pois pode correr crop em mais do que uma pessoa por frame.
