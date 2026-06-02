# Model Card - EPI Detector (v2.0)

## 1. Overview
- **Goal:** Detetar automaticamente Equipamentos de Proteção Individual (EPI) em ambiente industrial e verificar conformidade com os requisitos de segurança associados à ferramenta em uso pelo trabalhador. Versão melhorada com foco na distinção entre luvas e mãos expostas.
- **Task:** Object Detection
- **Classes:** bare-hand, cutter, drill, glasses, glove, hammer, helmet, person, vest
- **Intended users:** Supervisores de segurança, operadores de linha, sistemas de monitorização automatizada de conformidade

## 2. Intended Use and Scope
- **Intended environment:** Interior industrial com iluminação artificial controlada, câmara fixa instalada no posto de trabalho.
- **Assumptions:** Câmara fixa a 1–4 metros de distância, pessoa visível pelo menos a 30% do corpo, iluminação de interior (sem contraluz direto), resolução mínima de 640×480.
- **Out-of-scope uses:** Identificação biométrica de pessoas, deteção noturna ou em ambientes com iluminação muito reduzida, deteção de EPI com dano severo (capacete partido, colete rasgado), ambientes exteriores com variações de luz extremas.

## 3. Training Data
- **Data source:** Dataset público anotado manualmente pela equipa através da plataforma Roboflow. Dataset v10 (versão expandida do v9) com foco em luvas pretas e maior diversidade de instâncias glove/bare-hand para melhorar a distinção entre as duas classes.
- **Dataset size:** ~2 140 imagens (ppe-detector-10): train ~1 872, val ~134, test ~134. Augmentacao 3x no treino (vs 2x no v9); tempo de treino +53% vs v1.
- **Class distribution:** 9 classes, dataset v10 inclui mais exemplos de glove (especialmente luvas pretas) e bare-hand para reduzir confusão entre estas classes.
- **Labeling guidelines:** Bounding boxes cobrem a extensão visível do objeto; EPI parcialmente visível é anotado se >30% visível; bare-hand anotada como ausência de luva; glove anotada por proximidade à mão. Dataset v10 aplica critérios mais rigorosos para distinguir glove de bare-hand.
- **Augmentations:** Roboflow: flip horizontal, brightness ±25%, blur até 1.5px, noise 1%. YOLOv8: HSV (h=0.015, s=0.7, v=0.4), mosaic=1.0, flipLR=0.5, erasing=0.4, randaugment.

## 4. Evaluation

### Métricas de validação (split val do ppe-detector-10, durante treino)

- **Val set description:** Split de validação do ppe-detector-10, separado antes do treino.

| Métrica | Valor |
|---|---|
| mAP@0.5 | 0.814 |
| mAP@0.5:0.95 | 0.566 |
| Precision | 0.867 |
| Recall | 0.764 |
| F1 (pico) | 0.80 @ conf 0.420 |

**Por classe (mAP@0.5, validação):**

| Classe | mAP@0.5 | vs v1 (val) |
|---|---|---|
| bare-hand | 0.522 | +0.026 |
| cutter | 0.952 | +0.014 |
| drill | 0.864 | +0.053 |
| glasses | 0.861 | +0.063 |
| glove | 0.495 | -0.006 |
| hammer | 0.844 | +0.003 |
| helmet | 0.923 | -0.002 |
| person | 0.944 | -0.004 |
| vest | 0.916 | **-0.049** |

### Métricas no conjunto de teste comum (ppe-detector-11 test, via `eval.json`)

- **Test set description:** 134 imagens do split test do ppe-detector-11, conjunto de teste comum aos 3 modelos, gerado por `gerar_eval.py`.

| Métrica | Valor |
|---|---|
| mAP@0.5 | 0.688 |
| mAP@0.5:0.95 | 0.462 |
| Precision | 0.761 |
| Recall | 0.614 |

**Por classe (mAP@0.5, teste comum):**

| Classe | mAP@0.5 | vs v1 (teste) |
|---|---|---|
| bare-hand | 0.451 | +0.029 |
| cutter | 0.758 | -0.015 |
| drill | 0.798 | -0.016 |
| glasses | 0.772 | -0.023 |
| glove | **0.105** | **-0.131** |
| hammer | 0.734 | -0.109 |
| helmet | 0.861 | -0.019 |
| person | 0.834 | -0.014 |
| vest | 0.876 | -0.008 |

- **Qualitative analysis:** As melhorias de validação (+5.3pp drill, +6.3pp glasses) não generalizam para o teste comum; o modelo apresenta overfit ao domínio do v10. O colapso de glove (0.105 no teste vs 0.495 na validação) é a principal fraqueza: o dataset v10 provavelmente incluiu exemplos de luvas fáceis em treino/val mas não cobre a variabilidade do test v11.
- **Recommended confidence threshold(s):** 0.35–0.40 em produção. **Não recomendado para glove em produção:** a classe colapsa no teste independente.

## 5. Limitations and Failure Modes
- **Glove / bare-hand confusão:** Apesar da melhoria no dataset, mAP para glove (~0.50) continua baixo, luvas escuras em condições de pouca iluminação são difíceis de distinguir de bare-hand.
- **Regressão no vest:** -4.9pp vs v1; possível inconsistência nas anotações do dataset v10 para esta classe. 
- **Objetos pequenos:** Deteções abaixo de ~40px de largura são frequentemente perdidas (glasses em plano afastado).
- **Contraluz e reflexos:** Performance reduzida com iluminação forte por trás do trabalhador ou reflexos metálicos intensos.
- **Oclusão:** Pessoa parcialmente ocluída pode não ser detetada corretamente, afetando a avaliação de conformidade associada.

## 6. Deployment Notes
- **Input requirements:** Imagem RGB, resolução recomendada 640×640 (redimensionamento automático). Evitar JPEG com compressão elevada.
- **Output format:** Bounding boxes em coordenadas absolutas xyxy (pixels), score de confiança entre 0 e 1.
- **Compute:** GPU NVIDIA GTX 1660 Super (6GB VRAM): ~12ms/imagem; CPU: ~120ms/imagem. Tempo de treino: ~64 min. Tamanho do modelo: 21.5 MB.

## 7. Ethical / Safety / Privacy Considerations
- O sistema deteta pessoas como classe auxiliar para associação de EPIs, não para identificação biométrica.
- Nenhuma face foi intencionalmente anotada com dados de identidade.
- O dataset não inclui informação pessoal identificável.
- Uso incorreto como sistema de vigilância de identidade não é suportado pela arquitetura do modelo.

## 8. Versioning and Contact
- **Version:** v2.0
- **Date:** 2026-05-07
- **Authors:** José Carneiro, Eduardo Santos, Nuno Rocha (Grupo 12)
