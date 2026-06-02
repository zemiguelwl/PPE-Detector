# Model Card - EPI Detector (v3.0)

## 1. Overview
- **Goal:** Detetar automaticamente Equipamentos de Proteção Individual (EPI) em ambiente industrial e verificar conformidade com os requisitos de segurança associados à ferramenta em uso pelo trabalhador. Versão treinada no maior dataset recolhido (ppe-detector-11, v11).
- **Task:** Object Detection
- **Classes:** bare-hand, cutter, drill, glasses, glove, hammer, helmet, person, vest
- **Intended users:** Supervisores de segurança, operadores de linha, sistemas de monitorização automatizada de conformidade

## 2. Intended Use and Scope
- **Intended environment:** Interior industrial com iluminação artificial controlada, câmara fixa instalada no posto de trabalho.
- **Assumptions:** Câmara fixa a 1–4 metros de distância, pessoa visível pelo menos a 30% do corpo, iluminação de interior (sem contraluz direto), resolução mínima de 640×480.
- **Out-of-scope uses:** Identificação biométrica de pessoas, deteção noturna ou em ambientes com iluminação muito reduzida, deteção de EPI com dano severo (capacete partido, colete rasgado), ambientes exteriores com variações de luz extremas.

## 3. Training Data
- **Data source:** Dataset anotado manualmente pela equipa através da plataforma Roboflow. Imagens recolhidas em ambientes industriais simulados e reais com trabalhadores a usar ferramentas manuais.
- **Dataset:** ppe-detector-11, dataset mais extenso da série, com ~3 400 imagens totais. Expansão do v10 com maior diversidade de cenários, ângulos e condições de iluminação.
- **Dataset size:** 3 421 imagens (após augmentação Roboflow): train: 3 153, val: 134, test: 134. Imagens-fonte raw: ~1 056 (split 70 %/15 %/15 %; augmentação ×4 aplicada apenas ao treino)
- **Class distribution:** 9 classes, person, helmet e vest têm mais instâncias; bare-hand e glove têm menos amostras e maior variabilidade visual.
- **Labeling guidelines:** Bounding boxes cobrem a extensão visível do objeto; EPI parcialmente visível é anotado se >30% visível; bare-hand anotada como ausência de luva; glove anotada por proximidade à mão.
- **Augmentations:** Roboflow: flip horizontal, brightness ±25%, blur até 1.5px, noise 1%. YOLOv8: HSV (h=0.015, s=0.7, v=0.4), mosaic=1.0, flipLR=0.5, erasing=0.4, randaugment.

## 4. Evaluation
- **Test set description:** Split test separado antes do treino, sem sobreposição com train/val. Dataset ppe-detector-11 com maior diversidade que v10.
- **Validation metrics (melhor epoch de validação, epoch 43):**

| Métrica | Valor |
|---|---|
| mAP@0.5 | 0.798 |
| mAP@0.5:0.95 | 0.565 |
| Precision | 0.854 |
| Recall | 0.739 |
| F1 (pico) | 0.78 @ conf 0.515 |

- **Test set metrics (ppe-detector-11 test, via `eval.json`):**

| Métrica | Valor |
|---|---|
| mAP@0.5 | 0.713 |
| mAP@0.5:0.95 | 0.473 |
| Precision | 0.759 |
| Recall | 0.650 |

**Por classe (mAP@0.5, conjunto de teste):**

| Classe | mAP@0.5 | Nota |
|---|---|---|
| bare-hand | 0.542 | Melhor das 3 versões |
| cutter | 0.788 | Melhor das 3 versões |
| drill | 0.849 | Melhor das 3 versões |
| glasses | 0.705 | Queda face à validação (0.92), test v11 mais difícil |
| glove | 0.204 | Classe mais difícil; recuperou face a v2 (0.105) |
| hammer | 0.776 | 3% confusão com bare-hand/cutter na validação |
| helmet | 0.843 | |
| person | 0.859 | Melhor das 3 versões |
| vest | 0.846 | Declínio progressivo v1→v2→v3 |

- **Qualitative analysis:** T3 lidera em 5/9 classes no teste comum (bare-hand, cutter, drill, person, e recupera glove face a v2). Dataset maior beneficiou as classes com maior variabilidade. Glove e vest continuam problemáticos.
- **Recommended confidence threshold(s):** 0.35–0.40, threshold conservador para maximizar recall em contexto de segurança.

## 5. Limitations and Failure Modes
- **Glove / bare-hand confusão:** Problema persistente (~mAP 0.50), luvas escuras em condições de baixa iluminação são difíceis de distinguir de bare-hand.
- **Ferramentas junto ao corpo:** Ferramentas parcialmente ocluídas pela roupa/corpo do trabalhador têm recall reduzido; o dataset de treino tem poucos exemplos nessa configuração.
- **Objetos pequenos:** Deteções abaixo de ~40px de largura são frequentemente perdidas (glasses em plano afastado, cutter ao longe).
- **Contraluz e reflexos:** Performance reduzida com iluminação forte por trás do trabalhador ou reflexos metálicos intensos.
- **Oclusão:** Pessoa parcialmente ocluída pode não ser detetada corretamente, afetando a avaliação de conformidade associada.

## 6. Deployment Notes
- **Input requirements:** Imagem RGB, resolução recomendada 640×640 (redimensionamento automático). Evitar JPEG com compressão elevada.
- **Output format:** Bounding boxes em coordenadas absolutas xyxy (pixels), score de confiança entre 0 e 1.
- **Compute:** GPU NVIDIA GTX 1660 Super (6GB VRAM): ~12ms/imagem; CPU: ~120ms/imagem. Tempo de treino: ~105 min. Tamanho do modelo: 21.5 MB.

## 7. Ethical / Safety / Privacy Considerations
- O sistema deteta pessoas como classe auxiliar para associação de EPIs, não para identificação biométrica.
- Nenhuma face foi intencionalmente anotada com dados de identidade.
- O dataset não inclui informação pessoal identificável.
- Uso incorreto como sistema de vigilância de identidade não é suportado pela arquitetura do modelo.

## 8. Versioning and Contact
- **Version:** v3.0
- **Date:** 2026-05-09
- **Authors:** José Carneiro, Eduardo Santos, Nuno Rocha (Grupo 12)
