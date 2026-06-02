# Model Card - EPI Detector (v1.0)

## 1. Overview
- **Goal:** Detetar automaticamente Equipamentos de Proteção Individual (EPI) em ambiente industrial e verificar conformidade com os requisitos de segurança associados à ferramenta em uso pelo trabalhador.
- **Task:** Object Detection
- **Classes:** bare-hand, cutter, drill, glasses, glove, hammer, helmet, person, vest
- **Intended users:** Supervisores de segurança, operadores de linha, sistemas de monitorização automatizada de conformidade

## 2. Intended Use and Scope
- **Intended environment:** Interior industrial com iluminação artificial controlada, câmara fixa instalada no posto de trabalho.
- **Assumptions:** Câmara fixa a 1–4 metros de distância, pessoa visível pelo menos a 30% do corpo, iluminação de interior (sem contraluz direto), resolução mínima de 640×480.
- **Out-of-scope uses:** Identificação biométrica de pessoas, deteção noturna ou em ambientes com iluminação muito reduzida, deteção de EPI com dano severo (capacete partido, colete rasgado), ambientes exteriores com variações de luz extremas.

## 3. Training Data
- **Data source:** Dataset público anotado manualmente pela equipa através da plataforma Roboflow. Imagens recolhidas em ambientes industriais simulados e reais com trabalhadores a usar ferramentas manuais.
- **Dataset size:** ~872 imagens totais, train: ~610, val: ~131, test: ~131
- **Class distribution:** 9 classes, as classes person, helmet e vest têm mais instâncias; bare-hand e glove têm menos amostras e maior variabilidade visual.
- **Labeling guidelines:** Bounding boxes cobrem a extensão visível do objeto; EPI parcialmente visível é anotado se >30% visível; bare-hand anotada como ausência de luva; glove anotada por proximidade à mão.
- **Augmentations:** Roboflow: flip horizontal, brightness ±25%, blur até 1.5px, noise 1%. YOLOv8: HSV (h=0.015, s=0.7, v=0.4), mosaic=1.0, flipLR=0.5, erasing=0.4, randaugment.

## 4. Evaluation

### Métricas de validação (split val do ppe-detector-9, durante treino)

- **Val set description:** 131 imagens do split de validação do ppe-detector-9, separadas antes do treino.

| Métrica | Valor |
|---|---|
| mAP@0.5 | 0.803 |
| mAP@0.5:0.95 | 0.533 |
| Precision | 0.871 |
| Recall | 0.739 |
| F1 (pico) | 0.79 @ conf 0.565 |

**Por classe (mAP@0.5, validação):**

| Classe | mAP@0.5 |
|---|---|
| bare-hand | 0.496 |
| cutter | 0.938 |
| drill | 0.811 |
| glasses | 0.798 |
| glove | 0.501 |
| hammer | 0.841 |
| helmet | 0.925 |
| person | 0.948 |
| vest | 0.965 |

### Métricas no conjunto de teste comum (ppe-detector-11 test, via `eval.json`)

- **Test set description:** 134 imagens do split test do ppe-detector-11 - conjunto de teste comum aos 3 modelos, gerado por `gerar_eval.py`.

| Métrica | Valor |
|---|---|
| mAP@0.5 | 0.722 |
| mAP@0.5:0.95 | 0.495 |
| Precision | 0.778 |
| Recall | 0.683 |

**Por classe (mAP@0.5, teste comum):**

| Classe | mAP@0.5 |
|---|---|
| bare-hand | 0.422 |
| cutter | 0.773 |
| drill | 0.814 |
| glasses | 0.795 |
| glove | 0.236 |
| hammer | 0.843 |
| helmet | 0.880 |
| person | 0.848 |
| vest | 0.884 |

- **Qualitative analysis:** O modelo tem excelente desempenho em cutter, helmet, person e vest, objetos de tamanho médio/grande com aparência consistente. As classes mais fracas são bare-hand e glove, devido à sua semelhança visual e pequenas dimensões. No teste comum, glove cai para 0.236, indicando dificuldade de generalização para o domínio do v11.
- **Recommended confidence threshold(s):** 0.40 em produção, favorece recall em contexto de segurança (melhor detetar um falso positivo do que falhar um EPI em falta).

## 5. Limitations and Failure Modes
- **Glove / bare-hand confusão:** mAP ~0.50 para ambas as classes, luvas escuras ou com textura semelhante à pele são difíceis de distinguir.
- **Objetos pequenos:** Deteções abaixo de ~40px de largura são frequentemente perdidas (glasses em plano afastado, cutter ao longe).
- **Contraluz e reflexos:** Performance reduzida com iluminação forte por trás do trabalhador ou reflexos metálicos intensos.
- **Oclusão:** Pessoa parcialmente ocluída pode não ser detetada corretamente, afetando a avaliação de conformidade associada.
- **Falsos positivos típicos:** Peças de roupa com cor/forma semelhante a vest; capacetes coloridos confundidos com glasses em plano próximo.

## 6. Deployment Notes
- **Input requirements:** Imagem RGB, resolução recomendada 640×640 (redimensionamento automático). Evitar JPEG com compressão elevada.
- **Output format:** Bounding boxes em coordenadas absolutas xyxy (pixels), score de confiança entre 0 e 1.
- **Compute:** GPU NVIDIA GTX 1660 Super (6GB VRAM): ~12ms/imagem; CPU: ~120ms/imagem. Tamanho do modelo: 21.5 MB.

## 7. Ethical / Safety / Privacy Considerations
- O sistema deteta pessoas como classe auxiliar para associação de EPIs, não para identificação biométrica.
- Nenhuma face foi intencionalmente anotada com dados de identidade.
- O dataset não inclui informação pessoal identificável.
- Uso incorreto como sistema de vigilância de identidade não é suportado pela arquitetura do modelo.

## 8. Versioning and Contact
- **Version:** v1.0
- **Date:** 2026-05-07
- **Authors:** José Carneiro, Eduardo Santos, Nuno Rocha (Grupo 12)
