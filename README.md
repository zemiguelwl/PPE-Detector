# Detetor de EPIs com Visão Computacional (YOLOv8)

## Contexto Académico

Projeto desenvolvido para a Unidade Curricular de **Inteligência Artificial** - Engenharia Informática.  
O objetivo é demonstrar como modelos de Deep Learning podem aumentar a segurança em ambientes industriais através da monitorização automática de Equipamentos de Proteção Individual (EPIs).

---

## Descrição do Projeto

Sistema de monitorização automática de EPIs numa câmara fixa de departamento industrial.  
O modelo deteta trabalhadores, a ferramenta que estão a usar, e verifica se os EPIs obrigatórios para essa ferramenta estão presentes.

**Arquitetura:** YOLOv8s (Ultralytics)  
**Classes detetadas (9):**

| Classe | Descrição |
|--------|-----------|
| `bare-hand` | Mão exposta — indica ausência de luva |
| `cutter` | X-ato |
| `drill` | Furadeira / berbequim |
| `glasses` | Óculos de proteção |
| `glove` | Luva de proteção |
| `hammer` | Martelo |
| `helmet` | Capacete de proteção |
| `person` | Trabalhador |
| `vest` | Colete refletor |

**Lógica de compliance automática:**

| Ferramenta | EPIs obrigatórios |
|------------|------------------|
| Martelo | Capacete, Colete, Óculos |
| Furadeira | Capacete, Colete, Óculos, Luvas |
| X-ato | Colete, Luvas |

---

## Modelos Treinados

| Modelo | Ficheiro | Dataset | Imgs fonte | mAP@0.5 (val) | mAP@0.5 (teste comum) | Destaque |
|--------|----------|---------|-----------|--------------|----------------------|----------|
| v1 | `modelos/epi-detector-v1/primeiro_modelo.pt` | ppe-detector-9 | ~872 | 0.803 | **0.722** | Melhor EPIs estáticos (helmet, vest, glasses) |
| v2 | `modelos/epi-detector-v2/segundo_modelo.pt` | ppe-detector-10 | ~893 | **0.814** | 0.688 | Melhor mAP de validação; glove colapsa no teste |
| **v3** ✓ | `modelos/epi-detector-v3/terceiro_modelo.pt` | ppe-detector-11 | ~1 056 | 0.798 | 0.713 | **Melhor bare-hand (0.542) e ferramentas elétricas** |

> **Modelo recomendado para produção: v3** — `bare-hand` é a classe mais crítica para um sistema de segurança (indica mão exposta sem luva). O v3 tem +12pp vs v1 nesta classe e lidera em drill e cutter. O v2 não é recomendado porque a classe `glove` colapsa no teste independente (0.105 vs 0.236 no v1).

---

## Estrutura do Projeto

```
submissão/
│
│   # ── Código ──────────────────────────────────────────────────────────
├── infer.py                     # Inferência standalone 
├── gerar_eval.py                # Avalia os 3 modelos no test set → eval.json
├── data.yaml                    # Aponta para ppe-detector-11 (test set de referência)
├── requirements.txt             # Dependências Python
│
│   # ── Documentação ─────────────────────────────────────────────────────
├── README.md                    # Este ficheiro — índice e instruções de uso
├── analises_modelos.md          # Diário de desenvolvimento — métricas e decisões por iteração
│
│   # ── Modelos ──────────────────────────────────────────────────────────
├── modelos/
│   ├── epi-detector-v1/         # Modelo v1 — dataset v9 
│   │   ├── primeiro_modelo.pt   # Pesos YOLOv8s 
│   │   ├── eval.json            # Métricas no test set comum (gerado por gerar_eval.py)
│   │   ├── model_manifest.json  # Metadados e métricas 
│   │   ├── model_card.md        # Documentação do modelo 
│   │   ├── train_config.yaml    # Configuração de treino reproduzível
│   │   └── resultados/          # Artefactos do treino: curvas, matrizes de confusão, predições
│   ├── epi-detector-v2/         # Modelo v2 — dataset v10 
│   └── epi-detector-v3/         # Modelo v3 — dataset v11 
│
│   # ── Artefactos de Avaliação ───────────────────────────────────────────
├── runs/
│   └── detect/
│       ├── val/                 # Avaliação do v1 no test set (gerar_eval.py)
│       ├── val-2/               # Avaliação do v2 no test set (gerar_eval.py)
│       └── val-3/               # Avaliação do v3 no test set (gerar_eval.py)
│                                # Contém: curvas PR/F1, matrizes de confusão, predições
│
│   # ── Aplicação ─────────────────────────────────────────────────────────
├── app/
│   ├── app.py                   # Launcher Tkinter — ponto de entrada da aplicação
│   └──epi_detector.py          # Motor de deteção + compliance + UI OpenCV (modo vídeo)
│
│   # ── Datasets ──────────────────────────────────────────────────────────
│   # Três versões iterativas — cada uma usada para treinar o modelo correspondente.
│
├── dataset/                     # Dataset v11 (entrega oficial)
│   ├── train/ valid/ test/      # Imagens e etiquetas YOLO (.txt por imagem)
│   ├── data.yaml                # Configuração de splits e classes
│   └── dataset.md               # Documentação completa do dataset (classes, política, problemas)
│                               
│
├── ppe-detector-9/              # Dataset v9 — usado no treino do modelo v1
│   └── ppe-detector-9/          
│       ├── train/ valid/ test/
│       └── data.yaml
│
├── ppe-detector-10/             # Dataset v10 — usado no treino do modelo v2
│   ├── train/ test/             
│   └── data.yaml
│
└── ppe-detector-11/             # Dataset v11 — usado no treino do modelo v3
    ├── train/ valid/ test/      # test set de referência (data.yaml da raiz)
    └── data.yaml
```

### Relação datasets ↔ modelos

| Dataset | Modelo | Imgs fonte | Imgs treino (aug.) | Test set comum |
|---------|--------|-----------|-------------------|----------------|
| ppe-detector-9 | v1 | ~872 | ~1 220 | ppe-detector-11 test |
| ppe-detector-10 | v2 | ~893 | ~1 872 | ppe-detector-11 test |
| ppe-detector-11 | v3 | ~1 056 | 3 151 | ppe-detector-11 test |

O `gerar_eval.py` avalia os 3 modelos no **mesmo test set** (split test do ppe-detector-11, 134 imagens), permitindo comparação direta de generalização independentemente do dataset de treino.

---

## Como Executar

### Aplicação completa (launcher + vídeo + imagem)

```bash
# Ponto de entrada recomendado — abre o launcher gráfico
python app/app.py
```

O launcher permite selecionar o modelo, ajustar o threshold, e escolher entre:
- **Captura em Vídeo** — deteção em tempo real via webcam (janela OpenCV)
- **Imagem Estática** — carregar ficheiro de imagem e ver resultados com compliance

A opção **Exportar JSON automático** guarda um JSON por frame na pasta `exports/` (modo vídeo).

### Modo Imagem Estática (via launcher)

1. Clicar em **Imagem Estática** no launcher
2. Clicar em **Selecionar Imagem** e escolher um ficheiro (jpg, png, bmp, webp)
3. Clicar em **Executar Inferência**
4. Ver a imagem anotada com bounding boxes, a tabela de deteções (classe / confiança / bbox) e o estado de compliance por pessoa
5. Clicar em **Exportar JSON** para guardar os resultados

### Modo vídeo direto (sem launcher)

```bash
# Com o modelo recomendado (v3)
python app/epi_detector.py

# Com um modelo específico
python app/epi_detector.py --model modelos/epi-detector-v1/primeiro_modelo.pt

# Com threshold personalizado
python app/epi_detector.py --conf 0.35

# Com exportação automática de JSON por frame
python app/epi_detector.py --export-json
```

**Controlos do teclado:**

| Tecla | Ação |
|-------|------|
| `M` | Alternar entre Modo Operacional e Modo Diagnóstico |
| `S` | Ciclar entre modelos disponíveis (v1 → v2 → v3) |
| `+` / `-` | Aumentar / diminuir threshold de confiança |
| `E` | Exportar detecões do frame atual para JSON |
| `F` | Alternar fullscreen |
| `Q` | Sair |

### Dois modos de operação

**Modo Operacional** — Vista simplificada para uso em produção:
- Mostra apenas o estado de compliance de cada trabalhador (CONFORME / NÃO CONFORME)
- Indica zonas corporais onde EPIs estão ausentes (zona sombreada sobre o corpo)
- Ideal para monitorização contínua

**Modo Diagnóstico** — Vista completa para análise:
- Mostra todas as bounding boxes com classes e confiança
- Ferramenta ativa identificada por trabalhador
- EPIs ausentes destacados lateralmente

### Inferência em imagem estática (standalone)

```bash
python infer.py --model modelos/epi-detector-v3/terceiro_modelo.pt --image foto.jpg
python infer.py --model modelos/epi-detector-v3/terceiro_modelo.pt --image foto.jpg --conf 0.40 --output resultado.json
```

Thresholds disponíveis (sistema de 3 níveis):
- `--conf` — threshold para EPI e person (default: 0.40)
- `--tool-conf` — threshold para ferramentas, passe principal (default: 0.30)
- `--tool-crop-conf` — threshold para ferramentas, passe de crop (default: 0.20)

Gera automaticamente uma imagem anotada (`foto_annotated.jpg`) e, opcionalmente, o JSON de resultados.

### Gerar eval.json (métricas no test set)

```bash
python gerar_eval.py
```

Requer que o dataset esteja disponível no caminho configurado em `data.yaml`.

---

## Tecnologias

- **Python** 3.9+
- **YOLOv8** -  Ultralytics
- **OpenCV** - processamento de imagem e interface
- **Roboflow** - anotação e gestão do dataset
- **Hardware de treino:** NVIDIA GTX 1660 Super (6GB VRAM)
