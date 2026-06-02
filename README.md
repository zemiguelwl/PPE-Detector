# 🦺 Detetor de EPIs com Visão Computacional (YOLOv8s)
> Trabalho Prático — Inteligência Artificial | ESTG · P.PORTO | 2025/2026

---

## 📋 Índice

- [Descrição do Projeto](#-descrição-do-projeto)
- [Classes Detetadas](#-classes-detetadas)
- [Lógica de Compliance](#-lógica-de-compliance)
- [Modelos Treinados](#-modelos-treinados)
- [Arquitetura do Sistema](#-arquitetura-do-sistema)
- [Estrutura de Ficheiros](#-estrutura-de-ficheiros)
- [Resultados e Métricas](#-resultados-e-métricas)
- [Como Executar](#-como-executar)
- [Tecnologias](#️-tecnologias)
- [Autores](#-autores)

---

## 📌 Descrição do Projeto

O **Detetor de EPIs** é um sistema de monitorização automática de Equipamentos de Proteção Individual (EPIs) desenvolvido no âmbito da unidade curricular de **Inteligência Artificial** da Licenciatura em Engenharia Informática.

O sistema é direcionado a câmaras fixas em postos de trabalho industriais e permite:

- Detetar trabalhadores, ferramentas ativas e EPIs em tempo real
- Verificar automaticamente se os EPIs obrigatórios para cada ferramenta estão presentes
- Emitir alertas visuais de conformidade/não conformidade por trabalhador
- Exportar resultados em JSON por frame para integração com outros sistemas

A arquitetura base é **YOLOv8s** (Ultralytics), treinada em três iterações progressivas de dataset, cada uma com um modelo resultante.

---

## 🎯 Classes Detetadas

O modelo deteta **9 classes**:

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

---

## ⚙️ Lógica de Compliance

A conformidade é verificada por trabalhador, com base na ferramenta que este está a utilizar:

| Ferramenta | EPIs obrigatórios |
|------------|------------------|
| Martelo (`hammer`) | Capacete, Colete, Óculos |
| Furadeira (`drill`) | Capacete, Colete, Óculos, Luvas |
| X-ato (`cutter`) | Colete, Luvas |

**`bare-hand` é a classe mais crítica:** a sua deteção confirma a ausência de luva, mesmo quando a classe `glove` não é detetada. Uma falsa negativa nesta classe significa classificar um trabalhador desprotegido como "sem informação".

O sistema usa dois passes de inferência:
1. **Passe principal** — frame completo com threshold diferenciado por classe (EPI/person: 0.40, ferramentas: 0.30)
2. **Passe de crop** — crop com CLAHE por pessoa sem ferramenta associada, para detetar ferramentas junto ao corpo (threshold: 0.20)

---

## 🤖 Modelos Treinados

Foram treinadas três versões progressivas do modelo, avaliadas num **conjunto de teste comum** (split test do ppe-detector-11) para comparação direta de generalização.

| Modelo | Ficheiro | Dataset | Imgs fonte | mAP@0.5 (val) | mAP@0.5 (teste comum) | Destaque |
|--------|----------|---------|-----------|--------------|----------------------|----------|
| v1 | `epi-detector-v1/primeiro_modelo.pt` | ppe-detector-9 | ~872 | 0.803 | **0.722** | Melhor EPIs estáticos (helmet, vest, glasses) |
| v2 | `epi-detector-v2/segundo_modelo.pt` | ppe-detector-10 | ~893 | **0.814** | 0.688 | Melhor mAP de validação; glove colapsa no teste |
| **v3** ✓ | `epi-detector-v3/terceiro_modelo.pt` | ppe-detector-11 | ~1 056 | 0.798 | 0.713 | **Melhor bare-hand (0.542) e ferramentas elétricas** |

> **Modelo recomendado: v3** — `bare-hand` é a classe mais crítica para segurança. O v3 lidera nessa classe com mAP@50=0.542 no teste (+12pp vs v1). O v2 não é recomendado porque a classe `glove` colapsa no conjunto de teste independente (0.105 vs 0.236 no v1), apesar de ter o melhor mAP de validação.

---

## 🏗️ Arquitetura do Sistema

```
┌─────────────────────────────────────────────────────────────┐
│                         app.py                              │
│              (Launcher Tkinter — ponto de entrada)          │
└───────────────────┬────────────────┬────────────────────────┘
                    │                │
                    ▼                ▼
         ┌──────────────────┐  ┌───────────────────────────┐
         │  Modo Vídeo      │  │  Modo Imagem Estática      │
         │  (epi_detector)  │  │  (ImageWindow, inline)     │
         └────────┬─────────┘  └──────────────┬────────────┘
                  │                            │
                  └──────────────┬─────────────┘
                                 ▼
              ┌──────────────────────────────────────┐
              │           epi_detector.py            │
              │  assoc() · compliance() · render_*() │
              │  detect_tools_in_crops() (2.º passe) │
              └──────────────┬───────────────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  YOLOv8s (.pt)  │
                    └─────────────────┘

  Inferência standalone:
  ┌─────────────────────────────────────────────────────┐
  │  infer.py  (imagem única → anotação visual + JSON)  │
  └─────────────────────────────────────────────────────┘

  Avaliação de modelos:
  ┌─────────────────────────────────────────────────────┐
  │  gerar_eval.py  (avalia os 3 modelos → eval.json)   │
  └─────────────────────────────────────────────────────┘
```

**Dois modos de visualização:**

- **Modo Operacional** — vista simplificada: estado de compliance por trabalhador (CONFORME / NÃO CONFORME) com zonas sombreadas onde EPIs estão ausentes
- **Modo Diagnóstico** — vista completa: todas as bounding boxes com classe e confiança, ferramenta ativa identificada, EPIs ausentes destacados lateralmente

---

## 📁 Estrutura de Ficheiros

```
ppe_detector/
│
│   # ── Código ─────────────────────────────────────────────────────────────
├── app/
│   ├── app.py                  # Launcher Tkinter — ponto de entrada da aplicação
│   └── epi_detector.py         # Motor de deteção + compliance + UI OpenCV (modo vídeo)
│
├── infer.py                    # Inferência standalone em imagem estática
├── gerar_eval.py               # Avalia os 3 modelos no test set → eval.json
├── data.yaml                   # Configuração YOLO (aponta para ppe-detector-11)
├── requirements.txt            # Dependências Python
│
│   # ── Documentação ──────────────────────────────────────────────────────
├── README.md                   # Este ficheiro
├── analises_modelos.md         # Diário de desenvolvimento — métricas e decisões por iteração
│
│   # ── Modelos ───────────────────────────────────────────────────────────
├── modelos/
│   ├── epi-detector-v1/
│   │   ├── primeiro_modelo.pt  # Pesos YOLOv8s (dataset v9)
│   │   ├── eval.json           # Métricas no test set comum
│   │   ├── model_card.md       # Documentação do modelo
│   │   ├── model_manifest.json # Metadados e métricas de validação
│   │   ├── train_config.yaml   # Configuração de treino reproduzível
│   │   └── resultados/         # Curvas PR/F1, matrizes de confusão, distribuição de classes
│   ├── epi-detector-v2/        # Estrutura idêntica — dataset v10
│   └── epi-detector-v3/        # Estrutura idêntica — dataset v11 (modelo recomendado)
│
│   # ── Artefactos de Avaliação ───────────────────────────────────────────
└── runs/
    └── detect/
        ├── val/                # Avaliação do v1 no test set → curvas PR/F1, matrizes de confusão
        ├── val-2/              # Avaliação do v2 no test set → curvas PR/F1, matrizes de confusão
        └── val-3/              # Avaliação do v3 no test set → curvas PR/F1, matrizes de confusão
```

> **Nota:** Os datasets de treino não estão incluídos neste repositório. O `gerar_eval.py` requer o dataset ppe-detector-11 disponível localmente no caminho configurado em `data.yaml`.

---

## 📊 Resultados e Métricas

### mAP@0.5 no Conjunto de Teste Comum (ppe-detector-11)

| Classe | v1 | v2 | v3 | Melhor |
|--------|----|----|----|----|
| `bare-hand` | 0.422 | 0.451 | **0.542** | v3 |
| `cutter` | 0.773 | 0.758 | **0.788** | v3 |
| `drill` | 0.814 | 0.798 | **0.849** | v3 |
| `glasses` | **0.795** | 0.772 | 0.705 | v1 |
| `glove` | **0.236** | 0.105 | 0.204 | v1 |
| `hammer` | **0.843** | 0.734 | 0.776 | v1 |
| `helmet` | **0.880** | 0.861 | 0.843 | v1 |
| `person` | 0.848 | 0.834 | **0.859** | v3 |
| `vest` | **0.884** | 0.876 | 0.846 | v1 |
| **All** | **0.722** | 0.688 | 0.713 | v1 |

### Métricas Globais

| Métrica | v1 | v2 | v3 |
|---------|----|----|-----|
| Precision | **0.778** | 0.761 | 0.759 |
| Recall | **0.683** | 0.614 | 0.650 |
| mAP@0.5 | **0.722** | 0.688 | 0.713 |
| mAP@0.5:0.95 | **0.495** | 0.462 | 0.473 |

As métricas detalhadas por modelo e iteração estão em [`analises_modelos.md`](analises_modelos.md). Os artefactos gráficos (curvas PR/F1 e matrizes de confusão) estão em `modelos/*/resultados/` e `runs/detect/val*/`.

---

## 🚀 Como Executar

### Pré-requisitos

```bash
pip install -r requirements.txt
```

### Aplicação completa (launcher + vídeo + imagem)

```bash
python app/app.py
```

O launcher permite selecionar o modelo, ajustar o threshold de confiança, e escolher entre:
- **Captura em Vídeo** — deteção em tempo real via webcam (janela OpenCV)
- **Imagem Estática** — carregar ficheiro de imagem e ver resultados com compliance

### Modo vídeo direto (sem launcher)

```bash
# Com o modelo recomendado (v3)
python app/epi_detector.py

# Com modelo e threshold específicos
python app/epi_detector.py --model modelos/epi-detector-v3/terceiro_modelo.pt --conf 0.35

# Com exportação automática de JSON por frame
python app/epi_detector.py --export-json
```

**Controlos do teclado:**

| Tecla | Ação |
|-------|------|
| `M` | Alternar entre Modo Operacional e Modo Diagnóstico |
| `S` | Ciclar entre modelos disponíveis (v1 → v2 → v3) |
| `+` / `-` | Aumentar / diminuir threshold de confiança |
| `E` | Exportar deteções do frame atual para JSON |
| `F` | Alternar fullscreen |
| `Q` | Sair |

### Inferência em imagem estática (standalone)

```bash
python infer.py --model modelos/epi-detector-v3/terceiro_modelo.pt --image foto.jpg
python infer.py --model modelos/epi-detector-v3/terceiro_modelo.pt --image foto.jpg --conf 0.40 --output resultado.json
```

Gera automaticamente uma imagem anotada (`foto_annotated.jpg`) e, opcionalmente, o JSON de resultados.

**Thresholds disponíveis:**

| Argumento | Default | Aplica-se a |
|-----------|---------|------------|
| `--conf` | 0.40 | EPI e person |
| `--tool-conf` | 0.30 | Ferramentas — passe principal |
| `--tool-crop-conf` | 0.20 | Ferramentas — passe de crop (junto ao corpo) |

### Gerar eval.json (métricas no test set)

```bash
python gerar_eval.py
```

Requer o dataset ppe-detector-11 disponível no caminho configurado em `data.yaml`. Gera `eval.json` em cada pasta de modelo.

---

## 🛠️ Tecnologias

| Tecnologia | Versão | Uso |
|------------|--------|-----|
| Python | 3.9+ | Linguagem base |
| YOLOv8s (Ultralytics) | ≥8.0 | Deteção de objetos |
| OpenCV | ≥4.8 | Processamento de imagem e UI vídeo |
| Tkinter | stdlib | Interface gráfica (launcher) |
| Pillow | ≥10.0 | Renderização de imagem no launcher |
| Roboflow | — | Anotação e gestão do dataset |
| Hardware de treino | — | NVIDIA GTX 1660 Super (6 GB VRAM) |

---

## 👥 Autores

| Campo | Informação |
|-------|-----------|
| **Autor** | José Miguel Almeida |
| **Curso** | Licenciatura em Engenharia Informática |
| **Instituição** | ESTG · Politécnico do Porto |
| **UC** | Inteligência Artificial |
| **Ano letivo** | 2025/2026 |
