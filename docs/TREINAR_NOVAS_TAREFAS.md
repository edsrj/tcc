# Como Treinar Modelos para Novas Tarefas

Este documento mostra, na prática, como treinar um modelo para uma nova
tarefa de classificação de imagens médicas — usando o mesmo protocolo que
foi aplicado à pneumonia no TCC original (transferência de aprendizado em
duas fases: congelamento + fine-tuning).

A plataforma foi generalizada: qualquer tarefa registrada em
`app/tasks/` pode ser treinada com **um único script** — `scripts/train_task.py`.

## O mapa mental

Sua tarefa de pneumonia tinha três "pontos de troca":

```
Backbone ImageNet  →  [freeze]  →  cabeça de classificação  →  saída binária
      ↑                                      ↑                      ↑
  mesmo para                        Dense(N, activation)      ajusta por task
  todas as tasks                    via task.output_units
                                      e task.output_activation
```

Para treinar o mesmo backbone em uma condição diferente, 4 coisas mudam:

| Campo         | Pneumonia (hoje)           | Brain MRI (exemplo)                    |
|---------------|----------------------------|----------------------------------------|
| **Dataset**   | `NORMAL/` e `PNEUMONIA/`   | `glioma/`, `meningioma/`, `pituitary/`, `notumor/` |
| **Classes**   | 2 (binário)                | 4 (multi-class mutuamente exclusivo)   |
| **Ativação**  | `sigmoid` (1 neurônio)     | `softmax` (4 neurônios)                |
| **Loss**      | `binary_crossentropy`      | `categorical_crossentropy`             |
| **Preprocess**| `img / 255`                | `vgg16.preprocess_input` (ou igual)    |

Todas essas decisões estão na `ClinicalTask`. O `train_task.py` lê a task e
faz a coisa certa.

## Walkthrough completo: treinar **Brain MRI** do zero

### 1. Baixar o dataset

```bash
# Dataset público (Masoud Nickparvar — Kaggle):
# https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset
unzip brain-tumor-mri-dataset.zip -d datasets/brain_mri_raw
```

O dataset vem com `Training/` e `Testing/`. Reorganize para a estrutura que o
`train_task.py` espera (`train/`, `val/`, `test/`):

```bash
python scripts/prepare_task_data.py \
    --src datasets/brain_mri_raw \
    --dst datasets/brain_mri \
    --task brain_mri \
    --val-ratio 0.15
```

(Se esse script não existir ainda, basta renomear pastas — veja a seção final.)

Estrutura final:
```
datasets/brain_mri/
├── train/
│   ├── glioma/      (arquivos .jpg)
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
├── val/
│   └── (mesmas classes)
└── test/
    └── (mesmas classes)
```

**Nomes de pasta DEVEM bater com `task.labels` de `app/tasks/brain_mri.py`.**

### 2. Treinar

```bash
python scripts/train_task.py \
    --task brain_mri \
    --architecture VGG16 \
    --data-root datasets/brain_mri \
    --epochs-phase1 10 \
    --epochs-phase2 20 \
    --batch-size 32
```

O que vai acontecer:

1. Fixar seeds (`tf.random.set_seed(42)` etc — coisa que faltava no projeto original).
2. Carregar VGG16 ImageNet, **congelar** o backbone.
3. Aplicar `vgg16.preprocess_input` internamente (via `Lambda` layer — o modelo salvo é self-contained).
4. Adicionar head: `GAP → Dense(256,relu) → Dropout(0.5) → Dense(4,softmax)`.
5. Compilar com `categorical_crossentropy` + `Adam(1e-3)`.
6. Computar `class_weight` automaticamente (balanceamento).
7. **Fase 1**: treinar 10 epochs apenas a head.
8. **Fase 2**: descongelar backbone, recompilar com `Adam(1e-5)`, treinar 20 epochs.
9. Salvar em `models/VGG16_final.keras`.
10. Avaliar no test set e gravar `results/brain_mri/VGG16_detailed_metrics.csv`.

### 3. Usar o modelo na aplicação web

Nada a fazer. A tarefa `brain_mri` já está registrada — o `ClinicalPredictor`
detecta automaticamente os pesos em `models/VGG16_final.keras` e expõe via:

```bash
python app/app.py
# Abrir http://127.0.0.1:5000/tasks  ← nova página
```

Ou via API:

```bash
curl -F file=@paciente001.jpg http://127.0.0.1:5000/upload
# {"filename":"abc123_paciente001.jpg", ...}

curl -X POST http://127.0.0.1:5000/v2/predict \
    -H "Content-Type: application/json" \
    -d '{"filename":"abc123_paciente001.jpg","task_id":"brain_mri","model":"VGG16"}'
```

## Treinar em outra arquitetura

Trocar `--architecture VGG16` para `DenseNet121`, `ResNet50` ou `EfficientNetB0`.

> **Importante**: o `train_task.py` aplica o `preprocess_input` correto para cada
> backbone automaticamente. Esta é a correção do bug que derrubou a
> EfficientNetB0 a 65% no projeto original: ela precisa de entrada em `[0, 255]`,
> não normalizada para `[0, 1]` como as outras.

## Treinar outras tarefas

Mesma receita, trocando `--task`:

```bash
# Lesões de pele (multi-class, 8 classes)
python scripts/train_task.py --task skin_isic --architecture VGG16 \
    --data-root datasets/isic2019

# Retinopatia diabética (multi-class ordinal, 5 classes)
python scripts/train_task.py --task retina_aptos --architecture DenseNet121 \
    --data-root datasets/aptos2019
```

## Adicionar uma tarefa totalmente nova

Digamos tuberculose em RX (binário: TB vs normal). Crie `app/tasks/tb_shenzhen.py`:

```python
from .base import ClinicalTask, PreprocessingMode, ProblemType
from .registry import task_registry

TB_SHENZHEN = ClinicalTask(
    id="tb_shenzhen",
    name="Tuberculose em Radiografia de Tórax",
    modality="chest_xray",
    labels=["normal", "tb"],
    input_size=(224, 224),
    preprocessing_mode=PreprocessingMode.VGG,  # escolha por arquitetura
    problem_type=ProblemType.BINARY,
    architectures=["VGG16", "DenseNet121"],
    description="Shenzhen + Montgomery datasets.",
)

task_registry.register(TB_SHENZHEN)
```

Adicione ao `app/tasks/__init__.py`:
```python
from . import tb_shenzhen  # noqa
```

Pronto. `python scripts/train_task.py --task tb_shenzhen --architecture VGG16 ...`
já funciona — e a UI `/tasks` já lista a nova tarefa.

## Armadilhas que valem lembrar

1. **Split por paciente, não por imagem.** Se o mesmo paciente tem várias
   imagens no dataset, evite que apareçam em train *e* test — suas métricas
   ficam infladas. O projeto de pneumonia já tinha esse cuidado (split no
   `prepare_dataset.py`); replique a lógica ao preparar novos datasets.

2. **Preprocess errado = modelo treina mas não aprende.** Este foi o bug
   silencioso da EfficientNetB0. `train_task.py` tem a tabela correta; se
   você treinar fora do script, use `keras.applications.<backbone>.preprocess_input`.

3. **Class imbalance.** `class_weight` é calculado automaticamente.
   Para multi-label (ChestX-ray14 com 14 findings não-exclusivos) você precisaria
   usar `ProblemType.MULTILABEL` e uma lógica de pesos por label — ainda não
   implementada aqui, mas é um extend natural.

4. **Métricas.** `train_task.py` registra `accuracy` + `AUC` (para binário).
   Para retinopatia (ordinal), adicione um callback customizado computando
   *Quadratic Weighted Kappa* — acurácia plana penaliza pouco acertar "leve"
   quando a verdade é "proliferativa".

5. **Imagens em escala de cinza** (MRI, algumas RX). O pipeline já força RGB
   (replicando canais) via `PIL.Image.convert("RGB")`. Se você tiver modelos
   que se beneficiariam de 1-canal real, modifique `build_model` para aceitar
   `input_shape=(H, W, 1)` e reinicialize a primeira conv — trabalho extra
   raramente compensa.

## Reprodutibilidade

`set_seeds(42)` é chamado no início de cada treino. Para reproduzir um run:
passe `--seed 42` (default) e as mesmas hyperparameters. Se treinar em
GPU, defina também `TF_DETERMINISTIC_OPS=1` antes de rodar — o TF 2.x tem
algumas ops não-determinísticas por default.
