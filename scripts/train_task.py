#!/usr/bin/env python3
"""
Treinador genérico de duas fases para qualquer `ClinicalTask`.

Replica o protocolo usado para pneumonia:
  1. Fase 1 (transfer learning): backbone congelado, cabeça treina com LR=1e-3
  2. Fase 2 (fine-tuning):       backbone destravado, LR=1e-5

O que muda por tarefa é lido da ClinicalTask:
  - número de classes / ativação / loss (binário vs multi-class vs multi-label)
  - preprocessing correto por backbone (fix do bug da EfficientNetB0)
  - tamanho de entrada

Uso:
    python scripts/train_task.py --task brain_mri --architecture VGG16 \\
        --data-root datasets/brain_mri --epochs-phase1 10 --epochs-phase2 20

Estrutura esperada do `--data-root`:
    datasets/brain_mri/
      train/
        glioma/
        meningioma/
        pituitary/
        notumor/
      val/
        ...
      test/
        ...

Nomes de pasta DEVEM bater com `task.labels` (ordem dos labels = ordem das classes).
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from pathlib import Path

import numpy as np

# Faz `from tasks import ...` funcionar de qualquer diretório.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "app"))

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, metrics, applications  # type: ignore

from tasks import task_registry  # type: ignore
from tasks.base import ClinicalTask, PreprocessingMode, ProblemType  # type: ignore


# ------------------------------ reprodutibilidade ------------------------------

def set_seeds(seed: int = 42) -> None:
    """Fecha a lacuna de reprodutibilidade do projeto original."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ------------------------------ backbone / modelo ------------------------------

_BACKBONE_FACTORY = {
    "VGG16":          (applications.VGG16,          PreprocessingMode.VGG),
    "ResNet50":       (applications.ResNet50,       PreprocessingMode.RESNET),
    "DenseNet121":    (applications.DenseNet121,    PreprocessingMode.DENSENET),
    "EfficientNetB0": (applications.EfficientNetB0, PreprocessingMode.EFFICIENTNET),
}


def _preprocess_fn(mode: PreprocessingMode):
    if mode == PreprocessingMode.RESCALE_01:
        return lambda x: x / 255.0
    if mode == PreprocessingMode.VGG:
        return applications.vgg16.preprocess_input
    if mode == PreprocessingMode.RESNET:
        return applications.resnet50.preprocess_input
    if mode == PreprocessingMode.DENSENET:
        return applications.densenet.preprocess_input
    if mode == PreprocessingMode.EFFICIENTNET:
        return applications.efficientnet.preprocess_input
    raise ValueError(f"Preprocessing desconhecido: {mode}")


def build_model(task: ClinicalTask, arch: str) -> tf.keras.Model:
    """
    Monta o modelo: backbone ImageNet + GAP + dense + dropout + head específica da task.
    """
    if arch not in _BACKBONE_FACTORY:
        raise ValueError(f"Arquitetura desconhecida: {arch}")
    factory, default_mode = _BACKBONE_FACTORY[arch]
    # Se a task não override'ou o modo, usamos o default da arquitetura.
    # (Isso evita o bug da EfficientNetB0.)
    preproc_mode = task.preprocessing_mode if task.preprocessing_mode != PreprocessingMode.RESCALE_01 else default_mode

    h, w = task.input_size
    input_tensor = layers.Input(shape=(h, w, 3))
    # Aplicamos o preprocessing como camada interna — assim o modelo salvo é self-contained.
    x = layers.Lambda(_preprocess_fn(preproc_mode), name="preproc")(input_tensor)
    backbone = factory(weights="imagenet", include_top=False, input_tensor=x)
    backbone.trainable = False  # Fase 1

    x = layers.GlobalAveragePooling2D()(backbone.output)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    output = layers.Dense(task.output_units, activation=task.output_activation)(x)
    return models.Model(input_tensor, output), backbone


def compile_model(model: tf.keras.Model, task: ClinicalTask, lr: float) -> None:
    metric_list: list = ["accuracy"]
    if task.is_binary:
        metric_list.append(metrics.AUC(name="auc"))
    model.compile(optimizer=optimizers.Adam(lr), loss=task.loss, metrics=metric_list)


# ------------------------------ data pipeline ------------------------------

def _load_split(root: Path, split: str, task: ClinicalTask, batch_size: int) -> tf.data.Dataset:
    """Carrega uma partição (train/val/test) assumindo estrutura `<split>/<label>/*.jpg`."""
    split_dir = root / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split '{split}' ausente: {split_dir}")

    # image_dataset_from_directory já cuida do batching + one-hot.
    label_mode = "binary" if task.is_binary else "categorical"
    return tf.keras.utils.image_dataset_from_directory(
        str(split_dir),
        labels="inferred",
        label_mode=label_mode,
        class_names=task.labels,   # garante ordem consistente com task.labels
        image_size=task.input_size,
        batch_size=batch_size,
        shuffle=(split == "train"),
        seed=42,
    )


def build_datasets(task: ClinicalTask, data_root: Path, batch_size: int) -> tuple:
    train_ds = _load_split(data_root, "train", task, batch_size)
    val_ds = _load_split(data_root, "val", task, batch_size)
    try:
        test_ds = _load_split(data_root, "test", task, batch_size)
    except FileNotFoundError:
        test_ds = None
    return train_ds, val_ds, test_ds


# ------------------------------ class weighting ------------------------------

def compute_class_weights(train_ds: tf.data.Dataset, task: ClinicalTask) -> dict[int, float] | None:
    """
    Balanceamento via `class_weight` — a mesma técnica usada no treino original
    da pneumonia, generalizada para N classes. Só aplica para multi-class.
    """
    if task.is_binary:
        return None  # sklearn-style é mais natural para binário; simplificamos.
    counts = np.zeros(task.num_classes, dtype=np.int64)
    for _, y in train_ds.unbatch():
        counts[int(np.argmax(y.numpy()))] += 1
    total = counts.sum()
    weights = total / (task.num_classes * np.maximum(counts, 1))
    return {i: float(w) for i, w in enumerate(weights)}


# ------------------------------ treinamento ------------------------------

def train(
    task_id: str,
    arch: str,
    data_root: Path,
    output_dir: Path,
    epochs_phase1: int,
    epochs_phase2: int,
    batch_size: int,
    learning_rate_phase1: float,
    learning_rate_phase2: float,
    seed: int,
) -> dict:
    set_seeds(seed)
    task = task_registry.get(task_id)
    print(f"\n🧪 Tarefa: {task.name} ({task.problem_type.value}, {task.num_classes} classes)")
    print(f"🏗  Arquitetura: {arch} | input_size={task.input_size}")

    train_ds, val_ds, test_ds = build_datasets(task, data_root, batch_size)
    class_weight = compute_class_weights(train_ds, task)
    if class_weight:
        print(f"⚖  class_weight = {class_weight}")

    model, backbone = build_model(task, arch)
    compile_model(model, task, learning_rate_phase1)
    print(f"📊 Parâmetros totais: {model.count_params():,}")

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"{arch}_best.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt_path), save_best_only=True,
                                           monitor="val_accuracy", mode="max"),
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True,
                                          monitor="val_accuracy", mode="max"),
    ]

    # Fase 1: backbone congelado.
    print("\n=== Fase 1: Transfer Learning (backbone congelado) ===")
    hist1 = model.fit(train_ds, validation_data=val_ds,
                      epochs=epochs_phase1, callbacks=callbacks,
                      class_weight=class_weight)

    # Fase 2: descongela e re-compila com LR menor.
    print("\n=== Fase 2: Fine-tuning (backbone destravado) ===")
    backbone.trainable = True
    compile_model(model, task, learning_rate_phase2)
    hist2 = model.fit(train_ds, validation_data=val_ds,
                      epochs=epochs_phase2, callbacks=callbacks,
                      class_weight=class_weight)

    # Salva modelo final usando o padrão da task (pneumonia: flat; outras: <task_id>/<arch>...)
    final_path = task.model_path(output_dir, arch)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(final_path)
    print(f"\n💾 Modelo final salvo em {final_path}")

    # Avaliação
    metrics_summary: dict = {}
    if test_ds is not None:
        print("\n=== Avaliação no conjunto de teste ===")
        eval_results = model.evaluate(test_ds, return_dict=True)
        metrics_summary = {k: float(v) for k, v in eval_results.items()}
        print(metrics_summary)

    # Persiste CSV das métricas (mesmo padrão de `results/`)
    results_dir = _REPO_ROOT / "results" / task.id
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{arch}_detailed_metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics_summary.items():
            writer.writerow([k, v])
    print(f"📈 Métricas gravadas em {csv_path}")

    return metrics_summary


# ------------------------------ CLI ------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Treina qualquer ClinicalTask usando o protocolo de 2 fases.")
    parser.add_argument("--task", required=True, help=f"ID da task. Disponíveis: {task_registry.ids()}")
    parser.add_argument("--architecture", required=True, choices=list(_BACKBONE_FACTORY.keys()))
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Diretório com subpastas train/ val/ test/")
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "models",
                        help="Onde salvar os modelos (default: ./models)")
    parser.add_argument("--epochs-phase1", type=int, default=10)
    parser.add_argument("--epochs-phase2", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-phase1", type=float, default=1e-3)
    parser.add_argument("--lr-phase2", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        task_id=args.task,
        arch=args.architecture,
        data_root=args.data_root,
        output_dir=args.output_dir,
        epochs_phase1=args.epochs_phase1,
        epochs_phase2=args.epochs_phase2,
        batch_size=args.batch_size,
        learning_rate_phase1=args.lr_phase1,
        learning_rate_phase2=args.lr_phase2,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
