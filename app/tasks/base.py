"""Definição de `ClinicalTask` — o contrato que descreve uma tarefa de classificação."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional


class PreprocessingMode(str, Enum):
    """
    Cada backbone do Keras.applications espera um range/ordem de canais diferente.
    Aplicar o preprocessing errado é um erro silencioso — a rede treina mas não
    aprende (foi o que aconteceu com EfficientNetB0 no projeto original).
    """

    RESCALE_01 = "rescale_01"        # img / 255.0 — o que o pipeline antigo usava
    VGG = "vgg"                      # keras.applications.vgg16.preprocess_input
    RESNET = "resnet"                # keras.applications.resnet50.preprocess_input
    DENSENET = "densenet"            # keras.applications.densenet.preprocess_input
    EFFICIENTNET = "efficientnet"    # keras.applications.efficientnet.preprocess_input


class ProblemType(str, Enum):
    BINARY = "binary"                # 1 neurônio sigmoide, BCE
    MULTICLASS = "multiclass"        # N neurônios softmax, CCE (mutuamente exclusivos)
    MULTILABEL = "multilabel"        # N neurônios sigmoide, BCE (não-exclusivos)


@dataclass
class ClinicalTask:
    """
    Descreve uma tarefa de classificação de imagens médicas.

    Os campos que mais importam:
      - `labels`: nomes das classes na ORDEM em que o modelo emite probabilidades.
        Para tarefa binária, convenção: `labels[0]` = classe negativa, `labels[1]` = positiva
        (o modelo original emite 1 neurônio = P(pneumonia), i.e. da classe positiva).
      - `preprocessing_mode`: backbone-específico. Ver `PreprocessingMode`.
      - `threshold_map`: override do 0.5 padrão por label (útil p/ calibrar sensibilidade
        vs especificidade em triagem clínica).
      - `interpret_fn`: função opcional que recebe `{label: prob}` e devolve string clínica.
    """

    id: str
    name: str
    modality: str
    labels: list[str]
    input_size: tuple[int, int] = (224, 224)
    preprocessing_mode: PreprocessingMode = PreprocessingMode.RESCALE_01
    problem_type: ProblemType = ProblemType.BINARY
    architectures: list[str] = field(default_factory=lambda: ["VGG16", "DenseNet121", "ResNet50", "EfficientNetB0"])
    # Default: `models/<task_id>/<arch>_final.keras`. A task antiga (chest_pneumonia) override
    # para manter compatibilidade com os pesos já treinados em `models/<arch>_final.keras`.
    model_filename_pattern: str = "{task_id}/{arch}_final.keras"
    architecture_metrics: dict[str, dict] = field(default_factory=dict)
    threshold_map: dict[str, float] = field(default_factory=dict)
    interpret_fn: Optional[Callable[[dict], str]] = None
    description: str = ""

    @property
    def num_classes(self) -> int:
        return len(self.labels)

    @property
    def is_binary(self) -> bool:
        return self.problem_type == ProblemType.BINARY

    @property
    def output_activation(self) -> str:
        if self.problem_type == ProblemType.MULTICLASS:
            return "softmax"
        return "sigmoid"

    @property
    def output_units(self) -> int:
        if self.problem_type == ProblemType.BINARY:
            return 1
        return self.num_classes

    @property
    def loss(self) -> str:
        if self.problem_type == ProblemType.MULTICLASS:
            return "categorical_crossentropy"
        return "binary_crossentropy"

    def threshold_for(self, label: str) -> float:
        return self.threshold_map.get(label, 0.5)

    def model_path(self, models_dir: Path, arch: str) -> Path:
        return Path(models_dir) / self.model_filename_pattern.format(arch=arch, task_id=self.id)
