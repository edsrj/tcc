"""
Pacote de tarefas clínicas.

Cada tarefa (pneumonia em RX de tórax, lesões de pele ISIC, retinografia APTOS,
tumores cerebrais em MRI...) é uma instância de `ClinicalTask` registrada no
`task_registry`. A infraestrutura de predição (`app.model_predictor`) e a UI
Flask (`app.app`) consultam o registry pelo `task_id` — adicionar uma nova
tarefa é questão de criar um novo módulo aqui e chamar `task_registry.register()`.
"""
from .base import ClinicalTask, PreprocessingMode, ProblemType
from .registry import task_registry

# Side-effect imports: cada módulo registra sua task ao ser importado.
from . import chest_xray  # noqa: F401
from . import skin_isic  # noqa: F401
from . import retina_aptos  # noqa: F401
from . import brain_mri  # noqa: F401

__all__ = ["ClinicalTask", "PreprocessingMode", "ProblemType", "task_registry"]
