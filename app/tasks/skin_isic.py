"""
Classificação de lesões de pele — ISIC 2019 (8 classes, multi-class mutuamente exclusivo).

Dataset: https://challenge.isic-archive.com/data/#2019
  - ~25.000 imagens dermoscópicas
  - CSV com colunas one-hot: MEL, NV, BCC, AK, BKL, DF, VASC, SCC, UNK

Treinamento: `python scripts/train_task.py --task skin_isic --architecture VGG16`
"""
from .base import ClinicalTask, PreprocessingMode, ProblemType
from .registry import task_registry


ISIC_LABELS = [
    "MEL",   # Melanoma
    "NV",    # Nevo melanocítico
    "BCC",   # Carcinoma basocelular
    "AK",    # Ceratose actínica
    "BKL",   # Ceratose benigna
    "DF",    # Dermatofibroma
    "VASC",  # Lesão vascular
    "SCC",   # Carcinoma espinocelular
]


def _interpret_isic(probs: dict) -> str:
    top_label = max(probs, key=probs.get)
    top_prob = probs[top_label]
    malignant = {"MEL", "BCC", "SCC"}
    if top_label in malignant and top_prob > 0.5:
        return f"⚠️ SUSPEITA DE LESÃO MALIGNA ({top_label}, confiança {top_prob:.1%}). Avaliação dermatológica urgente."
    if top_prob > 0.7:
        return f"ℹ️ Classificação provável: {top_label} ({top_prob:.1%})."
    return "❓ INCONCLUSIVO: confiança baixa, recomenda-se avaliação dermatoscópica presencial."


SKIN_ISIC = ClinicalTask(
    id="skin_isic",
    name="Lesões de Pele (ISIC 2019)",
    modality="dermoscopy",
    labels=ISIC_LABELS,
    input_size=(224, 224),
    preprocessing_mode=PreprocessingMode.VGG,  # sobrescrever em fine-tune por arquitetura
    problem_type=ProblemType.MULTICLASS,
    architectures=["VGG16", "DenseNet121", "ResNet50", "EfficientNetB0"],
    interpret_fn=_interpret_isic,
    description="8 classes de lesões dermatoscópicas (melanoma, nevo, BCC, SCC, etc). "
                "Dataset ISIC 2019 Challenge.",
)

task_registry.register(SKIN_ISIC)
