"""
Classificação de tumores cerebrais em MRI — 4 classes.

Dataset: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
  - ~7.000 imagens MRI T1/T2
  - Estrutura de pastas: glioma/, meningioma/, pituitary/, notumor/

Preprocessing específico: imagens são grayscale → replicar canal para 3D.

Treinamento: `python scripts/train_task.py --task brain_mri --architecture VGG16`
"""
from .base import ClinicalTask, PreprocessingMode, ProblemType
from .registry import task_registry


BRAIN_LABELS = ["glioma", "meningioma", "pituitary", "notumor"]


def _interpret_brain(probs: dict) -> str:
    top_label = max(probs, key=probs.get)
    top_prob = probs[top_label]
    if top_label == "notumor":
        if top_prob > 0.85:
            return f"✅ Sem evidência de tumor ({top_prob:.1%})."
        return f"🔵 Provável ausência de tumor ({top_prob:.1%}). Acompanhamento recomendado."
    return f"⚠️ SUSPEITA DE {top_label.upper()} ({top_prob:.1%}). Avaliação neurológica/neurocirúrgica necessária."


BRAIN_MRI = ClinicalTask(
    id="brain_mri",
    name="Tumores Cerebrais (MRI)",
    modality="mri",
    labels=BRAIN_LABELS,
    input_size=(224, 224),
    preprocessing_mode=PreprocessingMode.VGG,
    problem_type=ProblemType.MULTICLASS,
    architectures=["VGG16", "DenseNet121", "ResNet50", "EfficientNetB0"],
    interpret_fn=_interpret_brain,
    description="Classificação multi-classe de tumores cerebrais em MRI (glioma, meningioma, "
                "adenoma hipofisário ou ausência de tumor).",
)

task_registry.register(BRAIN_MRI)
