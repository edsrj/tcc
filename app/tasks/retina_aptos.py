"""
Graduação de retinopatia diabética — APTOS 2019 (5 classes ordinais).

Dataset: https://www.kaggle.com/c/aptos2019-blindness-detection
  - ~3.700 imagens de fundo de olho
  - CSV: id_code,diagnosis (0=sem DR, 1=leve, 2=moderada, 3=severa, 4=proliferativa)

Métrica primária: Quadratic Weighted Kappa (não acurácia — as classes são ordinais).

Treinamento: `python scripts/train_task.py --task retina_aptos --architecture DenseNet121`
"""
from .base import ClinicalTask, PreprocessingMode, ProblemType
from .registry import task_registry


APTOS_LABELS = [
    "0-Sem retinopatia",
    "1-Leve",
    "2-Moderada",
    "3-Severa",
    "4-Proliferativa",
]


def _interpret_aptos(probs: dict) -> str:
    top_label = max(probs, key=probs.get)
    top_prob = probs[top_label]
    severity = int(top_label.split("-")[0])
    if severity >= 3:
        return f"⚠️ RETINOPATIA {top_label} (confiança {top_prob:.1%}). Encaminhamento oftalmológico urgente."
    if severity == 2:
        return f"🔶 RETINOPATIA MODERADA ({top_prob:.1%}). Avaliação oftalmológica recomendada."
    if severity == 1:
        return f"🔸 RETINOPATIA LEVE ({top_prob:.1%}). Acompanhamento periódico."
    return f"✅ Sem sinais de retinopatia ({top_prob:.1%})."


RETINA_APTOS = ClinicalTask(
    id="retina_aptos",
    name="Retinopatia Diabética (APTOS 2019)",
    modality="fundus",
    labels=APTOS_LABELS,
    # Idealmente 380x380 para EfficientNetB4, mas mantemos 224 compatível com o zoo atual.
    input_size=(224, 224),
    preprocessing_mode=PreprocessingMode.DENSENET,
    problem_type=ProblemType.MULTICLASS,
    architectures=["VGG16", "DenseNet121", "ResNet50", "EfficientNetB0"],
    interpret_fn=_interpret_aptos,
    description="Classificação ordinal (5 graus) de retinopatia diabética em imagens de fundo de olho. "
                "Métrica primária: Quadratic Weighted Kappa.",
)

task_registry.register(RETINA_APTOS)
