"""Tarefa de pneumonia em radiografias de tórax — o modelo original do TCC."""
from .base import ClinicalTask, PreprocessingMode, ProblemType
from .registry import task_registry


def _interpret_pneumonia(probs: dict) -> str:
    """Mantém a interpretação clínica do `model_predictor.PneumoniaPredictor` original."""
    pneumonia_prob = probs.get("pneumonia", 0.0)
    if pneumonia_prob > 0.5:
        if pneumonia_prob > 0.9:
            return "⚠️ ALTO RISCO: Sinais claros sugestivos de pneumonia. Consulte um médico imediatamente."
        if pneumonia_prob > 0.7:
            return "🔶 RISCO MODERADO: Possíveis sinais de pneumonia. Recomenda-se avaliação médica."
        return "🔸 RISCO BAIXO: Alguns sinais sugestivos. Monitore sintomas e consulte se necessário."
    normal_prob = 1 - pneumonia_prob
    if normal_prob > 0.9:
        return "✅ BAIXO RISCO: Imagem aparenta normalidade. Continue monitoramento preventivo."
    if normal_prob > 0.7:
        return "🔵 PROVÁVEL NORMAL: Imagem com poucas alterações suspeitas."
    return "❓ INCONCLUSIVO: Análise incerta. Recomenda-se nova imagem ou avaliação médica."


CHEST_PNEUMONIA = ClinicalTask(
    id="chest_pneumonia",
    name="Pneumonia em Radiografia de Tórax",
    modality="chest_xray",
    # labels[0] = classe negativa; labels[1] = classe positiva (P(pneumonia) = saída[0])
    labels=["normal", "pneumonia"],
    input_size=(224, 224),
    # NB: o pipeline original usou RESCALE_01 para TODAS as arquiteturas, o que
    # explica a baixa performance da EfficientNet (65%). Ao re-treinar, use
    # PreprocessingMode.EFFICIENTNET para a EfficientNetB0.
    preprocessing_mode=PreprocessingMode.RESCALE_01,
    problem_type=ProblemType.BINARY,
    architectures=["VGG16", "DenseNet121", "ResNet50", "EfficientNetB0"],
    # Backward-compat: o TCC original salvou em `models/<arch>_final.keras` (sem subdir).
    model_filename_pattern="{arch}_final.keras",
    architecture_metrics={
        "VGG16":          {"accuracy": 94.39, "sensitivity": 96.67, "specificity": 90.60,
                           "precision": 94.49, "auc": 97.52,
                           "description": "Melhor modelo geral com excelente balanceamento"},
        "DenseNet121":    {"accuracy": 91.99, "sensitivity": 93.33, "specificity": 89.74,
                           "precision": 93.83, "auc": 96.48,
                           "description": "Segunda melhor opção, boa eficiência"},
        "ResNet50":       {"accuracy": 88.14, "sensitivity": 91.28, "specificity": 83.33,
                           "precision": 89.66, "auc": 93.85,
                           "description": "Desempenho intermediário, rápido"},
        "EfficientNetB0": {"accuracy": 65.87, "sensitivity": 85.64, "specificity": 32.91,
                           "precision": 68.04, "auc": 69.23,
                           "description": "Menor performance (preprocessing incorreto no treino original)"},
    },
    threshold_map={"pneumonia": 0.5, "normal": 0.5},
    interpret_fn=_interpret_pneumonia,
    description="Classificação binária de radiografias de tórax em NORMAL vs PNEUMONIA. "
                "Treinado em ChestX-ray14 (8.374 imagens balanceadas).",
)

task_registry.register(CHEST_PNEUMONIA)
