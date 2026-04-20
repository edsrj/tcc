#!/usr/bin/env python3
"""
Predição genérica para qualquer `ClinicalTask` registrado.

O `ClinicalPredictor` é agnóstico de tarefa: ele consulta o registry,
aplica o preprocessing correto por backbone (VGG/ResNet/DenseNet/EfficientNet),
e devolve um payload uniforme `{label: probabilidade}`.

Mantemos `PneumoniaPredictor` como subclasse fina — backward-compat para
código antigo que instanciava diretamente.
"""
from __future__ import annotations

import numpy as np
from pathlib import Path
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications import (
    densenet as keras_densenet,
    efficientnet as keras_efficientnet,
    resnet50 as keras_resnet,
    vgg16 as keras_vgg,
)

from tasks import ClinicalTask, PreprocessingMode, task_registry


def _resolve_models_dir(explicit: Path | str | None) -> Path:
    """Resolve `models/` relativo à raiz do repo, ou usa caminho explícito."""
    if explicit is not None:
        return Path(explicit)
    parent = Path(__file__).parent.parent / "models"
    if parent.exists():
        return parent
    if Path("models").exists():
        return Path("models")
    return parent  # mesmo que não exista, devolvemos p/ mensagens de erro consistentes


def _apply_preprocessing(img_array: np.ndarray, mode: PreprocessingMode) -> np.ndarray:
    """
    Aplica o preprocessing correto por backbone. Este é o bug que derrubou a
    EfficientNetB0 para 65% no projeto original — alimentá-la com [0,1] em vez
    de [0,255] faz a rede treinar sem aprender.
    """
    if mode == PreprocessingMode.RESCALE_01:
        return img_array.astype("float32") / 255.0
    arr = img_array.astype("float32")  # preprocess_input espera [0, 255]
    if mode == PreprocessingMode.VGG:
        return keras_vgg.preprocess_input(arr)
    if mode == PreprocessingMode.RESNET:
        return keras_resnet.preprocess_input(arr)
    if mode == PreprocessingMode.DENSENET:
        return keras_densenet.preprocess_input(arr)
    if mode == PreprocessingMode.EFFICIENTNET:
        return keras_efficientnet.preprocess_input(arr)
    raise ValueError(f"Preprocessing mode não suportado: {mode}")


class ClinicalPredictor:
    """Preditor genérico — carrega modelos por tarefa e faz inferência."""

    def __init__(self, models_dir: Path | str | None = None) -> None:
        self.models_dir = _resolve_models_dir(models_dir)
        # models[(task_id, arch)] = keras.Model
        self.models: dict[tuple[str, str], tf.keras.Model] = {}
        print(f"🔍 Diretório de modelos: {self.models_dir.absolute()}  (existe={self.models_dir.exists()})")

    # ---------- carregamento ----------

    def load_model(self, task_id: str, arch: str) -> bool:
        task = task_registry.get(task_id)
        model_path = task.model_path(self.models_dir, arch)
        if not model_path.exists():
            print(f"❌ Modelo {arch} para '{task_id}' não encontrado em {model_path}")
            return False
        try:
            self.models[(task_id, arch)] = tf.keras.models.load_model(model_path)
            print(f"✅ Carregado {arch} para '{task_id}' de {model_path}")
            return True
        except Exception as e:
            print(f"❌ Erro carregando {arch} para '{task_id}': {e}")
            return False

    def load_task(self, task_id: str) -> int:
        """Carrega todas as arquiteturas disponíveis de uma tarefa. Retorna quantas subiram."""
        task = task_registry.get(task_id)
        return sum(self.load_model(task_id, arch) for arch in task.architectures)

    def load_all(self) -> None:
        """Carrega todas as tarefas registradas (silencia ausentes)."""
        for task in task_registry.all():
            self.load_task(task.id)

    # ---------- preprocessing ----------

    def preprocess_image(self, image_path: str | Path, task: ClinicalTask) -> np.ndarray | None:
        try:
            img = Image.open(image_path)
            if img.mode != "RGB":
                img = img.convert("RGB")
            img = img.resize(task.input_size)
            arr = np.array(img)
            arr = _apply_preprocessing(arr, task.preprocessing_mode)
            return np.expand_dims(arr, axis=0)
        except Exception as e:
            print(f"Erro no preprocessing: {e}")
            return None

    # ---------- predição ----------

    def _raw_to_label_probs(self, raw: np.ndarray, task: ClinicalTask) -> dict[str, float]:
        """
        Converte a saída bruta do modelo em `{label: probabilidade}`.

        - Binário: 1 neurônio sigmoide = P(label[1]). `label[0]` é complemento.
        - Multi-class: N neurônios softmax (já somam 1).
        - Multi-label: N neurônios sigmoide, cada um independente.
        """
        vec = raw[0]
        if task.is_binary:
            pos = float(vec[0])
            return {task.labels[0]: 1.0 - pos, task.labels[1]: pos}
        return {label: float(p) for label, p in zip(task.labels, vec)}

    def predict_single(self, task_id: str, arch: str, image_path: str | Path) -> dict | None:
        task = task_registry.get(task_id)
        key = (task_id, arch)
        if key not in self.models and not self.load_model(task_id, arch):
            return None
        x = self.preprocess_image(image_path, task)
        if x is None:
            return None
        try:
            raw = self.models[key].predict(x, verbose=0)
        except Exception as e:
            print(f"Erro na predição {arch}/{task_id}: {e}")
            return None
        probs = self._raw_to_label_probs(raw, task)
        top_label = max(probs, key=probs.get)
        return {
            "task_id": task_id,
            "model": arch,
            "predicted_class": top_label,
            "confidence": probs[top_label],
            "probabilities": probs,
            "metrics": task.architecture_metrics.get(arch, {}),
        }

    def predict_ensemble(
        self,
        task_id: str,
        image_path: str | Path,
        archs: list[str] | None = None,
    ) -> dict | None:
        task = task_registry.get(task_id)
        if archs is None:
            # Usa top-3 por acurácia reportada; cai para todas se não houver métricas.
            metrics = task.architecture_metrics
            if metrics:
                archs = sorted(
                    task.architectures,
                    key=lambda a: metrics.get(a, {}).get("accuracy", 0),
                    reverse=True,
                )[:3]
            else:
                archs = task.architectures[:3]

        individual = []
        per_arch_probs: list[dict[str, float]] = []
        weights: list[float] = []

        for arch in archs:
            r = self.predict_single(task_id, arch, image_path)
            if r is None:
                continue
            individual.append(r)
            per_arch_probs.append(r["probabilities"])
            # Peso = acurácia reportada (fallback = 1.0)
            w = task.architecture_metrics.get(arch, {}).get("accuracy", 1.0)
            weights.append(float(w))

        if not individual:
            return None

        total = sum(weights)
        ensemble_probs: dict[str, float] = {label: 0.0 for label in task.labels}
        for probs, w in zip(per_arch_probs, weights):
            for label in task.labels:
                ensemble_probs[label] += probs[label] * w / total

        top_label = max(ensemble_probs, key=ensemble_probs.get)
        return {
            "task_id": task_id,
            "ensemble_result": {
                "predicted_class": top_label,
                "confidence": ensemble_probs[top_label],
                "probabilities": ensemble_probs,
            },
            "individual_results": individual,
            "models_used": [r["model"] for r in individual],
        }

    # ---------- utilitários de UI ----------

    def get_clinical_interpretation(self, task_id: str, result_or_probs: dict) -> str:
        """`result_or_probs` aceita tanto um dict de predict_single quanto `{label: p}`."""
        task = task_registry.get(task_id)
        probs = result_or_probs.get("probabilities", result_or_probs)
        if task.interpret_fn is not None:
            return task.interpret_fn(probs)
        top_label = max(probs, key=probs.get)
        return f"Classe predita: {top_label} ({probs[top_label]:.1%})"

    def get_available_models(self, task_id: str) -> list[dict]:
        task = task_registry.get(task_id)
        return [
            {"name": arch, "info": task.architecture_metrics.get(arch, {})}
            for arch in task.architectures
            if task.model_path(self.models_dir, arch).exists()
        ]

    def get_available_tasks(self) -> list[dict]:
        out = []
        for task in task_registry.all():
            available_archs = [
                arch for arch in task.architectures
                if task.model_path(self.models_dir, arch).exists()
            ]
            out.append({
                "id": task.id,
                "name": task.name,
                "modality": task.modality,
                "labels": task.labels,
                "problem_type": task.problem_type.value,
                "description": task.description,
                "available_architectures": available_archs,
                "has_models": bool(available_archs),
            })
        return out


class PneumoniaPredictor(ClinicalPredictor):
    """
    Compat: instanciação antiga `PneumoniaPredictor()` continua funcionando.
    Delega à tarefa `chest_pneumonia`.
    """

    TASK_ID = "chest_pneumonia"

    def load_all_models(self) -> None:  # nome antigo
        self.load_task(self.TASK_ID)

    def predict_single_model(self, model_name: str, image_path) -> dict | None:
        return self.predict_single(self.TASK_ID, model_name, image_path)

    def predict_ensemble(self, image_path, models_to_use=None) -> dict | None:  # noqa: D401
        return super().predict_ensemble(self.TASK_ID, image_path, models_to_use)

    def get_available_models(self, task_id: str | None = None) -> list[dict]:  # type: ignore[override]
        return super().get_available_models(task_id or self.TASK_ID)

    def get_clinical_interpretation(self, result) -> str:  # type: ignore[override]
        return super().get_clinical_interpretation(self.TASK_ID, result)

    @property
    def model_info(self) -> dict:
        return task_registry.get(self.TASK_ID).architecture_metrics
