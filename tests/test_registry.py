"""Regression tests for `tasks.registry`."""
import pytest

from tasks import task_registry
from tasks.base import ClinicalTask, PreprocessingMode, ProblemType


def test_registry_has_four_canonical_tasks():
    ids = set(task_registry.ids())
    assert {"chest_pneumonia", "skin_isic", "retina_aptos", "brain_mri"}.issubset(ids)


def test_chest_pneumonia_preserves_original_labels():
    task = task_registry.get("chest_pneumonia")
    assert task.labels == ["normal", "pneumonia"]
    assert task.is_binary
    assert task.output_units == 1
    assert task.output_activation == "sigmoid"
    assert task.loss == "binary_crossentropy"


def test_multiclass_output_schema():
    task = task_registry.get("brain_mri")
    assert task.num_classes == 4
    assert task.output_units == 4
    assert task.output_activation == "softmax"
    assert task.loss == "categorical_crossentropy"


def test_unknown_task_raises():
    with pytest.raises(KeyError):
        task_registry.get("does_not_exist")


def test_duplicate_registration_raises():
    task = ClinicalTask(
        id="chest_pneumonia",  # já registrado
        name="dup",
        modality="x",
        labels=["a", "b"],
    )
    with pytest.raises(ValueError):
        task_registry.register(task)


def test_threshold_map_defaults_to_half():
    task = task_registry.get("chest_pneumonia")
    assert task.threshold_for("normal") == 0.5
    assert task.threshold_for("ausente_no_map") == 0.5
