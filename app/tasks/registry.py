"""Registry global de `ClinicalTask`. Fonte única de verdade para tarefas disponíveis."""
from __future__ import annotations

from .base import ClinicalTask


class TaskRegistry:
    def __init__(self) -> None:
        self._tasks: dict[str, ClinicalTask] = {}

    def register(self, task: ClinicalTask) -> None:
        if task.id in self._tasks:
            raise ValueError(f"Tarefa '{task.id}' já registrada")
        self._tasks[task.id] = task

    def get(self, task_id: str) -> ClinicalTask:
        if task_id not in self._tasks:
            raise KeyError(f"Tarefa desconhecida: '{task_id}'. Disponíveis: {list(self._tasks)}")
        return self._tasks[task_id]

    def all(self) -> list[ClinicalTask]:
        return list(self._tasks.values())

    def ids(self) -> list[str]:
        return list(self._tasks.keys())


task_registry = TaskRegistry()
