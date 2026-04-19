"""Schemas para ingestão de documentos."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class ExamMetadata:
    """
    Metadados extraídos via OCR de um laudo/exame.
    Todos os campos são opcionais — campos ausentes viram None, o pipeline
    prossegue com warnings em vez de falhar.
    """
    patient_name: Optional[str] = None
    patient_id: Optional[str] = None
    patient_age: Optional[str] = None
    patient_sex: Optional[str] = None
    exam_date: Optional[str] = None
    modality: Optional[str] = None
    referring_physician: Optional[str] = None
    clinical_indication: Optional[str] = None
    findings: Optional[str] = None
    raw_text: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    def is_empty(self) -> bool:
        return all(v is None or v == "" for k, v in self.to_dict().items() if k != "raw_text")


@dataclass
class IngestResult:
    source_path: Path
    images: list[Path] = field(default_factory=list)
    metadata: ExamMetadata = field(default_factory=ExamMetadata)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source_path": str(self.source_path),
            "images": [str(p) for p in self.images],
            "metadata": self.metadata.to_dict(),
            "warnings": self.warnings,
        }
