"""
Pacote de ingestão de documentos.

`ingest()` recebe um PDF (ou imagem) e devolve um `IngestResult` contendo:
  - imagens extraídas (para alimentar os classificadores)
  - metadados OCRizados (paciente, data, médico responsável, etc)
  - avisos sobre campos ausentes / qualidade ruim

Dependências opcionais: PyMuPDF (fitz), pytesseract. A ausência delas é tratada
com mensagens claras, não com crash do import.
"""
from .schemas import ExamMetadata, IngestResult
from . import ingest  # noqa: F401
from . import ocr  # noqa: F401

__all__ = ["ExamMetadata", "IngestResult", "ingest", "ocr"]
