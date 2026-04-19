"""
OCR de laudos/exames: pytesseract (pt-BR) + extratores regex.

Laudos hospitalares brasileiros seguem padrões recorrentes; os regexes abaixo
cobrem os mais comuns. Nenhum campo é obrigatório — falha em extrair um campo
vira `None` no `ExamMetadata`, não exceção.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from .schemas import ExamMetadata


# Cada padrão: (nome_campo, regex). Case-insensitive, multiline.
# O primeiro grupo de captura é o valor extraído.
# `[^\n]` = "qualquer coisa menos quebra de linha" → cada campo casa só até o fim da linha.
_FIELD_PATTERNS: list[tuple[str, str]] = [
    ("patient_name",         r"(?:Paciente|Nome(?:\s+do\s+paciente)?)\s*[:\-]\s*([^\n]{2,80}?)\s*$"),
    ("patient_id",           r"(?:Prontu[áa]rio|Matr[íi]cula|ID\s+do\s+paciente)\s*[:\-]\s*([A-Z0-9\-\./]{3,30})"),
    ("patient_age",          r"(?:Idade)\s*[:\-]\s*(\d{1,3}(?:\s*anos?)?)"),
    ("patient_sex",          r"(?:Sexo)\s*[:\-]\s*(Masculino|Feminino|M|F)\b"),
    ("exam_date",            r"(?:Data(?:\s+do\s+exame)?|Data\s+de\s+realiza[çc][ãa]o)\s*[:\-]\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})"),
    ("modality",             r"(?:Exame|Modalidade|Tipo\s+de\s+exame)\s*[:\-]\s*([^\n]{3,80}?)\s*$"),
    ("referring_physician",  r"(?:M[ée]dico(?:\s+solicitante|\s+respons[áa]vel)?|Solicitante)\s*[:\-]\s*([^\n]{3,80}?)\s*$"),
    ("clinical_indication",  r"(?:Indica[çc][ãa]o\s+cl[íi]nica|Hist[óo]ria\s+cl[íi]nica)\s*[:\-]\s*([^\n]{3,200})"),
    ("findings",             r"(?:Achados|Conclus[ãa]o|Impress[ãa]o\s+diagn[óo]stica)\s*[:\-]\s*([^\n]{3,500})"),
]


def _run_tesseract(image_path: Path) -> Optional[str]:
    try:
        import pytesseract
        from PIL import Image as PILImage
    except ImportError:
        return None
    try:
        return pytesseract.image_to_string(PILImage.open(image_path), lang="por")
    except pytesseract.TesseractNotFoundError:
        return None
    except Exception:
        # Tenta sem lang específica, pode não ter o pacote pt-BR
        try:
            return pytesseract.image_to_string(PILImage.open(image_path))
        except Exception:
            return None


def extract_metadata_from_text(text: str) -> ExamMetadata:
    """Extrai campos padrão via regex. Preserva o texto bruto em `raw_text`."""
    fields: dict[str, Optional[str]] = {}
    for field_name, pattern in _FIELD_PATTERNS:
        m = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            fields[field_name] = m.group(1).strip()
    metadata = ExamMetadata(raw_text=text, **fields)  # type: ignore[arg-type]
    return metadata


def extract_metadata_from_image(image_path: Path) -> ExamMetadata:
    """OCR + extração. Se Tesseract indisponível, devolve `ExamMetadata` vazio."""
    text = _run_tesseract(Path(image_path))
    if not text:
        return ExamMetadata()
    return extract_metadata_from_text(text)
