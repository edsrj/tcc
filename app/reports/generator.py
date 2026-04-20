"""
Geração de laudo clínico em PDF.

`render_report()` combina metadados do paciente + resultados de predição em um
relatório estruturado. Usa WeasyPrint (HTML → PDF).

Disclaimer legal: este é um artefato educacional. A mensagem
  "Ferramenta de apoio ao diagnóstico — não substitui avaliação médica"
está cravada no template e não deve ser removida.
"""
from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

from tasks.base import ClinicalTask


_TEMPLATE_DIR = Path(__file__).parent.parent / "templates"


def _encode_image_b64(path: Path) -> str:
    """Embute a imagem no HTML via data URI — evita dependência de FS pelo renderer."""
    try:
        return base64.b64encode(path.read_bytes()).decode("ascii")
    except Exception:
        return ""


def _render_html(
    task: ClinicalTask,
    metadata: dict,
    predictions: list[dict],
    source_pdf: Optional[str],
    images_dir: Path,
) -> str:
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("report.html")

    # Embute cada imagem como base64 para o WeasyPrint não precisar de file:// absoluto
    enriched = []
    for p in predictions:
        image_name = p.get("image")
        image_path = images_dir / image_name if image_name else None
        img_b64 = _encode_image_b64(image_path) if image_path and image_path.exists() else ""
        enriched.append({
            "image_name": image_name,
            "image_b64": img_b64,
            "predicted_class": p["result"]["predicted_class"],
            "confidence": p["result"]["confidence"] * 100,
            "probabilities": {k: v * 100 for k, v in p["result"]["probabilities"].items()},
        })

    return template.render(
        task={"id": task.id, "name": task.name, "modality": task.modality,
              "labels": task.labels, "description": task.description},
        metadata=metadata,
        predictions=enriched,
        source_pdf=source_pdf,
        generated_at=datetime.now().strftime("%d/%m/%Y %H:%M"),
    )


def render_report(
    task: ClinicalTask,
    metadata: dict,
    predictions: list[dict],
    source_pdf: Optional[str],
    images_dir: Path,
) -> bytes:
    """Gera o PDF. Requer WeasyPrint instalado (+ libs de sistema cairo/pango)."""
    html = _render_html(task, metadata, predictions, source_pdf, Path(images_dir))
    try:
        from weasyprint import HTML
    except ImportError as e:
        raise RuntimeError(
            "WeasyPrint não instalado. Rode `pip install weasyprint` e instale "
            "as libs de sistema (apt install libpango-1.0-0 libpangoft2-1.0-0)."
        ) from e
    return HTML(string=html).write_pdf()
