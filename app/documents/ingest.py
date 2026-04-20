"""
Ingestão de PDFs / imagens.

Fluxo para PDF:
  1. Extrai imagens embutidas (radiografias geralmente vêm como XObject)
  2. Se nenhuma imagem embutida → renderiza cada página como PNG (fallback)
  3. Extrai texto de todas as páginas e passa ao extrator OCR
"""
from __future__ import annotations

import io
import uuid
from pathlib import Path

from PIL import Image

from .schemas import ExamMetadata, IngestResult
from . import ocr


def _extract_pdf_images_and_text(pdf_path: Path, output_dir: Path) -> tuple[list[Path], str, list[str]]:
    """Requer PyMuPDF. Devolve (caminhos de imagens, texto bruto, warnings)."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return [], "", ["PyMuPDF não instalado — rode `pip install PyMuPDF`"]

    warnings: list[str] = []
    images: list[Path] = []
    raw_text_parts: list[str] = []

    doc = fitz.open(str(pdf_path))
    base = pdf_path.stem

    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            raw_text_parts.append(page.get_text())

            # Imagens embutidas (XObjects)
            for img_index, img in enumerate(page.get_images(full=True)):
                xref = img[0]
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if pix.n - pix.alpha >= 4:  # CMYK → converter para RGB
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    out_name = f"{base}_p{page_index + 1}_i{img_index + 1}_{uuid.uuid4().hex[:8]}.png"
                    out_path = output_dir / out_name
                    pix.save(str(out_path))
                    images.append(out_path)
                except Exception as e:
                    warnings.append(f"Imagem embutida p{page_index + 1}/{img_index + 1}: {e}")

        # Fallback: se nenhuma imagem embutida, rasteriza cada página como PNG
        if not images:
            warnings.append("Nenhuma imagem embutida encontrada — renderizando páginas como PNG.")
            for page_index in range(len(doc)):
                page = doc[page_index]
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom p/ melhor qualidade
                out_name = f"{base}_p{page_index + 1}_render_{uuid.uuid4().hex[:8]}.png"
                out_path = output_dir / out_name
                pix.save(str(out_path))
                images.append(out_path)
    finally:
        doc.close()

    return images, "\n".join(raw_text_parts), warnings


def ingest(path: Path | str, output_dir: Path | str) -> IngestResult:
    """
    Ingere um arquivo e devolve `IngestResult`.

    PDFs: extrai imagens + OCR.
    Imagens: faz pass-through (retorna a própria imagem) e OCR do conteúdo visual.
    """
    src = Path(path).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    result = IngestResult(source_path=src)

    if not src.exists():
        result.warnings.append(f"Arquivo não encontrado: {src}")
        return result

    suffix = src.suffix.lower()

    if suffix == ".pdf":
        images, raw_text, warnings = _extract_pdf_images_and_text(src, out)
        result.images.extend(images)
        result.warnings.extend(warnings)

        # OCR: se o texto nativo do PDF já veio bom, usamos ele; senão, OCRizamos
        # a primeira página renderizada (é onde costumam estar os metadados).
        if raw_text and raw_text.strip():
            metadata = ocr.extract_metadata_from_text(raw_text)
        elif images:
            metadata = ocr.extract_metadata_from_image(images[0])
        else:
            metadata = ExamMetadata()
            result.warnings.append("PDF sem conteúdo extraível.")
        result.metadata = metadata

    elif suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}:
        # Pass-through da imagem; OCR opcional por cima.
        result.images.append(src)
        try:
            result.metadata = ocr.extract_metadata_from_image(src)
        except Exception as e:
            result.warnings.append(f"OCR falhou: {e}")

    else:
        result.warnings.append(f"Formato não suportado: {suffix}")

    if result.metadata.is_empty():
        result.warnings.append("Nenhum metadado reconhecido — revise o exame manualmente.")

    return result
