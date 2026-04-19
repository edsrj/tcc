"""Smoke tests for the documents ingestion pipeline."""
from pathlib import Path

from documents import ocr
from documents.schemas import ExamMetadata, IngestResult
from documents import ingest


SAMPLE_LAUDO = """
Nome do paciente: Maria Silva
Prontuário: ABC-12345
Idade: 62 anos
Sexo: Feminino
Data do exame: 12/03/2024
Exame: Radiografia de tórax PA + perfil
Médico solicitante: Dr. João Pereira
Indicação clínica: tosse produtiva há 5 dias, febre
Conclusão: Opacidade alveolar em lobo inferior direito, compatível com processo infeccioso.
"""


def test_regex_extractors_parse_laudo():
    meta = ocr.extract_metadata_from_text(SAMPLE_LAUDO)
    assert meta.patient_name == "Maria Silva"
    assert meta.patient_id == "ABC-12345"
    assert meta.exam_date == "12/03/2024"
    assert meta.patient_sex == "Feminino"
    assert "lobo inferior" in (meta.findings or "")


def test_empty_text_returns_empty_metadata():
    meta = ocr.extract_metadata_from_text("")
    assert meta.is_empty()


def test_ingest_of_missing_file_yields_warning(tmp_path):
    result = ingest.ingest(tmp_path / "naoexiste.pdf", tmp_path)
    assert isinstance(result, IngestResult)
    assert any("não encontrado" in w.lower() for w in result.warnings)


def test_ingest_of_unknown_format_warns(tmp_path):
    fake = tmp_path / "arquivo.xyz"
    fake.write_bytes(b"dummy")
    result = ingest.ingest(fake, tmp_path)
    assert any("não suportado" in w.lower() for w in result.warnings)


def test_exam_metadata_dict_roundtrip():
    m = ExamMetadata(patient_name="X", exam_date="01/01/2024")
    d = m.to_dict()
    assert d["patient_name"] == "X"
    assert d["patient_id"] is None
    assert not m.is_empty()
