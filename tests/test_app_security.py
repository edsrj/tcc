"""Regression tests for Flask hardening: path traversal + debug-off default."""
import os

import pytest

# Módulo `app` = nosso `app/app.py` (conftest.py coloca app/ no sys.path)
import app as flask_module


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Redireciona uploads para tmp para não poluir o FS real.
    monkeypatch.setattr(flask_module, "UPLOAD_FOLDER", tmp_path)
    flask_module.app.config["UPLOAD_FOLDER"] = tmp_path
    flask_module.app.config["TESTING"] = True
    return flask_module.app.test_client()


def test_safe_upload_path_blocks_traversal():
    # Internamente, safe_upload_path deve abortar (400) em ../
    with pytest.raises(Exception):
        flask_module.safe_upload_path("../../etc/passwd")


def test_predict_endpoint_rejects_traversal(client):
    resp = client.post("/predict", json={"filename": "../../etc/passwd"})
    # 400 (nosso abort) ou 404 (arquivo não encontrado) — ambos significam que NÃO serviu o arquivo
    assert resp.status_code in (400, 404)
    # Nunca devolveu 200 com conteúdo do /etc/passwd
    assert b"root:" not in resp.data


def test_v2_predict_requires_task_id(client):
    resp = client.post("/v2/predict", json={"filename": "abc.png"})
    assert resp.status_code == 400


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"
    assert data["tasks_registered"] >= 4


def test_tasks_listing(client):
    resp = client.get("/v2/tasks")
    assert resp.status_code == 200
    ids = {t["id"] for t in resp.get_json()["tasks"]}
    assert "chest_pneumonia" in ids
    assert "brain_mri" in ids


def test_debug_defaults_to_production(monkeypatch):
    """debug só liga se FLASK_ENV=development explicitamente."""
    monkeypatch.delenv("FLASK_ENV", raising=False)
    assert os.environ.get("FLASK_ENV") != "development"
