#!/usr/bin/env python3
"""
Aplicação Flask — interface web do TCC.

Originalmente dedicada à pneumonia; agora despacha por `task_id` para qualquer
`ClinicalTask` registrado em `tasks/`. Endpoints com sufixo `/v2/` usam o payload
genérico `{label: probability}`; os endpoints antigos permanecem compatíveis com
o UI existente.
"""

import os
import time
import uuid
import secrets
from datetime import datetime
from pathlib import Path

from flask import (
    Flask, render_template, request, jsonify,
    send_from_directory, abort, send_file,
)
from werkzeug.utils import secure_filename

from model_predictor import ClinicalPredictor, PneumoniaPredictor
from tasks import task_registry

# Configuração da aplicação
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB — PDFs de exame costumam ser maiores

UPLOAD_FOLDER = Path(os.environ.get("UPLOAD_FOLDER", "uploads")).resolve()
UPLOAD_FOLDER.mkdir(exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Extensões permitidas — PDF adicionado para ingestão de laudos/exames.
IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff", "tif"}
DOCUMENT_EXTENSIONS = {"pdf"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | DOCUMENT_EXTENSIONS

# Predictors: um genérico + backward-compat para código antigo.
predictor = ClinicalPredictor()
legacy_pneumonia_predictor = PneumoniaPredictor()


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def is_pdf(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() == "pdf"


def safe_upload_path(filename: str) -> Path:
    """
    Resolve `filename` sob `UPLOAD_FOLDER` e aborta com 400 se escapar do diretório.
    Fecha o path-traversal do `/predict` original (onde o cliente mandava o nome
    via JSON e o servidor confiava nele cegamente).
    """
    candidate = (UPLOAD_FOLDER / filename).resolve()
    try:
        candidate.relative_to(UPLOAD_FOLDER)
    except ValueError:
        abort(400, description="Caminho de arquivo inválido")
    return candidate


def get_file_size_mb(filepath: Path) -> float:
    return os.path.getsize(filepath) / (1024 * 1024)


# -------------------------------------------------------------------------
# Rotas — páginas
# -------------------------------------------------------------------------

@app.route("/")
def index():
    """Home: UI legada (pneumonia). Mantém compatibilidade com o template existente."""
    available_models = legacy_pneumonia_predictor.get_available_models()
    tasks = predictor.get_available_tasks()
    return render_template("index.html", models=available_models, tasks=tasks)


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/tasks")
def tasks_page():
    """Página que lista todas as tarefas disponíveis (chest X-ray, ISIC, APTOS, MRI)."""
    return render_template("tasks.html", tasks=predictor.get_available_tasks())


# -------------------------------------------------------------------------
# Rotas — API
# -------------------------------------------------------------------------

@app.route("/upload", methods=["POST"])
def upload_file():
    """Upload de imagem OU PDF. Para PDF, executa o pipeline de ingestão."""
    if "file" not in request.files:
        return jsonify({"error": "Nenhum arquivo enviado"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Nenhum arquivo selecionado"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Tipo de arquivo não permitido"}), 400

    filename = secure_filename(file.filename)
    unique_filename = f"{uuid.uuid4()}_{filename}"
    filepath = safe_upload_path(unique_filename)
    file.save(str(filepath))

    response = {
        "success": True,
        "filename": unique_filename,
        "original_filename": filename,
        "file_size_mb": round(get_file_size_mb(filepath), 2),
        "kind": "image",
    }

    # Se for PDF, ingere: extrai imagens + OCR dos metadados.
    if is_pdf(filename):
        try:
            from documents import ingest  # import tardio: reduz custo de startup quando não há PDFs
        except ImportError as e:
            return jsonify({"error": f"Ingestão de PDF indisponível: {e}"}), 500

        try:
            result = ingest.ingest(filepath, output_dir=UPLOAD_FOLDER)
        except Exception as e:
            return jsonify({"error": f"Falha na ingestão do PDF: {e}"}), 500

        response["kind"] = "pdf"
        response["extracted_images"] = [p.name for p in result.images]
        response["metadata"] = result.metadata.to_dict()
        response["warnings"] = result.warnings

    return jsonify(response)


@app.route("/predict", methods=["POST"])
def predict_legacy():
    """
    Endpoint legado: predição de pneumonia (compatibilidade com o UI existente).
    Payload: { filename, model?, ensemble? }
    """
    data = request.get_json(silent=True) or {}
    filename = data.get("filename")
    if not filename:
        return jsonify({"error": "Nome do arquivo não fornecido"}), 400

    model_name = data.get("model", "VGG16")
    use_ensemble = bool(data.get("ensemble", False))
    filepath = safe_upload_path(filename)
    if not filepath.exists():
        return jsonify({"error": "Arquivo não encontrado"}), 404

    start = time.time()
    try:
        if use_ensemble:
            result = legacy_pneumonia_predictor.predict_ensemble(str(filepath))
            if not result:
                return jsonify({"error": "Erro na predição ensemble"}), 500
            ensemble = result["ensemble_result"]
            interp = legacy_pneumonia_predictor.get_clinical_interpretation(ensemble)
            return jsonify({
                "success": True,
                "prediction_type": "ensemble",
                "predicted_class": ensemble["predicted_class"].upper(),
                "confidence": round(ensemble["confidence"] * 100, 2),
                "probabilities": {
                    "pneumonia": round(ensemble["probabilities"]["pneumonia"] * 100, 2),
                    "normal": round(ensemble["probabilities"]["normal"] * 100, 2),
                },
                "clinical_interpretation": interp,
                "individual_results": [{
                    "model": r["model"],
                    "predicted_class": r["predicted_class"].upper(),
                    "confidence": round(r["confidence"] * 100, 2),
                    "probabilities": {
                        "pneumonia": round(r["probabilities"]["pneumonia"] * 100, 2),
                        "normal": round(r["probabilities"]["normal"] * 100, 2),
                    },
                    "metrics": r["metrics"],
                } for r in result["individual_results"]],
                "models_used": result["models_used"],
                "processing_time": round(time.time() - start, 2),
            })

        result = legacy_pneumonia_predictor.predict_single_model(model_name, str(filepath))
        if not result:
            return jsonify({"error": f"Erro na predição com {model_name}"}), 500
        interp = legacy_pneumonia_predictor.get_clinical_interpretation(result)
        return jsonify({
            "success": True,
            "prediction_type": "single",
            "model": result["model"],
            "predicted_class": result["predicted_class"].upper(),
            "confidence": round(result["confidence"] * 100, 2),
            "probabilities": {
                "pneumonia": round(result["probabilities"]["pneumonia"] * 100, 2),
                "normal": round(result["probabilities"]["normal"] * 100, 2),
            },
            "clinical_interpretation": interp,
            "metrics": result["metrics"],
            "processing_time": round(time.time() - start, 2),
        })
    except Exception as e:
        return jsonify({"error": f"Erro no processamento: {e}"}), 500


@app.route("/v2/predict", methods=["POST"])
def predict_generic():
    """
    Endpoint genérico — qualquer tarefa registrada.
    Payload: { filename, task_id, model? | ensemble? }
    Resposta: { task, predictions: {label: prob}, predicted_class, confidence, ... }
    """
    data = request.get_json(silent=True) or {}
    filename = data.get("filename")
    task_id = data.get("task_id")
    if not filename or not task_id:
        return jsonify({"error": "filename e task_id são obrigatórios"}), 400

    try:
        task = task_registry.get(task_id)
    except KeyError as e:
        return jsonify({"error": str(e)}), 404

    filepath = safe_upload_path(filename)
    if not filepath.exists():
        return jsonify({"error": "Arquivo não encontrado"}), 404

    arch = data.get("model")
    use_ensemble = bool(data.get("ensemble", False))

    start = time.time()
    try:
        if use_ensemble:
            result = predictor.predict_ensemble(task_id, str(filepath))
            if not result:
                return jsonify({"error": "Erro na predição ensemble"}), 500
            ensemble = result["ensemble_result"]
            return jsonify({
                "success": True,
                "task": {"id": task.id, "name": task.name, "labels": task.labels},
                "prediction_type": "ensemble",
                "predicted_class": ensemble["predicted_class"],
                "confidence": round(ensemble["confidence"] * 100, 2),
                "predictions": {k: round(v * 100, 2) for k, v in ensemble["probabilities"].items()},
                "clinical_interpretation": predictor.get_clinical_interpretation(task_id, ensemble),
                "individual_results": [{
                    "model": r["model"],
                    "predicted_class": r["predicted_class"],
                    "predictions": {k: round(v * 100, 2) for k, v in r["probabilities"].items()},
                    "metrics": r["metrics"],
                } for r in result["individual_results"]],
                "models_used": result["models_used"],
                "processing_time": round(time.time() - start, 2),
            })

        if not arch:
            arch = task.architectures[0]
        result = predictor.predict_single(task_id, arch, str(filepath))
        if not result:
            return jsonify({"error": f"Erro na predição com {arch}"}), 500
        return jsonify({
            "success": True,
            "task": {"id": task.id, "name": task.name, "labels": task.labels},
            "prediction_type": "single",
            "model": result["model"],
            "predicted_class": result["predicted_class"],
            "confidence": round(result["confidence"] * 100, 2),
            "predictions": {k: round(v * 100, 2) for k, v in result["probabilities"].items()},
            "clinical_interpretation": predictor.get_clinical_interpretation(task_id, result),
            "metrics": result["metrics"],
            "processing_time": round(time.time() - start, 2),
        })
    except Exception as e:
        return jsonify({"error": f"Erro no processamento: {e}"}), 500


@app.route("/v2/tasks", methods=["GET"])
def list_tasks():
    return jsonify({"tasks": predictor.get_available_tasks()})


@app.route("/models", methods=["GET"])
def get_models():
    """Legado: modelos da tarefa pneumonia."""
    return jsonify({"models": legacy_pneumonia_predictor.get_available_models()})


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    # Usa safe_upload_path para validar; depois deixa send_from_directory servir.
    safe_upload_path(filename)
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/report/<exam_id>", methods=["POST"])
def generate_report(exam_id):
    """Gera laudo clínico PDF — delega para `reports.generator`."""
    try:
        from reports import generator
    except ImportError as e:
        return jsonify({"error": f"Geração de laudo indisponível: {e}"}), 500

    data = request.get_json(silent=True) or {}
    task_id = data.get("task_id", "chest_pneumonia")
    pdf_filename = data.get("pdf_filename")
    image_filenames = data.get("image_filenames", [])
    metadata = data.get("metadata", {})

    if not image_filenames:
        return jsonify({"error": "Nenhuma imagem fornecida"}), 400

    try:
        task = task_registry.get(task_id)
    except KeyError as e:
        return jsonify({"error": str(e)}), 404

    predictions = []
    for image_name in image_filenames:
        image_path = safe_upload_path(image_name)
        if not image_path.exists():
            return jsonify({"error": f"Imagem não encontrada: {image_name}"}), 404
        result = predictor.predict_ensemble(task_id, str(image_path))
        if result:
            predictions.append({"image": image_name, "result": result["ensemble_result"]})

    try:
        pdf_bytes = generator.render_report(
            task=task,
            metadata=metadata,
            predictions=predictions,
            source_pdf=pdf_filename,
            images_dir=UPLOAD_FOLDER,
        )
    except Exception as e:
        return jsonify({"error": f"Falha na geração do laudo: {e}"}), 500

    out_path = safe_upload_path(f"laudo_{exam_id}.pdf")
    out_path.write_bytes(pdf_bytes)
    return send_file(out_path, mimetype="application/pdf", as_attachment=True,
                     download_name=f"laudo_{exam_id}.pdf")


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": len(predictor.models),
        "tasks_registered": len(task_registry.all()),
    })


# -------------------------------------------------------------------------
# Error handlers
# -------------------------------------------------------------------------

@app.errorhandler(400)
def bad_request(e):
    return jsonify({"error": getattr(e, "description", "Bad request")}), 400


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "Arquivo muito grande (máximo 32MB)"}), 413


@app.errorhandler(404)
def not_found(e):
    if request.path.startswith("/v2/") or request.path.startswith("/uploads/"):
        return jsonify({"error": "Not found"}), 404
    return render_template("404.html"), 404


@app.errorhandler(500)
def internal_error(e):
    return render_template("500.html"), 500


# -------------------------------------------------------------------------
# Entrypoint
# -------------------------------------------------------------------------

if __name__ == "__main__":
    # Pré-carrega todos os modelos no startup (tarefas sem arquivos são silenciosamente puladas).
    print("Carregando modelos registrados...")
    predictor.load_all()
    print(f"  {len(predictor.models)} modelo(s) em memória de {len(task_registry.all())} tarefa(s)")

    debug_mode = os.environ.get("FLASK_ENV") == "development"
    host = os.environ.get("FLASK_HOST", "127.0.0.1")  # antes era 0.0.0.0 — fechamos exposição por padrão
    port = int(os.environ.get("FLASK_PORT", "5000"))
    app.run(debug=debug_mode, host=host, port=port)
