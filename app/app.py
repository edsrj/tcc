#!/usr/bin/env python3
"""
Aplicação Flask para diagnóstico de pneumonia
Interface web para o projeto TCC
"""

import os
import time
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory, redirect, url_for
from werkzeug.utils import secure_filename
from pathlib import Path
import json
import uuid

from model_predictor import PneumoniaPredictor
import secrets

# Configuração da aplicação
app = Flask(__name__)
app.config['SECRET_KEY'] = secrets.token_hex(32)  # Gera chave aleatória de 256 bits
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Configurações de upload
UPLOAD_FOLDER = Path('uploads')
UPLOAD_FOLDER.mkdir(exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Extensões permitidas
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'}

# Inicializar preditor
predictor = PneumoniaPredictor()

def allowed_file(filename):
    """Verifica se o arquivo tem extensão permitida"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_file_size_mb(filepath):
    """Retorna tamanho do arquivo em MB"""
    return os.path.getsize(filepath) / (1024 * 1024)

@app.route('/')
def index():
    """Página principal"""
    available_models = predictor.get_available_models()
    return render_template('index.html', models=available_models)

@app.route('/upload', methods=['POST'])
def upload_file():
    """Endpoint para upload de arquivos"""
    if 'file' not in request.files:
        return jsonify({'error': 'Nenhum arquivo enviado'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Nenhum arquivo selecionado'}), 400
    
    if file and allowed_file(file.filename):
        # Gerar nome único para o arquivo
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4()}_{filename}"
        filepath = UPLOAD_FOLDER / unique_filename
        
        # Salvar arquivo
        file.save(str(filepath))
        
        # Verificar tamanho
        file_size_mb = get_file_size_mb(filepath)
        
        return jsonify({
            'success': True,
            'filename': unique_filename,
            'original_filename': filename,
            'file_size_mb': round(file_size_mb, 2),
            'message': 'Arquivo carregado com sucesso'
        })
    
    return jsonify({'error': 'Tipo de arquivo não permitido'}), 400

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint para fazer predições"""
    data = request.get_json()
    
    if not data or 'filename' not in data:
        return jsonify({'error': 'Nome do arquivo não fornecido'}), 400
    
    filename = data['filename']
    model_name = data.get('model', 'VGG16')  # Modelo padrão
    use_ensemble = data.get('ensemble', False)
    
    filepath = UPLOAD_FOLDER / filename
    
    if not filepath.exists():
        return jsonify({'error': 'Arquivo não encontrado'}), 404
    
    try:
        start_time = time.time()
        
        if use_ensemble:
            # Predição com ensemble
            result = predictor.predict_ensemble(str(filepath))
            if result:
                ensemble_result = result['ensemble_result']
                clinical_interpretation = predictor.get_clinical_interpretation(ensemble_result)
                
                response = {
                    'success': True,
                    'prediction_type': 'ensemble',
                    'predicted_class': ensemble_result['predicted_class'],
                    'confidence': round(ensemble_result['confidence'] * 100, 2),
                    'probabilities': {
                        'pneumonia': round(ensemble_result['probabilities']['pneumonia'] * 100, 2),
                        'normal': round(ensemble_result['probabilities']['normal'] * 100, 2)
                    },
                    'clinical_interpretation': clinical_interpretation,
                    'individual_results': [{
                        'model': r['model'],
                        'predicted_class': r['predicted_class'],
                        'confidence': round(r['confidence'] * 100, 2),
                        'probabilities': {
                            'pneumonia': round(r['probabilities']['pneumonia'] * 100, 2),
                            'normal': round(r['probabilities']['normal'] * 100, 2)
                        },
                        'metrics': r['metrics']
                    } for r in result['individual_results']],
                    'models_used': result['models_used'],
                    'processing_time': round(time.time() - start_time, 2)
                }
            else:
                return jsonify({'error': 'Erro na predição ensemble'}), 500
        else:
            # Predição com modelo único
            result = predictor.predict_single_model(model_name, str(filepath))
            if result:
                clinical_interpretation = predictor.get_clinical_interpretation(result)
                
                response = {
                    'success': True,
                    'prediction_type': 'single',
                    'model': result['model'],
                    'predicted_class': result['predicted_class'],
                    'confidence': round(result['confidence'] * 100, 2),
                    'probabilities': {
                        'pneumonia': round(result['probabilities']['pneumonia'] * 100, 2),
                        'normal': round(result['probabilities']['normal'] * 100, 2)
                    },
                    'clinical_interpretation': clinical_interpretation,
                    'metrics': result['metrics'],
                    'processing_time': round(time.time() - start_time, 2)
                }
            else:
                return jsonify({'error': f'Erro na predição com {model_name}'}), 500
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': f'Erro no processamento: {str(e)}'}), 500

@app.route('/models', methods=['GET'])
def get_models():
    """Endpoint para listar modelos disponíveis"""
    available_models = predictor.get_available_models()
    return jsonify({'models': available_models})

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Servir arquivos enviados"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/health', methods=['GET'])
def health_check():
    """Endpoint de saúde da aplicação"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': len(predictor.models),
        'available_models': len(predictor.get_available_models())
    })

@app.route('/about')
def about():
    """Página sobre o projeto"""
    return render_template('about.html')

@app.errorhandler(413)
def too_large(e):
    """Handler para arquivos muito grandes"""
    return jsonify({'error': 'Arquivo muito grande (máximo 16MB)'}), 413

@app.errorhandler(404)
def not_found(e):
    """Handler para páginas não encontradas"""
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(e):
    """Handler para erros internos"""
    return render_template('500.html'), 500

if __name__ == '__main__':
    # Carregar modelos no startup
    print("Carregando modelos...")
    predictor.load_all_models()
    print(f"Modelos carregados: {list(predictor.models.keys())}")
    
    # Executar aplicação
    app.run(debug=True, host='0.0.0.0', port=5000) 