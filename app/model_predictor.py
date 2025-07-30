#!/usr/bin/env python3
"""
Classe para carregar modelos treinados e fazer predições
Focado na aplicação web para diagnóstico de pneumonia
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG16, ResNet50, DenseNet121, EfficientNetB0
from tensorflow.keras.preprocessing import image
from pathlib import Path
import cv2
from PIL import Image
import json
import os

class PneumoniaPredictor:
    """
    Classe para predição de pneumonia usando modelos CNN treinados
    """
    
    def __init__(self, models_dir=None):
        # Detectar automaticamente o diretório dos modelos
        if models_dir is None:
            # Tentar primeiro no diretório pai (quando executado de dentro de app/)
            parent_models = Path(__file__).parent.parent / 'models'
            # Depois tentar no diretório atual (quando executado do raiz)
            current_models = Path('models')
            
            if parent_models.exists():
                models_dir = parent_models
            elif current_models.exists():
                models_dir = current_models
            else:
                # Último recurso: tentar ambos os caminhos relativos
                models_dir = Path('../models')
        
        self.models_dir = Path(models_dir)
        self.models = {}
        
        # Debug: mostrar diretório de modelos sendo usado
        print(f"🔍 Diretório de modelos configurado: {self.models_dir}")
        print(f"   Caminho absoluto: {self.models_dir.absolute()}")
        print(f"   Existe: {self.models_dir.exists()}")
        
        self.model_info = {
            'VGG16': {
                'accuracy': 94.39,
                'sensitivity': 96.67,
                'specificity': 90.60,
                'precision': 94.49,
                'auc': 97.52,
                'description': 'Melhor modelo geral com excelente balanceamento'
            },
            'DenseNet121': {
                'accuracy': 91.99,
                'sensitivity': 93.33,
                'specificity': 89.74,
                'precision': 93.83,
                'auc': 96.48,
                'description': 'Segunda melhor opção, boa eficiência'
            },
            'ResNet50': {
                'accuracy': 88.14,
                'sensitivity': 91.28,
                'specificity': 83.33,
                'precision': 89.66,
                'auc': 93.85,
                'description': 'Desempenho intermediário, rápido'
            },
            'EfficientNetB0': {
                'accuracy': 65.87,
                'sensitivity': 85.64,
                'specificity': 32.91,
                'precision': 68.04,
                'auc': 69.23,
                'description': 'Menor performance, mais conservador'
            }
        }
        
    def load_model(self, model_name):
        """Carrega modelo específico"""
        model_path = self.models_dir / f"{model_name}_final.keras"
        if model_path.exists():
            try:
                model = tf.keras.models.load_model(model_path)
                self.models[model_name] = model
                print(f"✅ Modelo {model_name} carregado com sucesso de {model_path}")
                return True
            except Exception as e:
                print(f"❌ Erro ao carregar {model_name}: {e}")
                return False
        else:
            print(f"❌ Modelo {model_name} não encontrado em {model_path}")
            # Debug: listar arquivos disponíveis
            if self.models_dir.exists():
                available_files = list(self.models_dir.glob("*.keras"))
                print(f"   Arquivos .keras disponíveis em {self.models_dir}:")
                for file in available_files:
                    print(f"   - {file.name}")
            else:
                print(f"   Diretório {self.models_dir} não existe!")
            return False
    
    def load_all_models(self):
        """Carrega todos os modelos disponíveis"""
        for model_name in self.model_info.keys():
            self.load_model(model_name)
    
    def preprocess_image(self, image_path, target_size=(224, 224)):
        """
        Pré-processa imagem para predição
        """
        try:
            # Carregar imagem
            img = Image.open(image_path)
            
            # Converter para RGB se necessário
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Redimensionar
            img = img.resize(target_size)
            
            # Converter para array numpy
            img_array = np.array(img)
            
            # Normalizar pixels para [0,1]
            img_array = img_array.astype('float32') / 255.0
            
            # Expandir dimensões para batch
            img_array = np.expand_dims(img_array, axis=0)
            
            return img_array
            
        except Exception as e:
            print(f"Erro no pré-processamento da imagem: {e}")
            return None
    
    def predict_single_model(self, model_name, image_path):
        """
        Faz predição com um modelo específico
        """
        if model_name not in self.models:
            if not self.load_model(model_name):
                return None
        
        # Pré-processar imagem
        processed_image = self.preprocess_image(image_path)
        if processed_image is None:
            return None
        
        # Fazer predição
        try:
            model = self.models[model_name]
            prediction = model.predict(processed_image, verbose=0)
            
            # Interpretar resultado
            pneumonia_prob = float(prediction[0][0])  # Probabilidade de pneumonia
            normal_prob = 1 - pneumonia_prob  # Probabilidade de normal
            
            predicted_class = "PNEUMONIA" if pneumonia_prob > 0.5 else "NORMAL"
            confidence = max(pneumonia_prob, normal_prob)
            
            return {
                'model': model_name,
                'predicted_class': predicted_class,
                'confidence': confidence,
                'probabilities': {
                    'pneumonia': pneumonia_prob,
                    'normal': normal_prob
                },
                'metrics': self.model_info[model_name]
            }
            
        except Exception as e:
            print(f"Erro na predição com {model_name}: {e}")
            return None
    
    def predict_ensemble(self, image_path, models_to_use=None):
        """
        Faz predição usando ensemble de modelos
        """
        if models_to_use is None:
            models_to_use = ['VGG16', 'DenseNet121', 'ResNet50']  # Top 3 modelos
        
        results = []
        pneumonia_probs = []
        
        for model_name in models_to_use:
            result = self.predict_single_model(model_name, image_path)
            if result:
                results.append(result)
                pneumonia_probs.append(result['probabilities']['pneumonia'])
        
        if not results:
            return None
        
        # Média ponderada baseada na acurácia
        weights = [self.model_info[r['model']]['accuracy'] for r in results]
        total_weight = sum(weights)
        
        # Probabilidade ensemble
        ensemble_pneumonia_prob = sum(p * w for p, w in zip(pneumonia_probs, weights)) / total_weight
        ensemble_normal_prob = 1 - ensemble_pneumonia_prob
        
        predicted_class = "PNEUMONIA" if ensemble_pneumonia_prob > 0.5 else "NORMAL"
        confidence = max(ensemble_pneumonia_prob, ensemble_normal_prob)
        
        return {
            'ensemble_result': {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'probabilities': {
                    'pneumonia': ensemble_pneumonia_prob,
                    'normal': ensemble_normal_prob
                }
            },
            'individual_results': results,
            'models_used': models_to_use
        }
    
    def get_clinical_interpretation(self, result):
        """
        Fornece interpretação clínica do resultado
        """
        if not result:
            return "Erro na análise da imagem"
        
        predicted_class = result.get('predicted_class', 'UNKNOWN')
        confidence = result.get('confidence', 0)
        
        if predicted_class == "PNEUMONIA":
            if confidence > 0.9:
                return "⚠️  ALTO RISCO: Sinais claros sugestivos de pneumonia. Consulte um médico imediatamente."
            elif confidence > 0.7:
                return "🔶 RISCO MODERADO: Possíveis sinais de pneumonia. Recomenda-se avaliação médica."
            else:
                return "🔸 RISCO BAIXO: Alguns sinais sugestivos. Monitore sintomas e consulte se necessário."
        else:
            if confidence > 0.9:
                return "✅ BAIXO RISCO: Imagem aparenta normalidade. Continue monitoramento preventivo."
            elif confidence > 0.7:
                return "🔵 PROVÁVEL NORMAL: Imagem com poucas alterações suspeitas."
            else:
                return "❓ INCONCLUSIVO: Análise incerta. Recomenda-se nova imagem ou avaliação médica."
    
    def get_available_models(self):
        """Retorna lista de modelos disponíveis"""
        available = []
        for model_name in self.model_info.keys():
            model_path = self.models_dir / f"{model_name}_final.keras"
            if model_path.exists():
                available.append({
                    'name': model_name,
                    'info': self.model_info[model_name]
                })
        return available 