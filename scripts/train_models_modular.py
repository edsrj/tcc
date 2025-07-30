#!/usr/bin/env python3
"""
TCC - Classificação de Pneumonia com CNN
Script: Treinamento Modular de Modelos

Autor: Eduardo Dias dos Santos
Descrição: Treinamento individualizado para cada arquitetura CNN
Permite customização específica por modelo (VGG16, ResNet50, DenseNet121, EfficientNetB0)
Uso: python train_models_modular.py --model <nome_modelo>
"""

import argparse
import json
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0, ResNet50, DenseNet121

# Configurações específicas por modelo
MODEL_CONFIGS = {
    'EfficientNetB0': {
        'base_model': EfficientNetB0,
        'input_size': (224, 224),
        'batch_size': 32,
        'epochs_fase1': 15,
        'epochs_fase2': 25,
        'lr_fase1': 5e-3,
        'lr_fase2': 1e-4,
        'dropout_rate': 0.3,
        'dense_units': [256, 128],
        'unfreeze_layers': -30,
        'augmentation': {
            'rotation_range': 10,
            'zoom_range': 0.08,
            'brightness_range': [0.9, 1.1]
        }
    },
    'ResNet50': {
        'base_model': ResNet50,
        'input_size': (224, 224),
        'batch_size': 32,
        'epochs_fase1': 20,
        'epochs_fase2': 30,
        'lr_fase1': 3e-3,
        'lr_fase2': 5e-5,
        'dropout_rate': 0.4,
        'dense_units': [512, 256],
        'unfreeze_layers': -20,
        'augmentation': {
            'rotation_range': 15,
            'zoom_range': 0.1,
            'brightness_range': [0.85, 1.15]
        }
    },
    'DenseNet121': {
        'base_model': DenseNet121,
        'input_size': (224, 224),
        'batch_size': 24,  # Menor para DenseNet
        'epochs_fase1': 18,
        'epochs_fase2': 35,
        'lr_fase1': 4e-3,
        'lr_fase2': 8e-5,
        'dropout_rate': 0.4,
        'dense_units': [512, 128],
        'unfreeze_layers': -25,
        'augmentation': {
            'rotation_range': 20,
            'zoom_range': 0.12,
            'brightness_range': [0.8, 1.2]
        }
    }
}

def train_single_model(model_name, config_override=None):
    """
    Treina um modelo específico com configurações otimizadas
    
    Args:
        model_name: Nome do modelo ('EfficientNetB0', 'ResNet50', 'DenseNet121')
        config_override: Dict com parâmetros customizados
    """
    
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Modelo {model_name} não suportado. Use: {list(MODEL_CONFIGS.keys())}")
    
    config = MODEL_CONFIGS[model_name].copy()
    if config_override:
        config.update(config_override)
    
    print(f"\n🚀 Treinando {model_name} com configurações otimizadas")
    print(f"Configurações: {json.dumps(config, indent=2, default=str)}")
    
    # Implementar treinamento específico aqui
    # (código similar ao script principal, mas com config personalizada)
    
    return f"Modelo {model_name} treinado com sucesso!"

def compare_models(models_to_compare=None):
    """
    Compara resultados de modelos já treinados
    
    Args:
        models_to_compare: Lista de nomes dos modelos ou None para todos
    """
    
    if models_to_compare is None:
        models_to_compare = list(MODEL_CONFIGS.keys())
    
    print(f"\n📊 Comparando modelos: {', '.join(models_to_compare)}")
    
    # Implementar comparação aqui
    # Ler CSVs de resultados e gerar comparação
    
    return "Comparação completa!"

def ensemble_models(models_to_ensemble=None):
    """
    Cria ensemble dos modelos treinados
    
    Args:
        models_to_ensemble: Lista de nomes dos modelos ou None para todos
    """
    
    if models_to_ensemble is None:
        models_to_ensemble = list(MODEL_CONFIGS.keys())
    
    print(f"\n🎯 Criando ensemble: {', '.join(models_to_ensemble)}")
    
    # Implementar ensemble aqui
    # Carregar modelos e criar voting/averaging
    
    return "Ensemble criado!"

def main():
    parser = argparse.ArgumentParser(description='Treinamento modular de modelos')
    parser.add_argument('--model', choices=list(MODEL_CONFIGS.keys()), 
                       help='Modelo específico para treinar')
    parser.add_argument('--all', action='store_true', 
                       help='Treinar todos os modelos')
    parser.add_argument('--compare', action='store_true',
                       help='Comparar modelos já treinados')
    parser.add_argument('--ensemble', action='store_true',
                       help='Criar ensemble dos modelos')
    parser.add_argument('--config', type=str,
                       help='Arquivo JSON com configurações customizadas')
    
    args = parser.parse_args()
    
    # Carregar configurações customizadas
    config_override = None
    if args.config:
        with open(args.config, 'r') as f:
            config_override = json.load(f)
    
    if args.model:
        # Treinar modelo específico
        result = train_single_model(args.model, config_override)
        print(result)
    
    elif args.all:
        # Treinar todos os modelos
        for model_name in MODEL_CONFIGS.keys():
            result = train_single_model(model_name, config_override)
            print(result)
    
    elif args.compare:
        # Comparar modelos
        result = compare_models()
        print(result)
    
    elif args.ensemble:
        # Criar ensemble
        result = ensemble_models()
        print(result)
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()

# Exemplos de uso:
# python train_models_modular.py --model EfficientNetB0
# python train_models_modular.py --all
# python train_models_modular.py --compare
# python train_models_modular.py --ensemble
# python train_models_modular.py --model ResNet50 --config custom_config.json 