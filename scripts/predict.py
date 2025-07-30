#!/usr/bin/env python3
"""
Script para fazer predições com o modelo treinado
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt

def load_trained_model(model_path="fase2_checkpoint.h5"):
    """
    Carrega o modelo treinado
    
    Args:
        model_path: Caminho para o arquivo do modelo
    
    Returns:
        Modelo carregado
    """
    if not os.path.exists(model_path):
        print(f"❌ Modelo não encontrado: {model_path}")
        print("Execute o treinamento primeiro: python train_model.py")
        return None
    
    try:
        model = load_model(model_path)
        print(f"✅ Modelo carregado: {model_path}")
        return model
    except Exception as e:
        print(f"❌ Erro ao carregar modelo: {e}")
        return None

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Pré-processa uma imagem para predição
    
    Args:
        image_path: Caminho para a imagem
        target_size: Tamanho alvo da imagem
    
    Returns:
        Array numpy da imagem pré-processada
    """
    try:
        # Carregar e redimensionar a imagem
        image = load_img(image_path, target_size=target_size)
        
        # Converter para array numpy
        image_array = img_to_array(image)
        
        # Normalizar (0-255 para 0-1)
        image_array = image_array / 255.0
        
        # Adicionar dimensão do batch
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    
    except Exception as e:
        print(f"❌ Erro ao processar imagem {image_path}: {e}")
        return None

def predict_image(model, image_path, show_image=True):
    """
    Faz predição para uma única imagem
    
    Args:
        model: Modelo treinado
        image_path: Caminho para a imagem
        show_image: Se deve mostrar a imagem
    
    Returns:
        Predição e probabilidade
    """
    # Pré-processar a imagem
    image_array = preprocess_image(image_path)
    
    if image_array is None:
        return None, None
    
    # Fazer predição
    prediction = model.predict(image_array, verbose=0)
    probability = prediction[0][0]
    
    # Interpretar resultado
    if probability > 0.5:
        diagnosis = "PNEUMONIA"
        confidence = probability
    else:
        diagnosis = "NORMAL"
        confidence = 1 - probability
    
    # Mostrar imagem se solicitado
    if show_image:
        plt.figure(figsize=(8, 6))
        image = load_img(image_path)
        plt.imshow(image)
        plt.axis('off')
        plt.title(f'Diagnóstico: {diagnosis}\nConfiança: {confidence:.2%}')
        plt.show()
    
    return diagnosis, confidence

def predict_batch(model, image_folder):
    """
    Faz predição em lote para todas as imagens em uma pasta
    
    Args:
        model: Modelo treinado
        image_folder: Pasta com as imagens
    """
    if not os.path.exists(image_folder):
        print(f"❌ Pasta não encontrada: {image_folder}")
        return
    
    # Extensões de imagem suportadas
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    # Encontrar todas as imagens
    image_files = []
    for file in os.listdir(image_folder):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(image_folder, file))
    
    if not image_files:
        print(f"❌ Nenhuma imagem encontrada em: {image_folder}")
        return
    
    print(f"📸 Processando {len(image_files)} imagens...")
    
    results = []
    for image_path in image_files:
        filename = os.path.basename(image_path)
        diagnosis, confidence = predict_image(model, image_path, show_image=False)
        
        if diagnosis:
            results.append({
                'filename': filename,
                'diagnosis': diagnosis,
                'confidence': confidence
            })
            print(f"✅ {filename}: {diagnosis} ({confidence:.2%})")
        else:
            print(f"❌ Erro processando: {filename}")
    
    return results

def main():
    """Função principal"""
    print("🔍 Preditor de Pneumonia - TCC")
    print("=" * 40)
    
    # Carregar modelo
    model = load_trained_model()
    if model is None:
        return
    
    # Menu de opções
    print("\nEscolha uma opção:")
    print("1. Predição de uma única imagem")
    print("2. Predição em lote (pasta)")
    print("3. Teste com imagens do dataset")
    
    try:
        choice = input("\nDigite sua escolha (1-3): ").strip()
        
        if choice == "1":
            image_path = input("Digite o caminho da imagem: ").strip()
            diagnosis, confidence = predict_image(model, image_path)
            
            if diagnosis:
                print(f"\n🩺 Diagnóstico: {diagnosis}")
                print(f"📊 Confiança: {confidence:.2%}")
            
        elif choice == "2":
            folder_path = input("Digite o caminho da pasta: ").strip()
            results = predict_batch(model, folder_path)
            
            if results:
                print(f"\n📋 Resumo de {len(results)} predições:")
                normal_count = sum(1 for r in results if r['diagnosis'] == 'NORMAL')
                pneumonia_count = sum(1 for r in results if r['diagnosis'] == 'PNEUMONIA')
                print(f"NORMAL: {normal_count}")
                print(f"PNEUMONIA: {pneumonia_count}")
        
        elif choice == "3":
            # Testar com algumas imagens do dataset de teste
            test_dirs = [
                'chest_xray/test/NORMAL',
                'chest_xray/test/PNEUMONIA'
            ]
            
            for test_dir in test_dirs:
                if os.path.exists(test_dir):
                    print(f"\n🧪 Testando em: {test_dir}")
                    predict_batch(model, test_dir)
                else:
                    print(f"❌ Pasta não encontrada: {test_dir}")
        
        else:
            print("❌ Opção inválida")
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrompido pelo usuário")
    except Exception as e:
        print(f"❌ Erro: {e}")

if __name__ == "__main__":
    main() 