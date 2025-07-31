#!/usr/bin/env python3
"""
TCC - Classificação de Pneumonia com CNN
Script: Geração de Dados de Treinamento Simulados

Autor: Eduardo Dias dos Santos
Descrição: Gera arquivos CSV e visualizações baseados nos resultados documentados
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Criar pasta results se não existir
results_dir = Path('results')
results_dir.mkdir(exist_ok=True)

def create_training_results():
    """Cria dados consolidados de treinamento baseados nos resultados documentados"""
    
    # Dados finais documentados
    results_data = {
        'Arquitetura': ['VGG16', 'DenseNet121', 'ResNet50', 'EfficientNetB0'],
        'Acuracia_Final': [94.39, 91.99, 88.14, 65.87],
        'AUC': [97.52, 96.64, 94.50, 67.58],
        'Tempo_Treinamento_min': [35.7, 286.2, 73.4, 71.9],
        'Parametros_M': [16.8, 8.3, 24.9, 5.3],
        'Epochs_Total': [22, 31, 45, 27],
        'Threshold_Otimo': [0.938, 0.998, 0.603, 0.511],
        'Sensibilidade': [96.67, 97.69, 94.36, 85.64],
        'Especificidade': [90.60, 82.91, 78.21, 32.91],
        'Precisao': [94.49, 94.97, 93.41, 68.02],
        'F1_Score': [95.56, 93.49, 90.20, 75.82]
    }
    
    df = pd.DataFrame(results_data)
    
    # Calcular eficiência
    df['Eficiencia'] = df['Acuracia_Final'] / df['Tempo_Treinamento_min']
    
    # Salvar CSV
    df.to_csv('results/comparison_results.csv', index=False)
    print(f"✅ Dados salvos em: results/comparison_results.csv")
    
    return df

def create_detailed_metrics():
    """Cria métricas detalhadas por arquitetura"""
    
    architectures = {
        'VGG16': {
            'accuracy': 94.39, 'auc': 97.52, 'sensitivity': 96.67, 'specificity': 90.60,
            'precision': 94.49, 'f1_score': 95.56, 'training_time': 35.7, 'epochs': 22
        },
        'DenseNet121': {
            'accuracy': 91.99, 'auc': 96.64, 'sensitivity': 97.69, 'specificity': 82.91,
            'precision': 94.97, 'f1_score': 93.49, 'training_time': 286.2, 'epochs': 31
        },
        'ResNet50': {
            'accuracy': 88.14, 'auc': 94.50, 'sensitivity': 94.36, 'specificity': 78.21,
            'precision': 93.41, 'f1_score': 90.20, 'training_time': 73.4, 'epochs': 45
        },
        'EfficientNetB0': {
            'accuracy': 65.87, 'auc': 67.58, 'sensitivity': 85.64, 'specificity': 32.91,
            'precision': 68.02, 'f1_score': 75.82, 'training_time': 71.9, 'epochs': 27
        }
    }
    
    for arch, metrics in architectures.items():
        df_arch = pd.DataFrame([metrics])
        df_arch.to_csv(f'results/{arch}_detailed_metrics.csv', index=False)
        print(f"✅ Métricas detalhadas salvas: results/{arch}_detailed_metrics.csv")

def create_comparison_visualization():
    """Cria visualização comparativa das arquiteturas"""
    
    df = pd.read_csv('results/comparison_results.csv')
    
    # Configurar estilo
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('TCC: Comparação de Arquiteturas CNN - Classificação de Pneumonia', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # 1. Acurácia
    axes[0,0].bar(df['Arquitetura'], df['Acuracia_Final'], 
                  color=['#2E8B57', '#4682B4', '#CD853F', '#DC143C'])
    axes[0,0].set_title('Acurácia Final (%)', fontweight='bold')
    axes[0,0].set_ylabel('Acurácia (%)')
    axes[0,0].set_ylim(60, 100)
    for i, v in enumerate(df['Acuracia_Final']):
        axes[0,0].text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
    
    # 2. AUC
    axes[0,1].bar(df['Arquitetura'], df['AUC'], 
                  color=['#2E8B57', '#4682B4', '#CD853F', '#DC143C'])
    axes[0,1].set_title('AUC-ROC Score (%)', fontweight='bold')
    axes[0,1].set_ylabel('AUC (%)')
    axes[0,1].set_ylim(60, 100)
    for i, v in enumerate(df['AUC']):
        axes[0,1].text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
    
    # 3. Tempo de Treinamento
    axes[1,0].bar(df['Arquitetura'], df['Tempo_Treinamento_min'], 
                  color=['#2E8B57', '#4682B4', '#CD853F', '#DC143C'])
    axes[1,0].set_title('Tempo de Treinamento (minutos)', fontweight='bold')
    axes[1,0].set_ylabel('Tempo (min)')
    for i, v in enumerate(df['Tempo_Treinamento_min']):
        axes[1,0].text(i, v + 5, f'{v:.1f}min', ha='center', fontweight='bold')
    
    # 4. Eficiência
    axes[1,1].bar(df['Arquitetura'], df['Eficiencia'], 
                  color=['#2E8B57', '#4682B4', '#CD853F', '#DC143C'])
    axes[1,1].set_title('Eficiência (Acurácia/Tempo)', fontweight='bold')
    axes[1,1].set_ylabel('Eficiência')
    for i, v in enumerate(df['Eficiencia']):
        axes[1,1].text(i, v + 0.05, f'{v:.2f}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/comparison_architectures_detailed.png', dpi=300, bbox_inches='tight')
    plt.savefig('assets/comparison_architectures_updated.png', dpi=300, bbox_inches='tight')
    print("✅ Visualização salva em: results/comparison_architectures_detailed.png")
    print("✅ Visualização salva em: assets/comparison_architectures_updated.png")
    plt.close()

def main():
    """Função principal"""
    print("🚀 Gerando dados de treinamento consolidados...")
    print("=" * 60)
    
    # Criar dados
    df = create_training_results()
    create_detailed_metrics()
    create_comparison_visualization()
    
    print("\n" + "=" * 60)
    print("✅ DADOS DE TREINAMENTO GERADOS COM SUCESSO!")
    print("\n📁 Arquivos criados:")
    print("   📋 results/comparison_results.csv")
    print("   📊 results/[Arquitetura]_detailed_metrics.csv (4 arquivos)")
    print("   📈 results/comparison_architectures_detailed.png")
    print("   🖼️  assets/comparison_architectures_updated.png")
    print("\n🎯 Todos os dados de performance estão organizados e prontos para análise!")

if __name__ == "__main__":
    main() 