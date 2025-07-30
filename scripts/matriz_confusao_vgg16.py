#!/usr/bin/env python3
"""
Visualização da Matriz de Confusão - VGG16
TCC: Comparativo de Arquiteturas CNN para Classificação de Pneumonia
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score

def plot_confusion_matrix():
    """
    Gera e plota a matriz de confusão do VGG16 com métricas detalhadas
    """
    # Dados da matriz de confusão do VGG16
    # Formato: [[TN, FP], [FN, TP]]
    cm = np.array([[212, 22],   # Normal: 212 corretos, 22 errados
                   [13, 377]])  # Pneumonia: 13 errados, 377 corretos
    
    # Labels das classes
    class_names = ['Normal', 'Pneumonia']
    
    # Cálculo das métricas
    tn, fp, fn, tp = cm.ravel()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    sensitivity = tp / (tp + fn)  # Recall/Sensibilidade
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp)
    f1 = 2 * (precision * sensitivity) / (precision + sensitivity)
    
    # Criar figura com subplot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Subplot 1: Matriz de Confusão
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                ax=ax1, cbar_kws={'label': 'Número de Casos'})
    
    ax1.set_title('Matriz de Confusão - VGG16\nDataset: 624 casos', 
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel('Predição do Modelo', fontsize=12)
    ax1.set_ylabel('Classe Real', fontsize=12)
    
    # Adicionar anotações detalhadas
    ax1.text(0.5, 0.25, f'TN = {tn}\nVerdadeiros\nNegativos', 
             ha='center', va='center', fontsize=10, fontweight='bold')
    ax1.text(1.5, 0.25, f'FP = {fp}\nFalsos\nPositivos', 
             ha='center', va='center', fontsize=10, fontweight='bold')
    ax1.text(0.5, 1.25, f'FN = {fn}\nFalsos\nNegativos', 
             ha='center', va='center', fontsize=10, fontweight='bold', color='red')
    ax1.text(1.5, 1.25, f'TP = {tp}\nVerdadeiros\nPositivos', 
             ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Subplot 2: Métricas
    ax2.axis('off')
    
    metrics_text = f"""
    MÉTRICAS DE DESEMPENHO - VGG16
    
    📊 RESULTADOS PRINCIPAIS:
    • Acurácia: {accuracy:.2%}
    • Sensibilidade (Recall): {sensitivity:.2%}
    • Especificidade: {specificity:.2%}
    • Precisão: {precision:.2%}
    • F1-Score: {f1:.2%}
    
    📈 ANÁLISE DETALHADA:
    • Total de casos: {tn + fp + fn + tp}
    • Casos corretos: {tn + tp} ({(tn + tp)/(tn + fp + fn + tp):.1%})
    • Casos errados: {fp + fn} ({(fp + fn)/(tn + fp + fn + tp):.1%})
    
    🏥 INTERPRETAÇÃO CLÍNICA:
    • De 100 pneumonias, detecta {sensitivity:.0%}
    • De 100 normais, classifica {specificity:.0%} corretamente
    • Apenas {fn} pneumonias foram perdidas
    • {fp} casos normais geraram falso alarme
    
    ✅ QUALIDADE: Excelente para triagem médica
    """
    
    ax2.text(0.1, 0.9, metrics_text, transform=ax2.transAxes, 
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('matriz_confusao_vgg16.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return cm, {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'f1_score': f1
    }

def print_detailed_analysis():
    """
    Imprime análise detalhada da matriz de confusão
    """
    print("=" * 80)
    print("ANÁLISE DETALHADA DA MATRIZ DE CONFUSÃO - VGG16")
    print("=" * 80)
    
    # Dados
    tn, fp, fn, tp = 212, 22, 13, 377
    total = tn + fp + fn + tp
    
    print(f"\n📊 DADOS BRUTOS:")
    print(f"   • Verdadeiros Negativos (TN): {tn}")
    print(f"   • Falsos Positivos (FP): {fp}")
    print(f"   • Falsos Negativos (FN): {fn}")
    print(f"   • Verdadeiros Positivos (TP): {tp}")
    print(f"   • Total de casos: {total}")
    
    print(f"\n🎯 MÉTRICAS PRINCIPAIS:")
    print(f"   • Acurácia: {(tp + tn)/total:.2%}")
    print(f"   • Sensibilidade: {tp/(tp + fn):.2%}")
    print(f"   • Especificidade: {tn/(tn + fp):.2%}")
    print(f"   • Precisão: {tp/(tp + fp):.2%}")
    print(f"   • F1-Score: {2 * (tp/(tp + fp)) * (tp/(tp + fn)) / ((tp/(tp + fp)) + (tp/(tp + fn))):.2%}")
    
    print(f"\n🏥 INTERPRETAÇÃO CLÍNICA:")
    print(f"   • Taxa de detecção de pneumonia: {tp/(tp + fn):.1%}")
    print(f"   • Taxa de identificação de normais: {tn/(tn + fp):.1%}")
    print(f"   • Casos de pneumonia perdidos: {fn} ({fn/(tp + fn):.1%})")
    print(f"   • Falsos alarmes: {fp} ({fp/(tn + fp):.1%})")
    
    print(f"\n⚠️ ANÁLISE DE RISCOS:")
    print(f"   • Risco de não diagnosticar pneumonia: {fn/(tp + fn):.1%}")
    print(f"   • Risco de falso alarme: {fp/(tn + fp):.1%}")
    print(f"   • Confiabilidade geral: {(tp + tn)/total:.1%}")
    
    print(f"\n✅ CONCLUSÃO:")
    print(f"   • Modelo adequado para triagem médica")
    print(f"   • Baixo risco de casos perdidos")
    print(f"   • Boa precisão diagnóstica")
    print(f"   • Reduz carga de trabalho médico")
    
    print("=" * 80)

if __name__ == "__main__":
    # Executar análise
    print("Gerando visualização da Matriz de Confusão...")
    cm, metrics = plot_confusion_matrix()
    
    # Imprimir análise detalhada
    print_detailed_analysis()
    
    print(f"\nArquivo salvo: matriz_confusao_vgg16.png")
    print("Visualização completa gerada!") 