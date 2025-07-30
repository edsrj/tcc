#!/usr/bin/env python3
"""
Análise da Discrepância entre Matrizes de Confusão
TCC: Comparativo de Arquiteturas CNN para Classificação de Pneumonia
"""

import numpy as np

def analisar_discrepancia():
    """
    Analisa a diferença entre as duas matrizes de confusão apresentadas
    """
    print("=" * 80)
    print("ANÁLISE DA DISCREPÂNCIA ENTRE MATRIZES DE CONFUSÃO")
    print("=" * 80)
    
    # Matriz 1: A que foi usada no TCC (VGG16 com performance alta)
    print("\n📊 MATRIZ 1 - DOCUMENTADA NO TCC:")
    print("                PREDITO")
    print("                Normal  Pneumonia  Total")
    print("    Normal       212      22       234")
    print("REAL")
    print("    Pneumonia     13     377       390")
    print("    ")
    print("    Total        225     399       624")
    
    # Valores da Matriz 1
    tn1, fp1, fn1, tp1 = 212, 22, 13, 377
    total1 = tn1 + fp1 + fn1 + tp1
    
    print(f"\n🔍 MÉTRICAS DA MATRIZ 1:")
    accuracy1 = (tp1 + tn1) / total1
    sensitivity1 = tp1 / (tp1 + fn1)
    specificity1 = tn1 / (tn1 + fp1)
    precision1 = tp1 / (tp1 + fp1)
    
    print(f"   • Acurácia: {accuracy1:.2%}")
    print(f"   • Sensibilidade: {sensitivity1:.2%}")
    print(f"   • Especificidade: {specificity1:.2%}")
    print(f"   • Precisão: {precision1:.2%}")
    
    # Matriz 2: A que o usuário mostrou
    print("\n📊 MATRIZ 2 - MOSTRADA PELO USUÁRIO:")
    print("                PREDITO")
    print("                Normal  Pneumonia  Total")
    print("    Normal        77     157       234")
    print("REAL")
    print("    Pneumonia     56     334       390")
    print("    ")
    print("    Total        133     491       624")
    
    # Valores da Matriz 2
    tn2, fp2, fn2, tp2 = 77, 157, 56, 334
    total2 = tn2 + fp2 + fn2 + tp2
    
    print(f"\n🔍 MÉTRICAS DA MATRIZ 2:")
    accuracy2 = (tp2 + tn2) / total2
    sensitivity2 = tp2 / (tp2 + fn2)
    specificity2 = tn2 / (tn2 + fp2)
    precision2 = tp2 / (tp2 + fp2)
    
    print(f"   • Acurácia: {accuracy2:.2%}")
    print(f"   • Sensibilidade: {sensitivity2:.2%}")
    print(f"   • Especificidade: {specificity2:.2%}")
    print(f"   • Precisão: {precision2:.2%}")
    
    # Comparação com métricas conhecidas do TCC
    print("\n" + "=" * 80)
    print("COMPARAÇÃO COM MÉTRICAS CONHECIDAS DO TCC")
    print("=" * 80)
    
    # Métricas dos modelos do TCC
    modelos_tcc = {
        'VGG16': {'accuracy': 94.39, 'sensitivity': 96.67, 'specificity': 90.60},
        'DenseNet121': {'accuracy': 91.99, 'sensitivity': 97.69, 'specificity': 82.91},
        'ResNet50': {'accuracy': 88.14, 'sensitivity': 94.36, 'specificity': 78.21},
        'EfficientNetB0': {'accuracy': 64.90, 'sensitivity': 85.64, 'specificity': 32.91}
    }
    
    print(f"\n🎯 IDENTIFICAÇÃO DA MATRIZ 1:")
    print(f"   Acurácia: {accuracy1:.2%} vs VGG16: {modelos_tcc['VGG16']['accuracy']:.2%}")
    print(f"   Sensibilidade: {sensitivity1:.2%} vs VGG16: {modelos_tcc['VGG16']['sensitivity']:.2%}")
    print(f"   Especificidade: {specificity1:.2%} vs VGG16: {modelos_tcc['VGG16']['specificity']:.2%}")
    print(f"   ✅ CONCLUSÃO: MATRIZ 1 = VGG16 (diferenças mínimas)")
    
    print(f"\n🎯 IDENTIFICAÇÃO DA MATRIZ 2:")
    for modelo, metricas in modelos_tcc.items():
        diff_acc = abs(accuracy2*100 - metricas['accuracy'])
        diff_sens = abs(sensitivity2*100 - metricas['sensitivity'])
        diff_spec = abs(specificity2*100 - metricas['specificity'])
        diff_total = diff_acc + diff_sens + diff_spec
        
        print(f"   {modelo}:")
        print(f"     Acurácia: {accuracy2:.2%} vs {metricas['accuracy']:.2%} (diff: {diff_acc:.2f}%)")
        print(f"     Sensibilidade: {sensitivity2:.2%} vs {metricas['sensitivity']:.2%} (diff: {diff_sens:.2f}%)")
        print(f"     Especificidade: {specificity2:.2%} vs {metricas['specificity']:.2%} (diff: {diff_spec:.2f}%)")
        print(f"     Diferença Total: {diff_total:.2f}%")
        
        if diff_total < 5.0:  # Threshold para considerar match
            print(f"     ✅ MATCH: MATRIZ 2 provavelmente corresponde ao {modelo}")
        print()
    
    # Análise das diferenças
    print("\n" + "=" * 80)
    print("ANÁLISE DAS DIFERENÇAS")
    print("=" * 80)
    
    print(f"\n📈 DIFERENÇAS ABSOLUTAS:")
    print(f"   • Verdadeiros Negativos: {tn1} → {tn2} (diferença: {tn2-tn1:+d})")
    print(f"   • Falsos Positivos: {fp1} → {fp2} (diferença: {fp2-fp1:+d})")
    print(f"   • Falsos Negativos: {fn1} → {fn2} (diferença: {fn2-fn1:+d})")
    print(f"   • Verdadeiros Positivos: {tp1} → {tp2} (diferença: {tp2-tp1:+d})")
    
    print(f"\n📉 IMPACTO DAS DIFERENÇAS:")
    print(f"   • Acurácia: {accuracy1:.2%} → {accuracy2:.2%} (diferença: {(accuracy2-accuracy1)*100:+.2f}%)")
    print(f"   • Sensibilidade: {sensitivity1:.2%} → {sensitivity2:.2%} (diferença: {(sensitivity2-sensitivity1)*100:+.2f}%)")
    print(f"   • Especificidade: {specificity1:.2%} → {specificity2:.2%} (diferença: {(specificity2-specificity1)*100:+.2f}%)")
    
    # Possíveis explicações
    print("\n" + "=" * 80)
    print("POSSÍVEIS EXPLICAÇÕES PARA A DISCREPÂNCIA")
    print("=" * 80)
    
    print(f"\n🤔 HIPÓTESES:")
    print(f"   1. 📊 MODELO DIFERENTE:")
    print(f"      • Matriz 1: VGG16 (94.39% accuracy)")
    print(f"      • Matriz 2: Possivelmente EfficientNetB0 (64.90% accuracy)")
    print(f"   ")
    print(f"   2. 🔄 THRESHOLD DIFERENTE:")
    print(f"      • Matriz 1: Threshold otimizado (0.938 para VGG16)")
    print(f"      • Matriz 2: Threshold padrão (0.5) ou diferente")
    print(f"   ")
    print(f"   3. 📂 VERSÃO DIFERENTE:")
    print(f"      • Matriz 1: Resultados finais publicados")
    print(f"      • Matriz 2: Resultados preliminares ou experimento anterior")
    print(f"   ")
    print(f"   4. 🎯 CONJUNTO DE TESTE DIFERENTE:")
    print(f"      • Matriz 1: Conjunto de teste final (624 casos)")
    print(f"      • Matriz 2: Outro subconjunto ou validação")
    
    print(f"\n✅ CONCLUSÃO MAIS PROVÁVEL:")
    print(f"   A Matriz 2 (77, 157, 56, 334) corresponde ao modelo EfficientNetB0")
    print(f"   ou a uma versão preliminar/não-otimizada de algum dos modelos.")
    print(f"   ")
    print(f"   A Matriz 1 (212, 22, 13, 377) é a matriz oficial do VGG16")
    print(f"   documentada no TCC e com threshold otimizado.")

if __name__ == "__main__":
    analisar_discrepancia() 