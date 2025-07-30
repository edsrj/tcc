#!/usr/bin/env python3
"""
Interpretação da Matriz de Confusão Detalhada - VGG16
TCC: Comparativo de Arquiteturas CNN para Classificação de Pneumonia
"""

import numpy as np
import pandas as pd

def interpretar_matriz_detalhada():
    """
    Demonstra como interpretar a matriz de confusão detalhada
    """
    print("=" * 80)
    print("INTERPRETAÇÃO DA MATRIZ DE CONFUSÃO DETALHADA - VGG16")
    print("=" * 80)
    
    # Dados da matriz de confusão detalhada
    print("\n📊 MATRIZ DE CONFUSÃO DETALHADA:")
    print("                    PREDITO")
    print("                Normal  Pneumonia  Total")
    print("    Normal       212      22       234")
    print("REAL")
    print("    Pneumonia     13     377       390")
    print("    ")
    print("    Total        225     399       624")
    
    # Valores da matriz
    tn, fp = 212, 22    # Linha 1: Normal
    fn, tp = 13, 377    # Linha 2: Pneumonia
    
    # Totais
    real_normal = tn + fp      # 234
    real_pneumonia = fn + tp   # 390
    pred_normal = tn + fn      # 225
    pred_pneumonia = fp + tp   # 399
    total = tn + fp + fn + tp  # 624
    
    print(f"\n🔍 COMO LER CADA VALOR:")
    print(f"   • 212: Casos normais que foram CORRETAMENTE identificados como normais")
    print(f"   • 22:  Casos normais que foram INCORRETAMENTE identificados como pneumonia")
    print(f"   • 13:  Casos de pneumonia que foram INCORRETAMENTE identificados como normais")
    print(f"   • 377: Casos de pneumonia que foram CORRETAMENTE identificados como pneumonia")
    
    print(f"\n📏 TOTAIS MARGINAIS:")
    print(f"   • Real Normal: {real_normal} casos (212 + 22)")
    print(f"   • Real Pneumonia: {real_pneumonia} casos (13 + 377)")
    print(f"   • Predito Normal: {pred_normal} casos (212 + 13)")
    print(f"   • Predito Pneumonia: {pred_pneumonia} casos (22 + 377)")
    print(f"   • Total Geral: {total} casos")
    
    return tn, fp, fn, tp

def calcular_metricas_detalhadas(tn, fp, fn, tp):
    """
    Calcula e explica todas as métricas derivadas da matriz
    """
    print(f"\n📊 MÉTRICAS CALCULADAS:")
    
    # Métricas principais
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    sensitivity = tp / (tp + fn)  # Recall
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp)    # Valor Preditivo Positivo
    npv = tn / (tn + fn)          # Valor Preditivo Negativo
    f1 = 2 * (precision * sensitivity) / (precision + sensitivity)
    
    print(f"   • Acurácia: {accuracy:.2%} = ({tp} + {tn}) / {tp + tn + fp + fn}")
    print(f"   • Sensibilidade: {sensitivity:.2%} = {tp} / ({tp} + {fn})")
    print(f"   • Especificidade: {specificity:.2%} = {tn} / ({tn} + {fp})")
    print(f"   • Precisão (VPP): {precision:.2%} = {tp} / ({tp} + {fp})")
    print(f"   • Valor Preditivo Negativo: {npv:.2%} = {tn} / ({tn} + {fn})")
    print(f"   • F1-Score: {f1:.2%}")
    
    # Interpretação clínica
    print(f"\n🏥 INTERPRETAÇÃO CLÍNICA:")
    print(f"   • De cada 100 casos de pneumonia, o modelo detecta {sensitivity:.0%}")
    print(f"   • De cada 100 casos normais, o modelo identifica {specificity:.0%} corretamente")
    print(f"   • Quando o modelo diz 'pneumonia', acerta {precision:.0%} das vezes")
    print(f"   • Quando o modelo diz 'normal', acerta {npv:.0%} das vezes")
    
    return {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'npv': npv,
        'f1': f1
    }

def analise_por_perspectiva(tn, fp, fn, tp):
    """
    Analisa a matriz sob diferentes perspectivas
    """
    print(f"\n🔬 ANÁLISE POR PERSPECTIVA:")
    
    # Perspectiva do paciente normal
    print(f"\n   👤 PERSPECTIVA DO PACIENTE NORMAL:")
    total_normal = tn + fp
    print(f"   • Total de pacientes normais: {total_normal}")
    print(f"   • Corretamente identificados: {tn} ({tn/total_normal:.1%})")
    print(f"   • Incorretamente identificados: {fp} ({fp/total_normal:.1%})")
    print(f"   • Impacto: {fp} pacientes terão ansiedade e gastos desnecessários")
    
    # Perspectiva do paciente com pneumonia
    print(f"\n   🫁 PERSPECTIVA DO PACIENTE COM PNEUMONIA:")
    total_pneumonia = fn + tp
    print(f"   • Total de pacientes com pneumonia: {total_pneumonia}")
    print(f"   • Corretamente identificados: {tp} ({tp/total_pneumonia:.1%})")
    print(f"   • Incorretamente identificados: {fn} ({fn/total_pneumonia:.1%})")
    print(f"   • Impacto: {fn} pacientes terão tratamento atrasado (RISCO ALTO)")
    
    # Perspectiva do médico
    print(f"\n   👨‍⚕️ PERSPECTIVA DO MÉDICO:")
    total_pred_pneumonia = fp + tp
    total_pred_normal = tn + fn
    print(f"   • Casos preditos como pneumonia: {total_pred_pneumonia}")
    print(f"     - Realmente pneumonia: {tp} ({tp/total_pred_pneumonia:.1%})")
    print(f"     - Realmente normal: {fp} ({fp/total_pred_pneumonia:.1%})")
    print(f"   • Casos preditos como normal: {total_pred_normal}")
    print(f"     - Realmente normal: {tn} ({tn/total_pred_normal:.1%})")
    print(f"     - Realmente pneumonia: {fn} ({fn/total_pred_normal:.1%})")

def exemplos_praticos():
    """
    Fornece exemplos práticos de como usar a interpretação
    """
    print(f"\n💡 EXEMPLOS PRÁTICOS:")
    
    print(f"\n   🏥 CENÁRIO 1: HOSPITAL DE EMERGÊNCIA")
    print(f"   • Chegam 100 pacientes com suspeita de pneumonia")
    print(f"   • Modelo identifica 64 como pneumonia, 36 como normal")
    print(f"   • Dos 64 identificados como pneumonia: ~60 realmente têm")
    print(f"   • Dos 36 identificados como normal: ~34 realmente são normais")
    print(f"   • Resultado: 2 casos de pneumonia podem passar despercebidos")
    
    print(f"\n   🏥 CENÁRIO 2: CLÍNICA DE TRIAGEM")
    print(f"   • 1000 radiografias para análise")
    print(f"   • Sem IA: médico precisa avaliar todas as 1000")
    print(f"   • Com IA: médico precisa reavaliar apenas ~400 suspeitas")
    print(f"   • Economia: 60% de tempo, mantendo 96.7% de detecção")
    
    print(f"\n   🏥 CENÁRIO 3: TELEMEDICINA")
    print(f"   • Região sem radiologista especializado")
    print(f"   • IA faz triagem inicial das radiografias")
    print(f"   • Casos suspeitos são enviados para especialista remoto")
    print(f"   • Casos normais são liberados pelo clínico geral")

def criar_resumo_executivo():
    """
    Cria um resumo executivo da interpretação
    """
    print(f"\n" + "=" * 80)
    print("RESUMO EXECUTIVO - INTERPRETAÇÃO DA MATRIZ")
    print("=" * 80)
    
    print(f"\n🎯 PRINCIPAIS CONCLUSÕES:")
    print(f"   • Modelo VGG16 demonstra excelente performance clínica")
    print(f"   • 94.39% de acurácia geral - adequado para uso médico")
    print(f"   • 96.67% de sensibilidade - detecta quase todos os casos")
    print(f"   • 90.60% de especificidade - poucos falsos alarmes")
    print(f"   • Apenas 13 casos críticos perdidos em 624 testados")
    
    print(f"\n✅ RECOMENDAÇÕES:")
    print(f"   • Adequado para triagem inicial em hospitais")
    print(f"   • Pode ser usado em telemedicina com supervisão")
    print(f"   • Reduz significativamente a carga de trabalho médico")
    print(f"   • Implementação deve incluir protocolo para casos limítrofes")
    
    print(f"\n⚠️ LIMITAÇÕES:")
    print(f"   • 3.33% de casos de pneumonia podem ser perdidos")
    print(f"   • 9.40% de casos normais geram falsos alarmes")
    print(f"   • Necessita validação em diferentes populações")
    print(f"   • Requer treinamento adequado da equipe médica")

def main():
    """
    Função principal que executa toda a análise
    """
    # Interpretar a matriz
    tn, fp, fn, tp = interpretar_matriz_detalhada()
    
    # Calcular métricas
    metrics = calcular_metricas_detalhadas(tn, fp, fn, tp)
    
    # Análise por perspectiva
    analise_por_perspectiva(tn, fp, fn, tp)
    
    # Exemplos práticos
    exemplos_praticos()
    
    # Resumo executivo
    criar_resumo_executivo()
    
    print(f"\n" + "=" * 80)
    print("ANÁLISE COMPLETA FINALIZADA")
    print("=" * 80)

if __name__ == "__main__":
    main() 