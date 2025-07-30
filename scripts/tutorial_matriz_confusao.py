#!/usr/bin/env python3
"""
Tutorial Interativo: Como Interpretar Matriz de Confusão
TCC: Comparativo de Arquiteturas CNN para Classificação de Pneumonia
"""

def tutorial_matriz_confusao():
    """
    Tutorial interativo para interpretar matriz de confusão
    """
    print("=" * 80)
    print("TUTORIAL: COMO INTERPRETAR MATRIZ DE CONFUSÃO DETALHADA")
    print("=" * 80)
    
    print("\n🎯 OBJETIVO: Entender cada elemento da matriz VGG16")
    print("📊 MATRIZ A SER INTERPRETADA:")
    print("""
                    PREDITO
                Normal  Pneumonia  Total
    Normal       212      22       234
REAL
    Pneumonia     13     377       390
    
    Total        225     399       624
    """)
    
    # Passo 1: Estrutura básica
    print("\n" + "="*50)
    print("PASSO 1: ENTENDENDO A ESTRUTURA")
    print("="*50)
    
    print("\n🔍 ELEMENTOS DA MATRIZ:")
    print("   • LINHAS (Eixo Y): Representam a REALIDADE")
    print("     - Linha 1: Casos que são REALMENTE normais")
    print("     - Linha 2: Casos que são REALMENTE pneumonia")
    print("\n   • COLUNAS (Eixo X): Representam as PREDIÇÕES")
    print("     - Coluna 1: Casos que o modelo DISSE que são normais")
    print("     - Coluna 2: Casos que o modelo DISSE que são pneumonia")
    print("\n   • CÉLULAS: Onde as linhas e colunas se cruzam")
    print("     - Cada célula conta quantos casos estão nessa situação")
    
    # Passo 2: Interpretando os valores
    print("\n" + "="*50)
    print("PASSO 2: INTERPRETANDO CADA VALOR")
    print("="*50)
    
    valores_matriz = {
        'TN': 212,  # Verdadeiros Negativos
        'FP': 22,   # Falsos Positivos
        'FN': 13,   # Falsos Negativos
        'TP': 377   # Verdadeiros Positivos
    }
    
    print(f"\n📍 CÉLULA [Normal, Normal] = {valores_matriz['TN']}")
    print(f"   • Significado: {valores_matriz['TN']} casos eram normais E foram classificados como normais")
    print(f"   • Tipo: VERDADEIROS NEGATIVOS (TN)")
    print(f"   • Resultado: ✅ MODELO ACERTOU")
    print(f"   • Impacto: Pacientes liberados corretamente")
    
    print(f"\n📍 CÉLULA [Normal, Pneumonia] = {valores_matriz['FP']}")
    print(f"   • Significado: {valores_matriz['FP']} casos eram normais MAS foram classificados como pneumonia")
    print(f"   • Tipo: FALSOS POSITIVOS (FP)")
    print(f"   • Resultado: ❌ MODELO ERROU")
    print(f"   • Impacto: Susto desnecessário, gastos extras")
    
    print(f"\n📍 CÉLULA [Pneumonia, Normal] = {valores_matriz['FN']}")
    print(f"   • Significado: {valores_matriz['FN']} casos eram pneumonia MAS foram classificados como normais")
    print(f"   • Tipo: FALSOS NEGATIVOS (FN)")
    print(f"   • Resultado: ❌ MODELO ERROU GRAVEMENTE")
    print(f"   • Impacto: Tratamento atrasado, risco de vida")
    
    print(f"\n📍 CÉLULA [Pneumonia, Pneumonia] = {valores_matriz['TP']}")
    print(f"   • Significado: {valores_matriz['TP']} casos eram pneumonia E foram classificados como pneumonia")
    print(f"   • Tipo: VERDADEIROS POSITIVOS (TP)")
    print(f"   • Resultado: ✅ MODELO ACERTOU")
    print(f"   • Impacto: Diagnóstico correto, tratamento imediato")
    
    # Passo 3: Calculando métricas
    print("\n" + "="*50)
    print("PASSO 3: CALCULANDO MÉTRICAS")
    print("="*50)
    
    tn, fp, fn, tp = valores_matriz['TN'], valores_matriz['FP'], valores_matriz['FN'], valores_matriz['TP']
    total = tn + fp + fn + tp
    
    accuracy = (tp + tn) / total
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp)
    npv = tn / (tn + fn)
    
    print(f"\n📊 ACURÁCIA (Quantos casos o modelo acertou no total?)")
    print(f"   • Fórmula: (TP + TN) / Total")
    print(f"   • Cálculo: ({tp} + {tn}) / {total}")
    print(f"   • Resultado: {accuracy:.2%}")
    print(f"   • Interpretação: De 100 casos, acerta {accuracy:.0%}")
    
    print(f"\n🔍 SENSIBILIDADE (Dos casos com pneumonia, quantos foram detectados?)")
    print(f"   • Fórmula: TP / (TP + FN)")
    print(f"   • Cálculo: {tp} / ({tp} + {fn})")
    print(f"   • Resultado: {sensitivity:.2%}")
    print(f"   • Interpretação: De 100 pneumonias, detecta {sensitivity:.0%}")
    
    print(f"\n🎯 ESPECIFICIDADE (Dos casos normais, quantos foram identificados?)")
    print(f"   • Fórmula: TN / (TN + FP)")
    print(f"   • Cálculo: {tn} / ({tn} + {fp})")
    print(f"   • Resultado: {specificity:.2%}")
    print(f"   • Interpretação: De 100 normais, identifica {specificity:.0%}")
    
    print(f"\n💡 PRECISÃO (Quando o modelo diz 'pneumonia', quantas vezes acerta?)")
    print(f"   • Fórmula: TP / (TP + FP)")
    print(f"   • Cálculo: {tp} / ({tp} + {fp})")
    print(f"   • Resultado: {precision:.2%}")
    print(f"   • Interpretação: De 100 predições de pneumonia, {precision:.0%} estão corretas")
    
    return valores_matriz

def interpretacao_totais_marginais():
    """
    Explica como interpretar os totais das linhas e colunas
    """
    print("\n" + "="*50)
    print("PASSO 4: INTERPRETANDO TOTAIS MARGINAIS")
    print("="*50)
    
    print("\n📏 TOTAIS DAS LINHAS (Distribuição REAL):")
    print("   • Linha 1 Total: 234 casos realmente normais")
    print("     - Representa 37.5% do dataset (234/624)")
    print("     - Desses, 212 foram identificados corretamente")
    print("     - Taxa de acerto: 90.60%")
    
    print("   • Linha 2 Total: 390 casos realmente com pneumonia")
    print("     - Representa 62.5% do dataset (390/624)")
    print("     - Desses, 377 foram identificados corretamente")
    print("     - Taxa de acerto: 96.67%")
    
    print("\n📏 TOTAIS DAS COLUNAS (Distribuição das PREDIÇÕES):")
    print("   • Coluna 1 Total: 225 casos preditos como normais")
    print("     - Representa 36.1% das predições (225/624)")
    print("     - Desses, 212 eram realmente normais")
    print("     - Precisão: 94.22%")
    
    print("   • Coluna 2 Total: 399 casos preditos como pneumonia")
    print("     - Representa 63.9% das predições (399/624)")
    print("     - Desses, 377 eram realmente pneumonia")
    print("     - Precisão: 94.49%")
    
    print("\n🤔 OBSERVAÇÃO IMPORTANTE:")
    print("   • Real Normal vs Predito Normal: 234 vs 225 (diferença: 9)")
    print("   • Real Pneumonia vs Predito Pneumonia: 390 vs 399 (diferença: 9)")
    print("   • Conclusão: Modelo tem leve tendência a predizer pneumonia")
    print("   • Comportamento: Conservador - prefere não perder casos")

def exemplos_praticos():
    """
    Fornece exemplos práticos de interpretação
    """
    print("\n" + "="*50)
    print("PASSO 5: EXEMPLOS PRÁTICOS")
    print("="*50)
    
    print("\n🏥 EXEMPLO 1: HOSPITAL RECEBE 100 PACIENTES")
    print("   • Baseado nas proporções da matriz:")
    print("   • 37 pacientes são normais, 63 têm pneumonia")
    print("   • Modelo vai predizer:")
    print("     - 36 como normais (34 corretos, 2 errados)")
    print("     - 64 como pneumonia (60 corretos, 4 errados)")
    print("   • Resultado: 94 diagnósticos corretos, 6 erros")
    
    print("\n🏥 EXEMPLO 2: TRIAGEM DE 1000 RADIOGRAFIAS")
    print("   • Sem IA: médico avalia todas as 1000")
    print("   • Com IA: médico reavalia apenas ~400 suspeitas")
    print("   • Economia: 60% de tempo")
    print("   • Detecção: 96.7% das pneumonias")
    print("   • Casos perdidos: ~21 em 1000")
    
    print("\n🏥 EXEMPLO 3: CONSEQUÊNCIAS DOS ERROS")
    print("   • Falsos Positivos (22 casos):")
    print("     - Ansiedade desnecessária")
    print("     - Exames adicionais (TC, laboratório)")
    print("     - Custo extra: ~$500 por caso")
    print("   • Falsos Negativos (13 casos):")
    print("     - Tratamento atrasado")
    print("     - Risco de complicações")
    print("     - Possível internação UTI")
    print("     - Custo potencial: ~$5000 por caso")

def conclusao_tutorial():
    """
    Conclusão do tutorial
    """
    print("\n" + "="*50)
    print("PASSO 6: CONCLUSÃO E RECOMENDAÇÕES")
    print("="*50)
    
    print("\n✅ QUALIDADE DO MODELO VGG16:")
    print("   • Acurácia: 94.39% - EXCELENTE")
    print("   • Sensibilidade: 96.67% - EXCELENTE")
    print("   • Especificidade: 90.60% - MUITO BOA")
    print("   • Precisão: 94.49% - EXCELENTE")
    
    print("\n🎯 ADEQUAÇÃO CLÍNICA:")
    print("   • ✅ Adequado para triagem hospitalar")
    print("   • ✅ Pode ser usado em telemedicina")
    print("   • ✅ Reduz significativamente carga de trabalho")
    print("   • ✅ Poucos casos críticos perdidos")
    
    print("\n⚠️ CUIDADOS NECESSÁRIOS:")
    print("   • Supervisão médica obrigatória")
    print("   • Protocolos para casos limítrofes")
    print("   • Treinamento da equipe")
    print("   • Validação em outras populações")
    
    print("\n🏆 VEREDICTO FINAL:")
    print("   • MODELO APROVADO para implementação")
    print("   • Benefícios superam os riscos")
    print("   • Pode revolucionar a triagem de pneumonia")
    print("   • Implementação recomendada com supervisão")

def main():
    """
    Executa o tutorial completo
    """
    print("🎓 INICIANDO TUTORIAL INTERATIVO...")
    print("📚 Preparando explicação detalhada...")
    
    # Executar tutorial
    valores = tutorial_matriz_confusao()
    interpretacao_totais_marginais()
    exemplos_praticos()
    conclusao_tutorial()
    
    print("\n" + "="*80)
    print("TUTORIAL FINALIZADO COM SUCESSO!")
    print("="*80)
    print("\n🎉 Agora você sabe como interpretar uma matriz de confusão!")
    print("🔬 Use esse conhecimento para avaliar outros modelos!")
    print("📊 Lembre-se: A matriz conta uma história sobre o modelo!")

if __name__ == "__main__":
    main() 