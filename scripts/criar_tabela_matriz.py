#!/usr/bin/env python3
"""
Criação de Tabela da Matriz de Confusão - VGG16
TCC: Comparativo de Arquiteturas CNN para Classificação de Pneumonia
"""

import pandas as pd
from tabulate import tabulate

def criar_matriz_confusao_detalhada():
    """
    Cria e exibe a matriz de confusão detalhada formatada
    """
    print("=" * 80)
    print("MATRIZ DE CONFUSÃO DETALHADA - VGG16")
    print("=" * 80)
    
    # Dados da matriz
    dados = {
        'Classe Real': ['Normal', 'Pneumonia', 'Total'],
        'Predito Normal': [212, 13, 225],
        'Predito Pneumonia': [22, 377, 399],
        'Total': [234, 390, 624]
    }
    
    # Criar DataFrame
    df = pd.DataFrame(dados)
    df.set_index('Classe Real', inplace=True)
    
    # Exibir tabela formatada
    print("\n📊 TABELA DA MATRIZ DE CONFUSÃO:")
    print(tabulate(df, headers=df.columns, tablefmt="grid", numalign="center"))
    
    return df

def criar_tabela_interpretacao():
    """
    Cria tabela com interpretação dos valores
    """
    print("\n" + "=" * 80)
    print("INTERPRETAÇÃO DOS VALORES DA MATRIZ")
    print("=" * 80)
    
    # Dados de interpretação
    interpretacao = {
        'Posição': ['[Normal, Normal]', '[Normal, Pneumonia]', '[Pneumonia, Normal]', '[Pneumonia, Pneumonia]'],
        'Valor': [212, 22, 13, 377],
        'Tipo': ['Verdadeiros Negativos (TN)', 'Falsos Positivos (FP)', 'Falsos Negativos (FN)', 'Verdadeiros Positivos (TP)'],
        'Resultado': ['✅ Acertou', '❌ Errou', '❌ Errou (Grave)', '✅ Acertou'],
        'Significado': [
            'Normal identificado como Normal',
            'Normal identificado como Pneumonia',
            'Pneumonia identificada como Normal',
            'Pneumonia identificada como Pneumonia'
        ]
    }
    
    df_interpretacao = pd.DataFrame(interpretacao)
    
    print("\n🔍 INTERPRETAÇÃO DE CADA CÉLULA:")
    print(tabulate(df_interpretacao, headers=df_interpretacao.columns, tablefmt="grid", numalign="center"))
    
    return df_interpretacao

def criar_tabela_metricas():
    """
    Cria tabela com métricas calculadas
    """
    print("\n" + "=" * 80)
    print("MÉTRICAS CALCULADAS A PARTIR DA MATRIZ")
    print("=" * 80)
    
    # Valores da matriz
    tn, fp, fn, tp = 212, 22, 13, 377
    total = tn + fp + fn + tp
    
    # Calcular métricas
    accuracy = (tp + tn) / total
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp)
    npv = tn / (tn + fn)
    f1 = 2 * (precision * sensitivity) / (precision + sensitivity)
    
    # Dados das métricas
    metricas = {
        'Métrica': ['Acurácia', 'Sensibilidade', 'Especificidade', 'Precisão', 'Valor Preditivo Negativo', 'F1-Score'],
        'Fórmula': [
            '(TP + TN) / Total',
            'TP / (TP + FN)',
            'TN / (TN + FP)',
            'TP / (TP + FP)',
            'TN / (TN + FN)',
            '2 × (Prec × Sens) / (Prec + Sens)'
        ],
        'Cálculo': [
            f'({tp} + {tn}) / {total}',
            f'{tp} / ({tp} + {fn})',
            f'{tn} / ({tn} + {fp})',
            f'{tp} / ({tp} + {fp})',
            f'{tn} / ({tn} + {fn})',
            '2 × (0.9449 × 0.9667) / (0.9449 + 0.9667)'
        ],
        'Resultado': [
            f'{accuracy:.2%}',
            f'{sensitivity:.2%}',
            f'{specificity:.2%}',
            f'{precision:.2%}',
            f'{npv:.2%}',
            f'{f1:.2%}'
        ],
        'Interpretação': [
            f'De 100 casos, acerta {accuracy:.0%}',
            f'De 100 pneumonias, detecta {sensitivity:.0%}',
            f'De 100 normais, identifica {specificity:.0%}',
            f'Quando diz "pneumonia", acerta {precision:.0%}',
            f'Quando diz "normal", acerta {npv:.0%}',
            'Média harmônica entre precisão e sensibilidade'
        ]
    }
    
    df_metricas = pd.DataFrame(metricas)
    
    print("\n📊 MÉTRICAS DE PERFORMANCE:")
    print(tabulate(df_metricas, headers=df_metricas.columns, tablefmt="grid", numalign="center"))
    
    return df_metricas

def criar_tabela_comparacao_clases():
    """
    Cria tabela comparando performance por classe
    """
    print("\n" + "=" * 80)
    print("PERFORMANCE POR CLASSE")
    print("=" * 80)
    
    # Dados por classe
    classes = {
        'Classe': ['Normal', 'Pneumonia'],
        'Total Real': [234, 390],
        'Identificados Corretamente': [212, 377],
        'Identificados Incorretamente': [22, 13],
        'Taxa de Acerto': ['90.60%', '96.67%'],
        'Taxa de Erro': ['9.40%', '3.33%'],
        'Impacto do Erro': ['Falsos alarmes', 'Casos perdidos (grave)']
    }
    
    df_classes = pd.DataFrame(classes)
    
    print("\n🎯 PERFORMANCE POR CLASSE:")
    print(tabulate(df_classes, headers=df_classes.columns, tablefmt="grid", numalign="center"))
    
    return df_classes

def criar_tabela_cenarios_praticos():
    """
    Cria tabela com cenários práticos de aplicação
    """
    print("\n" + "=" * 80)
    print("CENÁRIOS PRÁTICOS DE APLICAÇÃO")
    print("=" * 80)
    
    # Cenários práticos
    cenarios = {
        'Cenário': ['100 Pacientes', '1000 Radiografias', '10000 Exames'],
        'Casos Normais': [37, 375, 3750],
        'Casos Pneumonia': [63, 625, 6250],
        'Corretos Normal': [34, 340, 3398],
        'Corretos Pneumonia': [61, 604, 6042],
        'Falsos Alarmes': [3, 35, 352],
        'Casos Perdidos': [2, 21, 208],
        'Acurácia': ['94.4%', '94.4%', '94.4%'],
        'Economia Tempo': ['60%', '60%', '60%']
    }
    
    df_cenarios = pd.DataFrame(cenarios)
    
    print("\n🏥 CENÁRIOS PRÁTICOS:")
    print(tabulate(df_cenarios, headers=df_cenarios.columns, tablefmt="grid", numalign="center"))
    
    return df_cenarios

def criar_tabela_ascii():
    """
    Cria versão ASCII simples da matriz
    """
    print("\n" + "=" * 80)
    print("VERSÃO ASCII DA MATRIZ DE CONFUSÃO")
    print("=" * 80)
    
    print("""
    ┌─────────────────────────────────────────────────────────────┐
    │                    MATRIZ DE CONFUSÃO VGG16                  │
    ├─────────────────────────────────────────────────────────────┤
    │                          PREDITO                            │
    │                    Normal  Pneumonia   Total                │
    │              ┌──────────────────────────────────────────────┤
    │    Normal    │   212        22        234                  │
    │ REAL         │                                             │
    │    Pneumonia │    13       377        390                  │
    │              │                                             │
    │    Total     │   225       399        624                  │
    └─────────────────────────────────────────────────────────────┘
    
    Legenda:
    • 212 (TN): Verdadeiros Negativos  ✅
    • 22 (FP):  Falsos Positivos       ❌
    • 13 (FN):  Falsos Negativos       ❌ (Grave)
    • 377 (TP): Verdadeiros Positivos  ✅
    """)

def salvar_tabelas_markdown():
    """
    Salva as tabelas em formato Markdown
    """
    print("\n" + "=" * 80)
    print("SALVANDO TABELAS EM MARKDOWN")
    print("=" * 80)
    
    markdown_content = """
# Matriz de Confusão Detalhada - VGG16

## Tabela Principal

| Classe Real | Predito Normal | Predito Pneumonia | Total |
|-------------|----------------|-------------------|-------|
| Normal      | 212            | 22                | 234   |
| Pneumonia   | 13             | 377               | 390   |
| **Total**   | **225**        | **399**           | **624** |

## Interpretação dos Valores

| Posição | Valor | Tipo | Resultado | Significado |
|---------|-------|------|-----------|-------------|
| [Normal, Normal] | 212 | Verdadeiros Negativos (TN) | ✅ Acertou | Normal identificado como Normal |
| [Normal, Pneumonia] | 22 | Falsos Positivos (FP) | ❌ Errou | Normal identificado como Pneumonia |
| [Pneumonia, Normal] | 13 | Falsos Negativos (FN) | ❌ Errou (Grave) | Pneumonia identificada como Normal |
| [Pneumonia, Pneumonia] | 377 | Verdadeiros Positivos (TP) | ✅ Acertou | Pneumonia identificada como Pneumonia |

## Métricas Calculadas

| Métrica | Fórmula | Resultado | Interpretação |
|---------|---------|-----------|---------------|
| Acurácia | (TP + TN) / Total | 94.39% | De 100 casos, acerta 94% |
| Sensibilidade | TP / (TP + FN) | 96.67% | De 100 pneumonias, detecta 97% |
| Especificidade | TN / (TN + FP) | 90.60% | De 100 normais, identifica 91% |
| Precisão | TP / (TP + FP) | 94.49% | Quando diz "pneumonia", acerta 94% |
| VPN | TN / (TN + FN) | 94.49% | Quando diz "normal", acerta 94% |
| F1-Score | 2 × (Prec × Sens) / (Prec + Sens) | 95.56% | Média harmônica |

## Performance por Classe

| Classe | Total Real | Corretos | Incorretos | Taxa de Acerto | Impacto do Erro |
|--------|------------|----------|------------|----------------|-----------------|
| Normal | 234 | 212 | 22 | 90.60% | Falsos alarmes |
| Pneumonia | 390 | 377 | 13 | 96.67% | Casos perdidos (grave) |

## Cenários Práticos

| Cenário | Casos Normais | Casos Pneumonia | Corretos Normal | Corretos Pneumonia | Falsos Alarmes | Casos Perdidos |
|---------|---------------|-----------------|-----------------|-------------------|----------------|----------------|
| 100 Pacientes | 37 | 63 | 34 | 61 | 3 | 2 |
| 1000 Radiografias | 375 | 625 | 340 | 604 | 35 | 21 |
| 10000 Exames | 3750 | 6250 | 3398 | 6042 | 352 | 208 |
    """
    
    with open('matriz_confusao_detalhada.md', 'w', encoding='utf-8') as f:
        f.write(markdown_content)
    
    print("✅ Tabelas salvas em 'matriz_confusao_detalhada.md'")

def main():
    """
    Função principal que cria todas as tabelas
    """
    try:
        # Criar todas as tabelas
        df_matriz = criar_matriz_confusao_detalhada()
        df_interpretacao = criar_tabela_interpretacao()
        df_metricas = criar_tabela_metricas()
        df_classes = criar_tabela_comparacao_clases()
        df_cenarios = criar_tabela_cenarios_praticos()
        
        # Versão ASCII
        criar_tabela_ascii()
        
        # Salvar em Markdown
        salvar_tabelas_markdown()
        
        print("\n" + "=" * 80)
        print("TODAS AS TABELAS CRIADAS COM SUCESSO!")
        print("=" * 80)
        print("✅ Matriz de confusão detalhada")
        print("✅ Interpretação dos valores")
        print("✅ Métricas calculadas")
        print("✅ Performance por classe")
        print("✅ Cenários práticos")
        print("✅ Versão ASCII")
        print("✅ Arquivo Markdown salvo")
        
    except ImportError:
        print("❌ Erro: Biblioteca 'tabulate' não encontrada")
        print("📦 Instale com: pip install tabulate")
        print("🔄 Criando versão simplificada...")
        
        # Versão simplificada sem tabulate
        criar_tabela_ascii()
        salvar_tabelas_markdown()

if __name__ == "__main__":
    main() 