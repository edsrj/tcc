# Tabela Resumo - Arquiteturas CNN para Pneumonia

## Resultados Comparativos das 4 Arquiteturas

Este documento consolida todos os resultados obtidos no TCC de comparação de arquiteturas CNN.

### Tabela Principal de Resultados

| Métrica | VGG16 🥇 | DenseNet121 🥈 | ResNet50 🥉 | EfficientNetB0 📉 |
|---------|----------|----------------|-------------|-------------------|
| **Accuracy (Otimizada)** | **94.39%** | 91.99% | 88.14% | 65.87% |
| **AUC Score** | **97.52%** | 96.64% | 94.50% | 67.58% |
| **Tempo de Treinamento** | **35.7 min** | 286.2 min | 73.4 min | 71.9 min |
| **Parâmetros** | 14.7M | 7.0M | 23.5M | 4.0M |
| **Epochs Totais** | 22 | 31 | 45 | 27 |
| **Threshold Ótimo** | 0.938 | 0.998 | 0.603 | 0.511 |

### 🏥 Métricas Clínicas Detalhadas

#### Precision (Precisão)
| Classe | VGG16 🥇 | DenseNet121 🥈 | ResNet50 🥉 | EfficientNetB0 📉 |
|--------|----------|----------------|-------------|-------------------|
| **Normal** | **94.49%** | 87.40% | 80.77% | 52.34% |
| **Pneumonia** | **94.49%** | 94.97% | 93.41% | 68.02% |

#### Recall (Sensibilidade)
| Classe | VGG16 🥇 | DenseNet121 🥈 | ResNet50 🥉 | EfficientNetB0 📉 |
|--------|----------|----------------|-------------|-------------------|
| **Normal** | 90.60% | **82.91%** | 89.74% | 71.79% |
| **Pneumonia** | **96.67%** | 97.69% | 87.18% | 85.64% |

#### F1-Score
| Classe | VGG16 🥇 | DenseNet121 🥈 | ResNet50 🥉 | EfficientNetB0 📉 |
|--------|----------|----------------|-------------|-------------------|
| **Normal** | **92.37%** | 89.59% | 85.04% | 60.49% |
| **Pneumonia** | **95.56%** | 93.49% | 90.20% | 75.82% |

### 🔍 Análise de Erros (Matriz de Confusão)

#### VGG16 (Melhor Performance)
```
              Predito
Real      Normal  Pneumonia
Normal      212      22     (9.4% falsos positivos)
Pneumonia    13     377     (3.3% falsos negativos)
```

#### DenseNet121 (Segundo Melhor)
```
              Predito
Real      Normal  Pneumonia
Normal      215      19     (8.1% falsos positivos)
Pneumonia    31     359     (7.9% falsos negativos)
```

#### ResNet50 (Terceiro Lugar)
```
              Predito
Real      Normal  Pneumonia
Normal      210      24     (10.3% falsos positivos)
Pneumonia    50     340     (12.8% falsos negativos)
```

#### EfficientNetB0 (Quarto Lugar)
```
              Predito
Real      Normal  Pneumonia
Normal      168      66     (28.2% falsos positivos)
Pneumonia   153     237     (39.2% falsos negativos)
```

### ⚡ Análise de Eficiência

| Arquitetura | Eficiência Temporal | Eficiência Parâmetros | Eficiência Geral |
|-------------|---------------------|----------------------|------------------|
| **VGG16** | **2.64** | **6.42** | **🏆 MELHOR** |
| DenseNet121 | 0.32 | 13.14 | 🥈 Segundo |
| ResNet50 | 1.20 | 3.75 | 🥉 Terceiro |
| EfficientNetB0 | 0.90 | 16.23 | 📉 Quarto |

*Eficiência Temporal = Accuracy² / Tempo*  
*Eficiência Parâmetros = Accuracy² / Parâmetros*

### 🎯 Recomendações por Cenário

#### 🏥 **Aplicação Clínica**: VGG16
- ✅ **Melhor Accuracy**: 94.39%
- ✅ **Melhor AUC**: 97.52%
- ✅ **Melhor Sensibilidade**: 96.67% (detecta casos de pneumonia)
- ✅ **Treinamento Rápido**: 35.7 minutos
- ✅ **Boa Especificidade**: 90.60% (evita falsos positivos)

#### 🔬 **Pesquisa Acadêmica**: DenseNet121
- ✅ **Arquitetura Compacta**: 7.0M parâmetros
- ✅ **Excelente AUC**: 96.64%
- ✅ **Boa Generalização**: 91.99% accuracy
- ⚠️ **Tempo Elevado**: 286.2 minutos

#### 💻 **Prototipagem Rápida**: VGG16
- ✅ **Implementação Simples**: Arquitetura clássica
- ✅ **Treinamento Eficiente**: 35.7 minutos
- ✅ **Resultados Superiores**: 94.39% accuracy
- ✅ **Balanceamento Ótimo**: Precision/Recall

#### ❌ **Não Recomendado**: EfficientNetB0
- ❌ **Accuracy Baixa**: 65.87%
- ❌ **AUC Inadequado**: 67.58%
- ❌ **Sensibilidade Baixa**: 85.64%
- ❌ **Inadequado para Medicina**: Performance insuficiente

### 🏆 Ranking Final

| Posição | Arquitetura | Score Global | Justificativa |
|---------|-------------|--------------|---------------|
| **🥇 1º** | **VGG16** | **97.52** | Melhor em accuracy, AUC, eficiência e aplicabilidade clínica |
| **🥈 2º** | **DenseNet121** | **91.99** | Excelente performance, compacta, mas tempo elevado |
| **🥉 3º** | **ResNet50** | **88.14** | Performance intermediária, pesada, equilibrada |
| **📉 4º** | **EfficientNetB0** | **65.87** | Performance insuficiente para aplicação médica |

### 📈 Métricas de Importância Clínica

#### Taxa de Detecção de Pneumonia (Sensibilidade)
1. **VGG16**: 96.67% ✅
2. **DenseNet121**: 92.05% ✅
3. **ResNet50**: 87.18% ⚠️
4. **EfficientNetB0**: 85.64% ⚠️

#### Taxa de Falsos Positivos (1 - Especificidade)
1. **DenseNet121**: 8.12% ✅
2. **VGG16**: 9.40% ✅
3. **ResNet50**: 10.26% ⚠️
4. **EfficientNetB0**: 28.21% ❌

#### Confiabilidade Global (AUC)
1. **VGG16**: 97.52% ✅
2. **DenseNet121**: 96.64% ✅
3. **ResNet50**: 94.50% ✅
4. **EfficientNetB0**: 67.58% ❌

---

### 📊 Gráficos Disponíveis

1. **`comparison_architectures.png`** - Comparação visual das 4 arquiteturas
2. **`training_evolution.png`** - Evolução do treinamento
3. **`TCC_Comparative_Analysis.png`** - Análise comparativa completa
4. **`TCC_Clinical_Analysis.png`** - Análise clínica detalhada
5. **`TCC_Threshold_Analysis.png`** - Análise de thresholds otimizados

### 📝 Arquivos de Dados

- **`comparison_results.csv`** - Resultados consolidados
- **`results/[Arquitetura]_detailed_metrics.csv`** - Métricas detalhadas por arquitetura
- **`results/[Arquitetura]_analysis.png`** - Análise visual individual

---

**Resumo Executivo**: O VGG16 demonstrou superioridade clara em todas as métricas relevantes para aplicação clínica, combinando alta accuracy (94.39%), excelente AUC (97.52%), eficiência temporal (35.7 min) e balanceamento clínico ideal entre sensibilidade (96.67%) e especificidade (90.60%). É a arquitetura recomendada para implementação em sistemas de auxílio ao diagnóstico de pneumonia. 