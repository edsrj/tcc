
# Matriz de Confusão Detalhada - VGG16

Análise detalhada da matriz de confusão para o modelo VGG16, que obteve a melhor performance no TCC.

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
| VPN | TN / (TN + FN) | 94.22% | Quando diz "normal", acerta 94% |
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
    