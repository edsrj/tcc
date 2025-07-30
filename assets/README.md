# Assets - Visualizações do TCC

Esta pasta contém todas as visualizações e gráficos gerados para o TCC de Classificação de Pneumonia com CNN.

## Visualizações Disponíveis

### 1. comparison_architectures.png
**Descrição**: Comparação completa de performance entre as 4 arquiteturas CNN  
**Conteúdo**:
- Gráfico de barras com acurácia por modelo
- Comparativo de AUC-ROC
- Análise de tempo de treinamento
- Eficiência computacional

### 2. TCC_Clinical_Analysis.png  
**Descrição**: Análise clínica focada em aplicação médica  
**Conteúdo**:
- Sensibilidade vs Especificidade por modelo
- Análise de falsos positivos/negativos
- Recomendações para uso clínico
- Métricas otimizadas para diagnóstico

### 3. matriz_confusao_vgg16.png
**Descrição**: Matriz de confusão detalhada do modelo VGG16 (melhor performance)  
**Conteúdo**:
- Matriz de confusão com valores absolutos
- Métricas calculadas (Acurácia, Sensibilidade, Especificidade, etc.)
- Interpretação clínica dos resultados
- Análise de erros de classificação

## Uso das Visualizações

Estas imagens são referenciadas no:
- **README.md** principal do projeto
- **Documentação técnica** em `/docs`
- **Apresentações** e relatórios do TCC

## Reprodução

Para regenerar as visualizações, execute:
```bash
python scripts/criar_tabela_matriz.py
python scripts/interpretacao_matriz_detalhada.py
```

---
**Gerado para o TCC - Eduardo Dias dos Santos** 