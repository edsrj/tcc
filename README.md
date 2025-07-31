# Comparativo de Arquiteturas CNN para Classificação de Pneumonia em Radiografias de Tórax

**Autor:** Eduardo Dias dos Santos  
**Curso:** Pós-graduação em Ciência de Dados e Inteligência Artificial  
**Orientador:** Flávio Arthur Leal Ferreira  
**Instituição:** PUCRS  
**Ano:** 2025

## Sobre o Projeto

Este Trabalho de Conclusão de Curso (TCC) da Pós-graduação em Ciência de Dados e Inteligência Artificial apresenta uma investigação aplicada sobre o uso de técnicas de visão computacional na medicina, com foco na classificação de radiografias de tórax para detecção de pneumonia. O projeto realiza um comparativo rigoroso entre quatro arquiteturas de redes neurais convolucionais: **ResNet50 (Residual Network)**, **EfficientNetB0 (Efficient Network)**, **DenseNet121 (Densely Connected Network)** e **VGG16 (Visual Geometry Group)**.

## Principais Resultados

| Arquitetura | Acurácia | AUC | Tempo (min) | Parâmetros | Eficiência |
|-------------|----------|-----|-------------|------------|------------|
| **VGG16** | **94.39%** | **97.52%** | **35.7** | 16.8M | **2.64** |
| DenseNet121 | 91.99% | 96.64% | 286.2 | 8.3M | 0.32 |
| ResNet50 | 88.14% | 94.50% | 73.4 | 24.9M | 1.20 |
| EfficientNetB0 | 65.87% | 67.58% | 71.9 | 5.3M | 0.92 |

### Descoberta Principal

**VGG16** emergiu como a arquitetura superior, demonstrando que **arquiteturas mais simples podem superar modelos complexos** em aplicações médicas específicas, contrariando tendências da literatura recente.

## Metodologia

### Dataset
- **Base:** ChestX-ray14 (NIH Clinical Center) via [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Autor:** Paul Timothy Mooney
- **Total:** 8.374 imagens balanceadas
- **Classes:** Normal (4.187) e Pneumonia (4.187)
- **Divisão:** 74% treino, 18.5% validação, 7.5% teste

### Estratégia de Treinamento
1. **Fase 1 - Transfer Learning:** Congelamento das camadas pré-treinadas
2. **Fase 2 - Fine-tuning:** Liberação de todos os pesos
3. **Oversampling manual** para balanceamento (solução inovadora)
4. **Otimização de thresholds** baseada em critérios clínicos

### Métricas Avaliadas
- Acurácia, AUC-ROC, Sensibilidade, Especificidade
- Precisão, F1-Score, Tempo de treinamento
- Análise de interpretabilidade com Grad-CAM
- Validação estatística com intervalos de confiança

## Tecnologias Utilizadas

- **Deep Learning:** TensorFlow 2.17.0, Keras 3.4.1
- **Hardware:** MacBook Pro M2 Pro (aceleração Metal)
- **Linguagem:** Python 3.11.8
- **Visualização:** Matplotlib, Seaborn
- **Análise:** NumPy, Pandas, scikit-learn

## Estrutura do Projeto

```
TCC/
├── README.md                       # Este arquivo
├── docs/                           # Documentação completa
│   ├── TCC_Completo_Merge.md      # Documento principal
│   ├── TCC_Anexos_Tecnicos.md     # Anexos técnicos
│   ├── TCC_Metodologia_Estatistica.md
│   └── TCC_Tabela_Resumo.md
├── assets/                         # Gráficos e visualizações
│   ├── comparison_architectures.png
│   ├── TCC_Clinical_Analysis.png
│   └── matriz_confusao_vgg16.png
├── scripts/                        # Scripts de análise
│   ├── analise_discrepancia_matriz.py
│   ├── tutorial_matriz_confusao.py
│   └── benchmark_performance.py
├── models/                         # Modelos treinados
│   ├── VGG16_final.keras
│   ├── DenseNet121_final.keras
│   ├── ResNet50_final.keras
│   └── EfficientNetB0_final.keras
├── results/                        # Resultados detalhados
├── chest_xray/                     # Dataset organizados  
└── requirements.txt                # Dependências
```

## Como Reproduzir

### 1. Configuração do Ambiente
```bash
git clone https://github.com/edsrj/tcc.git
cd tcc
pip install -r requirements.txt
```

### 2. Download do Dataset
```bash
# Baixar ChestX-ray14 dataset
python scripts/prepare_dataset.py
```

### 3. Executar Análises
```bash
# Análise de performance
python scripts/benchmark_performance.py

# Tutorial de matriz de confusão
python scripts/tutorial_matriz_confusao.py

# Análise de discrepâncias
python scripts/analise_discrepancia_matriz.py
```

## Documentação Completa

A documentação completa está disponível em:
- **[Documento Principal](docs/TCC_Completo_Merge.md)** - TCC completo com metodologia e resultados
- **[Anexos Técnicos](docs/TCC_Anexos_Tecnicos.md)** - Detalhes técnicos e implementação
- **[Metodologia Estatística](docs/TCC_Metodologia_Estatistica.md)** - Análises estatísticas
- **[Resumo de Resultados](docs/TCC_Tabela_Resumo.md)** - Tabelas e métricas

## Destaques Técnicos

### Inovação Metodológica
- **Solução do Class Weight:** Identificação e resolução de instabilidade no treinamento
- **Oversampling Manual:** Técnica inovadora para balanceamento
- **Otimização Clínica:** Thresholds otimizados para aplicação médica

### Análise Aprofundada
- **Validação Estatística:** Intervalos de confiança e testes de significância
- **Interpretabilidade:** Mapas Grad-CAM para análise visual
- **Eficiência Computacional:** Análise de custo-benefício para deployment

### Aplicação Clínica
- **Sensibilidade Alta:** 96.67% para detecção de pneumonia (VGG16)
- **Especificidade Adequada:** 90.60% para minimizar falsos positivos
- **Deployment Prático:** Otimizado para uso hospitalar real

## Visualizações

### Comparação de Arquiteturas
![Comparação de Arquiteturas](assets/comparison_architectures.png)

### Análise Clínica
![Análise Clínica](assets/TCC_Clinical_Analysis.png)

### Matriz de Confusão - VGG16
![Matriz de Confusão](assets/matriz_confusao_vgg16.png)

*Todas as visualizações foram atualizadas e otimizadas para apresentação.*

## Contribuições Científicas

### Técnicas
- Comparação sistemática de 4 arquiteturas CNN em pneumonia
- Validação estatística rigorosa com intervalos de confiança
- Análise de eficiência computacional para aplicações práticas

### Metodológicas
- Protocolo de treinamento padronizado em duas fases
- Metodologia para resolução de instabilidade de treinamento
- Técnicas de interpretabilidade para IA médica

### Práticas
- Evidência para escolha arquitetural em aplicações médicas
- Demonstração de viabilidade de sistemas de auxílio diagnóstico
- Recomendações específicas por cenário clínico

## Impacto e Aplicações

### Cenários de Uso
- **Atenção Primária:** VGG16 como triagem inicial
- **Hospitais:** Sistemas de segunda opinião
- **Telemedicina:** Análise remota de radiografias

### Impacto Social
- Apoio a profissionais em regiões carentes
- Padronização de critérios diagnósticos
- Democratização do acesso a diagnóstico especializado

## Citação

```bibtex
@mastersthesis{dias2025pneumonia,
  title={Comparativo de Arquiteturas CNN para Classificação de Pneumonia em Radiografias de Tórax},
  author={Eduardo Dias},
  year={2025},
  school={[Nome da Instituição]},
  url={https://github.com/edsrj/tcc}
}
```

## Licença

Este projeto está licenciado sob a Licença MIT - veja o arquivo [LICENSE](LICENSE) para detalhes.

## Autor

**Eduardo Dias**
- GitHub: [@edsrj](https://github.com/edsrj)
- LinkedIn: [Eduardo Dias](https://www.linkedin.com/in/eduardodiassantos/)

## Contribuições

Contribuições são bem-vindas! Por favor, leia as diretrizes de contribuição e abra uma issue ou pull request.

## Contato

Para dúvidas sobre o projeto, metodologia ou resultados, entre em contato através do GitHub ou LinkedIn.

---

**"A simplicidade pode ser virtude em aplicações médicas, onde robustez, interpretabilidade e eficiência são frequentemente mais importantes que sofisticação técnica."**

*Este trabalho demonstra que a escolha arquitetural deve ser orientada pelo problema específico, não por tendências da literatura geral.*

---
**Repositório atualizado e organizado para melhor navegação** 
