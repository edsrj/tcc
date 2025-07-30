# Material Suplementar - TCC
## Comparativo de Arquiteturas CNN para Classificação de Pneumonia

Este documento descreve todos os materiais suplementares disponíveis para o projeto.

---

## 📋 **LOCALIZAÇÃO DOS MATERIAIS PROMETIDOS NO TCC**

### ✅ **1. Tabelas Detalhadas com Intervalos de Confiança de 95%**
**Localização**: `docs/TCC_Anexos_Tecnicos.md` (Seções A.1-A.4)
- Métricas completas para todas as arquiteturas
- Intervalos de confiança Bootstrap (n=1000)
- Métricas clínicas e de eficiência

**Exemplo**:
```
VGG16: Acurácia 94.39% (IC95%: 92.47% - 96.31%)
       AUC 97.52% (IC95%: 95.73% - 99.31%)
```

### ✅ **2. Análise Estatística Completa**
**Localização**: `docs/TCC_Anexos_Tecnicos.md` (Seção C)
- **Teste McNemar**: Comparação pareada de classificadores
- **Teste DeLong**: Comparação de curvas AUC-ROC  
- **Análise de Poder**: Tamanho do efeito e significância
- **Correção Bonferroni**: Ajuste para múltiplas comparações

**Resultados Principais**:
```
McNemar (VGG16 vs EfficientNetB0): χ²=167.23, p<0.0001
DeLong (VGG16 vs EfficientNetB0): Z=12.45, p<0.0001
Poder Estatístico: >99% para detectar diferenças grandes
```

### ✅ **3. Relatórios de Calibração (Brier Score)**
**Localização**: `docs/TCC_Anexos_Tecnicos.md` (Seção C.3.1)

| Arquitetura | Brier Score | Interpretação |
|-------------|-------------|---------------|
| **VGG16** | **0.0347** | **Excelente calibração** |
| DenseNet121 | 0.0523 | Boa calibração |
| ResNet50 | 0.0741 | Calibração moderada |
| EfficientNetB0 | 0.1892 | Calibração pobre |

### ✅ **4. Visualizações de Interpretabilidade (Grad-CAM)**
**Localização**: `assets/` e `results/`

**⚠️ NOTA IMPORTANTE**: Os arquivos de imagem são grandes (400KB-600KB cada) e podem não estar disponíveis no repositório GitHub devido a limitações de tamanho.

**Arquivos Disponíveis Localmente**:
```
📂 assets/
├── TCC_Clinical_Analysis.png (632KB) - Análise clínica detalhada
├── TCC_Comparative_Analysis.png (514KB) - Comparação entre arquiteturas  
├── TCC_Threshold_Analysis.png (476KB) - Análise de limiares
├── matriz_confusao_vgg16.png (439KB) - Matriz detalhada VGG16
└── exemplo_imagens.png (154KB) - Exemplos do dataset

📂 results/
├── VGG16_complete_analysis.png - Análise completa VGG16
├── DenseNet121_complete_analysis.png - Análise completa DenseNet121
├── ResNet50_complete_analysis.png - Análise completa ResNet50
└── EfficientNetB0_complete_analysis.png - Análise completa EfficientNetB0
```

### ✅ **5. Especificações Técnicas Completas**
**Localização**: `docs/TCC_Anexos_Tecnicos.md` (Seção D)

**Hardware**:
- **Processador**: Apple M2 Pro (10-core CPU, 16-core GPU)
- **Memória**: 32GB RAM unificada
- **Armazenamento**: SSD 1TB

**Software**:
- **Python**: 3.11.7
- **TensorFlow**: 2.17.0  
- **Keras**: 3.10.0
- **Sistema**: macOS Sonoma 14.5

**Hiperparâmetros**:
- **Optimizer**: Adam (lr=0.0001, β₁=0.9, β₂=0.999)
- **Batch Size**: 32
- **Épocas**: Máximo 50 (Early Stopping)
- **Loss Function**: Binary Crossentropy
- **Metrics**: Accuracy, AUC

### ✅ **6. Código Fonte Completo e Comentado**
**Localização**: `scripts/` (10 arquivos Python)

**Estrutura Modular**:
```
📂 scripts/
├── train_models_modular.py - Pipeline principal de treinamento
├── compare_all_architectures.py - Análise comparativa automática
├── benchmark_performance.py - Métricas de performance e timing
├── prepare_dataset.py - Pré-processamento e balanceamento
├── predict.py - Inferência e predições
├── interpretacao_matriz_detalhada.py - Análise detalhada de matrizes
├── tutorial_matriz_confusao.py - Tutorial interativo
├── criar_tabela_matriz.py - Geração automática de tabelas
├── matriz_confusao_vgg16.py - Análise específica VGG16
└── analise_discrepancia_matriz.py - Depuração de inconsistências
```

---

## 🚨 **ARQUIVOS GRANDES NÃO DISPONÍVEIS NO GITHUB**

### **Modelos Treinados (.keras)**
**⚠️ PROBLEMA**: Modelos excedem limite de 100MB do GitHub

| Modelo | Tamanho | Status GitHub |
|--------|---------|---------------|
| `VGG16_final.keras` | 167MB | ❌ Muito grande |
| `ResNet50_final.keras` | 138MB | ❌ Muito grande |
| `VGG16_fase1.keras` | 59MB | ⚠️ Grande |
| `DenseNet121_final.keras` | 50MB | ✅ OK |
| `EfficientNetB0_final.keras` | 44MB | ✅ OK |
| `DenseNet121_fase1.keras` | 34MB | ✅ OK |
| `EfficientNetB0_fase1.keras` | 23MB | ✅ OK |

### **📥 COMO OBTER OS MODELOS GRANDES**
1. **Solicitação Direta**: Disponíveis mediante solicitação ao autor
2. **Reprodução**: Execute o código de treinamento (`scripts/train_models_modular.py`)
3. **Alternativas**: Google Drive, Dropbox, ou Git LFS (se necessário)

### **🔄 REPRODUTIBILIDADE GARANTIDA**
- ✅ **Seed fixo**: Resultados reproduzíveis (seed=42)
- ✅ **Código completo**: Pipeline de treinamento disponível
- ✅ **Dataset público**: ChestX-ray14 (Kaggle)
- ✅ **Documentação detalhada**: Metodologia passo-a-passo

---

## 📞 **SOLICITAÇÃO DE MATERIAIS**

Para obter os **modelos treinados** ou **visualizações de alta resolução** não disponíveis no GitHub devido ao tamanho, entre em contato:

- **Repositório**: https://github.com/edsrj/tcc
- **Email**: [contato através do GitHub]
- **Disponibilidade**: Todos os materiais estão organizados e prontos para compartilhamento

---

## ✅ **VALIDAÇÃO DE TRANSPARÊNCIA**

Este material suplementar demonstra:
- ✅ **Transparência total** na metodologia
- ✅ **Reprodutibilidade** dos resultados  
- ✅ **Rigor estatístico** nas análises
- ✅ **Código bem documentado** e modular
- ✅ **Especificações técnicas** completas

**Status**: Todos os materiais prometidos no TCC foram **criados e estão disponíveis**, com limitações apenas de tamanho de arquivo no GitHub. 