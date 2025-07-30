# 🌐 Aplicação Web - Detector de Pneumonia

## 📋 Resumo

Transformei seu projeto TCC em uma aplicação web completa e funcional! Agora você pode carregar radiografias de tórax através de uma interface web moderna e obter análises automáticas de pneumonia usando seus modelos treinados.

## 🎯 Características da Aplicação

### 🔍 Funcionalidades Principais
- **Interface Web Responsiva**: Design moderno com Bootstrap 5
- **Upload de Imagens**: Suporte a JPEG, PNG, TIFF, BMP (máximo 16MB)
- **Múltiplos Modelos**: Escolha entre VGG16, DenseNet121, ResNet50, EfficientNetB0
- **Análise Individual ou Ensemble**: Use um modelo ou combine múltiplos
- **Interpretação Clínica**: Resultados com contexto médico automatizado
- **Métricas Detalhadas**: Acurácia, sensibilidade, especificidade, precisão, AUC

### 🏗️ Arquitetura Técnica
- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5
- **Deep Learning**: TensorFlow/Keras
- **Processamento**: OpenCV, PIL, NumPy
- **API REST**: Endpoints para upload e predição

## 🚀 Como Usar

### 1. Executar a Aplicação
```bash
# Método recomendado
python3 run_web_app.py

# Ou diretamente
cd app && python3 app.py
```

### 2. Acessar a Interface
- **URL Principal**: http://localhost:5000
- **Página Sobre**: http://localhost:5000/about
- **Status da API**: http://localhost:5000/health

### 3. Fluxo de Uso
1. **Carregar Imagem**: Selecione uma radiografia de tórax
2. **Escolher Modelo**: Selecione VGG16 (recomendado) ou outro modelo
3. **Método de Análise**: Modelo individual ou ensemble
4. **Analisar**: Clique em "Analisar Imagem"
5. **Resultados**: Veja a predição, probabilidades e interpretação clínica

## 📊 Modelos Disponíveis

| Modelo | Acurácia | Sensibilidade | Especificidade | Precisão | AUC | Recomendação |
|--------|----------|---------------|----------------|----------|-----|-------------|
| **VGG16** | 94.39% | 96.67% | 90.60% | 94.49% | 97.52% | ⭐ **Melhor** |
| **DenseNet121** | 91.99% | 93.33% | 89.74% | 93.83% | 96.48% | ✅ Muito Bom |
| **ResNet50** | 88.14% | 91.28% | 83.33% | 89.66% | 93.85% | ✅ Bom |
| **EfficientNetB0** | 65.87% | 85.64% | 32.91% | 68.04% | 69.23% | ⚠️ Limitado |

## 🖥️ Interface da Aplicação

### Página Principal
- **Seção de Upload**: Arraste e solte ou selecione imagem
- **Configuração**: Escolha modelo e método de análise
- **Pré-visualização**: Veja a imagem carregada
- **Resultados**: Análise detalhada com gráficos

### Interpretação Clínica
- **🔴 Alto Risco**: Confiança > 90% para pneumonia
- **🟠 Risco Moderado**: Confiança 70-90% para pneumonia
- **🟡 Risco Baixo**: Confiança 50-70% para pneumonia
- **🟢 Baixo Risco**: Confiança > 90% para normal
- **🔵 Provável Normal**: Confiança 70-90% para normal

### Análise Ensemble
- **Combinação Inteligente**: Média ponderada dos 3 melhores modelos
- **Resultados Individuais**: Veja a predição de cada modelo
- **Consenso**: Resultado final baseado na expertise combinada

## 🛠️ Estrutura de Arquivos

```
TCC/
├── app/                          # Aplicação web
│   ├── app.py                   # Aplicação Flask principal
│   ├── model_predictor.py       # Classe para predições
│   ├── templates/               # Templates HTML
│   │   ├── base.html           # Template base
│   │   ├── index.html          # Página principal
│   │   ├── about.html          # Página sobre
│   │   ├── 404.html            # Página de erro 404
│   │   └── 500.html            # Página de erro 500
│   ├── static/                 # Arquivos estáticos
│   ├── uploads/                # Imagens enviadas
│   └── README_WEB.md           # Documentação detalhada
├── models/                      # Modelos treinados
│   ├── VGG16_final.keras       # Modelo VGG16
│   ├── DenseNet121_final.keras # Modelo DenseNet121
│   ├── ResNet50_final.keras    # Modelo ResNet50
│   └── EfficientNetB0_final.keras # Modelo EfficientNetB0
├── run_web_app.py              # Script para executar aplicação
├── test_web_app.py             # Script de testes
├── requirements.txt            # Dependências
└── WEBAPP_SETUP.md            # Este arquivo
```

## 🔧 Configuração Avançada

### Variáveis de Ambiente
```bash
export FLASK_ENV=development
export FLASK_DEBUG=1
```

### Customização
- **Porta**: Modificar em `app.py` ou `run_web_app.py`
- **Limite de Upload**: Alterar `MAX_CONTENT_LENGTH` em `app.py`
- **Modelos**: Adicionar novos modelos na pasta `models/`

## 🧪 Testes

### Executar Testes
```bash
python3 test_web_app.py
```

### Testes Incluídos
- ✅ Importação de bibliotecas
- ✅ Estrutura de diretórios
- ✅ Arquivos de modelo
- ✅ Funcionalidade do PneumoniaPredictor
- ✅ Configuração do Flask

## 📡 API REST

### Endpoints Principais

#### `POST /upload`
Upload de imagem para análise
```bash
curl -X POST -F "file=@radiografia.jpg" http://localhost:5000/upload
```

#### `POST /predict`
Análise de imagem
```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"filename":"uuid_radiografia.jpg","model":"VGG16","ensemble":false}' \
  http://localhost:5000/predict
```

#### `GET /health`
Status da aplicação
```bash
curl http://localhost:5000/health
```

## 🔒 Segurança e Avisos

### Validações Implementadas
- ✅ Verificação de tipos de arquivo
- ✅ Limite de tamanho (16MB)
- ✅ Sanitização de nomes de arquivo
- ✅ Validação de parâmetros

### ⚠️ Avisos Importantes
- **USO EDUCACIONAL**: Não use para diagnóstico médico real
- **PRECISÃO**: Resultados podem conter falsos positivos/negativos
- **PRIVACIDADE**: Imagens são armazenadas temporariamente
- **SUPERVISÃO**: Sempre consulte um médico para diagnóstico definitivo

## 🎯 Próximos Passos

### Melhorias Sugeridas
- [ ] Implementar cache de modelos para melhor performance
- [ ] Adicionar visualização de regiões de interesse (Grad-CAM)
- [ ] Implementar histórico de análises
- [ ] Adicionar exportação de relatórios em PDF
- [ ] Implementar autenticação de usuários
- [ ] Otimizar para deployment em produção

### Deployment
Para colocar em produção:
1. Usar servidor WSGI (Gunicorn, uWSGI)
2. Configurar reverse proxy (Nginx)
3. Implementar HTTPS
4. Configurar domínio personalizado
5. Monitoramento e logs

## 📞 Suporte

### Problemas Comuns
- **Erro "Modelo não encontrado"**: Verificar pasta `models/`
- **Erro de dependências**: Executar `pip3 install -r requirements.txt`
- **Arquivo muito grande**: Reduzir tamanho da imagem
- **Erro de importação**: Verificar ambiente virtual

### Contato
- **Projeto**: TCC - Detecção de Pneumonia usando Deep Learning
- **Framework**: Flask + TensorFlow + Bootstrap
- **Licença**: MIT

---

## 🎉 Parabéns!

Seu projeto TCC agora tem uma interface web profissional e funcional. A aplicação demonstra de forma prática como algoritmos de Deep Learning podem ser aplicados na área médica, oferecendo uma ferramenta educacional valiosa para entender o potencial da IA no diagnóstico por imagem.

**Lembre-se**: Esta é uma ferramenta educacional. Sempre consulte profissionais médicos para diagnósticos reais! 