# Detector de Pneumonia - Aplicação Web

Interface web para análise automática de radiografias de tórax utilizando Deep Learning baseada no TCC de comparação de arquiteturas CNN.

## 🚀 Como Executar

### 1. Preparação do Ambiente

```bash
# Ativar ambiente virtual
source ../tcc_env/bin/activate

# Instalar dependências
pip install -r ../requirements.txt
```

### 2. Executar a Aplicação

```bash
# Opção 1: Script automatizado (recomendado)
python ../run_web_app.py

# Opção 2: Execução direta
python app.py
```

### 3. Acessar a Interface

- **Aplicação Principal:** http://localhost:5000
- **Status da API:** http://localhost:5000/health
- **Sobre o Projeto:** http://localhost:5000/about

## 📋 Funcionalidades

### 🔍 Análise de Imagens
- Upload de radiografias de tórax (JPEG, PNG, TIFF, BMP)
- Seleção de modelo de IA (VGG16, DenseNet121, ResNet50, EfficientNetB0)
- Análise individual ou ensemble
- Interpretação clínica automatizada

### 📊 Resultados Detalhados
- Probabilidades de pneumonia e normalidade
- Métricas de performance do modelo
- Tempo de processamento
- Visualização interativa dos resultados

### 🎯 Modelos Disponíveis
- **VGG16:** 94.39% acurácia (recomendado)
- **DenseNet121:** 91.99% acurácia
- **ResNet50:** 88.14% acurácia
- **EfficientNetB0:** 65.87% acurácia

## 🛠️ Arquitetura da Aplicação

```
app/
├── app.py                  # Aplicação Flask principal
├── model_predictor.py      # Classe para carregar e usar modelos
├── templates/              # Templates HTML
│   ├── base.html          # Template base
│   ├── index.html         # Página principal
│   ├── about.html         # Página sobre
│   ├── 404.html           # Página de erro 404
│   └── 500.html           # Página de erro 500
├── static/                # Arquivos estáticos
│   ├── css/               # Estilos CSS
│   ├── js/                # Scripts JavaScript
│   └── images/            # Imagens
└── uploads/               # Arquivos enviados pelo usuário
```

## 📡 API Endpoints

### `POST /upload`
Upload de imagem para análise.

**Parâmetros:**
- `file`: Arquivo de imagem (FormData)

**Resposta:**
```json
{
  "success": true,
  "filename": "uuid_nome_arquivo.jpg",
  "original_filename": "nome_original.jpg",
  "file_size_mb": 2.5,
  "message": "Arquivo carregado com sucesso"
}
```

### `POST /predict`
Análise de imagem carregada.

**Parâmetros:**
```json
{
  "filename": "uuid_nome_arquivo.jpg",
  "model": "VGG16",
  "ensemble": false
}
```

**Resposta (Modelo Individual):**
```json
{
  "success": true,
  "prediction_type": "single",
  "model": "VGG16",
  "predicted_class": "PNEUMONIA",
  "confidence": 94.5,
  "probabilities": {
    "pneumonia": 94.5,
    "normal": 5.5
  },
  "clinical_interpretation": "⚠️ ALTO RISCO: Sinais claros sugestivos de pneumonia...",
  "metrics": {
    "accuracy": 94.39,
    "sensitivity": 96.67,
    "specificity": 90.60,
    "precision": 94.49,
    "auc": 97.52
  },
  "processing_time": 2.3
}
```

### `GET /models`
Lista modelos disponíveis.

### `GET /health`
Status da aplicação.

### `GET /uploads/<filename>`
Serve arquivos enviados.

## 🔧 Configuração

### Variáveis de Ambiente
```python
# Configuração Flask
app.config['SECRET_KEY'] = secrets.token_hex(32)  # Gera chave aleatória
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# Diretórios
UPLOAD_FOLDER = 'uploads'
MODELS_FOLDER = '../models'
```

### Extensões Permitidas
- `.jpg`, `.jpeg`
- `.png`
- `.tiff`, `.tif`
- `.bmp`

## 🧪 Testes

### Teste Manual
1. Acesse http://localhost:5000
2. Carregue uma radiografia de tórax
3. Selecione um modelo
4. Clique em "Analisar Imagem"
5. Verifique os resultados

### Teste da API
```bash
# Upload de imagem
curl -X POST -F "file=@test_image.jpg" http://localhost:5000/upload

# Análise da imagem
curl -X POST -H "Content-Type: application/json" \
  -d '{"filename":"uuid_test_image.jpg","model":"VGG16","ensemble":false}' \
  http://localhost:5000/predict
```

## 🔒 Segurança

### Validações Implementadas
- Verificação de tipos de arquivo
- Limite de tamanho de upload (16MB)
- Sanitização de nomes de arquivo
- Validação de parâmetros de entrada

### Avisos Importantes
- ⚠️ **USO EDUCACIONAL:** Não use para diagnóstico médico real
- 🔒 **PRIVACIDADE:** Imagens são armazenadas temporariamente
- 📊 **PRECISÃO:** Resultados podem conter falsos positivos/negativos

## 🐛 Troubleshooting

### Problemas Comuns

**Erro: "Modelo não encontrado"**
```bash
# Verifique se os modelos estão na pasta correta
ls -la ../models/*.keras
```

**Erro: "Dependências não instaladas"**
```bash
# Reinstale as dependências
pip install -r ../requirements.txt
```

**Erro: "Arquivo muito grande"**
```bash
# Redimensione a imagem ou use um arquivo menor que 16MB
```

## 📚 Tecnologias Utilizadas

- **Backend:** Flask 2.3+
- **Frontend:** HTML5, Bootstrap 5, JavaScript
- **Deep Learning:** TensorFlow 2.x, Keras
- **Processamento:** OpenCV, PIL, NumPy
- **Interface:** Responsiva e moderna

## 🎯 Próximos Passos

- [ ] Implementar cache de modelos
- [ ] Adicionar análise de regiões de interesse (Grad-CAM)
- [ ] Implementar sistema de histórico
- [ ] Otimizar para deployment em produção
- [ ] Adicionar testes automatizados

## 📄 Licença

Este projeto é licenciado sob a MIT License - veja o arquivo [LICENSE](../LICENSE) para detalhes.

---

**Desenvolvido como parte do projeto TCC - Detecção de Pneumonia usando Deep Learning** 