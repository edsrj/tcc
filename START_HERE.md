# 🚀 Iniciar Aplicação Web - Detector de Pneumonia

## ⚡ Início Rápido

### 1. Executar a Aplicação
```bash
python3 run_web_app.py
```

### 2. Acessar no Navegador
```
http://localhost:5000
```

### 3. Como Usar
1. **Carregar imagem**: Selecione uma radiografia de tórax
2. **Escolher modelo**: VGG16 (recomendado - 94.39% acurácia)
3. **Analisar**: Clique em "Analisar Imagem"
4. **Ver resultados**: Probabilidades e interpretação clínica

## 📊 Modelos Disponíveis
- **🥇 VGG16**: 94.39% acurácia (melhor)
- **🥈 DenseNet121**: 91.99% acurácia
- **🥉 ResNet50**: 88.14% acurácia
- **EfficientNetB0**: 65.87% acurácia

## ⚠️ Importante
- **USO EDUCACIONAL**: Não substitui diagnóstico médico
- **FORMATOS**: JPEG, PNG, TIFF, BMP (máx. 16MB)

## 🔧 Solução de Problemas
- **Erro de dependências**: `pip3 install -r requirements.txt`
- **Testes**: `python3 test_web_app.py`

---
**Documentação completa**: `WEBAPP_SETUP.md` 