#!/usr/bin/env python3
"""
TCC - Classificação de Pneumonia com CNN
Script: Preparação do Dataset

Dataset: ChestX-ray14 (NIH Clinical Center) 
Fonte: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
Autor: Paul Timothy Mooney

Descrição: Reorganizar estrutura e aplicar oversampling para balanceamento
"""

import os
import shutil
import random
from pathlib import Path

# Caminhos base
base_dir = Path("chest_xray")
train_old = base_dir / "train"
val_old = base_dir / "val"
target_base = base_dir / "train_val_split"

train_new = target_base / "train"
val_new = target_base / "val"

# 1️⃣ Renomeia/Move para nova estrutura
def move_directories():
    """Move os diretórios train e val para a nova estrutura train_val_split"""
    
    # Verifica se já existe conteúdo na nova estrutura
    train_normal_new = train_new / "NORMAL"
    train_pneumonia_new = train_new / "PNEUMONIA"
    
    # Se as pastas de destino já têm conteúdo, pula
    if (train_normal_new.exists() and len(list(train_normal_new.glob("*.jpeg"))) > 0):
        print("⚠️ Diretórios já reorganizados e com conteúdo. Pulando etapa.")
        return
    
    # Cria estrutura se não existir
    train_normal_new.mkdir(parents=True, exist_ok=True)
    train_pneumonia_new.mkdir(parents=True, exist_ok=True)
    val_normal_new = val_new / "NORMAL"
    val_pneumonia_new = val_new / "PNEUMONIA"
    val_normal_new.mkdir(parents=True, exist_ok=True)
    val_pneumonia_new.mkdir(parents=True, exist_ok=True)
    
    # Move o conteúdo do treino
    if train_old.exists():
        train_normal_old = train_old / "NORMAL"
        train_pneumonia_old = train_old / "PNEUMONIA"
        
        if train_normal_old.exists():
            for img in train_normal_old.glob("*.jpeg"):
                shutil.move(str(img), str(train_normal_new / img.name))
            print(f"✅ Imagens NORMAL movidas para 'train_val_split/train/NORMAL'")
        
        if train_pneumonia_old.exists():
            for img in train_pneumonia_old.glob("*.jpeg"):
                shutil.move(str(img), str(train_pneumonia_new / img.name))
            print(f"✅ Imagens PNEUMONIA movidas para 'train_val_split/train/PNEUMONIA'")
        
        # Remove diretório vazio
        shutil.rmtree(train_old)
        print("✅ Diretório 'train' antigo removido")
    
    # Move o conteúdo da validação
    if val_old.exists():
        val_normal_old = val_old / "NORMAL"
        val_pneumonia_old = val_old / "PNEUMONIA"
        
        if val_normal_old.exists():
            for img in val_normal_old.glob("*.jpeg"):
                shutil.move(str(img), str(val_normal_new / img.name))
            print(f"✅ Imagens NORMAL movidas para 'train_val_split/val/NORMAL'")
        
        if val_pneumonia_old.exists():
            for img in val_pneumonia_old.glob("*.jpeg"):
                shutil.move(str(img), str(val_pneumonia_new / img.name))
            print(f"✅ Imagens PNEUMONIA movidas para 'train_val_split/val/PNEUMONIA'")
        
        # Remove diretório vazio
        shutil.rmtree(val_old)
        print("✅ Diretório 'val' antigo removido")

# 2️⃣ Oversampling para balancear NORMAL e PNEUMONIA
def oversample_normal():
    """Aplica oversampling na pasta NORMAL para equilibrar com PNEUMONIA"""
    normal_dir = train_new / "NORMAL"
    pneumonia_dir = train_new / "PNEUMONIA"

    # Verificar se os diretórios existem
    if not normal_dir.exists() or not pneumonia_dir.exists():
        print("❌ Diretórios NORMAL ou PNEUMONIA não encontrados")
        return

    normal_imgs = list(normal_dir.glob("*.jpeg"))
    pneumonia_imgs = list(pneumonia_dir.glob("*.jpeg"))
    
    pneumonia_count = len(pneumonia_imgs)
    normal_count = len(normal_imgs)

    deficit = pneumonia_count - normal_count
    print(f"\nImagens em NORMAL: {normal_count}")
    print(f"Imagens em PNEUMONIA: {pneumonia_count}")

    if deficit <= 0:
        print("✅ NORMAL já tem imagens suficientes. Nenhuma cópia necessária.")
        return

    print(f"🎯 Cópias necessárias: {deficit}")

    # Aplicar oversampling
    for i in range(deficit):
        src = random.choice(normal_imgs)
        dst = normal_dir / f"copy_{i}_{src.name}"
        shutil.copy(src, dst)
        
        # Adicionar a nova imagem à lista para possível reutilização
        normal_imgs.append(dst)

    final_count = len(list(normal_dir.glob("*.jpeg")))
    print(f"\n✅ {deficit} imagens copiadas com sucesso para NORMAL.")
    print(f"📦 Total final de imagens em NORMAL: {final_count}")

def show_final_stats():
    """Mostra estatísticas finais do dataset"""
    print("\n📊 Estatísticas finais do dataset:")
    print("-" * 50)
    
    paths = {
        'Train NORMAL': train_new / "NORMAL",
        'Train PNEUMONIA': train_new / "PNEUMONIA",
        'Val NORMAL': val_new / "NORMAL",
        'Val PNEUMONIA': val_new / "PNEUMONIA",
        'Test NORMAL': base_dir / "test" / "NORMAL",
        'Test PNEUMONIA': base_dir / "test" / "PNEUMONIA"
    }
    
    total_images = 0
    for name, path in paths.items():
        if path.exists():
            count = len(list(path.glob("*.jpeg")))
            total_images += count
            print(f"{name}: {count} imagens")
        else:
            print(f"{name}: Diretório não encontrado")
    
    print(f"\nTotal de imagens: {total_images}")

# ▶️ Execução principal
if __name__ == "__main__":
    print("🔄 Preparando dataset...")
    print("=" * 40)
    
    # Verificar se o diretório base existe
    if not base_dir.exists():
        print("❌ Diretório 'chest_xray' não encontrado!")
        exit(1)
    
    # Executar reorganização
    move_directories()
    
    # Executar oversampling
    oversample_normal()
    
    # Mostrar estatísticas finais
    show_final_stats()
    
    print("\n🚀 Dataset preparado com sucesso!") 