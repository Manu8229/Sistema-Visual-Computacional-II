"""
YOLO Dataset Helper - Auxiliar para criar e treinar modelo YOLO
==============================================================
Este script ajuda a preparar o dataset e treinar o modelo YOLO
para detecção de defeitos em mancais.

Uso:
    python yolo_dataset_helper.py setup      # Criar estrutura de pastas
    python yolo_dataset_helper.py convert    # Converter anotações
    python yolo_dataset_helper.py train      # Treinar modelo
    python yolo_dataset_helper.py test       # Testar modelo
"""

import os
import sys
import shutil
import json
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import argparse

# Verificar se ultralytics está disponível
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠️ Ultralytics não instalado. Execute: pip install ultralytics")


# ==========================================
# CONFIGURAÇÕES
# ==========================================

# Classes de defeitos para detecção
DEFECT_CLASSES = {
    0: 'risco',
    1: 'poro',
    2: 'sujeira',
    3: 'amassado',
    4: 'trinca',
    5: 'corrosao',
    6: 'rebarbas',
    7: 'deformacao'
}

# Estrutura de pastas do dataset
DATASET_STRUCTURE = {
    'root': 'dataset_yolo',
    'images': {
        'train': 'dataset_yolo/images/train',
        'val': 'dataset_yolo/images/val',
        'test': 'dataset_yolo/images/test'
    },
    'labels': {
        'train': 'dataset_yolo/labels/train',
        'val': 'dataset_yolo/labels/val',
        'test': 'dataset_yolo/labels/test'
    }
}


def setup_dataset_structure():
    """Cria estrutura de pastas para dataset YOLO"""
    print("📁 Criando estrutura de pastas do dataset YOLO...")
    
    base_dir = Path(DATASET_STRUCTURE['root'])
    
    # Criar todas as pastas
    for category in ['images', 'labels']:
        for split in ['train', 'val', 'test']:
            folder = Path(DATASET_STRUCTURE[category][split])
            folder.mkdir(parents=True, exist_ok=True)
            print(f"   ✅ Criado: {folder}")
    
    # Criar arquivo dataset.yaml
    yaml_content = f"""# Dataset YOLO para Detecção de Defeitos em Mancais
# Gerado automaticamente por yolo_dataset_helper.py

path: {base_dir.absolute()}
train: images/train
val: images/val
test: images/test

# Classes de defeitos
names:
"""
    for idx, name in DEFECT_CLASSES.items():
        yaml_content += f"  {idx}: {name}\n"
    
    yaml_path = base_dir / "dataset.yaml"
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"   ✅ Criado: {yaml_path}")
    
    # Criar arquivo de instruções
    instructions = """
# INSTRUÇÕES PARA ANOTAÇÃO DO DATASET
=====================================

## 1. Ferramentas de Anotação Recomendadas
   - LabelImg: https://github.com/heartexlabs/labelImg
   - Roboflow: https://roboflow.com (online, gratuito)
   - CVAT: https://cvat.ai (online)

## 2. Preparação das Imagens
   1. Copie as imagens COM DEFEITOS para: dataset_yolo/images/train/
   2. Copie algumas imagens para validação: dataset_yolo/images/val/ (20% do total)
   3. Copie algumas imagens para teste: dataset_yolo/images/test/ (10% do total)

## 3. Anotação com LabelImg
   1. Instale: pip install labelImg
   2. Execute: labelImg
   3. Abra a pasta de imagens
   4. Configure para salvar no formato YOLO
   5. Selecione a pasta de labels correspondente
   6. Desenhe retângulos ao redor dos defeitos
   7. Selecione a classe do defeito

## 4. Classes de Defeitos Disponíveis
"""
    for idx, name in DEFECT_CLASSES.items():
        instructions += f"   {idx}: {name}\n"
    
    instructions += """
## 5. Formato YOLO das Anotações
   Cada arquivo .txt tem o mesmo nome da imagem e contém:
   <class_id> <x_center> <y_center> <width> <height>
   
   Onde x_center, y_center, width, height são normalizados (0-1)
   
   Exemplo (risco na posição central):
   0 0.5 0.5 0.2 0.05

## 6. Após Anotar
   Execute: python yolo_dataset_helper.py train
"""
    
    instructions_path = base_dir / "INSTRUCOES.md"
    with open(instructions_path, 'w', encoding='utf-8') as f:
        f.write(instructions)
    print(f"   ✅ Criado: {instructions_path}")
    
    print("\n✅ Estrutura criada com sucesso!")
    print(f"\n📋 Próximos passos:")
    print(f"   1. Copie suas imagens COM DEFEITOS para: {DATASET_STRUCTURE['images']['train']}")
    print(f"   2. Anote com LabelImg ou Roboflow")
    print(f"   3. Execute: python yolo_dataset_helper.py train")


def populate_from_existing_images(source_dir: str, train_ratio: float = 0.7, val_ratio: float = 0.2):
    """
    Popula o dataset a partir de imagens existentes
    
    Args:
        source_dir: Pasta com imagens para incluir no dataset
        train_ratio: Proporção para treino (0.7 = 70%)
        val_ratio: Proporção para validação (0.2 = 20%)
    """
    source = Path(source_dir)
    if not source.exists():
        print(f"❌ Pasta não encontrada: {source_dir}")
        return
    
    # Encontrar todas as imagens
    extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    images = []
    for ext in extensions:
        images.extend(source.glob(f'*{ext}'))
        images.extend(source.glob(f'*{ext.upper()}'))
    
    if not images:
        print(f"❌ Nenhuma imagem encontrada em: {source_dir}")
        return
    
    print(f"📸 Encontradas {len(images)} imagens em {source_dir}")
    
    # Embaralhar
    random.shuffle(images)
    
    # Dividir
    n_train = int(len(images) * train_ratio)
    n_val = int(len(images) * val_ratio)
    
    train_images = images[:n_train]
    val_images = images[n_train:n_train + n_val]
    test_images = images[n_train + n_val:]
    
    # Copiar para as pastas
    splits = [
        ('train', train_images),
        ('val', val_images),
        ('test', test_images)
    ]
    
    for split_name, split_images in splits:
        dest_dir = Path(DATASET_STRUCTURE['images'][split_name])
        for img in split_images:
            dest_path = dest_dir / img.name
            shutil.copy2(img, dest_path)
        print(f"   ✅ {split_name}: {len(split_images)} imagens")
    
    print("\n✅ Imagens distribuídas!")
    print("📋 Agora anote as imagens com LabelImg ou Roboflow")


def train_yolo(epochs: int = 100, model_size: str = 'n', imgsz: int = 640, batch: int = 16):
    """
    Treina modelo YOLO para detecção de defeitos
    
    Args:
        epochs: Número de épocas de treinamento
        model_size: Tamanho do modelo ('n', 's', 'm', 'l', 'x')
        imgsz: Tamanho da imagem para treinamento
        batch: Batch size
    """
    if not YOLO_AVAILABLE:
        print("❌ Ultralytics não instalado. Execute: pip install ultralytics")
        return
    
    dataset_yaml = Path(DATASET_STRUCTURE['root']) / "dataset.yaml"
    if not dataset_yaml.exists():
        print(f"❌ Dataset não encontrado: {dataset_yaml}")
        print("   Execute primeiro: python yolo_dataset_helper.py setup")
        return
    
    # Verificar se há imagens anotadas
    train_images = list(Path(DATASET_STRUCTURE['images']['train']).glob('*'))
    train_labels = list(Path(DATASET_STRUCTURE['labels']['train']).glob('*.txt'))
    
    if not train_images:
        print("❌ Nenhuma imagem encontrada na pasta de treino")
        return
    
    if not train_labels:
        print("⚠️ Nenhuma anotação encontrada!")
        print("   Anote suas imagens com LabelImg ou Roboflow antes de treinar")
        return
    
    print(f"📊 Dataset encontrado:")
    print(f"   Imagens de treino: {len(train_images)}")
    print(f"   Anotações de treino: {len(train_labels)}")
    
    # Carregar modelo base
    model_name = f"yolov8{model_size}.pt"
    print(f"\n🚀 Iniciando treinamento com {model_name}...")
    print(f"   Épocas: {epochs}")
    print(f"   Tamanho: {imgsz}px")
    print(f"   Batch: {batch}")
    
    model = YOLO(model_name)
    
    # Treinar
    results = model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project="runs/detect",
        name="defeitos_mancais",
        exist_ok=True,
        patience=20,  # Early stopping
        save=True,
        plots=True
    )
    
    # Copiar melhor modelo para artifacts
    best_model = Path("runs/detect/defeitos_mancais/weights/best.pt")
    if best_model.exists():
        artifacts_dir = Path("artifacts")
        artifacts_dir.mkdir(exist_ok=True)
        dest = artifacts_dir / "yolo_defects.pt"
        shutil.copy2(best_model, dest)
        print(f"\n✅ Modelo salvo em: {dest}")
    
    print("\n✅ Treinamento concluído!")
    print("📋 O modelo está pronto para uso no sistema de inspeção")


def test_model(image_path: Optional[str] = None, conf: float = 0.25):
    """
    Testa o modelo YOLO treinado
    
    Args:
        image_path: Caminho para imagem de teste (opcional)
        conf: Threshold de confiança
    """
    if not YOLO_AVAILABLE:
        print("❌ Ultralytics não instalado")
        return
    
    model_path = Path("artifacts/yolo_defects.pt")
    if not model_path.exists():
        print(f"❌ Modelo não encontrado: {model_path}")
        print("   Execute primeiro: python yolo_dataset_helper.py train")
        return
    
    model = YOLO(str(model_path))
    
    if image_path:
        # Testar imagem específica
        results = model(image_path, conf=conf)
        for r in results:
            print(f"\n📸 Resultado para: {image_path}")
            print(f"   Detecções: {len(r.boxes)}")
            for box in r.boxes:
                cls = int(box.cls[0])
                conf_val = float(box.conf[0])
                cls_name = DEFECT_CLASSES.get(cls, f"classe_{cls}")
                print(f"   • {cls_name}: {conf_val*100:.1f}%")
            
            # Salvar imagem com anotações
            annotated = r.plot()
            import cv2
            output_path = Path(image_path).stem + "_resultado.jpg"
            cv2.imwrite(output_path, annotated)
            print(f"   Salvo: {output_path}")
    else:
        # Testar todas as imagens de teste
        test_dir = Path(DATASET_STRUCTURE['images']['test'])
        test_images = list(test_dir.glob('*'))
        
        if not test_images:
            print("❌ Nenhuma imagem de teste encontrada")
            return
        
        print(f"🧪 Testando {len(test_images)} imagens...")
        
        for img_path in test_images[:5]:  # Limitar a 5 para não sobrecarregar
            results = model(str(img_path), conf=conf, verbose=False)
            for r in results:
                n_detections = len(r.boxes)
                print(f"   {img_path.name}: {n_detections} defeito(s)")


def validate_annotations():
    """Valida se as anotações estão corretas"""
    print("🔍 Validando anotações...")
    
    errors = []
    warnings = []
    
    for split in ['train', 'val']:
        images_dir = Path(DATASET_STRUCTURE['images'][split])
        labels_dir = Path(DATASET_STRUCTURE['labels'][split])
        
        images = set(p.stem for p in images_dir.glob('*') if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp'])
        labels = set(p.stem for p in labels_dir.glob('*.txt'))
        
        # Imagens sem anotação
        missing_labels = images - labels
        if missing_labels:
            warnings.append(f"{split}: {len(missing_labels)} imagens sem anotação")
        
        # Anotações sem imagem
        orphan_labels = labels - images
        if orphan_labels:
            errors.append(f"{split}: {len(orphan_labels)} anotações sem imagem")
        
        # Validar formato das anotações
        for label_file in labels_dir.glob('*.txt'):
            with open(label_file, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    parts = line.strip().split()
                    if len(parts) != 5:
                        errors.append(f"{label_file.name}:{line_num} - formato inválido (esperado 5 valores)")
                        continue
                    
                    try:
                        cls = int(parts[0])
                        x, y, w, h = map(float, parts[1:])
                        
                        if cls not in DEFECT_CLASSES:
                            warnings.append(f"{label_file.name}:{line_num} - classe desconhecida: {cls}")
                        
                        if not all(0 <= v <= 1 for v in [x, y, w, h]):
                            errors.append(f"{label_file.name}:{line_num} - coordenadas fora do range 0-1")
                    except ValueError:
                        errors.append(f"{label_file.name}:{line_num} - valores inválidos")
    
    # Relatório
    print("\n📊 Resultado da validação:")
    
    if errors:
        print(f"\n❌ {len(errors)} ERROS encontrados:")
        for e in errors[:10]:
            print(f"   • {e}")
        if len(errors) > 10:
            print(f"   ... e mais {len(errors) - 10} erros")
    
    if warnings:
        print(f"\n⚠️ {len(warnings)} AVISOS:")
        for w in warnings[:10]:
            print(f"   • {w}")
        if len(warnings) > 10:
            print(f"   ... e mais {len(warnings) - 10} avisos")
    
    if not errors and not warnings:
        print("✅ Todas as anotações estão corretas!")
    
    return len(errors) == 0


def main():
    parser = argparse.ArgumentParser(description='YOLO Dataset Helper para Detecção de Defeitos')
    parser.add_argument('command', choices=['setup', 'populate', 'train', 'test', 'validate'],
                       help='Comando a executar')
    parser.add_argument('--source', type=str, help='Pasta fonte para populate')
    parser.add_argument('--epochs', type=int, default=100, help='Épocas de treinamento')
    parser.add_argument('--model', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'],
                       help='Tamanho do modelo')
    parser.add_argument('--image', type=str, help='Imagem para teste')
    parser.add_argument('--conf', type=float, default=0.25, help='Threshold de confiança')
    
    args = parser.parse_args()
    
    if args.command == 'setup':
        setup_dataset_structure()
    
    elif args.command == 'populate':
        if not args.source:
            print("❌ Especifique a pasta fonte com --source")
            return
        populate_from_existing_images(args.source)
    
    elif args.command == 'train':
        train_yolo(epochs=args.epochs, model_size=args.model)
    
    elif args.command == 'test':
        test_model(image_path=args.image, conf=args.conf)
    
    elif args.command == 'validate':
        validate_annotations()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(__doc__)
        print("\nComandos disponíveis:")
        print("  setup     - Criar estrutura de pastas do dataset")
        print("  populate  - Copiar imagens existentes para o dataset")
        print("  train     - Treinar modelo YOLO")
        print("  test      - Testar modelo treinado")
        print("  validate  - Validar anotações")
        print("\nExemplos:")
        print("  python yolo_dataset_helper.py setup")
        print("  python yolo_dataset_helper.py populate --source 'Imagens_Com_Defeitos'")
        print("  python yolo_dataset_helper.py train --epochs 100")
        print("  python yolo_dataset_helper.py test --image 'teste.jpg'")
    else:
        main()
