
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
   0: risco
   1: poro
   2: sujeira
   3: amassado
   4: trinca
   5: corrosao
   6: rebarbas
   7: deformacao

## 5. Formato YOLO das Anotações
   Cada arquivo .txt tem o mesmo nome da imagem e contém:
   <class_id> <x_center> <y_center> <width> <height>
   
   Onde x_center, y_center, width, height são normalizados (0-1)
   
   Exemplo (risco na posição central):
   0 0.5 0.5 0.2 0.05

## 6. Após Anotar
   Execute: python yolo_dataset_helper.py train
