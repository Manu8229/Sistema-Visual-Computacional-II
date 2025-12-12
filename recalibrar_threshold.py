"""
Script para recalibrar o threshold do autoencoder
Usa percentil 99.5 e std_factor 6.0 para tolerar mais variação natural em peças boas
"""

import json
import torch
import numpy as np
from pathlib import Path
from statistics import mean, stdev
import cv2

from gradient_autoencoder_system import (
    GradientPreprocessor,
    GradientYAutoEncoder
)

def recalibrar_threshold():
    """Recalcula threshold usando imagens de treinamento com parâmetros mais permissivos"""
    
    print("="*70)
    print("🔧 RECALIBRAÇÃO DE THRESHOLD DO AUTOENCODER")
    print("="*70)
    
    # Carregar configuração e modelo atuais
    artifacts_dir = Path("artifacts")
    config_path = artifacts_dir / "gradient_autoencoder.json"
    model_path = artifacts_dir / "gradient_autoencoder.pt"
    
    if not config_path.exists() or not model_path.exists():
        print("❌ Artefatos não encontrados em 'artifacts/'")
        return False
    
    # Carregar config
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    print(f"\n📊 Configuração ATUAL:")
    print(f"   Threshold: {config['threshold']:.6f}")
    print(f"   Estratégia: {config['strategy']}")
    print(f"   Percentil: {config['percentile']}")
    print(f"   STD Factor: {config['std_factor']}")
    print(f"   Mean Error: {config['mean_error']:.6f}")
    print(f"   STD Error: {config['std_error']:.6f}")
    
    # Carregar modelo
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    latent_dim = int(config.get("latent_dim", 256))
    model = GradientYAutoEncoder(latent_dim=latent_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    print(f"\n✅ Modelo carregado em {device}")
    
    # Preparar preprocessador
    roi_size = int(config["roi_size"])
    preprocessor = GradientPreprocessor(roi_size=roi_size)
    
    # Carregar imagens de treinamento (boas)
    dataset_dirs = [
        Path("Imagens Gradienty Aprovadas std"),
        Path("Imagens Gradienty Aprovadas tst")
    ]
    
    image_paths = []
    for dataset_dir in dataset_dirs:
        if dataset_dir.exists():
            for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
                image_paths.extend(list(dataset_dir.rglob(f"*{ext}")))
    
    if not image_paths:
        print("❌ Nenhuma imagem de treinamento encontrada!")
        return False
    
    print(f"\n📂 Encontradas {len(image_paths)} imagens de treinamento")
    
    # Calcular erros de reconstrução para todas as imagens boas
    errors = []
    print("\n🔄 Processando imagens...")
    
    for i, img_path in enumerate(image_paths):
        try:
            # Carregar e preprocessar
            image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            
            roi, roi_mask, tensor = preprocessor.process(image)
            input_tensor = tensor.unsqueeze(0).to(device)
            
            # Reconstruir e calcular erro
            with torch.no_grad():
                recon = model(input_tensor)
                mse = (recon - input_tensor) ** 2
                error = float(mse.mean().item())
                errors.append(error)
            
            if (i + 1) % 50 == 0:
                print(f"   Processadas {i+1}/{len(image_paths)} imagens...")
        
        except Exception as e:
            print(f"   ⚠️ Erro ao processar {img_path.name}: {e}")
            continue
    
    if not errors:
        print("❌ Nenhum erro calculado!")
        return False
    
    print(f"\n✅ Erros calculados: {len(errors)} imagens")
    
    # Estatísticas dos erros
    errors_array = np.array(errors)
    mu = float(mean(errors))
    sigma = float(stdev(errors)) if len(errors) > 1 else 0.0
    
    print(f"\n📊 Estatísticas dos erros:")
    print(f"   Média: {mu:.6f}")
    print(f"   Desvio: {sigma:.6f}")
    print(f"   Mínimo: {errors_array.min():.6f}")
    print(f"   Máximo: {errors_array.max():.6f}")
    print(f"   Mediana: {np.median(errors_array):.6f}")
    
    # Calcular novos thresholds com parâmetros mais permissivos
    print(f"\n🔧 Calculando NOVOS thresholds:")
    
    # Método 1: Mean + STD (std_factor 6.0 - mais permissivo)
    std_factor = 6.0
    threshold_mean_std = mu + std_factor * sigma
    print(f"   Mean+STD (factor={std_factor}): {threshold_mean_std:.6f}")
    
    # Método 2: Percentil 99.5 (mais permissivo que 98)
    percentile = 99.5
    threshold_percentile = float(np.percentile(errors_array, percentile))
    print(f"   Percentil {percentile}: {threshold_percentile:.6f}")
    
    # Método 3: Percentil 99.9 (ultra permissivo)
    percentile_ultra = 99.9
    threshold_percentile_ultra = float(np.percentile(errors_array, percentile_ultra))
    print(f"   Percentil {percentile_ultra}: {threshold_percentile_ultra:.6f}")
    
    # Escolher threshold: usar o percentil 99.5 (balanceado)
    new_threshold = threshold_percentile
    
    print(f"\n✅ NOVO threshold selecionado: {new_threshold:.6f}")
    print(f"   Aumento: {((new_threshold / config['threshold']) - 1) * 100:.1f}%")
    
    # Atualizar configuração
    config["threshold"] = new_threshold
    config["percentile"] = percentile
    config["std_factor"] = std_factor
    config["mean_error"] = mu
    config["std_error"] = sigma
    config["strategy"] = "percentile"
    
    # Criar backup do config antigo
    backup_path = artifacts_dir / f"gradient_autoencoder_backup_{int(Path('artifacts/gradient_autoencoder.json').stat().st_mtime)}.json"
    with open(config_path, "r") as f:
        with open(backup_path, "w") as fb:
            fb.write(f.read())
    print(f"\n💾 Backup criado: {backup_path.name}")
    
    # Salvar novo config
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Configuração atualizada: {config_path}")
    
    # Análise de aprovação estimada
    approved_count = sum(1 for e in errors if e <= new_threshold)
    approval_rate = (approved_count / len(errors)) * 100
    
    print(f"\n📈 Taxa de aprovação estimada (dataset treinamento):")
    print(f"   {approved_count}/{len(errors)} = {approval_rate:.1f}%")
    
    print("\n" + "="*70)
    print("✅ RECALIBRAÇÃO CONCLUÍDA COM SUCESSO!")
    print("="*70)
    
    return True


if __name__ == "__main__":
    try:
        success = recalibrar_threshold()
        if not success:
            print("\n❌ Recalibração falhou!")
            exit(1)
        
        print("\n🎯 Próximo passo: Execute teste de integração")
        print("   python test_integracao_autoencoder.py")
        
    except Exception as e:
        print(f"\n❌ Erro durante recalibração: {e}")
        import traceback
        print(traceback.format_exc())
        exit(1)
