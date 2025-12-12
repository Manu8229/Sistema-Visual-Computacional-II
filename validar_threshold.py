"""
Validação rápida: testa autoencoder com lote de peças boas
Mede taxa de aprovação antes/depois do ajuste de threshold
"""

import json
import cv2
import numpy as np
from pathlib import Path
from gradient_autoencoder_system import RealTimeInspector

def validar_com_pecas_boas():
    """Testa autoencoder com peças boas do dataset"""
    
    print("="*70)
    print("🔍 VALIDAÇÃO DO THRESHOLD COM PEÇAS BOAS")
    print("="*70)
    
    # Inicializar inspector
    artifacts_dir = Path("artifacts")
    inspector = RealTimeInspector(artifacts_dir)
    
    # Carregar config
    config_path = artifacts_dir / "gradient_autoencoder.json"
    with open(config_path, "r") as f:
        config = json.load(f)
    
    print(f"\n📊 Threshold atual: {config['threshold']:.6f}")
    print(f"   Estratégia: {config['strategy']}")
    print(f"   Percentil: {config['percentile']}")
    
    # Buscar peças boas para testar
    test_dirs = [
        Path("Imagens Gradienty Aprovadas std"),
        Path("Imagens Gradienty Aprovadas tst")
    ]
    
    test_images = []
    for test_dir in test_dirs:
        if test_dir.exists():
            for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
                test_images.extend(list(test_dir.rglob(f"*{ext}")))
    
    if not test_images:
        print("❌ Nenhuma imagem de teste encontrada!")
        return
    
    # Limitar a 100 imagens para teste rápido
    test_sample = test_images[:100] if len(test_images) > 100 else test_images
    
    print(f"\n🔄 Testando com {len(test_sample)} peças BOAS...")
    
    # Processar e coletar resultados
    results = {
        'aprovadas': 0,
        'reprovadas': 0,
        'erros': [],
        'confidencias': [],
        'reprovadas_detalhes': []
    }
    
    for i, img_path in enumerate(test_sample):
        try:
            # Carregar imagem
            frame = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if frame is None:
                continue
            
            # Inspecionar
            result = inspector.inspect(frame)
            
            # Coletar estatísticas
            results['erros'].append(result.error)
            confidence = getattr(result, 'confidence', 1.0)
            results['confidencias'].append(confidence)
            
            if result.approved:
                results['aprovadas'] += 1
            else:
                results['reprovadas'] += 1
                results['reprovadas_detalhes'].append({
                    'nome': img_path.name,
                    'erro': result.error,
                    'confidence': confidence,
                    'decision': result.decision
                })
            
            # Progress
            if (i + 1) % 20 == 0:
                print(f"   Processadas {i+1}/{len(test_sample)}...")
        
        except Exception as e:
            print(f"   ⚠️ Erro ao processar {img_path.name}: {e}")
            continue
    
    # Calcular estatísticas
    total = results['aprovadas'] + results['reprovadas']
    if total == 0:
        print("❌ Nenhuma imagem processada!")
        return
    
    taxa_aprovacao = (results['aprovadas'] / total) * 100
    
    erros = np.array(results['erros'])
    confidencias = np.array(results['confidencias'])
    
    print("\n" + "="*70)
    print("📊 RESULTADOS DA VALIDAÇÃO")
    print("="*70)
    
    print(f"\n✅ Taxa de Aprovação: {taxa_aprovacao:.1f}%")
    print(f"   Aprovadas: {results['aprovadas']}/{total}")
    print(f"   Reprovadas: {results['reprovadas']}/{total}")
    
    print(f"\n📈 Estatísticas de Erro de Reconstrução:")
    print(f"   Média: {erros.mean():.6f}")
    print(f"   Mediana: {np.median(erros):.6f}")
    print(f"   Mínimo: {erros.min():.6f}")
    print(f"   Máximo: {erros.max():.6f}")
    print(f"   Desvio: {erros.std():.6f}")
    print(f"   Threshold: {config['threshold']:.6f}")
    
    print(f"\n🎯 Estatísticas de Confiança:")
    print(f"   Média: {confidencias.mean():.3f}")
    print(f"   Mediana: {np.median(confidencias):.3f}")
    print(f"   Mínimo: {confidencias.min():.3f}")
    
    # Análise de reprovadas
    if results['reprovadas'] > 0:
        print(f"\n⚠️ PEÇAS BOAS REPROVADAS ({results['reprovadas']}):")
        for detalhe in results['reprovadas_detalhes'][:10]:  # Mostrar até 10
            print(f"   • {detalhe['nome']}")
            print(f"     Erro: {detalhe['erro']:.6f} | Conf: {detalhe['confidence']:.3f}")
            print(f"     Decision: {detalhe['decision']}")
        
        if len(results['reprovadas_detalhes']) > 10:
            print(f"   ... e mais {len(results['reprovadas_detalhes']) - 10} peças")
    
    # Avaliação e recomendações
    print("\n" + "="*70)
    print("💡 AVALIAÇÃO")
    print("="*70)
    
    if taxa_aprovacao >= 95.0:
        print("✅ EXCELENTE: Taxa de aprovação satisfatória!")
        print("   Sistema calibrado corretamente para produção.")
    elif taxa_aprovacao >= 90.0:
        print("⚠️ BOM: Taxa de aprovação aceitável, mas pode melhorar.")
        print("   Considere aumentar threshold se houver muitos falsos negativos.")
    else:
        print("❌ ATENÇÃO: Taxa de aprovação baixa!")
        print("   Recomendações:")
        print("   1. Aumentar threshold (percentil 99.9 ou std_factor 7-8)")
        print("   2. Verificar qualidade das imagens de treinamento")
        print("   3. Re-treinar modelo com mais dados")
    
    # Recomendação de threshold baseada nos dados
    erro_max = erros.max()
    percentil_99 = np.percentile(erros, 99)
    percentil_995 = np.percentile(erros, 99.5)
    percentil_999 = np.percentile(erros, 99.9)
    
    print(f"\n🔧 SUGESTÕES DE THRESHOLD:")
    print(f"   Conservador (99.0%): {percentil_99:.6f}")
    print(f"   Balanceado (99.5%): {percentil_995:.6f} ← ATUAL")
    print(f"   Permissivo (99.9%): {percentil_999:.6f}")
    print(f"   Máximo observado: {erro_max:.6f}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    try:
        validar_com_pecas_boas()
    except Exception as e:
        print(f"\n❌ Erro durante validação: {e}")
        import traceback
        print(traceback.format_exc())
        exit(1)
