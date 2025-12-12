"""
Script de Teste - Integração do Autoencoder
============================================
Verifica se o autoencoder está corretamente integrado ao sistema_inspecao_otimizado.py
"""

import sys
from pathlib import Path

def test_autoencoder_integration():
    """Testa se autoencoder está integrado e funcional"""
    
    print("\n" + "="*70)
    print("🧪 TESTE DE INTEGRAÇÃO DO AUTOENCODER")
    print("="*70 + "\n")
    
    # 1. Verificar imports
    print("1️⃣ Verificando imports...")
    try:
        from sistema_inspecao_otimizado import AUTOENCODER_AVAILABLE, RealTimeInspector
        print(f"   ✅ AUTOENCODER_AVAILABLE = {AUTOENCODER_AVAILABLE}")
        print(f"   ✅ RealTimeInspector importado: {RealTimeInspector is not None}")
    except ImportError as e:
        print(f"   ❌ Erro ao importar: {e}")
        return False
    
    # 2. Verificar arquivos de modelo
    print("\n2️⃣ Verificando arquivos do modelo...")
    artifacts_dir = Path("artifacts")
    model_file = artifacts_dir / "gradient_autoencoder.pt"
    config_file = artifacts_dir / "gradient_autoencoder.json"
    
    if artifacts_dir.exists():
        print(f"   ✅ Diretório artifacts/ existe")
    else:
        print(f"   ❌ Diretório artifacts/ não encontrado")
        return False
    
    if model_file.exists():
        size_mb = model_file.stat().st_size / (1024 * 1024)
        print(f"   ✅ Modelo encontrado: {model_file.name} ({size_mb:.2f} MB)")
    else:
        print(f"   ❌ Modelo não encontrado: {model_file}")
        return False
    
    if config_file.exists():
        print(f"   ✅ Config encontrado: {config_file.name}")
    else:
        print(f"   ⚠️ Config não encontrado (opcional): {config_file}")
    
    # 3. Verificar se pode inicializar
    print("\n3️⃣ Testando inicialização...")
    if AUTOENCODER_AVAILABLE and RealTimeInspector:
        try:
            inspector = RealTimeInspector(artifacts_dir)
            print(f"   ✅ RealTimeInspector inicializado com sucesso")
            print(f"   ✅ Threshold: {inspector.threshold:.6f}")
            print(f"   ✅ ROI Size: {inspector.preprocessor.roi_size}")
        except Exception as e:
            print(f"   ❌ Erro ao inicializar: {e}")
            return False
    else:
        print(f"   ❌ Autoencoder não disponível")
        return False
    
    # 4. Verificar método inspect
    print("\n4️⃣ Verificando método inspect()...")
    import cv2
    import numpy as np
    
    # Criar imagem de teste (256x256 grayscale)
    test_image = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
    
    try:
        result = inspector.inspect(test_image)
        print(f"   ✅ inspect() executado com sucesso")
        print(f"   • Aprovado: {result.approved}")
        print(f"   • Erro: {result.error:.6f}")
        print(f"   • Threshold: {result.threshold:.6f}")
        print(f"   • Confiança: {result.confidence:.4f}")
        print(f"   • Decision: {result.decision}")
        print(f"   • Heatmap shape: {result.heatmap_bgr.shape}")
        print(f"   • Defect mask shape: {result.defect_mask.shape}")
    except Exception as e:
        print(f"   ❌ Erro ao executar inspect(): {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 5. Verificar integração no sistema
    print("\n5️⃣ Verificando integração no sistema_inspecao_otimizado...")
    try:
        from sistema_inspecao_otimizado import DEFAULT_DEFECT_LIMITS
        modo = DEFAULT_DEFECT_LIMITS.get('modo_deteccao', 'desconhecido')
        print(f"   ✅ modo_deteccao configurado: {modo}")
        
        if modo == 'autoencoder':
            print(f"   ✅ Sistema configurado para usar AUTOENCODER!")
        elif modo == 'hibrido':
            print(f"   ⚠️ Sistema em modo híbrido (autoencoder + morfológico)")
        else:
            print(f"   ❌ Sistema NÃO está usando autoencoder (modo: {modo})")
            return False
    except Exception as e:
        print(f"   ❌ Erro ao verificar configuração: {e}")
        return False
    
    # 6. Verificar thresholds ajustados
    print("\n6️⃣ Verificando thresholds morfológicos (fallback)...")
    try:
        per_detector = DEFAULT_DEFECT_LIMITS.get('per_detector', {})
        scratches = per_detector.get('scratches', 0)
        poros = per_detector.get('poros', 0)
        sujeiras = per_detector.get('sujeiras', 0)
        cantos = per_detector.get('cantos', 0)
        
        print(f"   • Scratches: {scratches}% (esperado: 20.0%)")
        print(f"   • Poros: {poros}% (esperado: 15.0%)")
        print(f"   • Sujeiras: {sujeiras}% (esperado: 15.0%)")
        print(f"   • Cantos: {cantos}% (esperado: 10.0%)")
        
        if scratches >= 20.0 and poros >= 15.0:
            print(f"   ✅ Thresholds ajustados corretamente")
        else:
            print(f"   ⚠️ Thresholds podem estar desatualizados")
    except Exception as e:
        print(f"   ❌ Erro ao verificar thresholds: {e}")
    
    print("\n" + "="*70)
    print("✅ INTEGRAÇÃO VERIFICADA COM SUCESSO!")
    print("="*70)
    print("\n📋 Resumo:")
    print(f"   • Autoencoder disponível: {AUTOENCODER_AVAILABLE}")
    print(f"   • Modelo carregado: {model_file.name} ({size_mb:.2f} MB)")
    print(f"   • Modo de detecção: {modo}")
    print(f"   • Threshold: {inspector.threshold:.6f}")
    print(f"   • Status: PRONTO PARA PRODUÇÃO ✅")
    print("\n🚀 Execute o sistema: python sistema_inspecao_otimizado.py")
    print("   Verifique na interface: 🤖 Modo: AUTOENCODER (Alta Precisão)")
    print("="*70 + "\n")
    
    return True


if __name__ == "__main__":
    try:
        sucesso = test_autoencoder_integration()
        sys.exit(0 if sucesso else 1)
    except Exception as e:
        print(f"\n❌ ERRO CRÍTICO NO TESTE: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
