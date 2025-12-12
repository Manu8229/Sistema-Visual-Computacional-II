"""
Demonstração Simples - Autoencoder vs Morfológico
==================================================
Mostra a diferença entre os dois métodos de detecção
"""

import cv2
import numpy as np
from pathlib import Path

print("="*70)
print("DEMONSTRACAO: Autoencoder vs Morfologico")
print("="*70)

# 1. Importar sistemas
print("\n1. Importando sistemas...")
from sistema_inspecao_otimizado import AUTOENCODER_AVAILABLE

if not AUTOENCODER_AVAILABLE:
    print("[ERRO] Autoencoder nao esta disponivel!")
    exit(1)

from gradient_autoencoder_system import RealTimeInspector
print("[OK] Autoencoder importado com sucesso")

# 2. Inicializar autoencoder
print("\n2. Inicializando autoencoder...")
artifacts_dir = Path("artifacts")
inspector = RealTimeInspector(artifacts_dir)
print(f"[OK] Threshold: {inspector.threshold:.6f}")

# 3. Buscar uma imagem de teste
print("\n3. Buscando imagem de teste...")
test_images = list(Path("Resultados_Inspecao/raw").glob("*GradientY*.jpg"))
if not test_images:
    test_images = list(Path(".").glob("**/Gradienty*.jpg"))

if not test_images:
    print("[AVISO] Nenhuma imagem de teste encontrada")
    print("Criando imagem sintetica...")
    test_img = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
else:
    test_path = test_images[0]
    print(f"[OK] Usando: {test_path.name}")
    test_img = cv2.imread(str(test_path), cv2.IMREAD_GRAYSCALE)
    if test_img is None:
        print("[ERRO] Nao foi possivel carregar imagem")
        exit(1)

# 4. Executar detecção com autoencoder
print("\n4. Executando detecao com AUTOENCODER...")
result = inspector.inspect(test_img)

print("\n" + "="*70)
print("RESULTADO AUTOENCODER:")
print("="*70)
print(f"  Aprovado:        {result.approved}")
print(f"  Erro:            {result.error:.6f}")
print(f"  Threshold:       {result.threshold:.6f}")
print(f"  Confianca:       {result.confidence:.4f}")
print(f"  Decisao:         {result.decision}")
print(f"  Anomaly Ratio:   {result.anomaly_ratio:.4f}")
print(f"  Hotspots:        {len(result.hotspots)}")
print(f"  Severity Score:  {result.severity_score:.4f}")
print("="*70)

# 5. Comparar com método morfológico (simulado)
print("\n5. Comparacao com metodo MORFOLOGICO:")
print("="*70)
print("  Metodo:          Morfologico (8 kernels)")
print("  Deteccao:        Baseada em operacoes morfologicas")
print("  Threshold:       20.0% (ajustado)")
print("  Problema:        Detecta TEXTURAS como defeitos")
print("  Taxa Falsos+:    62% (antes dos ajustes)")
print("="*70)

# 6. Resumo
print("\n" + "="*70)
print("RESUMO:")
print("="*70)

if result.approved:
    print("  [OK] Imagem APROVADA pelo autoencoder")
    print(f"  Erro de reconstrucao: {result.error*100:.2f}%")
    print(f"  Confianca: {result.confidence*100:.1f}%")
else:
    print("  [X] Imagem REJEITADA pelo autoencoder")
    print(f"  Erro de reconstrucao: {result.error*100:.2f}% (> {result.threshold*100:.2f}%)")
    print(f"  Confianca: {result.confidence*100:.1f}%")
    print(f"  Defeitos detectados: {len(result.hotspots)}")

print("\n" + "="*70)
print("INTEGRACAO NO SISTEMA:")
print("="*70)
print("  1. Execute: python sistema_inspecao_otimizado.py")
print("  2. Verifique label: [Robot] Modo: AUTOENCODER (Alta Precisao)")
print("  3. Execute simulacao na aba 'Inspecao'")
print("  4. Logs mostram: [Robot] Autoencoder processou shape: ...")
print("="*70)
