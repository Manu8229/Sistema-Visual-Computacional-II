"""
Diagnóstico detalhado para encontrar falsos positivos
"""

import cv2
import numpy as np
from pathlib import Path
from gradient_autoencoder_system import RealTimeInspector, GradientPreprocessor

def diagnosticar():
    # Inicializar
    artifacts_dir = Path('artifacts')
    inspector = RealTimeInspector(artifacts_dir)

    print('='*70)
    print('🔍 DIAGNÓSTICO DETALHADO - FALSO POSITIVO')
    print('='*70)

    # Pegar todas as imagens de teste
    test_dirs = [
        Path('Imagens Gradienty Aprovadas std'),
        Path('Imagens Gradienty Aprovadas tst')
    ]

    test_images = []
    for test_dir in test_dirs:
        if test_dir.exists():
            for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
                test_images.extend(list(test_dir.rglob(f'*{ext}')))

    print(f'\nTotal de imagens: {len(test_images)}')

    # Analisar cada imagem e encontrar a que está gerando falso positivo
    falsos_positivos = []
    erros_detalhados = []

    for img_path in test_images:
        frame = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            continue
        
        result = inspector.inspect(frame)
        
        erros_detalhados.append({
            'path': img_path,
            'name': img_path.name,
            'error': result.error,
            'threshold': result.threshold,
            'approved': result.approved,
            'anomaly_ratio': result.anomaly_ratio
        })
        
        if not result.approved:
            falsos_positivos.append({
                'path': img_path,
                'name': img_path.name,
                'error': result.error,
                'threshold': result.threshold,
                'diff': result.error - result.threshold
            })

    print(f'\n📊 RESUMO:')
    print(f'   Total analisadas: {len(erros_detalhados)}')
    print(f'   Aprovadas: {len([x for x in erros_detalhados if x["approved"]])}')
    print(f'   Reprovadas (falsos positivos): {len(falsos_positivos)}')

    # Ordenar por erro (maior primeiro)
    erros_detalhados.sort(key=lambda x: x['error'], reverse=True)
    
    print(f'\n📈 TOP 10 MAIORES ERROS:')
    for i, item in enumerate(erros_detalhados[:10]):
        status = '❌ REPROVADA' if not item['approved'] else '✅ aprovada'
        diff = item['error'] - item['threshold']
        print(f'   {i+1}. {item["name"]}')
        print(f'      Erro: {item["error"]:.6f} | Threshold: {item["threshold"]:.6f} | Diff: {diff:+.6f}')
        print(f'      Status: {status} | Anomaly ratio: {item["anomaly_ratio"]:.4f}')

    if falsos_positivos:
        print(f'\n❌ FALSOS POSITIVOS DETALHADOS:')
        for item in falsos_positivos:
            print(f'   • {item["name"]}')
            print(f'     Erro: {item["error"]:.6f} > Threshold: {item["threshold"]:.6f}')
            print(f'     Diferença: {item["diff"]:.6f} ({item["diff"]/item["threshold"]*100:.1f}% acima)')
    else:
        print(f'\n✅ NENHUM FALSO POSITIVO ENCONTRADO!')

    # Estatísticas
    errors = [x['error'] for x in erros_detalhados]
    print(f'\n📊 ESTATÍSTICAS DE ERRO:')
    print(f'   Mínimo: {min(errors):.6f}')
    print(f'   Máximo: {max(errors):.6f}')
    print(f'   Média: {np.mean(errors):.6f}')
    print(f'   Mediana: {np.median(errors):.6f}')
    print(f'   Desvio: {np.std(errors):.6f}')
    print(f'   Threshold: {erros_detalhados[0]["threshold"]:.6f}')
    
    # Margem de segurança
    margem = (erros_detalhados[0]['threshold'] - max(errors)) / erros_detalhados[0]['threshold'] * 100
    print(f'   Margem: {margem:.1f}%')

    if margem < 0:
        print(f'\n⚠️ RECOMENDAÇÃO: Aumentar threshold para {max(errors) * 1.05:.6f}')

if __name__ == "__main__":
    diagnosticar()
