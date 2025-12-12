"""
🔍 ANÁLISE DE IMAGENS REMOTAS vs APROVADAS
Compara visualmente imagens remotas com as referências aprovadas
"""

import cv2
import numpy as np
from pathlib import Path
import os

def analisar_imagem(img_remota_path, pasta_aprovadas):
    """Analisa uma imagem remota comparando com todas as aprovadas"""
    
    print("\n" + "="*80)
    print("🔍 ANÁLISE DE IMAGENS REMOTAS vs APROVADAS")
    print("="*80)
    
    # Carregar imagem remota
    if not os.path.exists(img_remota_path):
        print(f"❌ Imagem remota não encontrada: {img_remota_path}")
        return
    
    img_remota = cv2.imread(img_remota_path, cv2.IMREAD_GRAYSCALE)
    if img_remota is None:
        print(f"❌ Erro ao carregar imagem remota")
        return
    
    print(f"\n📁 Imagem Remota: {Path(img_remota_path).name}")
    print(f"📐 Resolução: {img_remota.shape[1]}x{img_remota.shape[0]}")
    
    # Redimensionar para análise
    img_remota_resized = cv2.resize(img_remota, (800, 600), interpolation=cv2.INTER_LANCZOS4)
    
    # Carregar todas as imagens aprovadas
    pasta_aprovadas = Path(pasta_aprovadas)
    if not pasta_aprovadas.exists():
        print(f"❌ Pasta de aprovadas não encontrada: {pasta_aprovadas}")
        return
    
    aprovadas_files = sorted(pasta_aprovadas.glob("*.jpg"))
    if not aprovadas_files:
        print(f"❌ Nenhuma imagem aprovada encontrada em: {pasta_aprovadas}")
        return
    
    print(f"\n📂 Pasta Aprovadas: {pasta_aprovadas}")
    print(f"📊 Total de Referências: {len(aprovadas_files)}")
    print("\n" + "-"*80)
    print("COMPARAÇÃO COM REFERÊNCIAS APROVADAS:")
    print("-"*80)
    
    resultados = []
    
    for idx, aprovada_path in enumerate(aprovadas_files[:10], 1):  # Primeiras 10
        img_aprovada = cv2.imread(str(aprovada_path), cv2.IMREAD_GRAYSCALE)
        if img_aprovada is None:
            continue
        
        img_aprovada_resized = cv2.resize(img_aprovada, (800, 600), interpolation=cv2.INTER_LANCZOS4)
        
        # Calcular similaridade
        result = cv2.matchTemplate(img_remota_resized, img_aprovada_resized, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        
        # Calcular diferença pixel a pixel
        diff = cv2.absdiff(img_remota_resized, img_aprovada_resized)
        diff_percent = (np.sum(diff > 10) / diff.size) * 100
        
        resultados.append({
            'nome': aprovada_path.name,
            'similaridade': max_val,
            'diferenca': diff_percent
        })
        
        status = "✅" if max_val > 0.98 else "⚠️" if max_val > 0.90 else "❌"
        print(f"{status} Ref {idx:2d}: {aprovada_path.name[:40]:40s} | Similaridade: {max_val:.4f} | Diferença: {diff_percent:5.2f}%")
    
    # Estatísticas gerais
    print("\n" + "-"*80)
    print("📊 ESTATÍSTICAS GERAIS:")
    print("-"*80)
    
    if resultados:
        melhor = max(resultados, key=lambda x: x['similaridade'])
        print(f"🏆 Melhor Match:")
        print(f"   📄 Arquivo: {melhor['nome']}")
        print(f"   📈 Similaridade: {melhor['similaridade']:.4f} ({melhor['similaridade']*100:.2f}%)")
        print(f"   📉 Diferença: {melhor['diferenca']:.2f}%")
        
        print(f"\n📊 Média de Similaridade: {np.mean([r['similaridade'] for r in resultados]):.4f}")
        print(f"📊 Média de Diferença: {np.mean([r['diferenca'] for r in resultados]):.2f}%")
    
    # Análise de características
    print("\n" + "-"*80)
    print("🔬 ANÁLISE DE CARACTERÍSTICAS DA IMAGEM REMOTA:")
    print("-"*80)
    print(f"🌑 Pixels Pretos (0-50): {np.sum(img_remota_resized < 50):,} px ({(np.sum(img_remota_resized < 50) / img_remota_resized.size * 100):.2f}%)")
    print(f"⚪ Pixels Brancos (200-255): {np.sum(img_remota_resized > 200):,} px ({(np.sum(img_remota_resized > 200) / img_remota_resized.size * 100):.2f}%)")
    print(f"📊 Média de Intensidade: {np.mean(img_remota_resized):.2f}")
    print(f"📊 Desvio Padrão: {np.std(img_remota_resized):.2f}")
    
    # Comparar com primeira aprovada
    if aprovadas_files:
        img_ref = cv2.imread(str(aprovadas_files[0]), cv2.IMREAD_GRAYSCALE)
        if img_ref is not None:
            img_ref_resized = cv2.resize(img_ref, (800, 600), interpolation=cv2.INTER_LANCZOS4)
            
            print(f"\n📊 COMPARAÇÃO COM PRIMEIRA REFERÊNCIA: {aprovadas_files[0].name}")
            print(f"🌑 Pixels Pretos: {np.sum(img_ref_resized < 50):,} px ({(np.sum(img_ref_resized < 50) / img_ref_resized.size * 100):.2f}%)")
            print(f"⚪ Pixels Brancos: {np.sum(img_ref_resized > 200):,} px ({(np.sum(img_ref_resized > 200) / img_ref_resized.size * 100):.2f}%)")
            print(f"📊 Média de Intensidade: {np.mean(img_ref_resized):.2f}")
            print(f"📊 Desvio Padrão: {np.std(img_ref_resized):.2f}")
    
    print("\n" + "="*80)
    print("✅ ANÁLISE CONCLUÍDA")
    print("="*80 + "\n")


if __name__ == "__main__":
    # Configurações
    PASTA_REMOTA_STD = r"\\10.9.86.166\sd2\xg\images\std"
    PASTA_REMOTA_TST = r"\\10.9.86.166\sd2\xg\images\tst"
    PASTA_APROVADAS = r"C:\Users\dw\Desktop\Sistema Visual computacional\Imagens Shape Aprovadas"
    
    print("\n🔍 SELECIONANDO IMAGENS PARA ANÁLISE...")
    
    # Buscar uma imagem Shape remota STD
    std_path = Path(PASTA_REMOTA_STD)
    if std_path.exists():
        shape_files = sorted(std_path.glob("*Shape*.jpg"))
        if shape_files:
            print(f"\n✅ Encontradas {len(shape_files)} imagens Shape em STD")
            print(f"📁 Analisando: {shape_files[0].name}\n")
            analisar_imagem(str(shape_files[0]), PASTA_APROVADAS)
        else:
            print(f"❌ Nenhuma imagem Shape encontrada em STD")
    else:
        print(f"❌ Pasta STD não acessível: {PASTA_REMOTA_STD}")
    
    # Buscar uma imagem Shape remota TST
    tst_path = Path(PASTA_REMOTA_TST)
    if tst_path.exists():
        shape_files = sorted(tst_path.glob("*Shape*.jpg"))
        if shape_files:
            print(f"\n✅ Encontradas {len(shape_files)} imagens Shape em TST")
            print(f"📁 Analisando: {shape_files[0].name}\n")
            analisar_imagem(str(shape_files[0]), PASTA_APROVADAS)
        else:
            print(f"❌ Nenhuma imagem Shape encontrada em TST")
    else:
        print(f"❌ Pasta TST não acessível: {PASTA_REMOTA_TST}")
