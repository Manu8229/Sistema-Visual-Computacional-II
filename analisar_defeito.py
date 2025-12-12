"""
Script para analisar por que uma imagem com defeito está sendo aprovada
"""
import cv2
import numpy as np
from pathlib import Path
import sys

def analisar_imagem(normal_path, gradient_path):
    """Analisa imagem e mostra métricas detalhadas"""
    
    print("="*80)
    print("🔍 ANÁLISE DETALHADA DE DEFEITO")
    print("="*80)
    
    # Carregar imagens
    normal = cv2.imread(str(normal_path))
    gradient = cv2.imread(str(gradient_path), cv2.IMREAD_GRAYSCALE)
    
    if normal is None or gradient is None:
        print("❌ Erro ao carregar imagens")
        return
    
    print(f"\n📁 Imagem Normal: {normal_path.name}")
    print(f"   Dimensões: {normal.shape}")
    print(f"\n📁 Imagem Gradient: {gradient_path.name}")
    print(f"   Dimensões: {gradient.shape}")
    
    # Estatísticas da imagem gradient
    print(f"\n📊 ESTATÍSTICAS GRADIENT:")
    print(f"   Mínimo: {gradient.min()}")
    print(f"   Máximo: {gradient.max()}")
    print(f"   Média: {gradient.mean():.2f}")
    print(f"   Desvio padrão: {gradient.std():.2f}")
    
    # Análise de pixels escuros (possíveis defeitos)
    pixels_muito_escuros = np.sum(gradient < 50)
    pixels_escuros = np.sum((gradient >= 50) & (gradient < 100))
    pixels_medios = np.sum((gradient >= 100) & (gradient < 150))
    pixels_claros = np.sum((gradient >= 150) & (gradient < 200))
    pixels_muito_claros = np.sum(gradient >= 200)
    total_pixels = gradient.size
    
    print(f"\n🎨 DISTRIBUIÇÃO DE INTENSIDADES:")
    print(f"   Muito escuros (< 50):    {pixels_muito_escuros:,} ({pixels_muito_escuros/total_pixels*100:.2f}%)")
    print(f"   Escuros (50-100):        {pixels_escuros:,} ({pixels_escuros/total_pixels*100:.2f}%)")
    print(f"   Médios (100-150):        {pixels_medios:,} ({pixels_medios/total_pixels*100:.2f}%)")
    print(f"   Claros (150-200):        {pixels_claros:,} ({pixels_claros/total_pixels*100:.2f}%)")
    print(f"   Muito claros (>= 200):   {pixels_muito_claros:,} ({pixels_muito_claros/total_pixels*100:.2f}%)")
    
    # Detectar regiões com defeitos potenciais
    print(f"\n🔎 DETECÇÃO DE POSSÍVEIS DEFEITOS:")
    
    # Threshold para defeitos escuros (riscos, sujeira)
    defeitos_escuros = cv2.threshold(gradient, 80, 255, cv2.THRESH_BINARY_INV)[1]
    area_defeitos_escuros = np.sum(defeitos_escuros > 0)
    pct_defeitos_escuros = (area_defeitos_escuros / total_pixels) * 100
    print(f"   Defeitos escuros (< 80): {area_defeitos_escuros:,} pixels ({pct_defeitos_escuros:.2f}%)")
    
    # Threshold para defeitos claros (reflexos, desgaste)
    defeitos_claros = cv2.threshold(gradient, 180, 255, cv2.THRESH_BINARY)[1]
    area_defeitos_claros = np.sum(defeitos_claros > 0)
    pct_defeitos_claros = (area_defeitos_claros / total_pixels) * 100
    print(f"   Defeitos claros (> 180): {area_defeitos_claros:,} pixels ({pct_defeitos_claros:.2f}%)")
    
    # Análise de componentes conectados (aglomerados de defeitos)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(defeitos_escuros, connectivity=8)
    print(f"\n🔴 COMPONENTES CONECTADOS (defeitos agrupados):")
    print(f"   Total de regiões: {num_labels - 1}")  # -1 para excluir background
    
    if num_labels > 1:
        # Ordenar por área (maior para menor)
        areas = stats[1:, cv2.CC_STAT_AREA]  # Excluir background
        sorted_idx = np.argsort(areas)[::-1]
        
        print(f"\n   🔝 Top 10 maiores defeitos:")
        for i, idx in enumerate(sorted_idx[:10], 1):
            area = stats[idx + 1, cv2.CC_STAT_AREA]
            x = stats[idx + 1, cv2.CC_STAT_LEFT]
            y = stats[idx + 1, cv2.CC_STAT_TOP]
            w = stats[idx + 1, cv2.CC_STAT_WIDTH]
            h = stats[idx + 1, cv2.CC_STAT_HEIGHT]
            pct = (area / total_pixels) * 100
            print(f"      {i}. Área: {area:,} px ({pct:.3f}%) | Posição: ({x}, {y}) | Tamanho: {w}x{h}")
    
    # Verificar bordas (margem de 50 pixels)
    margem = 50
    h, w = gradient.shape
    regiao_borda = np.zeros_like(gradient, dtype=bool)
    regiao_borda[:margem, :] = True
    regiao_borda[-margem:, :] = True
    regiao_borda[:, :margem] = True
    regiao_borda[:, -margem:] = True
    
    defeitos_na_borda = np.sum(defeitos_escuros[regiao_borda] > 0)
    defeitos_no_centro = np.sum(defeitos_escuros[~regiao_borda] > 0)
    
    print(f"\n📍 LOCALIZAÇÃO DOS DEFEITOS:")
    print(f"   Na borda (margem 50px): {defeitos_na_borda:,} pixels ({defeitos_na_borda/area_defeitos_escuros*100:.1f}% do total)")
    print(f"   No centro: {defeitos_no_centro:,} pixels ({defeitos_no_centro/area_defeitos_escuros*100:.1f}% do total)")
    
    # Análise de gradientes (transições bruscas = defeitos)
    grad_x = cv2.Sobel(gradient, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gradient, cv2.CV_64F, 0, 1, ksize=3)
    grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    
    transicoes_bruscas = np.sum(grad_magnitude > 30)
    pct_transicoes = (transicoes_bruscas / total_pixels) * 100
    
    print(f"\n📈 ANÁLISE DE GRADIENTES (transições):")
    print(f"   Transições bruscas: {transicoes_bruscas:,} pixels ({pct_transicoes:.2f}%)")
    print(f"   Magnitude média: {grad_magnitude.mean():.2f}")
    print(f"   Magnitude máxima: {grad_magnitude.max():.2f}")
    
    print("\n" + "="*80)
    print("💡 CONCLUSÃO:")
    print("="*80)
    
    if pct_defeitos_escuros > 5.0 or pct_transicoes > 3.0:
        print("⚠️  IMAGEM POSSUI DEFEITOS SIGNIFICATIVOS!")
        print(f"   - {pct_defeitos_escuros:.2f}% de pixels escuros (threshold: 5%)")
        print(f"   - {pct_transicoes:.2f}% de transições bruscas (threshold: 3%)")
        print(f"\n❌ DEVERIA SER REPROVADA")
    else:
        print("✅ Imagem dentro dos padrões de qualidade")
    
    # Salvar visualizações
    output_dir = Path("analise_defeitos")
    output_dir.mkdir(exist_ok=True)
    
    # Mapa de calor dos defeitos
    heatmap = cv2.applyColorMap(gradient, cv2.COLORMAP_JET)
    cv2.imwrite(str(output_dir / "1_heatmap_gradient.jpg"), heatmap)
    
    # Defeitos detectados
    cv2.imwrite(str(output_dir / "2_defeitos_escuros.jpg"), defeitos_escuros)
    cv2.imwrite(str(output_dir / "3_defeitos_claros.jpg"), defeitos_claros)
    
    # Componentes conectados coloridos
    if num_labels > 1:
        labels_colored = cv2.normalize(labels, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        labels_colored = cv2.applyColorMap(labels_colored, cv2.COLORMAP_RAINBOW)
        cv2.imwrite(str(output_dir / "4_componentes_conectados.jpg"), labels_colored)
    
    # Gradientes
    grad_viz = cv2.normalize(grad_magnitude, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    cv2.imwrite(str(output_dir / "5_gradientes.jpg"), grad_viz)
    
    print(f"\n💾 Visualizações salvas em: {output_dir.absolute()}")
    print("="*80)

if __name__ == "__main__":
    # Caminhos das imagens
    base_path = Path(r"c:\Users\dw\Desktop\Sistema Visual computacional")
    
    normal_path = base_path / "imagens" / "normal" / "250716_145922_0000000001_0_&Cam2Img.Normal.jpg"
    gradient_path = base_path / "imagens" / "gradienty" / "250716_145922_0000000001_0_&Cam2Img.GradientY.jpg"
    
    if not normal_path.exists():
        print(f"❌ Arquivo não encontrado: {normal_path}")
        sys.exit(1)
    
    if not gradient_path.exists():
        print(f"❌ Arquivo não encontrado: {gradient_path}")
        sys.exit(1)
    
    analisar_imagem(normal_path, gradient_path)
