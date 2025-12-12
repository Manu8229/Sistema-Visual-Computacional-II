"""
Script para visualizar a ROI (Region of Interest) e demonstrar
o realce de defeitos (riscos, poros, sujeiras) pelo sistema de inspeção.
"""

import cv2
import numpy as np
from pathlib import Path
import sys

# Adicionar o diretório ao path
sys.path.insert(0, str(Path(__file__).parent))

from gradient_autoencoder_system import GradientPreprocessor

def visualizar_roi():
    """Gera visualização da ROI mostrando realce de defeitos"""
    
    # Encontrar uma imagem de teste
    pastas_possiveis = [
        Path("Imagens Gradienty Aprovadas std"),
        Path("Imagens Gradienty Aprovadas tst"),
        Path("Imagens_Teste"),
        Path("imagens/shape"),
    ]
    
    imagens = []
    for pasta in pastas_possiveis:
        if pasta.exists():
            imagens = list(pasta.glob("*.jpg")) + list(pasta.glob("*.png"))
            if imagens:
                print(f"📁 Usando pasta: {pasta}")
                break
    
    if not imagens:
        print("❌ Nenhuma imagem encontrada para teste")
        return
    
    # Usar a primeira imagem
    img_path = imagens[0]
    print(f"📷 Processando: {img_path.name}")
    
    # Carregar imagem
    img_original = cv2.imread(str(img_path))
    if img_original is None:
        print(f"❌ Erro ao carregar imagem: {img_path}")
        return
    
    # Criar preprocessador
    preprocessor = GradientPreprocessor(enhance_defects=True)
    preprocessor_no_enhance = GradientPreprocessor(enhance_defects=False)
    
    # Processar imagem
    print("🔄 Aplicando segmentação, ROI e realce de defeitos...")
    
    # 1. Segmentar mancal (remover fundo)
    segmented = preprocessor.segment_mancal(img_original)
    
    # 2. Construir máscara ROI
    roi_mask = preprocessor.build_roi_mask(segmented)
    
    # 3. Aplicar ROI SEM realce (para comparação)
    roi_sem_realce, _ = preprocessor_no_enhance.apply_roi(img_original, roi_mask)
    
    # 4. Aplicar ROI COM realce de defeitos
    roi_com_realce, mask_norm = preprocessor.apply_roi(img_original, roi_mask)
    
    # Criar visualização
    h, w = img_original.shape[:2]
    
    # Redimensionar para tamanho uniforme
    display_size = (400, 400)
    
    # Imagem original
    img_orig_display = cv2.resize(img_original, display_size)
    
    # Imagem sem realce (para comparação)
    roi_sem_realce_uint8 = (roi_sem_realce * 255).astype(np.uint8)
    roi_sem_realce_color = cv2.cvtColor(roi_sem_realce_uint8, cv2.COLOR_GRAY2BGR)
    img_sem_realce_display = cv2.resize(roi_sem_realce_color, display_size)
    
    # Imagem COM realce de defeitos
    roi_com_realce_uint8 = (roi_com_realce * 255).astype(np.uint8)
    roi_com_realce_color = cv2.cvtColor(roi_com_realce_uint8, cv2.COLOR_GRAY2BGR)
    img_com_realce_display = cv2.resize(roi_com_realce_color, display_size)
    
    # Máscara ROI (colorida para visualização)
    if roi_mask is not None:
        roi_mask_resized = cv2.resize(roi_mask, display_size)
        
        # Criar visualização colorida da máscara
        roi_visual = np.zeros((display_size[1], display_size[0], 3), dtype=np.uint8)
        roi_visual[roi_mask_resized > 0] = [0, 255, 0]  # Verde = área analisada
        roi_visual[roi_mask_resized == 0] = [0, 0, 255]  # Vermelho = área ignorada (fundo)
    else:
        roi_visual = np.zeros((display_size[1], display_size[0], 3), dtype=np.uint8)
        cv2.putText(roi_visual, "ROI nao disponivel", (50, 200), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Criar imagem combinada (2x2 grid)
    top_row = np.hstack([img_orig_display, img_sem_realce_display])
    bottom_row = np.hstack([roi_visual, img_com_realce_display])
    combined = np.vstack([top_row, bottom_row])
    
    # Adicionar labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_color = (255, 255, 255)
    thickness = 2
    bg_color = (0, 0, 0)
    
    labels = [
        ("1. Original", (10, 30)),
        ("2. ROI SEM Realce", (410, 30)),
        ("3. Mascara ROI (Verde=Analisa, Vermelho=Fundo)", (10, 430)),
        ("4. ROI COM Realce (riscos/poros/sujeiras)", (410, 430))
    ]
    
    for text, pos in labels:
        # Fundo preto para legibilidade
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(combined, (pos[0]-2, pos[1]-text_h-5), 
                     (pos[0]+text_w+2, pos[1]+5), bg_color, -1)
        cv2.putText(combined, text, pos, font, font_scale, font_color, thickness)
    
    # Adicionar título
    titulo = "SISTEMA DE DETECCAO: RISCOS, POROS E SUJEIRAS"
    (tw, th), _ = cv2.getTextSize(titulo, font, 0.9, 2)
    cv2.rectangle(combined, (0, 0), (combined.shape[1], 60), (50, 50, 50), -1)
    cv2.putText(combined, titulo, ((combined.shape[1]-tw)//2, 40), 
                font, 0.9, (0, 255, 255), 2)
    
    # Salvar imagem
    output_path = Path("visualizacao_roi.png")
    cv2.imwrite(str(output_path), combined)
    print(f"\n✅ Imagem salva: {output_path.absolute()}")
    
    # Também salvar componentes individuais
    cv2.imwrite("roi_1_original.png", img_orig_display)
    cv2.imwrite("roi_2_sem_realce.png", img_sem_realce_display)
    cv2.imwrite("roi_3_mascara.png", roi_visual)
    cv2.imwrite("roi_4_com_realce.png", img_com_realce_display)
    
    print("\n📊 Componentes salvos:")
    print("   • roi_1_original.png - Imagem original")
    print("   • roi_2_sem_realce.png - ROI sem realce de defeitos")
    print("   • roi_3_mascara.png - Máscara ROI (verde=analisa, vermelho=fundo)")
    print("   • roi_4_com_realce.png - ROI COM realce de defeitos (entrada do autoencoder)")
    
    # Estatísticas
    if roi_mask is not None:
        total_pixels = roi_mask.size
        pixels_analisados = np.sum(roi_mask > 0)
        pixels_ignorados = total_pixels - pixels_analisados
        
        print(f"\n📈 Estatísticas da ROI:")
        print(f"   • Total de pixels: {total_pixels:,}")
        print(f"   • Pixels analisados (verde): {pixels_analisados:,} ({100*pixels_analisados/total_pixels:.1f}%)")
        print(f"   • Pixels ignorados - fundo (vermelho): {pixels_ignorados:,} ({100*pixels_ignorados/total_pixels:.1f}%)")
    
    print("\n🎯 REALCE DE DEFEITOS ATIVO:")
    print("   • CLAHE: Equalização adaptativa de histograma")
    print("   • Laplaciano: Detecção de bordas (riscos profundos)")
    print("   • Alta frequência: Textura (poros, sujeiras)")
    print("\n⚠️ IMPORTANTE: Retreine o modelo após estas alterações!")

if __name__ == "__main__":
    visualizar_roi()
