import cv2
import numpy as np
from pathlib import Path

# Carregar uma imagem de teste e uma referência aprovada
test_img = cv2.imread('imagens/gradienty/251031_011820_0000000001_1_&Cam2Img.GradientY.jpg')
ref_img = cv2.imread('Imagens Gradienty Aprovadas std/251128_133625_0000000002_&Cam2Img.GradientY_sem_fundo.png')

print('=' * 80)
print(' ANÁLISE DE CONSTRUÇÃO DE PIXELS')
print('=' * 80)

# Informações básicas
print(f'\n IMAGEM DE TESTE:')
print(f'   Shape: {test_img.shape}')
print(f'   Dtype: {test_img.dtype}')
print(f'   Range: [{test_img.min()}, {test_img.max()}]')
print(f'   Mean: {test_img.mean():.2f}')
print(f'   Std: {test_img.std():.2f}')

print(f'\n IMAGEM REFERÊNCIA (APROVADA):')
print(f'   Shape: {ref_img.shape}')
print(f'   Dtype: {ref_img.dtype}')
print(f'   Range: [{ref_img.min()}, {ref_img.max()}]')
print(f'   Mean: {ref_img.mean():.2f}')
print(f'   Std: {ref_img.std():.2f}')

# Converter para grayscale (como o sistema faz)
test_gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)

# Redimensionar para target_size (800x600)
test_resized = cv2.resize(test_gray, (800, 600))
ref_resized = cv2.resize(ref_gray, (800, 600))

print(f'\n APÓS PROCESSAMENTO (GRAY + RESIZE 800x600):')
print(f'   Teste - Range: [{test_resized.min()}, {test_resized.max()}], Mean: {test_resized.mean():.2f}')
print(f'   Ref   - Range: [{ref_resized.min()}, {ref_resized.max()}], Mean: {ref_resized.mean():.2f}')

# Diferença absoluta (como o sistema faz)
diff = cv2.absdiff(test_resized, ref_resized)
print(f'\n DIFERENÇA ABSOLUTA:')
print(f'   Range: [{diff.min()}, {diff.max()}]')
print(f'   Mean: {diff.mean():.2f}')
print(f'   Pixels > 0: {np.count_nonzero(diff)} ({np.count_nonzero(diff)/diff.size*100:.2f}%)')
print(f'   Pixels > 10: {np.count_nonzero(diff > 10)} ({np.count_nonzero(diff > 10)/diff.size*100:.2f}%)')
print(f'   Pixels > 50: {np.count_nonzero(diff > 50)} ({np.count_nonzero(diff > 50)/diff.size*100:.2f}%)')

# Threshold (como o sistema faz)
_, thresh_diff = cv2.threshold(diff, 10, 255, cv2.THRESH_BINARY)
defect_pixels = np.count_nonzero(thresh_diff)
total_pixels = thresh_diff.size
defect_percentage = (defect_pixels / total_pixels) * 100

print(f'\n THRESHOLD = 10:')
print(f'   Pixels detectados como defeito: {defect_pixels}')
print(f'   Total de pixels: {total_pixels}')
print(f'   Porcentagem de defeito: {defect_percentage:.2f}%')

# Template matching (similaridade)
result = cv2.matchTemplate(test_resized, ref_resized, cv2.TM_CCOEFF_NORMED)
_, max_val, _, _ = cv2.minMaxLoc(result)

print(f'\n TEMPLATE MATCHING:')
print(f'   Similaridade: {max_val:.3f} ({max_val*100:.1f}%)')

# Análise de pixels em regiões específicas
h, w = test_resized.shape
center_y, center_x = h // 2, w // 2
region_size = 50

test_center = test_resized[center_y-region_size:center_y+region_size, center_x-region_size:center_x+region_size]
ref_center = ref_resized[center_y-region_size:center_y+region_size, center_x-region_size:center_x+region_size]

print(f'\n ANÁLISE REGIÃO CENTRAL (100x100):')
print(f'   Teste - Mean: {test_center.mean():.2f}, Std: {test_center.std():.2f}')
print(f'   Ref   - Mean: {ref_center.mean():.2f}, Std: {ref_center.std():.2f}')
print(f'   Diferença média: {abs(test_center.mean() - ref_center.mean()):.2f}')

print('\n' + '=' * 80)
print(' ANÁLISE CONCLUÍDA')
print('=' * 80)
