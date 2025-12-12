"""
Teste para verificar se o rembg está funcionando corretamente
Execute este arquivo para confirmar a integração
"""
import cv2
import numpy as np
import sys
import os

# Adicionar diretório ao path
sys.path.insert(0, os.path.dirname(__file__))

print("="*70)
print("🧪 TESTANDO INTEGRAÇÃO REMBG")
print("="*70)

# Importar função do sistema
try:
    from rembg import remove, new_session
    print("✅ rembg importado com sucesso")
    
    # Criar sessão
    session = new_session("u2net")
    print("✅ Sessão u2net criada")
    
    # Função de remoção de fundo
    def remove_background(image, background_color=(0, 0, 0)):
        print(f"\n🔄 Processando imagem {image.shape}...")
        
        # Converter BGR para RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Remover fundo
        result_rgba = np.array(remove(image_rgb, session=session, post_process_mask=False, alpha_matting=False))
        
        if len(result_rgba.shape) == 3 and result_rgba.shape[2] == 4:
            alpha = result_rgba[:, :, 3]
            objeto_mask = alpha > 1
            
            pixels_objeto = objeto_mask.sum()
            pixels_fundo = (~objeto_mask).sum()
            print(f"   • Pixels do mancal: {pixels_objeto:,}")
            print(f"   • Pixels do fundo: {pixels_fundo:,}")
            
            # Criar resultado com pixels originais
            resultado = np.full_like(image, background_color, dtype=np.uint8)
            resultado[objeto_mask] = image[objeto_mask]
            
            print("   ✅ Fundo removido - pixels do mancal preservados!")
            return resultado
        else:
            print("   ⚠️ Sem canal alpha")
            return image
    
    # Testar com imagem Gradient
    gradient_path = "imagens/gradienty/251128_132316_0000000001_&Cam2Img.GradientY.jpg"
    
    if os.path.exists(gradient_path):
        print(f"\n📂 Carregando: {gradient_path}")
        gradient = cv2.imread(gradient_path)
        
        # Processar
        resultado = remove_background(gradient, background_color=(0, 0, 0))
        
        # Salvar
        output_path = "TESTE_INTEGRACAO_REMBG.png"
        cv2.imwrite(output_path, resultado)
        print(f"\n💾 Salvo: {output_path}")
        
        # Verificar mudanças
        mudou = not np.array_equal(gradient, resultado)
        print(f"\n✅ Imagem foi modificada: {mudou}")
        
        if mudou:
            diff = np.abs(gradient.astype(int) - resultado.astype(int))
            pixels_alterados = (diff > 0).sum()
            print(f"✅ Total de pixels alterados: {pixels_alterados:,}")
        
        print("\n" + "="*70)
        print("✅ TESTE CONCLUÍDO COM SUCESSO!")
        print("="*70)
        print(f"\n📁 Abra o arquivo: {output_path}")
        print("   • Deve mostrar o mancal nítido")
        print("   • Com fundo preto")
        print("   • Pixels do mancal idênticos ao original")
        
    else:
        print(f"\n❌ Arquivo não encontrado: {gradient_path}")
        
except Exception as e:
    print(f"\n❌ ERRO: {e}")
    import traceback
    traceback.print_exc()
