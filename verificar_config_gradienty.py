#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TESTE DE VERIFICAÇÃO DE CONFIGURAÇÃO GRADIENTHY
Verifica se o sistema está corretamente configurado para processar GradientY
"""

import sys
import json
from pathlib import Path
import cv2
import numpy as np

def verificar_configuracao():
    """Verifica se toda a configuração está correta para GradientY"""
    
    print("🔍 VERIFICAÇÃO DE CONFIGURAÇÃO GRADIENTHY")
    print("=" * 50)
    
    # 1. Verificar configuração JSON
    config_file = Path("config_sensibilidade.json")
    if config_file.exists():
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        print("✅ Configuração JSON encontrada:")
        print(f"   • Sensibilidade: {config.get('sensibilidade', 'N/A')}")
        print(f"   • Modo: {config.get('modo_deteccao', 'N/A')}")
        print(f"   • SSIM mínimo: {config.get('ssim_minimo_aprovacao', 'N/A')}")
        print(f"   • Diferença máxima: {config.get('diff_maxima_aprovacao', 'N/A')}%")
        print(f"   • Versão: {config.get('versao_config', 'N/A')}")
    else:
        print("❌ Arquivo config_sensibilidade.json não encontrado!")
        return False
    
    # 2. Verificar pastas GradientY
    pasta_std = Path("Imagens Gradienty Aprovadas std")
    pasta_tst = Path("Imagens Gradienty Aprovadas tst")
    pasta_normal = Path("imagens/gradienty")
    
    print(f"\n📁 VERIFICAÇÃO DE PASTAS:")
    
    if pasta_std.exists():
        imagens_std = list(pasta_std.glob("*.jpg")) + list(pasta_std.glob("*.jpeg")) + list(pasta_std.glob("*.png"))
        print(f"   ✅ Pasta STD: {len(imagens_std)} imagens encontradas")
    else:
        print(f"   ❌ Pasta STD não encontrada: {pasta_std}")
        
    if pasta_tst.exists():
        imagens_tst = list(pasta_tst.glob("*.jpg")) + list(pasta_tst.glob("*.jpeg")) + list(pasta_tst.glob("*.png"))
        print(f"   ✅ Pasta TST: {len(imagens_tst)} imagens encontradas")
    else:
        print(f"   ❌ Pasta TST não encontrada: {pasta_tst}")
        
    if pasta_normal.exists():
        imagens_test = list(pasta_normal.glob("*.jpg")) + list(pasta_normal.glob("*.jpeg")) + list(pasta_normal.glob("*.png"))
        print(f"   ✅ Pasta teste: {len(imagens_test)} imagens para análise")
    else:
        print(f"   ⚠️ Pasta teste não encontrada: {pasta_normal}")
    
    # 3. Verificar sistema principal
    sistema_file = Path("sistema_inspecao_otimizado.py")
    if sistema_file.exists():
        with open(sistema_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        print(f"\n🔧 VERIFICAÇÃO DO CÓDIGO:")
        
        if "ADAPTADO PARA GRADIENTHY" in content:
            print("   ✅ Sistema adaptado para GradientY")
        else:
            print("   ❌ Sistema ainda não adaptado para GradientY")
            
        if "Imagens Gradienty Aprovadas" in content:
            print("   ✅ Referências GradientY configuradas")
        else:
            print("   ❌ Referências GradientY não configuradas")
            
        if "GradientY atual vs GradientY de referência" in content:
            print("   ✅ Comparação GradientY vs GradientY implementada")
        else:
            print("   ❌ Comparação ainda não corrigida")
    
    print(f"\n🎯 RECOMENDAÇÕES:")
    
    # Verificar se configuração é adequada
    if config.get('sensibilidade', 0) < 10:
        print("   ⚠️ Sensibilidade muito baixa - considere valores entre 10-20 para GradientY")
        
    if config.get('diff_maxima_aprovacao', 0) < 10:
        print("   ⚠️ Diferença máxima muito baixa - considere valores entre 10-20% para GradientY")
        
    if config.get('ssim_minimo_aprovacao', 1.0) > 0.90:
        print("   ⚠️ SSIM muito alto - considere valores entre 0.80-0.90 para GradientY")
        
    print("\n✅ Verificação concluída!")
    
    return True

def teste_carregamento_imagem():
    """Teste básico de carregamento de uma imagem GradientY"""
    
    print("\n🖼️ TESTE DE CARREGAMENTO DE IMAGEM")
    print("=" * 40)
    
    # Procurar uma imagem GradientY para teste
    pasta_gradienty = Path("imagens/gradienty")
    if pasta_gradienty.exists():
        imagens = list(pasta_gradienty.glob("*.jpg")) + list(pasta_gradienty.glob("*.jpeg"))
        
        if imagens:
            img_path = imagens[0]
            print(f"📸 Testando carregamento: {img_path.name}")
            
            img = cv2.imread(str(img_path))
            if img is not None:
                print(f"   ✅ Imagem carregada: {img.shape}")
                
                # Converter para cinza
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                print(f"   ✅ Conversão para cinza: {gray.shape}")
                
                # Estatísticas básicas
                print(f"   📊 Pixel min: {gray.min()}, max: {gray.max()}, média: {gray.mean():.1f}")
                
                return True
            else:
                print(f"   ❌ Falha ao carregar imagem: {img_path}")
        else:
            print("   ❌ Nenhuma imagem GradientY encontrada para teste")
    else:
        print("   ❌ Pasta imagens/gradienty não encontrada")
    
    return False

if __name__ == "__main__":
    print("🚀 INICIANDO VERIFICAÇÃO COMPLETA DO SISTEMA GRADIENTHY\n")
    
    try:
        config_ok = verificar_configuracao()
        image_ok = teste_carregamento_imagem()
        
        print(f"\n{'='*50}")
        print("🎯 RESULTADO FINAL:")
        
        if config_ok and image_ok:
            print("✅ Sistema configurado e pronto para GradientY!")
            print("\n🔧 Para testar o sistema:")
            print("   1. Execute: python sistema_inspecao_otimizado.py")
            print("   2. Clique em 'Iniciar Simulação Par a Par'")
            print("   3. Verifique se o percentual de diferenças está adequado (10-20%)")
        else:
            print("❌ Sistema precisa de ajustes antes de usar GradientY")
            print("\n🔧 Próximos passos:")
            if not config_ok:
                print("   • Verificar configurações no arquivo config_sensibilidade.json")
            if not image_ok:
                print("   • Verificar se há imagens GradientY na pasta imagens/gradienty")
        
    except Exception as e:
        print(f"❌ Erro durante verificação: {e}")
        sys.exit(1)