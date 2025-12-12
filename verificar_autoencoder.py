"""Script simples para verificar se autoencoder funciona na simulacao"""
import sys
import os

# Suprimir warnings
os.environ['PYTHONIOENCODING'] = 'utf-8'

print("="*60)
print("TESTE: Verificando modo de deteccao")
print("="*60)

# Importar e verificar
from sistema_inspecao_otimizado import AUTOENCODER_AVAILABLE, DEFAULT_DEFECT_LIMITS

print(f"\n1. AUTOENCODER_AVAILABLE: {AUTOENCODER_AVAILABLE}")
print(f"2. modo_deteccao: {DEFAULT_DEFECT_LIMITS.get('modo_deteccao')}")

if AUTOENCODER_AVAILABLE:
    print("\n[OK] Autoencoder esta DISPONIVEL")
    print("[OK] Sistema vai usar deteccao inteligente")
else:
    print("\n[AVISO] Autoencoder NAO disponivel")
    print("[AVISO] Sistema vai usar deteccao morfologica")

print("\n" + "="*60)
print("Para ver funcionando:")
print("1. Execute: python sistema_inspecao_otimizado.py")
print("2. Va na aba 'Inspecao'")
print("3. Clique 'Executar Simulacao'")
print("4. Verifique os logs no terminal")
print("="*60)
