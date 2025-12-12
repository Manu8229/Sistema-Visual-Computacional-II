"""Verifica se autoencoder está ativo no sistema"""
import sys
print("Importando sistema...")
from sistema_inspecao_otimizado import AUTOENCODER_AVAILABLE, DEFAULT_DEFECT_LIMITS, SistemaInspecaoOtimizado

print(f"\n{'='*60}")
print(f"AUTOENCODER_AVAILABLE: {AUTOENCODER_AVAILABLE}")
print(f"modo_deteccao: {DEFAULT_DEFECT_LIMITS.get('modo_deteccao')}")
print(f"{'='*60}\n")

# Verificar se consegue criar instância
print("Tentando criar instância do sistema...")
try:
    from PyQt6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    sistema = SistemaInspecaoOtimizado()
    
    print(f"\n{'='*60}")
    print(f"Sistema inicializado:")
    print(f"  detection_mode: {sistema.detection_mode}")
    print(f"  autoencoder_inspector: {sistema.autoencoder_inspector is not None}")
    if hasattr(sistema, 'label_detection_mode'):
        print(f"  label_detection_mode existe: True")
    else:
        print(f"  label_detection_mode existe: False")
    print(f"{'='*60}\n")
    
    sys.exit(0)
except Exception as e:
    print(f"Erro ao criar instância: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
