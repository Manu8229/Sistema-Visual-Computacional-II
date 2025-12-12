"""Teste simples de visibilidade do label"""
import sys
from PyQt6.QtWidgets import QApplication

print("\n=== TESTE DE VISIBILIDADE DO LABEL ===\n")

from sistema_inspecao_otimizado import SistemaInspecaoOtimizado

app = QApplication(sys.argv)
sistema = SistemaInspecaoOtimizado()

print(f"1. Modo de deteccao: {sistema.detection_mode}")
print(f"2. Label existe: {hasattr(sistema, 'label_detection_mode')}")

if hasattr(sistema, 'label_detection_mode'):
    label = sistema.label_detection_mode
    print(f"3. Texto: {label.text()}")
    print(f"4. Visivel ANTES: {label.isVisible()}")
    
    # Forçar update
    sistema.update_detection_mode_label()
    
    print(f"5. Visivel DEPOIS: {label.isVisible()}")
    print(f"6. Parent visivel: {label.parent().isVisible() if label.parent() else 'Sem parent'}")
    
    # Mostrar janela
    sistema.show()
    print(f"7. Visivel APOS SHOW: {label.isVisible()}")
    
print("\n=== RESULTADO ===")
if sistema.detection_mode == 'autoencoder':
    print("OK: Sistema esta usando AUTOENCODER")
else:
    print("AVISO: Sistema esta usando morfologico")

print("\n>>> OLHE A JANELA - O LABEL DEVE ESTAR VISIVEL")
print(">>> Pressione Ctrl+C para fechar\n")

try:
    sys.exit(app.exec())
except KeyboardInterrupt:
    print("\nFechando...")
    sys.exit(0)
