"""
Teste Visual - Verifica se label está visível na interface
===========================================================
"""
import sys
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer

print("\n" + "="*70)
print("TESTE VISUAL: Verificando label de modo de detecção")
print("="*70)

# Importar sistema
from sistema_inspecao_otimizado import SistemaInspecaoOtimizado

# Criar aplicação
app = QApplication(sys.argv)

# Criar instância do sistema
print("\n[1/4] Criando instância do sistema...")
sistema = SistemaInspecaoOtimizado()

# Verificar modo de detecção
print(f"\n[2/4] Modo de detecção: {sistema.detection_mode}")

# Verificar se label existe
if hasattr(sistema, 'label_detection_mode'):
    print(f"[3/4] Label existe: True")
    print(f"      Texto atual: {sistema.label_detection_mode.text()}")
    print(f"      Visível: {sistema.label_detection_mode.isVisible()}")
else:
    print("[3/4] Label existe: False")
    print("      [ERRO] Label não foi criado!")
    sys.exit(1)

# Forçar atualização
print("\n[4/4] Forçando atualização do label...")
sistema.update_detection_mode_label()

print(f"\n      Texto após update: {sistema.label_detection_mode.text()}")
print(f"      Visível após update: {sistema.label_detection_mode.isVisible()}")

# Mostrar janela
print("\n" + "="*70)
print("JANELA DO SISTEMA SERÁ ABERTA")
print("="*70)
print("\n>>> PROCURE O LABEL NO PAINEL 'Status do Sistema':")
print("    - Localização: Lado esquerdo/inferior")
print("    - Deve mostrar: '🤖 Modo: AUTOENCODER (Alta Precisão)'")
print("    - Cor: VERDE (#00ff88)")
print("    - Borda: VERDE com fundo escuro")
print("    - Tamanho: 14px, destacado")
print("\n>>> A janela fechará automaticamente em 10 segundos...")
print("="*70 + "\n")

# Mostrar sistema
sistema.show()

# Fechar automaticamente após 10 segundos
def fechar():
    print("\n[INFO] Fechando janela automaticamente...")
    print("\n" + "="*70)
    if sistema.detection_mode == 'autoencoder':
        print("SUCESSO: Sistema está usando AUTOENCODER")
        print("         Label deve estar visível em VERDE")
    else:
        print("AVISO: Sistema está usando modo MORFOLÓGICO")
    print("="*70 + "\n")
    app.quit()

QTimer.singleShot(10000, fechar)

# Executar
sys.exit(app.exec())
