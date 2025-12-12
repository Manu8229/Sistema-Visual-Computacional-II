"""
Diagnóstico: Verificar qual pipeline está sendo usada
"""

import os
import sys
from pathlib import Path
import json

print("="*80)
print("🔍 DIAGNÓSTICO: QUAL PIPELINE ESTÁ ATIVA?")
print("="*80)

# 1. Verificar arquivos existentes
print("\n1️⃣ ARQUIVOS DISPONÍVEIS:")
print("-" * 80)

sistemas = {
    'sistema_inspecao_otimizado.py': 'Sistema morfológico (detecta_arranhoes)',
    'gradient_autoencoder_system.py': 'Sistema autoencoder + ensemble',
    'launcher_aprimorado.py': 'Launcher para autoencoder',
    'ensemble_analysis.py': 'Módulo ensemble (multi-escala)'
}

for arquivo, descricao in sistemas.items():
    existe = os.path.exists(arquivo)
    emoji = "✅" if existe else "❌"
    print(f"{emoji} {arquivo:<35} - {descricao}")

# 2. Verificar artifacts (modelo treinado)
print("\n2️⃣ MODELO TREINADO:")
print("-" * 80)

artifacts_dir = Path("artifacts")
if artifacts_dir.exists():
    print("✅ Diretório 'artifacts' existe")
    
    modelo = artifacts_dir / "gradient_autoencoder.pt"
    config = artifacts_dir / "gradient_autoencoder.json"
    
    if modelo.exists():
        tamanho_mb = modelo.stat().st_size / (1024 * 1024)
        print(f"✅ Modelo treinado: {modelo.name} ({tamanho_mb:.2f} MB)")
    else:
        print("❌ Modelo NÃO encontrado: gradient_autoencoder.pt")
    
    if config.exists():
        print(f"✅ Configuração: {config.name}")
        with open(config, 'r') as f:
            cfg = json.load(f)
            print(f"   • Threshold: {cfg.get('threshold', 'N/A')}")
            print(f"   • ROI size: {cfg.get('roi_size', 'N/A')}")
            print(f"   • Latent dim: {cfg.get('latent_dim', 'N/A')}")
            print(f"   • Strategy: {cfg.get('strategy', 'N/A')}")
    else:
        print("❌ Configuração NÃO encontrada: gradient_autoencoder.json")
else:
    print("❌ Diretório 'artifacts' NÃO existe")

# 3. Verificar qual sistema está importado no sistema_inspecao_otimizado.py
print("\n3️⃣ VERIFICAR IMPORTS EM sistema_inspecao_otimizado.py:")
print("-" * 80)

try:
    with open('sistema_inspecao_otimizado.py', 'r', encoding='utf-8') as f:
        conteudo = f.read()
    
    # Verificar imports
    imports_encontrados = []
    
    if 'gradient_autoencoder_system' in conteudo:
        imports_encontrados.append("✅ Importa gradient_autoencoder_system")
    else:
        imports_encontrados.append("❌ NÃO importa gradient_autoencoder_system")
    
    if 'ensemble_analysis' in conteudo:
        imports_encontrados.append("✅ Importa ensemble_analysis")
    else:
        imports_encontrados.append("❌ NÃO importa ensemble_analysis")
    
    if 'detecta_arranhoes' in conteudo:
        imports_encontrados.append("⚠️  Usa detecta_arranhoes (morfológico)")
    
    if 'GradientYAutoEncoder' in conteudo:
        imports_encontrados.append("✅ Usa GradientYAutoEncoder")
    else:
        imports_encontrados.append("❌ NÃO usa GradientYAutoEncoder")
    
    for imp in imports_encontrados:
        print(f"   {imp}")
    
except Exception as e:
    print(f"❌ Erro ao ler arquivo: {e}")

# 4. Verificar launcher
print("\n4️⃣ VERIFICAR LAUNCHER:")
print("-" * 80)

try:
    with open('launcher_aprimorado.py', 'r', encoding='utf-8') as f:
        launcher_conteudo = f.read()
    
    if 'gradient_autoencoder_system' in launcher_conteudo:
        print("✅ launcher_aprimorado.py → chama gradient_autoencoder_system")
        print("   Uso: python launcher_aprimorado.py [comando]")
    else:
        print("❌ launcher_aprimorado.py → NÃO chama autoencoder")
        
except Exception as e:
    print(f"❌ Erro ao ler launcher: {e}")

# 5. Conclusão
print("\n" + "="*80)
print("📊 CONCLUSÃO:")
print("="*80)

# Verificar qual está ativo
sistema_ativo = None

if os.path.exists('artifacts/gradient_autoencoder.pt'):
    print("\n✅ MODELO AUTOENCODER TREINADO EXISTE!")
    print("   Arquivo: artifacts/gradient_autoencoder.pt")
    sistema_ativo = "autoencoder"
else:
    print("\n❌ Modelo autoencoder NÃO encontrado")
    sistema_ativo = "morfologico"

# Verificar imports
with open('sistema_inspecao_otimizado.py', 'r', encoding='utf-8') as f:
    conteudo_sistema = f.read()

if 'gradient_autoencoder_system' not in conteudo_sistema:
    print("\n❌ PROBLEMA: sistema_inspecao_otimizado.py NÃO usa autoencoder")
    print("   → Ainda usa pipeline morfológica (detecta_arranhoes)")
    print("\n⚠️  RECOMENDAÇÃO:")
    print("   1. Use o launcher_aprimorado.py ao invés do sistema_inspecao_otimizado.py")
    print("   2. Comando: python launcher_aprimorado.py inspect artifacts --images teste")
    print("   3. Ou migre sistema_inspecao_otimizado.py para usar autoencoder")
    sistema_atual = "❌ MORFOLÓGICO (detecta_arranhoes - 62% falsos positivos)"
else:
    print("\n✅ sistema_inspecao_otimizado.py está integrado com autoencoder")
    sistema_atual = "✅ AUTOENCODER + ENSEMBLE (10-15% falsos positivos)"

print("\n" + "="*80)
print(f"🎯 SISTEMA ATUALMENTE ATIVO: {sistema_atual}")
print("="*80)

# 6. Comandos úteis
print("\n📝 COMANDOS ÚTEIS:")
print("-" * 80)
print("\n🔧 Para usar AUTOENCODER (solução definitiva):")
print("   python launcher_aprimorado.py train dataset_treinamento artifacts --epochs 80")
print("   python launcher_aprimorado.py inspect artifacts --images teste")
print("   python launcher_aprimorado.py inspect artifacts --camera 0")
print("\n🔧 Para usar sistema MORFOLÓGICO (sistema atual - problemático):")
print("   python sistema_inspecao_otimizado.py")

# 7. Verificar dataset
print("\n5️⃣ VERIFICAR DATASET DE TREINAMENTO:")
print("-" * 80)

dataset_paths = [
    "dataset_treinamento",
    "Imagens Gradienty Aprovadas std",
    "Imagens Gradienty Aprovadas tst"
]

total_imagens = 0
for path in dataset_paths:
    if os.path.exists(path):
        imagens = list(Path(path).glob("*.png")) + list(Path(path).glob("*.jpg"))
        total_imagens += len(imagens)
        print(f"✅ {path}: {len(imagens)} imagens")
    else:
        print(f"❌ {path}: não encontrado")

print(f"\n📊 Total de imagens para treinamento: {total_imagens}")

if total_imagens < 30:
    print("⚠️  ATENÇÃO: Dataset muito pequeno! Recomendado: 50-100 imagens")
elif total_imagens < 50:
    print("⚠️  Dataset razoável, mas poderia ter mais imagens")
else:
    print("✅ Dataset adequado para treinamento")

print("\n" + "="*80)
