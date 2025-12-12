"""
Script para baixar a DLL do Snap7
"""
import urllib.request
import os

print("🔽 Baixando snap7.dll...")

# URL da DLL do Snap7 (Windows 64-bit)
urls = [
    "https://raw.githubusercontent.com/python-snap7/python-snap7/master/snap7/lib/snap7.dll",
    "https://github.com/setlog/snap7/raw/master/build/bin/x86_64-windows/snap7.dll",
]

success = False
for i, url in enumerate(urls, 1):
    try:
        print(f"📡 Tentativa {i}: {url}")
        urllib.request.urlretrieve(url, "snap7.dll")
        
        if os.path.exists("snap7.dll"):
            size = os.path.getsize("snap7.dll")
            print(f"✅ Download concluído! Tamanho: {size:,} bytes")
            print(f"📍 Arquivo salvo em: {os.path.abspath('snap7.dll')}")
            success = True
            break
    except Exception as e:
        print(f"❌ Erro: {e}")
        continue

if not success:
    print("\n⚠️ Não foi possível baixar automaticamente.")
    print("📥 Baixe manualmente de:")
    print("   https://github.com/setlog/snap7/releases")
    print("   Procure por 'snap7.dll' na pasta bin/x86_64-windows/")
else:
    print("\n✅ Snap7 DLL pronta para uso!")
    print("🔧 Você pode copiar para C:\\Windows\\System32\\ (como admin)")
    print("   ou manter na pasta do projeto.")
