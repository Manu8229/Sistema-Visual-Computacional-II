"""
Script de Teste - Conexão com PLC via Snap7
"""
import snap7
from snap7.util import *
import sys

def testar_conexao_plc(ip='192.168.0.1', rack=0, slot=1):
    """
    Testa conexão com PLC Siemens S7
    
    Args:
        ip: Endereço IP do PLC
        rack: Rack do PLC (geralmente 0)
        slot: Slot do PLC (geralmente 1 para S7-1200/1500, 2 para S7-300/400)
    """
    print("=" * 60)
    print("🔧 TESTE DE CONEXÃO COM PLC SIEMENS S7")
    print("=" * 60)
    
    # Criar cliente S7
    plc = snap7.client.Client()
    
    print(f"\n📡 Tentando conectar ao PLC...")
    print(f"   IP: {ip}")
    print(f"   Rack: {rack}")
    print(f"   Slot: {slot}")
    
    try:
        # Conectar ao PLC
        plc.connect(ip, rack, slot)
        
        if plc.get_connected():
            print("✅ CONEXÃO ESTABELECIDA COM SUCESSO!")
            
            # Obter informações do PLC
            print("\n📊 INFORMAÇÕES DO PLC:")
            cpu_info = plc.get_cpu_info()
            print(f"   Nome do Módulo: {cpu_info.ModuleName.decode('utf-8')}")
            print(f"   Tipo de Módulo: {cpu_info.ModuleTypeName.decode('utf-8')}")
            print(f"   Número de Série: {cpu_info.SerialNumber.decode('utf-8')}")
            
            # Testar leitura de uma área de memória (DB1, byte 0, 10 bytes)
            print("\n🔍 Testando leitura de dados...")
            try:
                # Exemplo: Ler DB1 (Data Block 1), começando no byte 0, 10 bytes
                data = plc.db_read(1, 0, 10)
                print(f"✅ Leitura bem-sucedida! Dados: {data.hex()}")
            except Exception as e:
                print(f"⚠️ Aviso na leitura (DB pode não existir): {e}")
            
            # Desconectar
            plc.disconnect()
            print("\n✅ Teste concluído com sucesso!")
            return True
            
        else:
            print("❌ Falha ao conectar")
            return False
            
    except Exception as e:
        print(f"❌ ERRO NA CONEXÃO: {e}")
        print("\n💡 Possíveis causas:")
        print("   - PLC não está ligado ou não está na rede")
        print("   - IP incorreto")
        print("   - Rack/Slot incorretos")
        print("   - Firewall bloqueando comunicação")
        print("   - PLC não tem comunicação S7 habilitada")
        return False
    finally:
        try:
            plc.destroy()
        except:
            pass

def main():
    """Função principal"""
    print("\n🎯 CONFIGURAÇÃO DO PLC")
    print("-" * 60)
    
    # Configuração padrão
    ip_default = '192.168.0.1'
    rack_default = 0
    slot_default = 1
    
    print(f"\nConfigurações padrão:")
    print(f"  IP: {ip_default}")
    print(f"  Rack: {rack_default}")
    print(f"  Slot: {slot_default}")
    
    usar_padrao = input("\nUsar configuração padrão? (S/n): ").strip().lower()
    
    if usar_padrao == 'n':
        ip = input("Digite o IP do PLC: ").strip() or ip_default
        try:
            rack = int(input("Digite o Rack (0): ").strip() or rack_default)
            slot = int(input("Digite o Slot (1): ").strip() or slot_default)
        except:
            rack = rack_default
            slot = slot_default
    else:
        ip = ip_default
        rack = rack_default
        slot = slot_default
    
    # Testar conexão
    sucesso = testar_conexao_plc(ip, rack, slot)
    
    if sucesso:
        print("\n" + "=" * 60)
        print("✅ SISTEMA PRONTO PARA INTEGRAÇÃO COM PLC!")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("❌ Configure o PLC e tente novamente")
        print("=" * 60)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Teste interrompido pelo usuário")
        sys.exit(0)
