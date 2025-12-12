"""
Módulo de Gestão de Configuração Robusta
========================================
Implementa gestão avançada de configurações com:
- Backup automático
- Validação de dados
- Cache em memória
- Recuperação de erro
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, Optional
import shutil
from datetime import datetime


class ConfigurationManager:
    """Gerenciador robusto de configurações com backup e validação"""
    
    def __init__(self, config_path: str = "config_sensibilidade.json"):
        self.config_path = Path(config_path)
        self.backup_dir = Path("config_backups")
        self._config_cache = None
        
        # Configurações padrão validadas
        self.default_config = {
            'sensibilidade': 3.66,
            'margem_bordas': 50,
            'versao_config': '2.0',
            'ultima_atualizacao': datetime.now().isoformat(),
            'performance': {
                'buffer_size': 1024,
                'num_threads': 4,
                'cache_size': 100
            }
        }
        
        # Criar diretório de backup
        self.backup_dir.mkdir(exist_ok=True)
    
    def load_config(self) -> Dict[str, Any]:
        """
        Carrega configuração com fallback robusto
        
        Returns:
            Dict com configurações validadas
        """
        if self._config_cache is not None:
            return self._config_cache
        
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    loaded_config = json.load(f)
                
                # Validar e mesclar com defaults
                config = self._validate_and_merge(loaded_config, self.default_config.copy())
                print(f"✅ Configuração carregada: {self.config_path}")
                
            else:
                config = self.default_config.copy()
                print("📄 Usando configuração padrão (arquivo não existe)")
                
        except (json.JSONDecodeError, IOError, KeyError) as e:
            print(f"⚠️ Erro ao carregar config: {e}")
            
            # Tentar recuperar do backup
            config = self._restore_from_backup()
            if config is None:
                print("🔧 Usando configuração padrão")
                config = self.default_config.copy()
        
        # Cache e salvar se necessário
        self._config_cache = config
        
        # Salvar se não existir ou versão for antiga
        if not self.config_path.exists() or config.get('versao_config') != self.default_config['versao_config']:
            self.save_config({})
            
        return config
    
    def save_config(self, updates: Dict[str, Any]) -> bool:
        """
        Salva configuração com backup automático
        
        Args:
            updates: Dicionário com atualizações
            
        Returns:
            True se salvou com sucesso
        """
        try:
            # Criar backup antes de salvar
            if self.config_path.exists():
                self._create_backup()
            
            # Atualizar cache
            if self._config_cache is None:
                self._config_cache = self.default_config.copy()
            
            # Aplicar atualizações recursivamente
            self._update_nested_dict(self._config_cache, updates)
            
            # Adicionar timestamp
            self._config_cache['ultima_atualizacao'] = datetime.now().isoformat()
            
            # Validar antes de salvar
            validated_config = self._validate_and_merge(
                self._config_cache, 
                self.default_config.copy()
            )
            
            # Salvar arquivo
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(validated_config, f, indent=2, ensure_ascii=False)
            
            self._config_cache = validated_config
            
            if updates:
                print(f"✅ Configuração salva: {updates}")
            return True
            
        except (IOError, json.JSONEncodeError) as e:
            print(f"❌ Erro ao salvar config: {e}")
            return False
    
    def get_value(self, key_path: str, default: Any = None) -> Any:
        """
        Obtém valor usando caminho com pontos (ex: 'performance.buffer_size')
        
        Args:
            key_path: Caminho da chave separado por pontos
            default: Valor padrão se não encontrar
            
        Returns:
            Valor encontrado ou padrão
        """
        config = self.load_config()
        
        try:
            keys = key_path.split('.')
            value = config
            
            for key in keys:
                value = value[key]
                
            return value
            
        except (KeyError, TypeError):
            return default
    
    def set_value(self, key_path: str, value: Any) -> bool:
        """
        Define valor usando caminho com pontos
        
        Args:
            key_path: Caminho da chave separado por pontos  
            value: Novo valor
            
        Returns:
            True se salvou com sucesso
        """
        keys = key_path.split('.')
        updates = {}
        current = updates
        
        # Construir dicionário aninhado
        for i, key in enumerate(keys[:-1]):
            current[key] = {}
            current = current[key]
        
        current[keys[-1]] = value
        
        return self.save_config(updates)
    
    def reset_to_defaults(self) -> bool:
        """
        Restaura configuração padrão (com backup)
        
        Returns:
            True se resetou com sucesso
        """
        try:
            # Backup atual
            if self.config_path.exists():
                self._create_backup("reset")
            
            # Limpar cache
            self._config_cache = None
            
            # Salvar defaults
            return self.save_config(self.default_config.copy())
            
        except Exception as e:
            print(f"❌ Erro ao resetar config: {e}")
            return False
    
    def _validate_and_merge(self, user_config: Dict, default_config: Dict) -> Dict:
        """Valida e mescla configuração do usuário com padrões"""
        
        result = default_config.copy()
        
        for key, value in user_config.items():
            if key in default_config:
                if isinstance(value, dict) and isinstance(default_config[key], dict):
                    # Recursivo para dicts aninhados
                    result[key] = self._validate_and_merge(value, default_config[key])
                else:
                    # Validar tipo
                    default_type = type(default_config[key])
                    if isinstance(value, default_type):
                        result[key] = value
                    else:
                        print(f"⚠️ Tipo inválido para '{key}': esperado {default_type.__name__}, recebido {type(value).__name__}")
            else:
                # Permitir chaves extras (compatibilidade futura)
                result[key] = value
        
        return result
    
    def _update_nested_dict(self, target: Dict, updates: Dict):
        """Atualiza dicionário aninhado recursivamente"""
        for key, value in updates.items():
            if key in target and isinstance(target[key], dict) and isinstance(value, dict):
                self._update_nested_dict(target[key], value)
            else:
                target[key] = value
    
    def _create_backup(self, suffix: str = "") -> Path:
        """Cria backup do arquivo de configuração atual"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_name = f"config_backup_{timestamp}"
            if suffix:
                backup_name += f"_{suffix}"
            backup_name += ".json"
            
            backup_path = self.backup_dir / backup_name
            shutil.copy2(self.config_path, backup_path)
            
            print(f"💾 Backup criado: {backup_path}")
            
            # Manter apenas os 10 backups mais recentes
            self._cleanup_old_backups()
            
            return backup_path
            
        except Exception as e:
            print(f"⚠️ Erro ao criar backup: {e}")
            return None
    
    def _cleanup_old_backups(self, max_backups: int = 10):
        """Remove backups antigos, mantendo apenas os mais recentes"""
        try:
            backups = list(self.backup_dir.glob("config_backup_*.json"))
            backups.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            for old_backup in backups[max_backups:]:
                old_backup.unlink()
                
        except Exception as e:
            print(f"⚠️ Erro ao limpar backups: {e}")
    
    def _restore_from_backup(self) -> Optional[Dict]:
        """Tenta restaurar configuração do backup mais recente"""
        try:
            backups = list(self.backup_dir.glob("config_backup_*.json"))
            if not backups:
                return None
            
            # Backup mais recente
            latest_backup = max(backups, key=lambda x: x.stat().st_mtime)
            
            with open(latest_backup, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            print(f"🔄 Configuração restaurada do backup: {latest_backup}")
            return config
            
        except Exception as e:
            print(f"⚠️ Erro ao restaurar backup: {e}")
            return None
    
    def get_backup_info(self) -> Dict[str, Any]:
        """Retorna informações sobre backups disponíveis"""
        try:
            backups = list(self.backup_dir.glob("config_backup_*.json"))
            
            backup_info = {
                'total_backups': len(backups),
                'backup_dir': str(self.backup_dir),
                'backups': []
            }
            
            for backup in sorted(backups, key=lambda x: x.stat().st_mtime, reverse=True):
                stat = backup.stat()
                backup_info['backups'].append({
                    'nome': backup.name,
                    'tamanho_kb': round(stat.st_size / 1024, 2),
                    'modificado': datetime.fromtimestamp(stat.st_mtime).isoformat()
                })
            
            return backup_info
            
        except Exception as e:
            print(f"⚠️ Erro ao obter info dos backups: {e}")
            return {'error': str(e)}


# Instância global para reutilização
config_manager = ConfigurationManager()


def get_config() -> Dict[str, Any]:
    """Função de conveniência para obter configuração"""
    return config_manager.load_config()


def save_config(**kwargs) -> bool:
    """Função de conveniência para salvar configuração"""
    return config_manager.save_config(kwargs)


def get_setting(key_path: str, default: Any = None) -> Any:
    """Função de conveniência para obter configuração específica"""
    return config_manager.get_value(key_path, default)


def set_setting(key_path: str, value: Any) -> bool:
    """Função de conveniência para definir configuração específica"""
    return config_manager.set_value(key_path, value)