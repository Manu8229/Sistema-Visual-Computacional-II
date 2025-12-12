"""
Sistema de Conexões Robustas - Inspeção Visual
==============================================
Gerencia conexões PLC e rede com retry automático e fallback
"""

import asyncio
import time
import logging
from typing import Optional, Dict, Any, Callable
from dataclasses import dataclass
from enum import Enum
import threading
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class ConnectionState(Enum):
    """Estados de conexão"""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting" 
    CONNECTED = "connected"
    ERROR = "error"
    RETRY = "retry"

@dataclass
class ConnectionConfig:
    """Configuração de conexão"""
    host: str
    port: int = 502
    timeout: float = 5.0
    retry_count: int = 3
    retry_delay: float = 2.0
    backoff_factor: float = 2.0
    max_retry_delay: float = 30.0
    health_check_interval: float = 10.0

class RobustConnection:
    """Conexão robusta com retry automático"""
    
    def __init__(self, config: ConnectionConfig, connection_factory: Callable):
        self.config = config
        self.connection_factory = connection_factory
        self.state = ConnectionState.DISCONNECTED
        self.connection = None
        self.last_error = None
        self.retry_count = 0
        self.last_attempt = None
        self.callbacks = {
            'on_connect': [],
            'on_disconnect': [],
            'on_error': [],
            'on_retry': []
        }
        self.health_check_running = False
        
    def add_callback(self, event: str, callback: Callable):
        """Adiciona callback para eventos"""
        if event in self.callbacks:
            self.callbacks[event].append(callback)
    
    def _notify_callbacks(self, event: str, *args):
        """Notifica callbacks"""
        for callback in self.callbacks.get(event, []):
            try:
                callback(self, *args)
            except Exception as e:
                logger.error(f"Erro em callback {event}: {e}")
    
    async def connect(self) -> bool:
        """Conecta com retry automático"""
        if self.state == ConnectionState.CONNECTED:
            return True
        
        self.state = ConnectionState.CONNECTING
        self.retry_count = 0
        
        while self.retry_count < self.config.retry_count:
            try:
                self.last_attempt = datetime.now()
                
                # Tentar criar conexão
                self.connection = await asyncio.wait_for(
                    self.connection_factory(self.config.host, self.config.port),
                    timeout=self.config.timeout
                )
                
                if await self._verify_connection():
                    self.state = ConnectionState.CONNECTED
                    self.retry_count = 0
                    self.last_error = None
                    
                    logger.info(f"Conectado com sucesso: {self.config.host}:{self.config.port}")
                    self._notify_callbacks('on_connect')
                    
                    # Iniciar health check
                    if not self.health_check_running:
                        asyncio.create_task(self._health_check_loop())
                    
                    return True
                
            except asyncio.TimeoutError:
                error_msg = f"Timeout na conexão com {self.config.host}:{self.config.port}"
                self.last_error = error_msg
                logger.warning(error_msg)
                
            except Exception as e:
                error_msg = f"Erro na conexão: {e}"
                self.last_error = error_msg
                logger.error(error_msg)
            
            # Incrementar contador e aguardar antes do próximo retry
            self.retry_count += 1
            
            if self.retry_count < self.config.retry_count:
                delay = min(
                    self.config.retry_delay * (self.config.backoff_factor ** (self.retry_count - 1)),
                    self.config.max_retry_delay
                )
                
                self.state = ConnectionState.RETRY
                logger.info(f"Retry {self.retry_count}/{self.config.retry_count} em {delay:.1f}s")
                self._notify_callbacks('on_retry', self.retry_count, delay)
                
                await asyncio.sleep(delay)
        
        # Falhou em todas as tentativas
        self.state = ConnectionState.ERROR
        error_msg = f"Falha na conexão após {self.config.retry_count} tentativas"
        logger.error(error_msg)
        self._notify_callbacks('on_error', self.last_error or error_msg)
        
        return False
    
    async def _verify_connection(self) -> bool:
        """Verifica se a conexão está funcional"""
        try:
            if hasattr(self.connection, 'ping'):
                return await self.connection.ping()
            elif hasattr(self.connection, 'is_connected'):
                return self.connection.is_connected()
            return True  # Assume que está ok se não há método de verificação
            
        except Exception as e:
            logger.warning(f"Falha na verificação de conexão: {e}")
            return False
    
    async def _health_check_loop(self):
        """Loop de verificação de saúde da conexão"""
        self.health_check_running = True
        
        try:
            while self.state == ConnectionState.CONNECTED:
                await asyncio.sleep(self.config.health_check_interval)
                
                if not await self._verify_connection():
                    logger.warning("Health check falhou - reconectando...")
                    await self.reconnect()
                    
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Erro no health check: {e}")
        finally:
            self.health_check_running = False
    
    async def reconnect(self):
        """Reconecta após falha"""
        await self.disconnect()
        await self.connect()
    
    async def disconnect(self):
        """Desconecta"""
        if self.connection:
            try:
                if hasattr(self.connection, 'close'):
                    await self.connection.close()
                elif hasattr(self.connection, 'disconnect'):
                    await self.connection.disconnect()
            except Exception as e:
                logger.warning(f"Erro ao desconectar: {e}")
            
            self.connection = None
        
        if self.state == ConnectionState.CONNECTED:
            self._notify_callbacks('on_disconnect')
        
        self.state = ConnectionState.DISCONNECTED
        logger.info("Desconectado")
    
    def is_connected(self) -> bool:
        """Verifica se está conectado"""
        return self.state == ConnectionState.CONNECTED
    
    def get_status(self) -> Dict[str, Any]:
        """Retorna status da conexão"""
        return {
            'state': self.state.value,
            'connected': self.is_connected(),
            'host': self.config.host,
            'port': self.config.port,
            'retry_count': self.retry_count,
            'last_error': self.last_error,
            'last_attempt': self.last_attempt.isoformat() if self.last_attempt else None,
            'health_check_running': self.health_check_running
        }

class ConnectionManager:
    """Gerenciador de múltiplas conexões robustas"""
    
    def __init__(self):
        self.connections: Dict[str, RobustConnection] = {}
        self.fallback_modes = {}
        self.status_callbacks = []
        
    def add_connection(self, name: str, config: ConnectionConfig, factory: Callable):
        """Adiciona conexão gerenciada"""
        connection = RobustConnection(config, factory)
        
        # Callbacks para monitoramento
        connection.add_callback('on_connect', lambda conn: self._notify_status_change(name, 'connected'))
        connection.add_callback('on_disconnect', lambda conn: self._notify_status_change(name, 'disconnected'))
        connection.add_callback('on_error', lambda conn, error: self._notify_status_change(name, 'error', error))
        
        self.connections[name] = connection
        logger.info(f"Conexão {name} adicionada ao gerenciador")
    
    def set_fallback_mode(self, connection_name: str, fallback_func: Callable):
        """Define modo fallback para conexão"""
        self.fallback_modes[connection_name] = fallback_func
    
    def add_status_callback(self, callback: Callable):
        """Adiciona callback para mudanças de status"""
        self.status_callbacks.append(callback)
    
    def _notify_status_change(self, connection_name: str, status: str, error: str = None):
        """Notifica mudanças de status"""
        status_info = {
            'connection': connection_name,
            'status': status,
            'timestamp': datetime.now().isoformat(),
            'error': error
        }
        
        for callback in self.status_callbacks:
            try:
                callback(status_info)
            except Exception as e:
                logger.error(f"Erro em callback de status: {e}")
        
        # Ativar fallback se necessário
        if status in ['disconnected', 'error'] and connection_name in self.fallback_modes:
            try:
                self.fallback_modes[connection_name]()
                logger.info(f"Modo fallback ativado para {connection_name}")
            except Exception as e:
                logger.error(f"Erro no modo fallback para {connection_name}: {e}")
    
    async def connect_all(self) -> Dict[str, bool]:
        """Conecta todas as conexões"""
        results = {}
        
        for name, connection in self.connections.items():
            try:
                results[name] = await connection.connect()
            except Exception as e:
                logger.error(f"Erro ao conectar {name}: {e}")
                results[name] = False
        
        return results
    
    async def disconnect_all(self):
        """Desconecta todas as conexões"""
        for name, connection in self.connections.items():
            try:
                await connection.disconnect()
            except Exception as e:
                logger.error(f"Erro ao desconectar {name}: {e}")
    
    def get_connection(self, name: str) -> Optional[RobustConnection]:
        """Obtém conexão por nome"""
        return self.connections.get(name)
    
    def get_all_status(self) -> Dict[str, Dict[str, Any]]:
        """Retorna status de todas as conexões"""
        return {
            name: connection.get_status()
            for name, connection in self.connections.items()
        }
    
    def is_any_connected(self) -> bool:
        """Verifica se pelo menos uma conexão está ativa"""
        return any(conn.is_connected() for conn in self.connections.values())

# Factory functions para diferentes tipos de conexão
async def create_plc_connection(host: str, port: int):
    """Factory para conexão PLC"""
    try:
        import snap7
        client = snap7.client.Client()
        
        # Conectar de forma assíncrona (simulação)
        await asyncio.to_thread(client.connect, host, 0, 1)
        
        # Wrapper para métodos assíncronos
        class AsyncPLCWrapper:
            def __init__(self, client):
                self.client = client
                
            async def ping(self):
                return await asyncio.to_thread(self.client.get_connected)
                
            async def close(self):
                return await asyncio.to_thread(self.client.disconnect)
                
            def is_connected(self):
                return self.client.get_connected()
        
        return AsyncPLCWrapper(client)
        
    except Exception as e:
        raise ConnectionError(f"Falha na conexão PLC: {e}")

async def create_network_connection(host: str, port: int):
    """Factory para conexão de rede genérica"""
    try:
        reader, writer = await asyncio.open_connection(host, port)
        
        class AsyncNetworkWrapper:
            def __init__(self, reader, writer):
                self.reader = reader
                self.writer = writer
                
            async def ping(self):
                try:
                    self.writer.write(b"PING\n")
                    await self.writer.drain()
                    return True
                except:
                    return False
                    
            async def close(self):
                self.writer.close()
                await self.writer.wait_closed()
        
        return AsyncNetworkWrapper(reader, writer)
        
    except Exception as e:
        raise ConnectionError(f"Falha na conexão de rede: {e}")

# Exemplo de uso
if __name__ == "__main__":
    async def test_connections():
        manager = ConnectionManager()
        
        # Adicionar conexão PLC
        plc_config = ConnectionConfig(
            host="10.9.86.166",
            port=502,
            retry_count=5,
            health_check_interval=30.0
        )
        manager.add_connection("plc_main", plc_config, create_plc_connection)
        
        # Callback de status
        def on_status_change(status_info):
            print(f"Status mudou: {status_info}")
        
        manager.add_status_callback(on_status_change)
        
        # Fallback para PLC
        def plc_fallback():
            print("Modo offline ativado - PLC indisponível")
        
        manager.set_fallback_mode("plc_main", plc_fallback)
        
        # Conectar todas
        results = await manager.connect_all()
        print(f"Resultados de conexão: {results}")
        
        # Aguardar um pouco
        await asyncio.sleep(5)
        
        # Status final
        status = manager.get_all_status()
        print(f"Status final: {status}")
        
        # Desconectar
        await manager.disconnect_all()
    
    # asyncio.run(test_connections())