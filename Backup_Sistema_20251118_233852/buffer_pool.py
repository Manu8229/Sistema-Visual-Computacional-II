"""
Sistema de Buffer Pool OpenCV para Otimização de Memória
=======================================================
Implementa pool de buffers reutilizáveis para:
- Redução de alocações de memória
- Melhoria de performance
- Gestão automática de recursos
- Monitoramento de uso
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque, defaultdict
import threading
import time
from datetime import datetime


class OpenCVBufferPool:
    """Pool de buffers OpenCV para reutilização de memória"""
    
    def __init__(self, max_buffers_per_size: int = 10):
        self.max_buffers_per_size = max_buffers_per_size
        
        # Pools organizados por (altura, largura, canais, dtype)
        self._pools: Dict[Tuple, deque] = defaultdict(lambda: deque(maxlen=max_buffers_per_size))
        
        # Estatísticas
        self.stats = {
            'allocations': 0,
            'reuses': 0,
            'releases': 0,
            'active_buffers': 0,
            'pool_hits': 0,
            'pool_misses': 0,
            'start_time': time.time()
        }
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Buffer tracking para debug
        self._active_buffers = set()
        
        print("⚡ Buffer Pool OpenCV inicializado")
    
    def get_buffer(self, height: int, width: int, channels: int = 3, 
                  dtype: np.dtype = np.uint8) -> np.ndarray:
        """
        Obtém buffer reutilizável ou cria novo
        
        Args:
            height: Altura da imagem
            width: Largura da imagem  
            channels: Número de canais
            dtype: Tipo dos dados
            
        Returns:
            Array numpy reutilizável
        """
        with self._lock:
            pool_key = (height, width, channels, dtype)
            pool = self._pools[pool_key]
            
            if pool:
                # Reutilizar buffer existente
                buffer = pool.popleft()
                buffer.fill(0)  # Limpar conteúdo anterior
                
                self.stats['reuses'] += 1
                self.stats['pool_hits'] += 1
                
                # Tracking
                self._active_buffers.add(id(buffer))
                self.stats['active_buffers'] = len(self._active_buffers)
                
                return buffer
            
            else:
                # Criar novo buffer
                if channels == 1:
                    buffer = np.zeros((height, width), dtype=dtype)
                else:
                    buffer = np.zeros((height, width, channels), dtype=dtype)
                
                self.stats['allocations'] += 1
                self.stats['pool_misses'] += 1
                
                # Tracking
                self._active_buffers.add(id(buffer))
                self.stats['active_buffers'] = len(self._active_buffers)
                
                return buffer
    
    def release_buffer(self, buffer: np.ndarray):
        """
        Retorna buffer ao pool para reutilização
        
        Args:
            buffer: Array numpy para retornar ao pool
        """
        with self._lock:
            # Verificar se é um buffer nosso
            buffer_id = id(buffer)
            if buffer_id not in self._active_buffers:
                return  # Não é nosso buffer
            
            # Remover do tracking
            self._active_buffers.discard(buffer_id)
            self.stats['active_buffers'] = len(self._active_buffers)
            self.stats['releases'] += 1
            
            # Determinar características do buffer
            if len(buffer.shape) == 2:
                height, width = buffer.shape
                channels = 1
            else:
                height, width, channels = buffer.shape
            
            dtype = buffer.dtype
            pool_key = (height, width, channels, dtype)
            pool = self._pools[pool_key]
            
            # Adicionar ao pool se houver espaço
            if len(pool) < self.max_buffers_per_size:
                pool.append(buffer)
            
            # Se pool cheio, buffer será coletado pelo GC
    
    def get_image_buffer(self, reference_image: np.ndarray) -> np.ndarray:
        """
        Obtém buffer com as mesmas dimensões de uma imagem de referência
        
        Args:
            reference_image: Imagem de referência para dimensões
            
        Returns:
            Buffer com mesmas dimensões
        """
        if len(reference_image.shape) == 2:
            height, width = reference_image.shape
            channels = 1
        else:
            height, width, channels = reference_image.shape
            
        return self.get_buffer(height, width, channels, reference_image.dtype)
    
    def clear_pools(self):
        """Limpa todos os pools de buffer"""
        with self._lock:
            cleared_buffers = sum(len(pool) for pool in self._pools.values())
            self._pools.clear()
            
            print(f"🗑️ Buffer pools limpos: {cleared_buffers} buffers removidos")
    
    def get_pool_stats(self) -> Dict:
        """Retorna estatísticas detalhadas dos pools"""
        with self._lock:
            total_requests = self.stats['pool_hits'] + self.stats['pool_misses']
            hit_rate = (self.stats['pool_hits'] / total_requests * 100) if total_requests > 0 else 0
            
            uptime = time.time() - self.stats['start_time']
            
            pool_info = {}
            total_pooled_buffers = 0
            
            for pool_key, pool in self._pools.items():
                height, width, channels, dtype = pool_key
                buffer_count = len(pool)
                total_pooled_buffers += buffer_count
                
                # Corrigir acesso ao itemsize do numpy dtype
                itemsize = dtype.itemsize if hasattr(dtype, 'itemsize') else np.dtype(dtype).itemsize
                size_mb = (height * width * channels * itemsize) / (1024 * 1024)
                
                pool_info[f"{height}x{width}x{channels}_{dtype.name}"] = {
                    'buffers_disponiveis': buffer_count,
                    'tamanho_mb_por_buffer': round(size_mb, 2),
                    'memoria_total_mb': round(size_mb * buffer_count, 2)
                }
            
            return {
                'performance': {
                    'hit_rate_pct': round(hit_rate, 2),
                    'total_requests': total_requests,
                    'pool_hits': self.stats['pool_hits'],
                    'pool_misses': self.stats['pool_misses'],
                    'reuses': self.stats['reuses'],
                    'allocations': self.stats['allocations']
                },
                'memory': {
                    'active_buffers': self.stats['active_buffers'],
                    'pooled_buffers': total_pooled_buffers,
                    'total_buffers': self.stats['active_buffers'] + total_pooled_buffers,
                    'max_per_size': self.max_buffers_per_size
                },
                'pools': pool_info,
                'uptime_seconds': round(uptime, 2)
            }


class BufferContext:
    """Context manager para uso automático de buffers"""
    
    def __init__(self, pool: OpenCVBufferPool, height: int, width: int, 
                 channels: int = 3, dtype: np.dtype = np.uint8):
        self.pool = pool
        self.height = height
        self.width = width
        self.channels = channels
        self.dtype = dtype
        self.buffer = None
    
    def __enter__(self) -> np.ndarray:
        self.buffer = self.pool.get_buffer(self.height, self.width, self.channels, self.dtype)
        return self.buffer
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.buffer is not None:
            self.pool.release_buffer(self.buffer)


# Instância global do pool
buffer_pool = OpenCVBufferPool()


# Funções otimizadas usando buffer pool
def resize_with_pool(image: np.ndarray, target_size: Tuple[int, int], 
                    interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    """Redimensiona imagem usando buffer pool"""
    target_width, target_height = target_size
    channels = image.shape[2] if len(image.shape) == 3 else 1
    
    with BufferContext(buffer_pool, target_height, target_width, channels, image.dtype) as buffer:
        resized = cv2.resize(image, target_size, interpolation=interpolation)
        buffer[:] = resized
        return buffer.copy()  # Retornar cópia para uso externo


def convert_color_with_pool(image: np.ndarray, conversion_code: int) -> np.ndarray:
    """Converte cor usando buffer pool"""
    # Determinar dimensões do resultado
    if conversion_code in [cv2.COLOR_BGR2GRAY, cv2.COLOR_RGB2GRAY]:
        channels = 1
        height, width = image.shape[:2]
    else:
        channels = 3
        height, width = image.shape[:2]
    
    with BufferContext(buffer_pool, height, width, channels, image.dtype) as buffer:
        converted = cv2.cvtColor(image, conversion_code)
        if len(converted.shape) == 2 and channels == 1:
            buffer[:] = converted
        else:
            buffer[:] = converted
        return buffer.copy()


def subtract_with_pool(image1: np.ndarray, image2: np.ndarray) -> np.ndarray:
    """Subtrai imagens usando buffer pool"""
    height, width = image1.shape[:2]
    channels = image1.shape[2] if len(image1.shape) == 3 else 1
    
    with BufferContext(buffer_pool, height, width, channels, image1.dtype) as buffer:
        result = cv2.subtract(image1, image2)
        buffer[:] = result
        return buffer.copy()


def threshold_with_pool(image: np.ndarray, thresh: float, maxval: float, 
                       type_flag: int) -> Tuple[float, np.ndarray]:
    """Aplica threshold usando buffer pool"""
    height, width = image.shape[:2]
    
    with BufferContext(buffer_pool, height, width, 1, image.dtype) as buffer:
        ret, thresh_img = cv2.threshold(image, thresh, maxval, type_flag)
        buffer[:] = thresh_img
        return ret, buffer.copy()


def canny_with_pool(image: np.ndarray, threshold1: float, 
                   threshold2: float) -> np.ndarray:
    """Aplica Canny usando buffer pool"""
    height, width = image.shape[:2]
    
    with BufferContext(buffer_pool, height, width, 1, np.uint8) as buffer:
        edges = cv2.Canny(image, threshold1, threshold2)
        buffer[:] = edges
        return buffer.copy()


def morphology_with_pool(image: np.ndarray, operation: int, kernel: np.ndarray,
                        iterations: int = 1) -> np.ndarray:
    """Aplica operação morfológica usando buffer pool"""
    height, width = image.shape[:2]
    channels = image.shape[2] if len(image.shape) == 3 else 1
    
    with BufferContext(buffer_pool, height, width, channels, image.dtype) as buffer:
        result = cv2.morphologyEx(image, operation, kernel, iterations=iterations)
        buffer[:] = result
        return buffer.copy()


# Funções de conveniência para o pool
def get_buffer_for_image(reference_image: np.ndarray) -> np.ndarray:
    """Obtém buffer com mesmas dimensões de uma imagem"""
    return buffer_pool.get_image_buffer(reference_image)


def release_buffer(buffer: np.ndarray):
    """Retorna buffer ao pool"""
    buffer_pool.release_buffer(buffer)


def get_buffer_stats() -> Dict:
    """Obtém estatísticas do buffer pool"""
    return buffer_pool.get_pool_stats()


def clear_buffer_pools():
    """Limpa todos os pools de buffer"""
    buffer_pool.clear_pools()


# Context managers para operações complexas
class ImageProcessingContext:
    """Context manager para processamento de imagem com múltiplos buffers"""
    
    def __init__(self, reference_image: np.ndarray, num_buffers: int = 3):
        self.reference_image = reference_image
        self.num_buffers = num_buffers
        self.buffers = []
        
    def __enter__(self) -> List[np.ndarray]:
        for _ in range(self.num_buffers):
            buffer = buffer_pool.get_image_buffer(self.reference_image)
            self.buffers.append(buffer)
        return self.buffers
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        for buffer in self.buffers:
            buffer_pool.release_buffer(buffer)