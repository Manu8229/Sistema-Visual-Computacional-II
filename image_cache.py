"""
Sistema de Cache Inteligente para Imagens de Referência
======================================================
Implementa cache avançado com:
- Hash MD5 para detecção de mudanças
- Cache LRU (Least Recently Used)
- Pré-carregamento assíncrono
- Estatísticas de performance
"""

import hashlib
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from collections import OrderedDict
import numpy as np
import cv2
import time
from datetime import datetime
import threading
import json


class ImageCache:
    """Cache inteligente para imagens processadas com gestão automática de memória"""
    
    def __init__(self, max_cache_size: int = 100, cache_dir: str = "cache"):
        self.max_cache_size = max_cache_size
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Cache em memória (LRU)
        self._memory_cache: OrderedDict = OrderedDict()
        
        # Cache em disco
        self._disk_cache_path = self.cache_dir / "image_cache.pkl"
        self._hash_index_path = self.cache_dir / "hash_index.json"
        
        # Estatísticas
        self.stats = {
            'hits': 0,
            'misses': 0,
            'disk_hits': 0,
            'total_loads': 0,
            'cache_builds': 0,
            'last_reset': datetime.now().isoformat()
        }
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Carregar índice de hashes do disco
        self._hash_index = self._load_hash_index()
        
        print(f"🧠 Cache inicializado: {max_cache_size} slots em memória")
    
    def get_image_hash(self, image_path: str) -> str:
        """
        Gera hash MD5 do arquivo de imagem
        
        Args:
            image_path: Caminho da imagem
            
        Returns:
            Hash MD5 como string
        """
        try:
            path = Path(image_path)
            
            # Usar modificação + tamanho para hash rápido
            stat = path.stat()
            content_hash = f"{stat.st_mtime}_{stat.st_size}_{path.name}"
            
            return hashlib.md5(content_hash.encode()).hexdigest()
            
        except Exception as e:
            print(f"⚠️ Erro ao gerar hash: {e}")
            return hashlib.md5(str(image_path).encode()).hexdigest()
    
    def get_processed_image(self, image_path: str, process_func, *args, **kwargs) -> Any:
        """
        Obtém imagem processada do cache ou processa e armazena
        
        Args:
            image_path: Caminho da imagem
            process_func: Função de processamento
            *args, **kwargs: Argumentos para a função
            
        Returns:
            Resultado do processamento
        """
        with self._lock:
            self.stats['total_loads'] += 1
            
            # Gerar chave do cache
            image_hash = self.get_image_hash(image_path)
            func_signature = f"{process_func.__name__}_{hash(str(args) + str(kwargs))}"
            cache_key = f"{image_hash}_{func_signature}"
            
            # Verificar cache em memória
            if cache_key in self._memory_cache:
                # Mover para o final (LRU)
                self._memory_cache.move_to_end(cache_key)
                self.stats['hits'] += 1
                
                result = self._memory_cache[cache_key]['data']
                print(f"🎯 Cache HIT (memória): {Path(image_path).name}")
                return result
            
            # Verificar cache em disco
            disk_result = self._load_from_disk(cache_key)
            if disk_result is not None:
                self.stats['disk_hits'] += 1
                
                # Adicionar ao cache em memória
                self._add_to_memory_cache(cache_key, disk_result, image_path)
                
                print(f"💾 Cache HIT (disco): {Path(image_path).name}")
                return disk_result
            
            # Cache MISS - processar imagem
            self.stats['misses'] += 1
            self.stats['cache_builds'] += 1
            
            start_time = time.time()
            
            try:
                result = process_func(image_path, *args, **kwargs)
                process_time = time.time() - start_time
                
                # Armazenar nos caches
                self._add_to_memory_cache(cache_key, result, image_path)
                self._save_to_disk(cache_key, result)
                
                print(f"🔄 Cache MISS - Processado em {process_time:.2f}s: {Path(image_path).name}")
                return result
                
            except Exception as e:
                print(f"❌ Erro no processamento: {e}")
                raise
    
    def _add_to_memory_cache(self, key: str, data: Any, image_path: str):
        """Adiciona item ao cache em memória com gestão LRU"""
        
        # Informações do cache
        cache_item = {
            'data': data,
            'timestamp': datetime.now().isoformat(),
            'image_path': image_path,
            'access_count': 1
        }
        
        # Adicionar/atualizar
        if key in self._memory_cache:
            cache_item['access_count'] = self._memory_cache[key]['access_count'] + 1
        
        self._memory_cache[key] = cache_item
        self._memory_cache.move_to_end(key)
        
        # Limpar cache se necessário
        while len(self._memory_cache) > self.max_cache_size:
            removed_key, removed_item = self._memory_cache.popitem(last=False)
            print(f"🗑️ Cache removido (LRU): {Path(removed_item['image_path']).name}")
    
    def _save_to_disk(self, key: str, data: Any):
        """Salva item no cache de disco"""
        try:
            cache_file = self.cache_dir / f"{key}.pkl"
            
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            # Atualizar índice
            self._hash_index[key] = {
                'file': cache_file.name,
                'timestamp': datetime.now().isoformat()
            }
            
            self._save_hash_index()
            
        except Exception as e:
            print(f"⚠️ Erro ao salvar cache em disco: {e}")
    
    def _load_from_disk(self, key: str) -> Optional[Any]:
        """Carrega item do cache de disco"""
        try:
            if key not in self._hash_index:
                return None
            
            cache_file = self.cache_dir / self._hash_index[key]['file']
            
            if not cache_file.exists():
                # Remover entrada inválida do índice
                del self._hash_index[key]
                self._save_hash_index()
                return None
            
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
                
        except Exception as e:
            print(f"⚠️ Erro ao carregar cache do disco: {e}")
            return None
    
    def _load_hash_index(self) -> Dict:
        """Carrega índice de hashes do disco"""
        try:
            if self._hash_index_path.exists():
                with open(self._hash_index_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            print(f"⚠️ Erro ao carregar índice: {e}")
        
        return {}
    
    def _save_hash_index(self):
        """Salva índice de hashes no disco"""
        try:
            with open(self._hash_index_path, 'w', encoding='utf-8') as f:
                json.dump(self._hash_index, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"⚠️ Erro ao salvar índice: {e}")
    
    def clear_memory_cache(self):
        """Limpa cache em memória"""
        with self._lock:
            cleared_count = len(self._memory_cache)
            self._memory_cache.clear()
            print(f"🗑️ Cache em memória limpo: {cleared_count} itens removidos")
    
    def clear_disk_cache(self):
        """Limpa cache em disco"""
        with self._lock:
            try:
                # Remover arquivos de cache
                removed_count = 0
                for cache_file in self.cache_dir.glob("*.pkl"):
                    cache_file.unlink()
                    removed_count += 1
                
                # Limpar índice
                self._hash_index.clear()
                self._save_hash_index()
                
                print(f"🗑️ Cache em disco limpo: {removed_count} arquivos removidos")
                
            except Exception as e:
                print(f"⚠️ Erro ao limpar cache em disco: {e}")
    
    def clear_all_cache(self):
        """Limpa todo o cache"""
        self.clear_memory_cache()
        self.clear_disk_cache()
        
        # Reset estatísticas
        self.stats = {
            'hits': 0,
            'misses': 0,
            'disk_hits': 0,
            'total_loads': 0,
            'cache_builds': 0,
            'last_reset': datetime.now().isoformat()
        }
        
        print("🗑️ Todo o cache foi limpo")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do cache"""
        with self._lock:
            total_requests = self.stats['hits'] + self.stats['misses']
            hit_rate = (self.stats['hits'] / total_requests * 100) if total_requests > 0 else 0
            
            memory_usage = len(self._memory_cache)
            disk_usage = len(self._hash_index)
            
            return {
                'memory_cache': {
                    'itens': memory_usage,
                    'max_size': self.max_cache_size,
                    'utilizacao_pct': (memory_usage / self.max_cache_size * 100) if self.max_cache_size > 0 else 0
                },
                'disk_cache': {
                    'itens': disk_usage,
                    'diretorio': str(self.cache_dir)
                },
                'performance': {
                    'hit_rate_pct': round(hit_rate, 2),
                    'total_hits': self.stats['hits'],
                    'disk_hits': self.stats['disk_hits'],
                    'misses': self.stats['misses'],
                    'cache_builds': self.stats['cache_builds'],
                    'total_requests': total_requests
                },
                'info': {
                    'last_reset': self.stats['last_reset']
                }
            }
    
    def preload_directory(self, directory_path: str, process_func, *args, **kwargs):
        """
        Pré-carrega todas as imagens de um diretório (assíncrono)
        
        Args:
            directory_path: Caminho do diretório
            process_func: Função de processamento
            *args, **kwargs: Argumentos para a função
        """
        def _preload_worker():
            directory = Path(directory_path)
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
            
            image_files = [
                f for f in directory.glob('**/*') 
                if f.suffix.lower() in image_extensions and f.is_file()
            ]
            
            print(f"🔄 Pré-carregando {len(image_files)} imagens...")
            
            for i, image_file in enumerate(image_files, 1):
                try:
                    self.get_processed_image(str(image_file), process_func, *args, **kwargs)
                    
                    if i % 10 == 0:
                        print(f"📈 Pré-carregamento: {i}/{len(image_files)}")
                        
                except Exception as e:
                    print(f"⚠️ Erro no pré-carregamento de {image_file.name}: {e}")
            
            print(f"✅ Pré-carregamento concluído: {len(image_files)} imagens")
        
        # Executar em thread separada
        preload_thread = threading.Thread(target=_preload_worker, daemon=True)
        preload_thread.start()
        
        print(f"🚀 Pré-carregamento iniciado em background para: {directory_path}")
    
    def optimize_cache(self):
        """Otimiza cache removendo entradas antigas e inválidas"""
        with self._lock:
            print("🔧 Otimizando cache...")
            
            # Verificar arquivos de cache órfãos
            cache_files = set(self.cache_dir.glob("*.pkl"))
            indexed_files = {self.cache_dir / info['file'] for info in self._hash_index.values()}
            
            orphaned_files = cache_files - indexed_files
            for orphan in orphaned_files:
                orphan.unlink()
                print(f"🗑️ Arquivo órfão removido: {orphan.name}")
            
            # Verificar entradas do índice sem arquivo
            invalid_keys = []
            for key, info in self._hash_index.items():
                cache_file = self.cache_dir / info['file']
                if not cache_file.exists():
                    invalid_keys.append(key)
            
            for key in invalid_keys:
                del self._hash_index[key]
                print(f"🗑️ Entrada inválida removida do índice: {key[:12]}...")
            
            if invalid_keys:
                self._save_hash_index()
            
            print("✅ Otimização do cache concluída")


# Instância global para reutilização
image_cache = ImageCache()


def build_roi_mask(image: np.ndarray) -> np.ndarray:
    """Gera máscara binária destacando a face do mancal."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    mask = np.zeros_like(gray)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest], -1, 255, -1)
    else:
        mask = thresh
    return mask


# Funções de processamento otimizadas para cache
def load_and_resize_image(image_path: str, target_size: Tuple[int, int] = (800, 600)) -> np.ndarray:
    """Carrega e redimensiona imagem (otimizado para cache)"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Não foi possível carregar a imagem: {image_path}")
    
    return cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)


def load_and_preprocess_reference(image_path: str, target_size: Tuple[int, int] = (800, 600)) -> Dict[str, np.ndarray]:
    """Carrega e pré-processa imagem de referência (completo para cache)"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Não foi possível carregar a imagem: {image_path}")
    
    roi_mask: Optional[np.ndarray] = None
    try:
        from rembg import remove
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result_rgba = remove(img_rgb)
        result_rgba = np.array(result_rgba)
        
        if len(result_rgba.shape) == 3 and result_rgba.shape[2] == 4:
            alpha = result_rgba[:, :, 3]
            mask = alpha > 200
            kernel = np.ones((5,5), np.uint8)
            mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = mask > 0
            result = np.zeros_like(img)
            result[mask] = img[mask]
            img = result
            roi_mask = (mask.astype(np.uint8)) * 255
    except Exception:
        pass
    
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    if roi_mask is not None:
        roi_mask = cv2.resize(
            roi_mask, target_size, interpolation=cv2.INTER_NEAREST
        )
    else:
        roi_mask = build_roi_mask(img)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    
    return {
        'original': img,
        'gray': gray,
        'edges': edges,
        'path': image_path,
        'roi_mask': roi_mask
    }


def get_cached_image(image_path: str, target_size: Tuple[int, int] = (800, 600)) -> np.ndarray:
    """Função de conveniência para obter imagem do cache"""
    return image_cache.get_processed_image(image_path, load_and_resize_image, target_size)


def get_cached_reference(image_path: str, target_size: Tuple[int, int] = (800, 600)) -> Dict[str, np.ndarray]:
    """Função de conveniência para obter referência processada do cache"""
    return image_cache.get_processed_image(image_path, load_and_preprocess_reference, target_size)