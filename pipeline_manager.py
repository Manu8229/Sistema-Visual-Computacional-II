"""
Pipeline Manager - Sistema de Inspeção Visual Otimizado
======================================================
Gerencia pipeline completa com:
- Processamento assíncrono
- Cache inteligente
- Validação em etapas
- Sistema de scoring robusto
- Monitoramento em tempo real
"""

import asyncio
import time
import logging
import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
from collections import deque
import json
from datetime import datetime

# Configurar logging estruturado
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline_logs.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class ProcessingResult:
    """Resultado de processamento com métricas detalhadas"""
    image_path: str
    approved: bool
    confidence: float
    processing_time: float
    defect_percentage: float
    metrics: Dict[str, float] = field(default_factory=dict)
    validation_stages: List[str] = field(default_factory=list)
    error: Optional[str] = None

@dataclass
class PipelineStats:
    """Estatísticas da pipeline"""
    total_processed: int = 0
    approved_count: int = 0
    rejected_count: int = 0
    avg_processing_time: float = 0.0
    error_count: int = 0
    throughput_per_minute: float = 0.0

class QualityValidator:
    """Sistema de validação em múltiplas etapas"""
    
    def __init__(self):
        self.fast_filters = []
        self.detailed_validators = []
        self.confidence_threshold = 0.8
        
    def add_fast_filter(self, filter_func):
        """Adiciona filtro rápido para pré-seleção"""
        self.fast_filters.append(filter_func)
    
    def add_detailed_validator(self, validator_func):
        """Adiciona validador detalhado"""
        self.detailed_validators.append(validator_func)
    
    async def validate_image(self, image: np.ndarray, reference_images: List[np.ndarray]) -> Tuple[bool, float, Dict[str, float]]:
        """
        Valida imagem em etapas progressivas
        
        Returns:
            (aprovado, confiança, métricas_detalhadas)
        """
        metrics = {}
        
        # Etapa 1: Filtros rápidos
        for i, fast_filter in enumerate(self.fast_filters):
            try:
                passed, metric_value = await asyncio.to_thread(fast_filter, image, reference_images)
                metrics[f"fast_filter_{i}"] = metric_value
                
                if not passed:
                    logger.info(f"Rejeitado no filtro rápido {i}")
                    return False, 0.0, metrics
                    
            except Exception as e:
                logger.error(f"Erro no filtro rápido {i}: {e}")
                continue
        
        # Etapa 2: Validação detalhada
        detailed_scores = []
        for i, validator in enumerate(self.detailed_validators):
            try:
                score, detailed_metrics = await asyncio.to_thread(validator, image, reference_images)
                detailed_scores.append(score)
                metrics.update({f"detailed_{k}": v for k, v in detailed_metrics.items()})
                
            except Exception as e:
                logger.error(f"Erro no validador detalhado {i}: {e}")
                continue
        
        # Combinar scores com pesos
        if detailed_scores:
            final_confidence = np.mean(detailed_scores)
            approved = final_confidence >= self.confidence_threshold
            return approved, final_confidence, metrics
        
        return False, 0.0, metrics

class SmartCache:
    """Cache inteligente com predição de uso"""
    
    def __init__(self, max_size: int = 200):
        self.max_size = max_size
        self.cache = {}
        self.access_count = {}
        self.access_time = {}
        self.predictions = deque(maxlen=50)
        
    def get(self, key: str) -> Optional[Any]:
        """Obtém item do cache"""
        if key in self.cache:
            self.access_count[key] = self.access_count.get(key, 0) + 1
            self.access_time[key] = time.time()
            return self.cache[key]
        return None
    
    def put(self, key: str, value: Any):
        """Adiciona item ao cache com estratégia inteligente"""
        if len(self.cache) >= self.max_size:
            self._evict_least_valuable()
        
        self.cache[key] = value
        self.access_count[key] = 1
        self.access_time[key] = time.time()
    
    def _evict_least_valuable(self):
        """Remove item menos valioso baseado em uso e tempo"""
        if not self.cache:
            return
        
        # Calcular score de valor para cada item
        current_time = time.time()
        scores = {}
        
        for key in self.cache:
            access_freq = self.access_count.get(key, 1)
            time_since_access = current_time - self.access_time.get(key, current_time)
            
            # Score baseado em frequência e recência
            score = access_freq / (1 + time_since_access / 3600)  # Peso por hora
            scores[key] = score
        
        # Remove item com menor score
        least_valuable = min(scores, key=scores.get)
        del self.cache[least_valuable]
        del self.access_count[least_valuable]
        del self.access_time[least_valuable]

class PipelineManager:
    """Gerenciador principal da pipeline otimizada"""
    
    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.smart_cache = SmartCache(max_size=300)
        self.quality_validator = QualityValidator()
        self.stats = PipelineStats()
        self.processing_queue = asyncio.Queue(maxsize=100)
        self.result_callbacks = []
        self.is_running = False
        
        # Configurações adaptáveis
        self.adaptive_thresholds = {
            'defect_threshold': 8.0,
            'similarity_threshold': 0.75,
            'confidence_threshold': 0.8
        }
        
        # Histórico para calibração automática
        self.processing_history = deque(maxlen=1000)
        
        logger.info("Pipeline Manager inicializado")
    
    def add_result_callback(self, callback):
        """Adiciona callback para resultados"""
        self.result_callbacks.append(callback)
    
    async def start_pipeline(self):
        """Inicia pipeline assíncrona"""
        self.is_running = True
        logger.info("Pipeline iniciada")
        
        # Iniciar workers assíncronos
        workers = [
            asyncio.create_task(self._worker(f"worker_{i}"))
            for i in range(self.max_workers)
        ]
        
        # Iniciar monitoramento
        monitor_task = asyncio.create_task(self._monitor_performance())
        
        try:
            await asyncio.gather(*workers, monitor_task)
        except Exception as e:
            logger.error(f"Erro na pipeline: {e}")
        finally:
            self.is_running = False
            logger.info("Pipeline parada")
    
    async def _worker(self, worker_name: str):
        """Worker assíncrono para processamento"""
        logger.info(f"Worker {worker_name} iniciado")
        
        while self.is_running:
            try:
                # Aguardar item na fila com timeout
                item = await asyncio.wait_for(
                    self.processing_queue.get(), 
                    timeout=1.0
                )
                
                # Processar item
                result = await self._process_image_async(item)
                
                # Notificar callbacks
                for callback in self.result_callbacks:
                    try:
                        await callback(result)
                    except Exception as e:
                        logger.error(f"Erro em callback: {e}")
                
                # Marcar como concluído
                self.processing_queue.task_done()
                
            except asyncio.TimeoutError:
                # Timeout normal, continuar
                continue
            except Exception as e:
                logger.error(f"Erro no worker {worker_name}: {e}")
                continue
    
    async def _process_image_async(self, image_data: Dict[str, Any]) -> ProcessingResult:
        """Processa imagem de forma assíncrona"""
        start_time = time.time()
        image_path = image_data['path']
        
        try:
            # Verificar cache primeiro
            cache_key = f"processed_{Path(image_path).stem}"
            cached_result = self.smart_cache.get(cache_key)
            
            if cached_result:
                logger.info(f"Cache HIT: {image_path}")
                return cached_result
            
            # Carregar imagem
            image = await asyncio.to_thread(cv2.imread, image_path)
            if image is None:
                raise ValueError(f"Não foi possível carregar imagem: {image_path}")
            
            # Obter referências (do cache ou carregar)
            reference_images = await self._get_reference_images()
            
            # Validação em etapas
            approved, confidence, metrics = await self.quality_validator.validate_image(
                image, reference_images
            )
            
            # Calcular métricas adicionais
            defect_percentage = metrics.get('defect_percentage', 0.0)
            processing_time = time.time() - start_time
            
            # Criar resultado
            result = ProcessingResult(
                image_path=image_path,
                approved=approved,
                confidence=confidence,
                processing_time=processing_time,
                defect_percentage=defect_percentage,
                metrics=metrics,
                validation_stages=['fast_filter', 'detailed_validation']
            )
            
            # Cache resultado
            self.smart_cache.put(cache_key, result)
            
            # Atualizar estatísticas
            self._update_stats(result)
            
            # Adicionar ao histórico para calibração
            self.processing_history.append({
                'timestamp': datetime.now(),
                'approved': approved,
                'confidence': confidence,
                'defect_percentage': defect_percentage,
                'processing_time': processing_time
            })
            
            logger.info(f"Processado: {image_path} - {'APROVADO' if approved else 'REJEITADO'} - {confidence:.3f}")
            return result
            
        except Exception as e:
            error_msg = f"Erro ao processar {image_path}: {e}"
            logger.error(error_msg)
            
            return ProcessingResult(
                image_path=image_path,
                approved=False,
                confidence=0.0,
                processing_time=time.time() - start_time,
                defect_percentage=100.0,
                error=error_msg
            )
    
    async def _get_reference_images(self) -> List[np.ndarray]:
        """Obtém imagens de referência do cache ou carrega"""
        cache_key = "reference_images"
        references = self.smart_cache.get(cache_key)
        
        if references:
            return references
        
        # Carregar referências (implementar conforme necessário)
        # Por enquanto retorna lista vazia
        references = []
        self.smart_cache.put(cache_key, references)
        return references
    
    def _update_stats(self, result: ProcessingResult):
        """Atualiza estatísticas da pipeline"""
        self.stats.total_processed += 1
        
        if result.approved:
            self.stats.approved_count += 1
        else:
            self.stats.rejected_count += 1
        
        if result.error:
            self.stats.error_count += 1
        
        # Atualizar tempo médio
        total_time = self.stats.avg_processing_time * (self.stats.total_processed - 1)
        self.stats.avg_processing_time = (total_time + result.processing_time) / self.stats.total_processed
    
    async def _monitor_performance(self):
        """Monitora performance e ajusta thresholds"""
        while self.is_running:
            try:
                await asyncio.sleep(60)  # Monitorar a cada minuto
                
                # Calcular throughput
                if len(self.processing_history) > 0:
                    recent_history = [h for h in self.processing_history 
                                    if (datetime.now() - h['timestamp']).seconds < 60]
                    self.stats.throughput_per_minute = len(recent_history)
                
                # Auto-calibração (se habilitada)
                if len(self.processing_history) >= 100:
                    await self._auto_calibrate_thresholds()
                
                # Log estatísticas
                logger.info(f"Pipeline Stats: {self.stats.total_processed} processadas, "
                          f"{self.stats.throughput_per_minute} por minuto, "
                          f"tempo médio: {self.stats.avg_processing_time:.3f}s")
                
            except Exception as e:
                logger.error(f"Erro no monitoramento: {e}")
    
    async def _auto_calibrate_thresholds(self):
        """Calibra thresholds automaticamente baseado no histórico"""
        try:
            recent_data = list(self.processing_history)[-100:]  # Últimas 100 amostras
            
            approved_confidences = [d['confidence'] for d in recent_data if d['approved']]
            rejected_confidences = [d['confidence'] for d in recent_data if not d['approved']]
            
            if len(approved_confidences) > 10 and len(rejected_confidences) > 10:
                # Calcular threshold otimizado
                approved_mean = np.mean(approved_confidences)
                rejected_mean = np.mean(rejected_confidences)
                
                # Novo threshold no meio, com margem de segurança
                new_threshold = (approved_mean + rejected_mean) / 2 * 0.9
                
                if new_threshold != self.adaptive_thresholds['confidence_threshold']:
                    logger.info(f"Auto-calibração: threshold ajustado para {new_threshold:.3f}")
                    self.adaptive_thresholds['confidence_threshold'] = new_threshold
                    self.quality_validator.confidence_threshold = new_threshold
                    
        except Exception as e:
            logger.error(f"Erro na auto-calibração: {e}")
    
    async def add_to_queue(self, image_data: Dict[str, Any]):
        """Adiciona imagem à fila de processamento"""
        try:
            await self.processing_queue.put(image_data)
            logger.debug(f"Imagem adicionada à fila: {image_data.get('path', 'desconhecido')}")
        except Exception as e:
            logger.error(f"Erro ao adicionar à fila: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas atuais"""
        return {
            'total_processed': self.stats.total_processed,
            'approved_count': self.stats.approved_count,
            'rejected_count': self.stats.rejected_count,
            'approval_rate': self.stats.approved_count / max(self.stats.total_processed, 1) * 100,
            'avg_processing_time': self.stats.avg_processing_time,
            'throughput_per_minute': self.stats.throughput_per_minute,
            'error_count': self.stats.error_count,
            'cache_size': len(self.smart_cache.cache),
            'queue_size': self.processing_queue.qsize(),
            'adaptive_thresholds': self.adaptive_thresholds.copy()
        }
    
    async def stop_pipeline(self):
        """Para pipeline gracefully"""
        logger.info("Parando pipeline...")
        self.is_running = False
        
        # Aguardar fila esvaziar
        await self.processing_queue.join()
        
        # Fechar executor
        self.executor.shutdown(wait=True)
        
        logger.info("Pipeline parada")

# Funções auxiliares para filtros e validadores
def fast_brightness_filter(image: np.ndarray, references: List[np.ndarray]) -> Tuple[bool, float]:
    """Filtro rápido baseado em brilho"""
    brightness = np.mean(image)
    # Critério simples: imagens muito escuras ou claras podem ser rejeitadas
    return 30 < brightness < 200, brightness

def ssim_validator(image: np.ndarray, references: List[np.ndarray]) -> Tuple[float, Dict[str, float]]:
    """Validador baseado em SSIM com múltiplas referências"""
    if not references:
        return 0.5, {'ssim_score': 0.0}
    
    from skimage.metrics import structural_similarity as ssim
    
    scores = []
    for ref in references:
        try:
            # Redimensionar se necessário
            if image.shape != ref.shape:
                ref_resized = cv2.resize(ref, (image.shape[1], image.shape[0]))
            else:
                ref_resized = ref
            
            # Converter para grayscale se necessário
            if len(image.shape) == 3:
                img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                ref_gray = cv2.cvtColor(ref_resized, cv2.COLOR_BGR2GRAY)
            else:
                img_gray = image
                ref_gray = ref_resized
            
            score = ssim(img_gray, ref_gray)
            scores.append(score)
            
        except Exception as e:
            logger.warning(f"Erro no cálculo SSIM: {e}")
            continue
    
    if scores:
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        return max_score, {
            'ssim_avg': avg_score,
            'ssim_max': max_score,
            'ssim_count': len(scores)
        }
    
    return 0.0, {'ssim_score': 0.0}

if __name__ == "__main__":
    # Exemplo de uso
    async def test_pipeline():
        pipeline = PipelineManager(max_workers=2)
        
        # Configurar validadores
        pipeline.quality_validator.add_fast_filter(fast_brightness_filter)
        pipeline.quality_validator.add_detailed_validator(ssim_validator)
        
        # Callback de resultado
        async def on_result(result: ProcessingResult):
            print(f"Resultado: {result.image_path} - {'APROVADO' if result.approved else 'REJEITADO'}")
        
        pipeline.add_result_callback(on_result)
        
        # Iniciar pipeline (em um ambiente real)
        # await pipeline.start_pipeline()
        
        print("Pipeline configurada e pronta para uso")
    
    # asyncio.run(test_pipeline())