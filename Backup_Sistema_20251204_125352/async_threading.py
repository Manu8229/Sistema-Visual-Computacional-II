"""
Sistema de Threading Assíncrono para Interface Responsiva
========================================================
Implementa processamento assíncrono com:
- QThread workers para operações pesadas
- Signals/slots para comunicação thread-safe
- Queue de trabalho com prioridades
- Monitoramento de progresso
"""

import sys
from PyQt6.QtCore import QThread, QObject, pyqtSignal, QTimer, QMutex, QWaitCondition
from PyQt6.QtWidgets import QApplication
import queue
import time
from typing import Dict, Any, List, Callable, Optional
from dataclasses import dataclass
from enum import IntEnum
import traceback
import logging
from datetime import datetime


class WorkerPriority(IntEnum):
    """Prioridades para fila de trabalho"""
    LOW = 3
    NORMAL = 2
    HIGH = 1
    CRITICAL = 0


@dataclass
class WorkItem:
    """Item de trabalho para a fila"""
    priority: WorkerPriority
    task_id: str
    function: Callable
    args: tuple
    kwargs: dict
    callback: Optional[Callable] = None
    error_callback: Optional[Callable] = None
    
    def __lt__(self, other):
        return self.priority < other.priority


class WorkerSignals(QObject):
    """Signals para comunicação thread-safe"""
    
    # Progresso do trabalho
    progress = pyqtSignal(str, int)  # task_id, percentage
    
    # Resultado do trabalho
    result = pyqtSignal(str, object)  # task_id, result
    
    # Erro no trabalho
    error = pyqtSignal(str, str, str)  # task_id, error_message, traceback
    
    # Status do worker
    started = pyqtSignal(str)  # task_id
    finished = pyqtSignal(str)  # task_id
    
    # Estatísticas
    stats_update = pyqtSignal(dict)


class AsyncWorker(QThread):
    """Worker thread assíncrono para processamento pesado"""
    
    def __init__(self, worker_id: str = "main"):
        super().__init__()
        self.worker_id = worker_id
        self.signals = WorkerSignals()
        
        # Fila de trabalho com prioridades
        self.work_queue = queue.PriorityQueue()
        
        # Controle de thread
        self._running = False
        self._mutex = QMutex()
        self._condition = QWaitCondition()
        
        # Estatísticas
        self.stats = {
            'tasks_completed': 0,
            'tasks_failed': 0,
            'total_processing_time': 0.0,
            'start_time': time.time(),
            'current_task': None
        }
        
        # Logger
        self.logger = logging.getLogger(f"AsyncWorker-{worker_id}")
        self.logger.setLevel(logging.INFO)
        
    def run(self):
        """Loop principal do worker thread"""
        self._running = True
        self.logger.info(f"Worker {self.worker_id} iniciado")
        
        while self._running:
            try:
                # Aguardar item na fila (timeout de 1 segundo)
                try:
                    work_item = self.work_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                
                # Processar item
                self._process_work_item(work_item)
                
            except Exception as e:
                self.logger.error(f"Erro no loop principal: {e}")
                time.sleep(0.1)  # Evitar loop muito rápido em caso de erro
        
        self.logger.info(f"Worker {self.worker_id} finalizado")
    
    def _process_work_item(self, work_item: WorkItem):
        """Processa um item de trabalho"""
        start_time = time.time()
        
        # Atualizar status
        self.stats['current_task'] = work_item.task_id
        self.signals.started.emit(work_item.task_id)
        
        try:
            # Executar função
            result = work_item.function(*work_item.args, **work_item.kwargs)
            
            # Emitir resultado
            self.signals.result.emit(work_item.task_id, result)
            
            # Callback de sucesso
            if work_item.callback:
                work_item.callback(result)
            
            # Estatísticas de sucesso
            self.stats['tasks_completed'] += 1
            
        except Exception as e:
            error_message = str(e)
            error_trace = traceback.format_exc()
            
            # Emitir erro
            self.signals.error.emit(work_item.task_id, error_message, error_trace)
            
            # Callback de erro
            if work_item.error_callback:
                work_item.error_callback(e)
            
            # Estatísticas de erro
            self.stats['tasks_failed'] += 1
            
            self.logger.error(f"Erro na tarefa {work_item.task_id}: {error_message}")
        
        finally:
            # Atualizar estatísticas
            processing_time = time.time() - start_time
            self.stats['total_processing_time'] += processing_time
            self.stats['current_task'] = None
            
            # Emitir finalização
            self.signals.finished.emit(work_item.task_id)
            
            # Emitir estatísticas
            self.signals.stats_update.emit(self.get_stats())
    
    def add_task(self, task_id: str, function: Callable, *args, 
                priority: WorkerPriority = WorkerPriority.NORMAL,
                callback: Optional[Callable] = None,
                error_callback: Optional[Callable] = None, **kwargs):
        """
        Adiciona tarefa à fila de trabalho
        
        Args:
            task_id: Identificador único da tarefa
            function: Função para executar
            *args: Argumentos posicionais
            priority: Prioridade da tarefa
            callback: Callback de sucesso
            error_callback: Callback de erro
            **kwargs: Argumentos nomeados
        """
        work_item = WorkItem(
            priority=priority,
            task_id=task_id,
            function=function,
            args=args,
            kwargs=kwargs,
            callback=callback,
            error_callback=error_callback
        )
        
        self.work_queue.put(work_item)
        self.logger.info(f"Tarefa adicionada: {task_id} (prioridade: {priority.name})")
    
    def stop_worker(self):
        """Para o worker thread"""
        self._running = False
        self.logger.info(f"Parando worker {self.worker_id}")
    
    def get_queue_size(self) -> int:
        """Retorna tamanho atual da fila"""
        return self.work_queue.qsize()
    
    def get_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do worker"""
        uptime = time.time() - self.stats['start_time']
        total_tasks = self.stats['tasks_completed'] + self.stats['tasks_failed']
        
        avg_time = (self.stats['total_processing_time'] / total_tasks 
                   if total_tasks > 0 else 0)
        
        success_rate = (self.stats['tasks_completed'] / total_tasks * 100 
                       if total_tasks > 0 else 0)
        
        return {
            'worker_id': self.worker_id,
            'uptime_seconds': round(uptime, 2),
            'queue_size': self.get_queue_size(),
            'current_task': self.stats['current_task'],
            'tasks': {
                'completed': self.stats['tasks_completed'],
                'failed': self.stats['tasks_failed'],
                'total': total_tasks
            },
            'performance': {
                'avg_processing_time': round(avg_time, 3),
                'success_rate_pct': round(success_rate, 2),
                'total_processing_time': round(self.stats['total_processing_time'], 2)
            }
        }


class AsyncTaskManager(QObject):
    """Gerenciador de múltiplos workers assíncronos"""
    
    # Signals para interface
    task_started = pyqtSignal(str, str)  # worker_id, task_id
    task_finished = pyqtSignal(str, str)  # worker_id, task_id
    task_result = pyqtSignal(str, str, object)  # worker_id, task_id, result
    task_error = pyqtSignal(str, str, str, str)  # worker_id, task_id, error, trace
    
    def __init__(self, num_workers: int = 2):
        super().__init__()
        
        self.workers: Dict[str, AsyncWorker] = {}
        self.task_counter = 0
        
        # Criar workers
        for i in range(num_workers):
            worker_id = f"worker_{i}"
            worker = AsyncWorker(worker_id)
            
            # Conectar signals
            worker.signals.started.connect(
                lambda task_id, wid=worker_id: self.task_started.emit(wid, task_id)
            )
            worker.signals.finished.connect(
                lambda task_id, wid=worker_id: self.task_finished.emit(wid, task_id)
            )
            worker.signals.result.connect(
                lambda task_id, result, wid=worker_id: self.task_result.emit(wid, task_id, result)
            )
            worker.signals.error.connect(
                lambda task_id, error, trace, wid=worker_id: self.task_error.emit(wid, task_id, error, trace)
            )
            
            # Iniciar worker
            worker.start()
            self.workers[worker_id] = worker
        
        print(f"🔄 Task Manager inicializado com {num_workers} workers")
    
    def submit_task(self, function: Callable, *args, 
                   priority: WorkerPriority = WorkerPriority.NORMAL,
                   worker_id: Optional[str] = None,
                   callback: Optional[Callable] = None,
                   error_callback: Optional[Callable] = None, **kwargs) -> str:
        """
        Submete tarefa para execução assíncrona
        
        Args:
            function: Função para executar
            *args: Argumentos posicionais
            priority: Prioridade da tarefa
            worker_id: ID específico do worker (ou None para balanceamento)
            callback: Callback de sucesso
            error_callback: Callback de erro
            **kwargs: Argumentos nomeados
            
        Returns:
            ID único da tarefa
        """
        # Gerar ID único da tarefa
        self.task_counter += 1
        task_id = f"task_{self.task_counter}_{int(time.time())}"
        
        # Selecionar worker
        if worker_id and worker_id in self.workers:
            selected_worker = self.workers[worker_id]
        else:
            # Balanceamento de carga - escolher worker com menor fila
            selected_worker = min(self.workers.values(), key=lambda w: w.get_queue_size())
        
        # Adicionar tarefa ao worker
        selected_worker.add_task(
            task_id,
            function,
            *args,
            priority=priority,
            callback=callback,
            error_callback=error_callback,
            **kwargs
        )
        
        return task_id
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas de todo o sistema"""
        worker_stats = {}
        total_queue_size = 0
        total_tasks = 0
        total_completed = 0
        total_failed = 0
        
        for worker_id, worker in self.workers.items():
            stats = worker.get_stats()
            worker_stats[worker_id] = stats
            
            total_queue_size += stats['queue_size']
            total_tasks += stats['tasks']['total']
            total_completed += stats['tasks']['completed']
            total_failed += stats['tasks']['failed']
        
        overall_success_rate = (total_completed / total_tasks * 100 
                              if total_tasks > 0 else 0)
        
        return {
            'workers': worker_stats,
            'system': {
                'total_workers': len(self.workers),
                'total_queue_size': total_queue_size,
                'total_tasks': total_tasks,
                'total_completed': total_completed,
                'total_failed': total_failed,
                'overall_success_rate_pct': round(overall_success_rate, 2)
            }
        }
    
    def shutdown(self):
        """Para todos os workers"""
        print("🛑 Parando todos os workers...")
        
        for worker in self.workers.values():
            worker.stop_worker()
        
        # Aguardar finalização
        for worker in self.workers.values():
            worker.wait(5000)  # Timeout de 5 segundos
            
        print("✅ Todos os workers foram finalizados")


# Instância global do gerenciador
task_manager = None


def initialize_async_system(num_workers: int = 2) -> AsyncTaskManager:
    """Inicializa sistema assíncrono global"""
    global task_manager
    
    if task_manager is None:
        task_manager = AsyncTaskManager(num_workers)
    
    return task_manager


def get_task_manager() -> Optional[AsyncTaskManager]:
    """Obtém gerenciador de tarefas global"""
    return task_manager


def submit_async_task(function: Callable, *args, 
                     priority: WorkerPriority = WorkerPriority.NORMAL,
                     callback: Optional[Callable] = None,
                     error_callback: Optional[Callable] = None, **kwargs) -> str:
    """Função de conveniência para submeter tarefa assíncrona"""
    if task_manager is None:
        raise RuntimeError("Sistema assíncrono não foi inicializado")
    
    return task_manager.submit_task(
        function, *args, 
        priority=priority,
        callback=callback,
        error_callback=error_callback,
        **kwargs
    )


def shutdown_async_system():
    """Para sistema assíncrono global"""
    global task_manager
    
    if task_manager:
        task_manager.shutdown()
        task_manager = None


# Decorators para facilitar uso
def async_task(priority: WorkerPriority = WorkerPriority.NORMAL):
    """Decorator para marcar função como tarefa assíncrona"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            return submit_async_task(func, *args, priority=priority, **kwargs)
        return wrapper
    return decorator


def background_task(func):
    """Decorator para executar função em background com prioridade baixa"""
    def wrapper(*args, **kwargs):
        return submit_async_task(func, *args, priority=WorkerPriority.LOW, **kwargs)
    return wrapper


def critical_task(func):
    """Decorator para executar função com prioridade crítica"""
    def wrapper(*args, **kwargs):
        return submit_async_task(func, *args, priority=WorkerPriority.CRITICAL, **kwargs)
    return wrapper


# Classes auxiliares para integração com PyQt6
class AsyncProgressDialog(QObject):
    """Dialog de progresso para tarefas assíncronas"""
    
    progress_updated = pyqtSignal(int)
    task_completed = pyqtSignal(object)
    task_failed = pyqtSignal(str)
    
    def __init__(self, task_function: Callable, *args, **kwargs):
        super().__init__()
        self.task_function = task_function
        self.args = args
        self.kwargs = kwargs
        self.task_id = None
        
    def start_task(self):
        """Inicia tarefa assíncrona"""
        if task_manager is None:
            raise RuntimeError("Sistema assíncrono não inicializado")
        
        self.task_id = task_manager.submit_task(
            self.task_function,
            *self.args,
            callback=self._on_success,
            error_callback=self._on_error,
            **self.kwargs
        )
    
    def _on_success(self, result):
        """Callback de sucesso"""
        self.task_completed.emit(result)
    
    def _on_error(self, error):
        """Callback de erro"""
        self.task_failed.emit(str(error))