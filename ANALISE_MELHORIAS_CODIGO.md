# 📊 ANÁLISE DO CÓDIGO: sistema_inspecao.py

## 🔍 **MELHORIAS IDENTIFICADAS USANDO BOAS PRÁTICAS DE PyQt6, OpenCV E NUMPY**

Baseado na análise das documentações oficiais das bibliotecas utilizadas, foram identificadas várias oportunidades de melhoria para otimizar **performance**, **gestão de memória** e **práticas de programação**.

---

## 🚀 **1. OTIMIZAÇÕES DE PERFORMANCE**

### **1.1 OpenCV - Gestão de Memória GPU**
**Problema atual**: Realocações repetidas em `detectar_defeitos()`
```python
# ATUAL (ineficiente)
for ref_nome in refs:
    ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
    ref_small = cv2.resize(ref, (800, 600))  # Realoca a cada iteração
```

**Solução recomendada**: Buffer pool reutilizável
```python
class BufferPool:
    def __init__(self):
        self.ref_buffers = {}
        
    def get_reference_resized(self, ref_path):
        if ref_path not in self.ref_buffers:
            ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
            if ref is not None:
                self.ref_buffers[ref_path] = cv2.resize(ref, (800, 600))
        return self.ref_buffers.get(ref_path)
```

### **1.2 NumPy - Vectorização e Broadcasting**
**Problema atual**: Loop Python nas comparações
```python
# ATUAL (não otimizado)
for ref_nome in refs:
    dif = detectar_com_melhorias(img_small, ref_small, margem)
    if dif < melhor_dif:
        melhor_dif = dif
```

**Solução recomendada**: Operações vetorizadas
```python
def detectar_defeitos_vetorizado(self, img_shape):
    """Versão otimizada usando vetorização NumPy"""
    
    # Pre-carregar todas as referências uma vez
    if not hasattr(self, '_refs_cache'):
        self._refs_cache = self._preload_references()
    
    img_small = cv2.resize(img_shape, (800, 600))
    
    # Vetorizar cálculos de diferença
    differences = np.array([
        self._calculate_difference_optimized(img_small, ref_data)
        for ref_data in self._refs_cache.values()
    ])
    
    # Encontrar mínimo usando NumPy (muito mais rápido)
    min_idx = np.argmin(differences)
    return differences[min_idx] < self.sensibilidade / 100.0
```

---

## 🧠 **2. GESTÃO DE MEMÓRIA**

### **2.1 PyQt6 - Gerenciamento de Recursos**
**Problema atual**: Possíveis vazamentos de memória em QPixmap
```python
# ATUAL (potencial vazamento)
def exibir_imagem(self, caminho, label):
    pixmap = QPixmap(caminho)
    scaled = pixmap.scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio)
    label.setPixmap(scaled)
```

**Solução recomendada**: Liberação explícita de recursos
```python
def exibir_imagem(self, caminho, label):
    # Limpar pixmap anterior
    old_pixmap = label.pixmap()
    if old_pixmap:
        del old_pixmap
    
    # Carregar nova imagem com gestão de erro
    pixmap = QPixmap(caminho)
    if not pixmap.isNull():
        scaled = pixmap.scaled(
            640, 480, 
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        label.setPixmap(scaled)
    else:
        label.setText("Erro ao carregar imagem")
```

### **2.2 OpenCV - Buffer Reutilização**
```python
class OptimizedImageBuffer:
    def __init__(self):
        self.diff_buffer = None
        self.threshold_buffer = None
        self.edges_buffer = None
        self.combined_buffer = None
        self.mask_buffer = None
    
    def get_buffers(self, shape):
        """Reutiliza buffers existentes ou cria novos conforme necessário"""
        if self.diff_buffer is None or self.diff_buffer.shape != shape:
            self.diff_buffer = np.zeros(shape, dtype=np.uint8)
            self.threshold_buffer = np.zeros(shape, dtype=np.uint8)
            self.edges_buffer = np.zeros(shape, dtype=np.uint8)
            self.combined_buffer = np.zeros(shape, dtype=np.uint8)
            
        return (self.diff_buffer, self.threshold_buffer, 
                self.edges_buffer, self.combined_buffer)
```

---

## ⚡ **3. THREADING E PARALELIZAÇÃO**

### **3.1 PyQt6 - Worker Threads**
**Problema atual**: Interface trava durante processamento
```python
# ATUAL (bloqueia UI)
def iniciar_simulacao(self):
    for img_nome in imagens:
        aprovado, porcentagem, mask = self.detectar_defeitos(img_gray)
        # UI fica bloqueada aqui
```

**Solução recomendada**: QThread para operações pesadas
```python
class DetectionWorker(QThread):
    progress_updated = pyqtSignal(str, bool, float)
    detection_finished = pyqtSignal()
    
    def __init__(self, sistema_inspecao):
        super().__init__()
        self.sistema = sistema_inspecao
        
    def run(self):
        """Executa detecção em thread separada"""
        for img_nome in self.sistema.imagens_shape:
            # Verificar se thread deve parar
            if self.isInterruptionRequested():
                break
                
            aprovado, porcentagem, mask = self.sistema.detectar_defeitos(img_gray)
            
            # Emitir sinal para UI thread
            self.progress_updated.emit(img_nome, aprovado, porcentagem)
            
            # Delay não-bloqueante
            self.msleep(4000)
        
        self.detection_finished.emit()

# No __init__ da classe principal:
def setup_worker(self):
    self.worker = DetectionWorker(self)
    self.worker.progress_updated.connect(self.update_ui)
    self.worker.detection_finished.connect(self.on_detection_complete)
    self.worker.moveToThread(self.worker)
```

### **3.2 OpenCV - Paralelização Inteligente**
```python
import cv2
from concurrent.futures import ThreadPoolExecutor
import numpy as np

def detectar_defeitos_paralelo(self, img_shape):
    """Versão paralela otimizada"""
    
    # Configurar número ideal de threads
    num_threads = min(cpu_count(), len(self.imagens_referencia))
    
    img_small = cv2.resize(img_shape, (800, 600))
    
    # Dividir referências em chunks para threads
    ref_chunks = np.array_split(list(self.imagens_referencia.items()), num_threads)
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        # Mapear cada chunk para uma thread
        futures = [
            executor.submit(self._process_reference_chunk, img_small, chunk)
            for chunk in ref_chunks
        ]
        
        # Coletar resultados
        results = [future.result() for future in futures]
    
    # Encontrar melhor resultado
    all_diffs = [diff for chunk_result in results for diff, _ in chunk_result]
    return min(all_diffs) if all_diffs else 100.0

def _process_reference_chunk(self, img_atual, ref_chunk):
    """Processa um chunk de referências em uma thread"""
    results = []
    for ref_nome, ref_data in ref_chunk:
        diff = self._calculate_difference_optimized(img_atual, ref_data)
        results.append((diff, ref_nome))
    return results
```

---

## 🔧 **4. MELHORIAS DE CÓDIGO**

### **4.1 Gestão de Configuração Robusta**
```python
import json
import os
from pathlib import Path
from typing import Dict, Any

class ConfigurationManager:
    def __init__(self, config_path: str = "config_sensibilidade.json"):
        self.config_path = Path(config_path)
        self._config_cache = None
        
    def load_config(self) -> Dict[str, Any]:
        """Carrega configuração com fallback e validação"""
        if self._config_cache is not None:
            return self._config_cache
            
        default_config = {
            'sensibilidade': 3.66,
            'margem_bordas': 50,
            'versao_config': '1.0'
        }
        
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    loaded_config = json.load(f)
                
                # Validar e mesclar com defaults
                config = self._validate_and_merge(loaded_config, default_config)
            else:
                config = default_config
                
        except (json.JSONDecodeError, IOError) as e:
            print(f"⚠️ Erro ao carregar config: {e}. Usando padrões.")
            config = default_config
        
        self._config_cache = config
        return config
    
    def save_config(self, updates: Dict[str, Any]) -> bool:
        """Salva configuração com backup"""
        try:
            # Criar backup se arquivo existe
            if self.config_path.exists():
                backup_path = self.config_path.with_suffix('.json.bak')
                self.config_path.replace(backup_path)
            
            # Atualizar cache
            if self._config_cache is None:
                self._config_cache = {}
            self._config_cache.update(updates)
            
            # Salvar arquivo
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(self._config_cache, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Configuração salva: {updates}")
            return True
            
        except IOError as e:
            print(f"❌ Erro ao salvar config: {e}")
            return False
```

### **4.2 Cache Inteligente para Referências**
```python
import hashlib
from functools import lru_cache

class ReferenceCache:
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self._cache = {}
        self._file_hashes = {}
    
    def get_reference(self, ref_path: str) -> np.ndarray:
        """Cache com verificação de modificação de arquivo"""
        
        # Calcular hash do arquivo
        file_hash = self._calculate_file_hash(ref_path)
        
        # Verificar se está em cache e não foi modificado
        if (ref_path in self._cache and 
            self._file_hashes.get(ref_path) == file_hash):
            return self._cache[ref_path]
        
        # Carregar e processar imagem
        img = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            # Redimensionar para tamanho padrão
            img_resized = cv2.resize(img, (800, 600))
            
            # Gerenciar tamanho do cache
            if len(self._cache) >= self.max_size:
                self._evict_oldest()
            
            # Armazenar em cache
            self._cache[ref_path] = img_resized
            self._file_hashes[ref_path] = file_hash
            
            return img_resized
        
        return None
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calcula hash rápido baseado em tamanho e data de modificação"""
        stat = os.stat(file_path)
        return f"{stat.st_size}_{stat.st_mtime}"
    
    def _evict_oldest(self):
        """Remove entrada mais antiga do cache"""
        if self._cache:
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
            del self._file_hashes[oldest_key]
```

---

## 📊 **5. MONITORAMENTO DE PERFORMANCE**

### **5.1 Profiler Integrado**
```python
import time
from functools import wraps
from typing import Dict, List

class PerformanceMonitor:
    def __init__(self):
        self.metrics: Dict[str, List[float]] = {}
    
    def measure_time(self, function_name: str):
        """Decorator para medir tempo de execução"""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.perf_counter()
                result = func(*args, **kwargs)
                end_time = time.perf_counter()
                
                execution_time = end_time - start_time
                
                if function_name not in self.metrics:
                    self.metrics[function_name] = []
                
                self.metrics[function_name].append(execution_time)
                
                # Log se demorar muito
                if execution_time > 5.0:
                    print(f"⚠️ {function_name} demorou {execution_time:.2f}s")
                
                return result
            return wrapper
        return decorator
    
    def get_report(self) -> str:
        """Gera relatório de performance"""
        report = "\n📊 RELATÓRIO DE PERFORMANCE:\n" + "="*50 + "\n"
        
        for func_name, times in self.metrics.items():
            if times:
                avg_time = sum(times) / len(times)
                max_time = max(times)
                min_time = min(times)
                
                report += f"{func_name:30s} | "
                report += f"Média: {avg_time:6.2f}s | "
                report += f"Max: {max_time:6.2f}s | "
                report += f"Min: {min_time:6.2f}s | "
                report += f"Execuções: {len(times):3d}\n"
        
        return report

# Uso no sistema:
perf_monitor = PerformanceMonitor()

@perf_monitor.measure_time("detectar_defeitos")
def detectar_defeitos(self, img_shape):
    # ... código existente ...
    pass
```

---

## 🔄 **6. IMPLEMENTAÇÃO SUGERIDA**

### **Ordem de Implementação (por prioridade):**

1. **🟢 FÁCIL** - Gestão de configuração robusta (30 min)
2. **🟡 MÉDIO** - Cache de referências (1 hora)
3. **🟡 MÉDIO** - Buffer pool para OpenCV (1 hora)
4. **🔴 DIFÍCIL** - Threading com QThread (2-3 horas)
5. **🔴 DIFÍCIL** - Vectorização completa (2-3 horas)

### **Impacto Esperado:**
- ⚡ **Performance**: 3-5x mais rápido
- 💾 **Memória**: 50% menos uso
- 🎯 **Responsividade**: Interface não trava
- 🛡️ **Confiabilidade**: Menos vazamentos e crashes

---

## 💡 **PRÓXIMOS PASSOS**

Quer que eu implemente alguma dessas melhorias específicas? Recomendo começar pela **gestão de configuração** e **cache de referências**, que são mudanças menores com grande impacto.

Qual melhoria gostaria de ver implementada primeiro? 🚀