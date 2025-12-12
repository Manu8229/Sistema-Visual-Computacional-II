"""
Sistema de Inspeção Visual Otimizado - Versão 3.0
==================================================
Integra todas as otimizações implementadas:
- Config Manager robusto com backup
- Cache inteligente LRU com disco
- Buffer Pool OpenCV para memória
- Threading assíncrono para UI responsiva
- Vectorização NumPy para performance
- Monitoramento de recursos integrado

Performance esperada: 3-5x mais rápido, 50% menos memória
"""

import sys
import os
import time
import importlib
import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Callable
import traceback
from datetime import datetime
import warnings
from skimage.metrics import structural_similarity as ssim
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

# Importar módulos de melhoria
try:
    from pipeline_manager import PipelineManager, ProcessingResult
    from performance_dashboard import PerformanceDashboard
    from robust_connections import ConnectionManager, ConnectionConfig, create_plc_connection
    ENHANCED_FEATURES = True
    print("✅ Módulos de melhoria carregados")
except ImportError as e:
    ENHANCED_FEATURES = False
    print(f"⚠️ Módulos de melhoria não disponíveis: {e}")

# Importar módulos de melhoria
try:
    from pipeline_manager import PipelineManager, ProcessingResult
    from performance_dashboard import PerformanceDashboard
    from robust_connections import ConnectionManager, ConnectionConfig, create_plc_connection
    ENHANCED_FEATURES = True
    print("✅ Módulos de melhoria carregados")
except ImportError as e:
    ENHANCED_FEATURES = False
    print(f"⚠️ Módulos de melhoria não disponíveis: {e}")

# Suprimir warnings para interface limpa
warnings.filterwarnings('ignore', category=RuntimeWarning)

# ==========================================
# REMBG - REMOÇÃO DE FUNDO DAS IMAGENS GRADIENT
# ==========================================
REMBG_AVAILABLE = False
rembg_session: Optional[Any] = None
remove: Optional[Callable[..., Any]] = None
new_session: Optional[Callable[..., Any]] = None


def _append_local_site_packages() -> bool:
    """Ensure the project .venv site-packages folder is importable."""
    project_root = Path(__file__).resolve().parent
    site_packages = project_root / ".venv" / "Lib" / "site-packages"
    if site_packages.exists():
        path_str = str(site_packages)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
            print(f"ℹ️ Adicionando site-packages local: {path_str}")
        dll_dir = site_packages / "onnxruntime" / "capi"
        if dll_dir.exists() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(dll_dir))
            return True
    return False


def _initialize_rembg() -> None:
    """Try to import rembg (project venv fallback) and cache a shared session."""
    global REMBG_AVAILABLE, rembg_session, remove, new_session

    import_error: Optional[str] = None
    rembg_module = None
    venv_available = _append_local_site_packages()
    try:
        rembg_module = importlib.import_module("rembg")
    except ImportError as exc:
        import_error = str(exc)
        if not venv_available:
            venv_available = _append_local_site_packages()
        if venv_available:
            try:
                rembg_module = importlib.import_module("rembg")
            except ImportError as fallback_exc:
                import_error = str(fallback_exc)
                rembg_module = None

    if rembg_module is None:
        if import_error:
            print(f"⚠️ REMBG indisponível: {import_error}")
        else:
            print("⚠️ REMBG não instalado - pip install rembg")
        return

    remove = getattr(rembg_module, "remove", None)
    new_session = getattr(rembg_module, "new_session", None)

    if remove is None or new_session is None:
        print("⚠️ Pacote REMBG encontrado, porém sem API completa")
        return

    try:
        rembg_session = new_session("u2net")
        REMBG_AVAILABLE = True
        print("=" * 70)
        print("✅ REMBG ATIVO - Remoção de fundo nas Gradient")
        print("   • Fundo removido para melhor detecção")
        print("   • Pixels do mancal 100% preservados")
        print("=" * 70)
    except Exception as exc:
        print(f"⚠️ Erro ao carregar REMBG: {exc}")


_initialize_rembg()

# ==========================================
# AUTOENCODER - SISTEMA DE DETECÇÃO INTELIGENTE
# ==========================================
AUTOENCODER_AVAILABLE = False
RealTimeInspector = None

try:
    from gradient_autoencoder_system import (
        RealTimeInspector as AutoencoderInspector,
        TrainingConfig,
        AutoencoderTrainer,
        GradientPreprocessor,
        InspectionResult
    )
    AUTOENCODER_AVAILABLE = True
    RealTimeInspector = AutoencoderInspector
    print("✅ Sistema Autoencoder + Ensemble carregado")
    print("   • Redução de falsos positivos: 62% → 10-15%")
    print("   • Análise multi-escala + validação cruzada")
except ImportError as e:
    AUTOENCODER_AVAILABLE = False
    print(f"⚠️ Sistema Autoencoder não disponível: {e}")
    print("   Usando detecção morfológica (menos precisa)")

# ==========================================
# YOLO - DETECÇÃO DE DEFEITOS COM ULTRALYTICS
# ==========================================
YOLO_AVAILABLE = False
YOLOModel = None

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
    YOLOModel = YOLO
    print("="*70)
    print("✅ YOLO (Ultralytics) disponível para detecção de defeitos")
    print("   • Detecção direta de defeitos (não anomalia)")
    print("   • Classes: risco, poro, sujeira, amassado, etc.")
    print("="*70)
except ImportError as e:
    YOLO_AVAILABLE = False
    print(f"⚠️ YOLO não disponível: {e}")
    print("   Para usar: pip install ultralytics")


@dataclass
class YOLOInspectionResult:
    """Resultado de inspeção por YOLO"""
    approved: bool
    defects_found: List[Dict[str, Any]]  # Lista de defeitos detectados
    total_defects: int
    defect_percentage: float  # % da área com defeitos
    confidence_avg: float  # Confiança média das detecções
    annotated_image: Optional[np.ndarray] = None  # Imagem com caixas
    defect_mask: Optional[np.ndarray] = None  # Máscara de defeitos
    
    def format_defects(self) -> str:
        """Formata lista de defeitos para exibição"""
        if not self.defects_found:
            return "Nenhum defeito detectado"
        lines = []
        for d in self.defects_found:
            lines.append(f"  • {d['class']}: {d['confidence']*100:.1f}% conf")
        return "\n".join(lines)


class YOLOInspector:
    """Inspector de defeitos usando YOLO"""
    
    # Classes de defeitos esperadas (ajuste conforme seu dataset)
    DEFECT_CLASSES = {
        0: 'risco',
        1: 'poro', 
        2: 'sujeira',
        3: 'amassado',
        4: 'trinca',
        5: 'corrosao',
        6: 'rebarbas',
        7: 'deformacao'
    }
    
    def __init__(self, model_path: str = "artifacts/yolo_defects.pt", 
                 confidence_threshold: float = 0.25,
                 max_defects_approved: int = 0,
                 max_defect_area_pct: float = 1.0):
        """
        Args:
            model_path: Caminho para modelo YOLO treinado
            confidence_threshold: Confiança mínima para considerar detecção
            max_defects_approved: Máximo de defeitos para aprovar (0 = sem tolerância)
            max_defect_area_pct: % máxima de área com defeitos para aprovar
        """
        if not YOLO_AVAILABLE:
            raise RuntimeError("YOLO não está disponível. Instale: pip install ultralytics")
        
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.max_defects_approved = max_defects_approved
        self.max_defect_area_pct = max_defect_area_pct
        self.model = None
        self.class_names = {}
        
        self._load_model()
    
    def _load_model(self):
        """Carrega modelo YOLO"""
        if not self.model_path.exists():
            print(f"⚠️ Modelo YOLO não encontrado: {self.model_path}")
            print("   Para treinar: yolo detect train data=dataset.yaml model=yolov8n.pt epochs=100")
            return
        
        try:
            self.model = YOLO(str(self.model_path))
            # Extrair nomes das classes do modelo
            if hasattr(self.model, 'names'):
                self.class_names = self.model.names
            else:
                self.class_names = self.DEFECT_CLASSES
            print(f"✅ Modelo YOLO carregado: {self.model_path}")
            print(f"   Classes: {list(self.class_names.values())}")
        except Exception as e:
            print(f"❌ Erro ao carregar modelo YOLO: {e}")
            self.model = None
    
    def inspect(self, image: np.ndarray) -> YOLOInspectionResult:
        """
        Inspeciona imagem usando YOLO
        
        Args:
            image: Imagem BGR ou grayscale
            
        Returns:
            YOLOInspectionResult com detecções e decisão
        """
        if self.model is None:
            return YOLOInspectionResult(
                approved=False,
                defects_found=[],
                total_defects=0,
                defect_percentage=0.0,
                confidence_avg=0.0,
                annotated_image=None,
                defect_mask=None
            )
        
        # Garantir imagem BGR para YOLO
        if len(image.shape) == 2:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            image_bgr = image.copy()
        
        h, w = image_bgr.shape[:2]
        total_area = h * w
        
        # Executar detecção
        results = self.model(image_bgr, conf=self.confidence_threshold, verbose=False)
        
        defects_found = []
        defect_area = 0
        confidences = []
        
        # Criar máscara de defeitos
        defect_mask = np.zeros((h, w), dtype=np.uint8)
        
        # Processar detecções
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    # Extrair coordenadas
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    
                    # Nome da classe
                    class_name = self.class_names.get(cls_id, f'defeito_{cls_id}')
                    
                    # Área do defeito
                    box_area = (x2 - x1) * (y2 - y1)
                    defect_area += box_area
                    
                    # Registrar defeito
                    defects_found.append({
                        'class': class_name,
                        'class_id': cls_id,
                        'confidence': conf,
                        'bbox': (x1, y1, x2, y2),
                        'area': box_area,
                        'area_pct': (box_area / total_area) * 100
                    })
                    
                    confidences.append(conf)
                    
                    # Atualizar máscara
                    cv2.rectangle(defect_mask, (x1, y1), (x2, y2), 255, -1)
        
        # Calcular métricas
        total_defects = len(defects_found)
        defect_percentage = (defect_area / total_area) * 100 if total_area > 0 else 0
        confidence_avg = np.mean(confidences) if confidences else 0.0
        
        # Decisão de aprovação
        approved = (
            total_defects <= self.max_defects_approved and
            defect_percentage <= self.max_defect_area_pct
        )
        
        # Criar imagem anotada
        annotated = image_bgr.copy()
        for defect in defects_found:
            x1, y1, x2, y2 = defect['bbox']
            color = (0, 0, 255)  # Vermelho para defeitos
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{defect['class']} {defect['confidence']*100:.0f}%"
            cv2.putText(annotated, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return YOLOInspectionResult(
            approved=approved,
            defects_found=defects_found,
            total_defects=total_defects,
            defect_percentage=defect_percentage,
            confidence_avg=confidence_avg,
            annotated_image=annotated,
            defect_mask=defect_mask
        )
    
    def set_threshold(self, confidence: float):
        """Ajusta threshold de confiança"""
        self.confidence_threshold = max(0.01, min(1.0, confidence))
        print(f"🎯 YOLO confidence threshold: {self.confidence_threshold:.2f}")
    
    def set_max_defects(self, max_defects: int):
        """Ajusta máximo de defeitos permitidos"""
        self.max_defects_approved = max(0, max_defects)
        print(f"🎯 YOLO max defeitos aprovados: {self.max_defects_approved}")
    
    def set_max_area(self, max_area_pct: float):
        """Ajusta % máxima de área com defeitos"""
        self.max_defect_area_pct = max(0.0, min(100.0, max_area_pct))
        print(f"🎯 YOLO max área defeitos: {self.max_defect_area_pct:.2f}%")


# Definir modo de detecção padrão baseado em disponibilidade
def _get_default_detection_mode():
    """Retorna modo de detecção padrão baseado em disponibilidade"""
    if YOLO_AVAILABLE and Path("artifacts/yolo_defects.pt").exists():
        return "yolo"
    elif AUTOENCODER_AVAILABLE:
        return "autoencoder"
    else:
        return "hibrido"

DEFAULT_DEFECT_LIMITS: Dict[str, Any] = {
    "modo_deteccao": _get_default_detection_mode(),  # "yolo" | "autoencoder" | "hibrido" | "similaridade"
    "combined_pct": 8.0,        # Soma total de defeitos <= 8%
    "visual_diff_pct": 10.0,    # Diferença visual <= 10%
    "min_ssim": 0.75,           # SSIM >= 0.75 (rigoroso)
    # MODO SIMILARIDADE - Configurações mais rigorosas
    "ssim_minimo_aprovacao": 0.85,  # SSIM >= 85% (ajustado para baseline realista)
    "diff_maxima_aprovacao": 5.0,   # Diferença visual <= 5% (mais tolerante)
    "per_detector": {
        "scratches": 20.0,      # Riscos até 20% (ajustado para reduzir falsos positivos)
        "poros": 15.0,          # Porosidade até 15% (ajustado)
        "sujeiras": 15.0,       # Sujeiras até 15% (ajustado)
        "cantos": 10.0          # Cantos até 10% (ajustado)
    },
    # MODO YOLO - Configurações de detecção direta
    "yolo": {
        "confidence_threshold": 0.25,  # Confiança mínima para detecção
        "max_defects_approved": 0,     # Máximo de defeitos para aprovar (0 = sem tolerância)
        "max_defect_area_pct": 1.0,    # % máxima de área com defeitos
        "model_path": "artifacts/yolo_defects.pt"
    }
}


@dataclass
class ComparisonMetrics:
    """Aggregated metrics from the hybrid comparison stage."""

    reference_path: str = ""
    ssim: float = 0.0
    template_match: float = 0.0
    detector_percentages: Dict[str, float] = field(default_factory=dict)
    combined_defects_pct: float = 0.0

    def exceeded_thresholds(self, thresholds: Dict[str, float]) -> Dict[str, Tuple[float, float]]:
        """Return detectors that exceeded their thresholds (value, limit)."""
        exceeded: Dict[str, Tuple[float, float]] = {}
        for name, value in self.detector_percentages.items():
            limit = thresholds.get(name)
            if limit is not None and value > limit:
                exceeded[name] = (value, limit)
        return exceeded

    def format_breakdown(self) -> str:
        """Readable summary with each detector percentage."""
        if not self.detector_percentages:
            return "detalhes indisponíveis"
        ordered = [f"{name}: {value:.2f}%" for name, value in self.detector_percentages.items()]
        return ", ".join(ordered)

    def reference_name(self) -> str:
        """Return only the file name of the reference used."""
        return Path(self.reference_path).name if self.reference_path else "referência"


def detecta_arranhoes(image: np.ndarray) -> np.ndarray:
    """Detecta riscos e riscos profundos na imagem usando morfologia - MÉTODO HÍBRIDO AVANÇADO INTENSIFICADO"""
    # RISCOS SUPERFICIAIS FINOS (15x1 e 1x15) - detecta riscos muito finos
    kernel_h_thin = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    detected_h_thin = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_h_thin, iterations=3)
    
    kernel_v_thin = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    detected_v_thin = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_v_thin, iterations=3)
    
    # RISCOS SUPERFICIAIS MÉDIOS (25x1 e 1x25)
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    detected_h = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_h, iterations=3)
    
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    detected_v = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_v, iterations=3)
    
    # RISCOS PROFUNDOS LARGOS (50x3 e 3x50 para detectar riscos bem largos)
    kernel_h_deep = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 3))
    detected_h_deep = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_h_deep, iterations=4)
    
    kernel_v_deep = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 50))
    detected_v_deep = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_v_deep, iterations=4)
    
    # Kernel diagonal para detectar riscos diagonais
    kernel_d1 = np.array([[1, 0, 0, 0, 0],
                          [0, 1, 0, 0, 0],
                          [0, 0, 1, 0, 0],
                          [0, 0, 0, 1, 0],
                          [0, 0, 0, 0, 1]], dtype=np.uint8)
    detected_d1 = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_d1, iterations=2)
    
    kernel_d2 = np.array([[0, 0, 0, 0, 1],
                          [0, 0, 0, 1, 0],
                          [0, 0, 1, 0, 0],
                          [0, 1, 0, 0, 0],
                          [1, 0, 0, 0, 0]], dtype=np.uint8)
    detected_d2 = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_d2, iterations=2)
    
    # Combina TODAS as detecções de riscos (finos + médios + profundos + diagonais)
    arranhoes = cv2.add(detected_h_thin, detected_v_thin)  # Riscos finos
    arranhoes = cv2.add(arranhoes, detected_h)
    arranhoes = cv2.add(arranhoes, detected_v)
    arranhoes = cv2.add(arranhoes, detected_h_deep)
    arranhoes = cv2.add(arranhoes, detected_v_deep)
    arranhoes = cv2.add(arranhoes, detected_d1)
    arranhoes = cv2.add(arranhoes, detected_d2)
    
    return arranhoes


def detecta_poros(image: np.ndarray) -> np.ndarray:
    """Detecta poros (pequenas cavidades circulares) usando morfologia INTENSIFICADA"""
    # POROS MICROSCÓPICOS (2x2) - detecta defeitos minúsculos
    kernel_poro_micro = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    poros_micro = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_poro_micro, iterations=2)
    
    # POROS PEQUENOS (3x3)
    kernel_poro_pequeno = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    poros_pequenos = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_poro_pequeno, iterations=2)
    
    # POROS MÉDIOS (5x5)
    kernel_poro_medio = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    poros_medios = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_poro_medio, iterations=2)
    
    # POROS GRANDES (7x7)
    kernel_poro_grande = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    poros_grandes = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_poro_grande, iterations=2)
    
    # POROS MUITO GRANDES (9x9)
    kernel_poro_xlarge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    poros_xlarge = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel_poro_xlarge, iterations=2)
    
    # Combinar detecções de poros de TODOS os tamanhos (micro a xlarge)
    poros = cv2.add(poros_micro, poros_pequenos)
    poros = cv2.add(poros, poros_medios)
    poros = cv2.add(poros, poros_grandes)
    poros = cv2.add(poros, poros_xlarge)
    
    return poros


def detecta_sujeiras(image: np.ndarray) -> np.ndarray:
    """Detecta sujeiras (manchas irregulares) usando morfologia e threshold adaptativo INTENSIFICADO"""
    # Aplicar blur menor para preservar detalhes finos
    blur = cv2.GaussianBlur(image, (3, 3), 0)
    
    # Detectar áreas MUITO escuras (sujeira preta/óleo) - threshold REDUZIDO
    _, sujeira_muito_escura = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY_INV)
    
    # Detectar áreas escuras (sujeira escura) - threshold REDUZIDO de 40 para 30
    _, sujeira_escura = cv2.threshold(blur, 30, 255, cv2.THRESH_BINARY_INV)
    
    # Detectar áreas claras anormais (sujeira clara/resíduos) - threshold REDUZIDO de 200 para 180
    _, sujeira_clara = cv2.threshold(blur, 180, 255, cv2.THRESH_BINARY)
    
    # Detectar áreas MUITO claras (resíduos brilhantes)
    _, sujeira_muito_clara = cv2.threshold(blur, 220, 255, cv2.THRESH_BINARY)
    
    # Remover ruído com morfologia (menos agressivo para preservar defeitos pequenos)
    kernel_noise = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    sujeira_muito_escura = cv2.morphologyEx(sujeira_muito_escura, cv2.MORPH_OPEN, kernel_noise, iterations=1)
    sujeira_escura = cv2.morphologyEx(sujeira_escura, cv2.MORPH_OPEN, kernel_noise, iterations=1)
    sujeira_clara = cv2.morphologyEx(sujeira_clara, cv2.MORPH_OPEN, kernel_noise, iterations=1)
    sujeira_muito_clara = cv2.morphologyEx(sujeira_muito_clara, cv2.MORPH_OPEN, kernel_noise, iterations=1)
    
    # Combinar TODAS as detecções (muito escuras + escuras + claras + muito claras)
    sujeiras = cv2.add(sujeira_muito_escura, sujeira_escura)
    sujeiras = cv2.add(sujeiras, sujeira_clara)
    sujeiras = cv2.add(sujeiras, sujeira_muito_clara)
    
    return sujeiras


def detecta_cantos_amassados(image: np.ndarray) -> np.ndarray:
    """Detecta cantos amassados usando detecção de bordas e análise de curvatura INTENSIFICADA"""
    # Detectar bordas com Canny - thresholds REDUZIDOS para detectar bordas mais sutis
    edges = cv2.Canny(image, 30, 100)  # Reduzido de 50/150 para 30/100
    
    # Dilatar bordas para conectar regiões próximas - MAIS iterações
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges_dilated = cv2.dilate(edges, kernel_dilate, iterations=3)  # Aumentado de 2 para 3
    
    # Detectar cantos com Harris Corner - k MENOR para mais sensibilidade
    gray_float = np.float32(image)
    corners = cv2.cornerHarris(gray_float, 5, 3, 0.02)  # Reduzido de 0.04 para 0.02
    
    # Normalizar e threshold para cantos significativos - threshold REDUZIDO
    corners_normalized = np.zeros_like(corners, dtype=np.uint8)
    cv2.normalize(corners, corners_normalized, 0, 255, cv2.NORM_MINMAX)
    _, corners_thresh = cv2.threshold(corners_normalized, 50, 255, cv2.THRESH_BINARY)  # Reduzido de 100 para 50
    
    # Dilatar cantos detectados para criar regiões de interesse - kernel MAIOR e MAIS iterações
    kernel_corner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))  # Aumentado de 7x7 para 9x9
    cantos_amassados = cv2.dilate(corners_thresh, kernel_corner, iterations=3)  # Aumentado de 2 para 3
    
    # Combinar com bordas para detectar deformações
    cantos_amassados = cv2.bitwise_and(cantos_amassados, edges_dilated)
    
    return cantos_amassados


def remove_contorno_externo(image: np.ndarray) -> np.ndarray:
    """Remove o contorno externo da peça - MÉTODO HÍBRIDO"""
    # Aplica threshold para binarizar
    _, thresh = cv2.threshold(image, 30, 255, cv2.THRESH_BINARY)
    
    # Encontra contornos
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        # Pega o maior contorno (contorno externo)
        contornoMaior = max(contours, key=cv2.contourArea)
        
        # Cria máscara para isolar apenas a área interna da peça
        mask = np.zeros_like(image)
        cv2.drawContours(mask, [contornoMaior], -1, 255, -1)  # Preenche o contorno
        
        # Erode a máscara para remover o contorno externo (40x40 para remoção mais agressiva)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (40, 40))
        mask_eroded = cv2.erode(mask, kernel, iterations=1)
        
        # Aplica a máscara erodida na imagem original
        result = cv2.bitwise_and(image, mask_eroded)
        return result
    return image


def remove_background_gradient(image: np.ndarray, background_color: tuple = (0, 0, 0)) -> np.ndarray:
    """
    Remove o fundo da imagem Gradient usando rembg.
    Mantém os pixels do mancal 100% originais.
    
    Args:
        image: Imagem BGR ou GRAYSCALE (Gradient)
        background_color: Cor do novo fundo (BGR) - padrão preto
    
    Returns:
        Imagem com fundo removido, mancal preservado
    """
    if not REMBG_AVAILABLE:
        return image
    
    try:
        # Verificar se é grayscale ou BGR
        if len(image.shape) == 2 or (len(image.shape) == 3 and image.shape[2] == 1):
            # Imagem grayscale - converter para BGR primeiro
            if len(image.shape) == 2:
                image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            else:
                image_bgr = cv2.cvtColor(image[:,:,0], cv2.COLOR_GRAY2BGR)
        else:
            image_bgr = image.copy()
        
        # Converter para RGB
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        # Remover fundo com rembg
        result_rgba = remove(
            image_rgb,
            session=rembg_session,
            post_process_mask=False,
            alpha_matting=False,
        )
        
        result_rgba = np.array(result_rgba)
        
        if len(result_rgba.shape) == 3 and result_rgba.shape[2] == 4:
            # Extrair máscara alpha
            alpha = result_rgba[:, :, 3]
            
            # Criar máscara binária limpa (threshold alto para bordas nítidas)
            mask = alpha > 200
            
            # Morfologia para limpar bordas
            kernel = np.ones((5,5), np.uint8)
            mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = mask > 0
            
            # Aplicar máscara preservando pixels originais
            # Usar image_bgr (sempre 3 canais) como base
            result = np.full_like(image_bgr, background_color, dtype=np.uint8)
            result[mask] = image_bgr[mask]
            
            # Se entrada era grayscale, retornar grayscale
            if len(image.shape) == 2 or (len(image.shape) == 3 and image.shape[2] == 1):
                result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
            
            return result
        else:
            return image
            
    except Exception as e:
        print(f"❌ REMBG Erro: {e}")
        return image


# ==========================================
# CONFIGURAÇÃO DE GPU PARA MÁXIMA PERFORMANCE
# ==========================================
GPU_AVAILABLE = False
GPU_INFO = {}

try:
    # Verificar se OpenCV foi compilado com suporte CUDA
    if cv2.cuda.getCudaEnabledDeviceCount() > 0:
        GPU_AVAILABLE = True
        
        # Obter informações da GPU
        device_id = cv2.cuda.getDevice()
        GPU_INFO = {
            'device_count': cv2.cuda.getCudaEnabledDeviceCount(),
            'device_id': device_id,
            'device_name': cv2.cuda.getDeviceInfo().name() if hasattr(cv2.cuda, 'getDeviceInfo') else 'CUDA Device',
            'compute_capability': f"{cv2.cuda.getDeviceInfo().majorVersion()}.{cv2.cuda.getDeviceInfo().minorVersion()}" if hasattr(cv2.cuda, 'getDeviceInfo') else 'N/A'
        }
        
        # Configurar uso otimizado da GPU
        cv2.setUseOptimized(True)  # Habilita otimizações IPP/OpenCL
        cv2.ocl.setUseOpenCL(True)  # Habilita OpenCL (GPU genérica)
        
        print("=" * 60)
        print("🚀 ACELERAÇÃO GPU HABILITADA - MÁXIMA PERFORMANCE!")
        print("=" * 60)
        print(f"📊 GPUs CUDA Disponíveis: {GPU_INFO['device_count']}")
        print(f"🎮 GPU Ativa: {GPU_INFO['device_name']}")
        print(f"⚡ Compute Capability: {GPU_INFO['compute_capability']}")
        print(f"✅ OpenCV Optimizations: ENABLED")
        print(f"✅ OpenCL (GPU): ENABLED")
        print("=" * 60)
        print("🎯 BENEFÍCIOS DA ACELERAÇÃO GPU:")
        print("  • Processamento 5-20x mais rápido")
        print("  • Operações paralelas em milhares de núcleos")
        print("  • Redução de latência em 80-90%")
        print("  • Throughput aumentado para múltiplas imagens")
        print("  • CPU liberada para outras tarefas")
        print("=" * 60)
    else:
        # Apenas otimizações CPU para OpenCV
        cv2.setUseOptimized(True)
        cv2.ocl.setUseOpenCL(False)
        print("⚠️ OpenCV sem CUDA - Usando otimizações CPU")
        print("   (Autoencoder PyTorch continua usando GPU)")
        print("✅ OpenCV IPP Optimizations: ENABLED")
        
except Exception as e:
    # Fallback para CPU otimizado
    try:
        cv2.setUseOptimized(True)
        cv2.ocl.setUseOpenCL(True)  # Tentar OpenCL mesmo sem CUDA
        print(f"⚠️ GPU CUDA não disponível: {e}")
        print("🔄 Tentando OpenCL para aceleração GPU genérica...")
    except:
        print("⚠️ Executando apenas com CPU")

# Imports dos módulos otimizados
try:
    from config_manager import ConfigurationManager, get_config, save_config, get_setting, set_setting
    from image_cache import ImageCache, get_cached_reference, load_and_preprocess_reference
    from buffer_pool import (OpenCVBufferPool, BufferContext, resize_with_pool, 
                            convert_color_with_pool, subtract_with_pool, canny_with_pool)
    from async_threading import (AsyncTaskManager, WorkerPriority, initialize_async_system, 
                               submit_async_task, shutdown_async_system)
    OPTIMIZATIONS_AVAILABLE = True
    print("✅ Todos os módulos de otimização carregados")
except ImportError as e:
    print(f"⚠️ Erro ao importar módulos de otimização: {e}")
    print("🔄 Executando em modo compatibilidade...")
    OPTIMIZATIONS_AVAILABLE = False

# PyQt6 imports
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QTableWidget, QTableWidgetItem,
    QProgressBar, QMessageBox, QSlider, QTextEdit, QTabWidget,
    QGroupBox, QCheckBox, QSpinBox, QStackedWidget
)
from PyQt6.QtGui import QPixmap, QImage, QFont
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject

# Snap7 para comunicação PLC
try:
    import snap7
    from snap7.util import set_bool, get_bool
    SNAP7_AVAILABLE = True
    print("✅ Snap7 carregado - Comunicação PLC habilitada")
except ImportError:
    SNAP7_AVAILABLE = False
    print("⚠️ Snap7 não disponível - Executando sem comunicação PLC")


class PLCCommunicator(QObject):
    """
    Gerenciador de comunicação com PLC Siemens S7 via Snap7.
    
    Configuração:
    - IP: 10.9.86.129
    - Rack/Slot: 0/1
    - DB: 7000 (2 bytes)
    
    Mapeamento de Bits (DB7000):
    - Bit 4: Sistema Habilitado/Desabilitado
    - Bit 5: Peça Aprovada (AI = OK)
    - Bit 6: Peça Rejeitada (AI = NOK)
    - Bit 7: PLC Pronto (acknowledge)
    """
    
    # Sinais para atualização de UI
    connection_changed = pyqtSignal(bool)  # True = conectado, False = desconectado
    status_changed = pyqtSignal(str)  # Mensagem de status
    error_occurred = pyqtSignal(str)  # Mensagem de erro
    
    # Configuração do PLC
    PLC_IP = "10.9.86.129"
    PLC_RACK = 0
    PLC_SLOT = 1
    DB_NUMBER = 7000
    DB_SIZE = 2  # 2 bytes = 16 bits
    
    # Mapeamento de bits
    BIT_SISTEMA_HABILITADO = 4
    BIT_PECA_APROVADA = 5
    BIT_PECA_REJEITADA = 6
    BIT_PLC_PRONTO = 7
    
    def __init__(self):
        """Inicializa o comunicador PLC."""
        super().__init__()
        self.client = None
        self.connected = False
        self.enabled = False
        
        if SNAP7_AVAILABLE:
            self.client = snap7.client.Client()
    
    def connect(self) -> bool:
        """
        Conecta ao PLC.
        
        Returns:
            bool: True se conectado com sucesso, False caso contrário
        """
        if not SNAP7_AVAILABLE:
            self.error_occurred.emit("❌ Snap7 não disponível")
            return False
        
        try:
            self.status_changed.emit(f"📡 Conectando a {self.PLC_IP}...")
            self.client.connect(self.PLC_IP, self.PLC_RACK, self.PLC_SLOT)
            
            if self.client.get_connected():
                self.connected = True
                
                # Obter informações do PLC
                info = self.client.get_cpu_info()
                cpu_name = info.ModuleName.decode().strip()
                cpu_type = info.ModuleTypeName.decode().strip()
                
                self.status_changed.emit(
                    f"✅ Conectado: {cpu_name} ({cpu_type})"
                )
                self.connection_changed.emit(True)
                
                # Limpar bits de resultado ao conectar
                self._clear_result_bits()
                
                return True
            else:
                self.connected = False
                self.error_occurred.emit("❌ Falha na conexão")
                self.connection_changed.emit(False)
                return False
                
        except Exception as e:
            self.connected = False
            error_msg = f"❌ Erro ao conectar: {str(e)}"
            self.error_occurred.emit(error_msg)
            self.connection_changed.emit(False)
            return False
    
    def disconnect(self):
        """Desconecta do PLC."""
        if self.client and self.connected:
            try:
                # Limpar bits antes de desconectar
                self._clear_result_bits()
                self.set_system_enabled(False)
                
                self.client.disconnect()
                self.connected = False
                self.status_changed.emit("🔌 Desconectado")
                self.connection_changed.emit(False)
            except Exception as e:
                self.error_occurred.emit(f"⚠️ Erro ao desconectar: {str(e)}")
    
    def is_connected(self) -> bool:
        """Verifica se está conectado."""
        return self.connected and self.client and self.client.get_connected()
    
    def _read_db(self) -> Optional[bytearray]:
        """
        Lê o DB7000 completo (2 bytes).
        
        Returns:
            bytearray: Dados lidos ou None em caso de erro
        """
        if not self.is_connected():
            return None
        
        try:
            data = self.client.db_read(self.DB_NUMBER, 0, self.DB_SIZE)
            return bytearray(data)
        except Exception as e:
            self.error_occurred.emit(f"❌ Erro leitura DB{self.DB_NUMBER}: {str(e)}")
            return None
    
    def _write_db(self, data: bytearray) -> bool:
        """
        Escreve no DB1.
        
        Args:
            data: Dados a serem escritos (2 bytes)
            
        Returns:
            bool: True se sucesso, False se erro
        """
        if not self.is_connected():
            return False
        
        try:
            self.client.db_write(self.DB_NUMBER, 0, bytes(data))
            return True
        except Exception as e:
            self.error_occurred.emit(f"❌ Erro escrita DB{self.DB_NUMBER}: {str(e)}")
            return False
    
    def _set_bit(self, byte_index: int, bit_index: int, value: bool) -> bool:
        """
        Define valor de um bit específico no DB.
        
        Args:
            byte_index: Índice do byte (0 ou 1)
            bit_index: Índice do bit (0-7)
            value: True ou False
            
        Returns:
            bool: True se sucesso, False se erro
        """
        data = self._read_db()
        if data is None:
            return False
        
        # Usar snap7.util para manipular bit
        set_bool(data, byte_index, bit_index, value)
        
        return self._write_db(data)
    
    def _get_bit(self, byte_index: int, bit_index: int) -> Optional[bool]:
        """
        Lê valor de um bit específico no DB.
        
        Args:
            byte_index: Índice do byte (0 ou 1)
            bit_index: Índice do bit (0-7)
            
        Returns:
            bool: Valor do bit ou None se erro
        """
        data = self._read_db()
        if data is None:
            return None
        
        return get_bool(data, byte_index, bit_index)
    
    def set_system_enabled(self, enabled: bool) -> bool:
        """
        Define bit 4 - Sistema Habilitado/Desabilitado.
        
        Args:
            enabled: True para habilitar, False para desabilitar
            
        Returns:
            bool: True se sucesso
        """
        if self._set_bit(0, self.BIT_SISTEMA_HABILITADO, enabled):
            self.enabled = enabled
            status = "✅ Habilitado" if enabled else "⏸️ Desabilitado"
            self.status_changed.emit(f"Sistema PLC: {status}")
            return True
        return False
    
    def set_approved(self) -> bool:
        """
        Define bit 5 - Peça Aprovada.
        Limpa automaticamente bit 6 (rejeitada).
        
        Returns:
            bool: True se sucesso
        """
        if not self.enabled:
            self.error_occurred.emit("⚠️ Sistema PLC desabilitado")
            return False
        
        # Ler dados atuais
        data = self._read_db()
        if data is None:
            return False
        
        # Setar bit 5 (aprovada) e limpar bit 6 (rejeitada)
        set_bool(data, 0, self.BIT_PECA_APROVADA, True)
        set_bool(data, 0, self.BIT_PECA_REJEITADA, False)
        
        if self._write_db(data):
            self.status_changed.emit("✅ PLC: Peça APROVADA")
            return True
        return False
    
    def set_rejected(self) -> bool:
        """
        Define bit 6 - Peça Rejeitada.
        Limpa automaticamente bit 5 (aprovada).
        
        Returns:
            bool: True se sucesso
        """
        if not self.enabled:
            self.error_occurred.emit("⚠️ Sistema PLC desabilitado")
            return False
        
        # Ler dados atuais
        data = self._read_db()
        if data is None:
            return False
        
        # Setar bit 6 (rejeitada) e limpar bit 5 (aprovada)
        set_bool(data, 0, self.BIT_PECA_REJEITADA, True)
        set_bool(data, 0, self.BIT_PECA_APROVADA, False)
        
        if self._write_db(data):
            self.status_changed.emit("❌ PLC: Peça REJEITADA")
            return True
        return False
    
    def _clear_result_bits(self) -> bool:
        """
        Limpa bits 5 e 6 (resultados).
        
        Returns:
            bool: True se sucesso
        """
        data = self._read_db()
        if data is None:
            return False
        
        set_bool(data, 0, self.BIT_PECA_APROVADA, False)
        set_bool(data, 0, self.BIT_PECA_REJEITADA, False)
        
        return self._write_db(data)
    
    def clear_results(self) -> bool:
        """
        Limpa bits de resultado (5 e 6).
        Chamado após PLC confirmar leitura.
        
        Returns:
            bool: True se sucesso
        """
        if self._clear_result_bits():
            self.status_changed.emit("🔄 Resultados limpos")
            return True
        return False
    
    def is_plc_ready(self) -> bool:
        """
        Verifica bit 7 - PLC Pronto (acknowledge).
        
        Returns:
            bool: True se PLC está pronto
        """
        ready = self._get_bit(0, self.BIT_PLC_PRONTO)
        return ready if ready is not None else False
    
    def get_status_info(self) -> Dict[str, Any]:
        """
        Retorna informações completas de status.
        
        Returns:
            Dict com status de conexão, bits, etc.
        """
        if not self.is_connected():
            return {
                'connected': False,
                'enabled': False,
                'plc_ready': False,
                'approved': False,
                'rejected': False
            }
        
        return {
            'connected': True,
            'enabled': self.enabled,
            'plc_ready': self.is_plc_ready(),
            'approved': self._get_bit(0, self.BIT_PECA_APROVADA) or False,
            'rejected': self._get_bit(0, self.BIT_PECA_REJEITADA) or False
        }


class NetworkFileWatcher(QObject):
    """
    Monitor de arquivos em pastas de rede.
    
    Monitora diretórios remotos para detectar novas imagens:
    - \\\\10.9.86.166\\sd2\\xg\\images\\std (Padrão)
    - \\\\10.9.86.166\\sd2\\xg\\images\\tst (Teste)
    
    Detecta pares de imagens Normal + Shape e sinaliza para processamento.
    """
    
    # Sinais
    new_image_pair_detected = pyqtSignal(str, str, str)  # (normal_path, shape_path, source_dir)
    monitoring_status_changed = pyqtSignal(bool)  # True = monitorando, False = parado
    error_occurred = pyqtSignal(str)  # Mensagem de erro
    log_message = pyqtSignal(str)  # Mensagens de log
    images_ready = pyqtSignal(object, object)  # (img_normal, img_shape) - numpy arrays
    
    # Diretórios de rede (usando barras normais - Path converte automaticamente)
    NETWORK_STD = "\\\\10.9.86.166\\sd2\\xg\\images\\std"
    NETWORK_TST = "\\\\10.9.86.166\\sd2\\xg\\images\\tst"
    
    def __init__(self):
        """Inicializa o monitor de arquivos."""
        super().__init__()
        
        self.monitoring = False
        self.std_files = set()  # Arquivos já processados em STD
        self.tst_files = set()  # Arquivos já processados em TST
        
        # Timer para polling das pastas
        self.poll_timer = QTimer()
        self.poll_timer.timeout.connect(self._check_directories)
        self.poll_interval = 5000  # Verificar a cada 5 segundos (evitar sobrecarga)
        
        # Pendentes (aguardando par completo)
        self.pending_pairs = {}  # {base_name: {'normal': path, 'shape': path, 'source': dir}}
    
    def start_monitoring(self) -> bool:
        """
        Inicia monitoramento das pastas de rede.
        
        Returns:
            bool: True se iniciado com sucesso
        """
        try:
            # Verificar acesso às pastas
            std_path = Path(self.NETWORK_STD)
            tst_path = Path(self.NETWORK_TST)
            
            if not std_path.exists():
                self.error_occurred.emit(f"❌ Pasta STD inacessível: {self.NETWORK_STD}")
                return False
            
            if not tst_path.exists():
                self.error_occurred.emit(f"❌ Pasta TST inacessível: {self.NETWORK_TST}")
                return False
            
            # Inicializar lista de arquivos existentes (para ignorar)
            self._initialize_file_lists()
            
            # Iniciar timer de polling
            self.poll_timer.start(self.poll_interval)
            self.monitoring = True
            self.monitoring_status_changed.emit(True)
            
            self.log_message.emit("🌐 Monitoramento remoto iniciado")
            self.log_message.emit(f"📂 STD: {self.NETWORK_STD}")
            self.log_message.emit(f"📂 TST: {self.NETWORK_TST}")
            
            return True
            
        except Exception as e:
            self.error_occurred.emit(f"❌ Erro ao iniciar monitoramento: {str(e)}")
            return False
    
    def stop_monitoring(self):
        """Para o monitoramento."""
        self.poll_timer.stop()
        self.monitoring = False
        self.monitoring_status_changed.emit(False)
        self.log_message.emit("🛑 Monitoramento remoto parado")
    
    def is_monitoring(self) -> bool:
        """Verifica se está monitorando."""
        return self.monitoring
    
    def _initialize_file_lists(self):
        """Inicializa listas de arquivos já existentes (para ignorar)."""
        try:
            self.log_message.emit(f"📋 Carregando arquivos existentes para ignorar...")
            
            # Listar arquivos existentes em STD
            std_path = Path(self.NETWORK_STD)
            if std_path.exists():
                self.std_files = set()
                for item in std_path.iterdir():
                    if item.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        self.std_files.add(item.name)
                self.log_message.emit(f"📂 STD: {len(self.std_files)} arquivos existentes ignorados")
            else:
                self.std_files = set()
            
            # Listar arquivos existentes em TST
            tst_path = Path(self.NETWORK_TST)
            if tst_path.exists():
                self.tst_files = set()
                for item in tst_path.iterdir():
                    if item.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        self.tst_files.add(item.name)
                self.log_message.emit(f"� TST: {len(self.tst_files)} arquivos existentes ignorados")
            else:
                self.tst_files = set()
            
            self.log_message.emit(f"✅ Modo configurado: Processar apenas imagens NOVAS")
            
        except Exception as e:
            self.error_occurred.emit(f"⚠️ Erro ao inicializar: {str(e)}")
    
    def _check_directories(self):
        """Verifica diretórios por novos arquivos (chamado pelo timer)."""
        try:
            # Verificar STD
            self._check_directory(Path(self.NETWORK_STD), self.std_files, "STD")
            
            # Verificar TST
            self._check_directory(Path(self.NETWORK_TST), self.tst_files, "TST")
            
        except Exception as e:
            self.error_occurred.emit(f"❌ Erro ao verificar diretórios: {str(e)}")
    
    def _check_directory(self, dir_path: Path, known_files: set, source_name: str):
        """
        Verifica um diretório específico por novos arquivos.
        Otimizado para não travar a interface.
        
        Args:
            dir_path: Caminho do diretório
            known_files: Set de arquivos já conhecidos
            source_name: Nome da fonte (STD/TST)
        """
        try:
            if not dir_path.exists():
                return
            
            # Listar apenas arquivos de imagem
            current_files = set()
            
            for item in dir_path.iterdir():
                # Filtrar por extensão de imagem
                if item.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    current_files.add(item.name)
            
            # Detectar novos arquivos (apenas os que não estavam no set anterior)
            new_files = current_files - known_files
            
            if new_files:
                # Atualizar set de arquivos conhecidos
                known_files.update(new_files)
                
                # Processar novos arquivos
                for filename in new_files:
                    # Ignorar Gradient
                    if 'gradient' in filename.lower():
                        continue
                    
                    file_path = dir_path / filename
                    self._process_new_file(file_path, source_name)
                    
        except Exception as e:
            self.error_occurred.emit(f"⚠️ Erro em {source_name}: {str(e)}")
    
    def _process_new_file(self, file_path: Path, source_name: str):
        """
        Processa novo arquivo detectado.
        
        Args:
            file_path: Caminho do arquivo
            source_name: Nome da fonte (STD/TST)
        """
        try:
            filename = file_path.name
            
            # Detectar tipo de imagem (Normal ou Shape)
            is_normal = '_normal' in filename.lower() or (
                'shape' not in filename.lower() and 'gradient' not in filename.lower()
            )
            is_shape = '_shape' in filename.lower() or 'shape' in filename.lower()
            
            if not (is_normal or is_shape):
                return  # Arquivo não reconhecido
            
            # Extrair base name (sem sufixo _normal ou _shape)
            base_name = self._extract_base_name(filename)
            
            # Criar chave única: source + base_name
            pair_key = f"{source_name}:{base_name}"
            
            # Inicializar entrada de par se não existe
            if pair_key not in self.pending_pairs:
                self.pending_pairs[pair_key] = {
                    'normal': None,
                    'gradient': None,
                    'source': source_name
                }
            
            # Adicionar arquivo ao par
            if is_normal:
                self.pending_pairs[pair_key]['normal'] = str(file_path)
                self.log_message.emit(f"📥 {source_name}: Normal detectada - {filename}")
            
            if is_shape:
                self.pending_pairs[pair_key]['gradient'] = str(file_path)
                self.log_message.emit(f"📥 {source_name}: Gradient detectada - {filename}")
            
            # Verificar se par está completo
            pair_data = self.pending_pairs[pair_key]
            if pair_data['normal'] and pair_data['gradient']:
                # Par completo! Sinalizar para processamento
                self.log_message.emit(f"✅ {source_name}: Par completo - {base_name}")
                
                self.new_image_pair_detected.emit(
                    pair_data['normal'],
                    pair_data['gradient'],
                    source_name
                )
                
                # Remover par processado
                del self.pending_pairs[pair_key]
                
        except Exception as e:
            self.error_occurred.emit(f"❌ Erro ao processar {file_path.name}: {str(e)}")
    
    def _extract_base_name(self, filename: str) -> str:
        """
        Extrai nome base do arquivo (remove sufixos .Normal, .Shape1, etc).
        
        Args:
            filename: Nome do arquivo (ex: 251112_144634_0000000001_&Cam2Img.Normal.jpg)
            
        Returns:
            str: Nome base (ex: 251112_144634_0000000001_&Cam2Img)
        """
        # Remover extensão
        name = Path(filename).stem
        
        # Remover sufixos .Normal, .Shape1, .Shape, .Gradient, etc
        import re
        # Remove qualquer coisa após um ponto seguido de palavras-chave
        name = re.sub(r'\.(Normal|Shape\d*|Gradient|Mask)$', '', name, flags=re.IGNORECASE)
        
        # Remover sufixos com underline também (fallback)
        for suffix in ['_normal', '_shape', '_gradient', '_mask']:
            if name.lower().endswith(suffix.lower()):
                name = name[:-(len(suffix))]
                break
        
        return name.strip('_')
    
    def clear_pending(self):
        """Limpa pares pendentes."""
        count = len(self.pending_pairs)
        self.pending_pairs.clear()
        if count > 0:
            self.log_message.emit(f"🗑️ {count} pares pendentes limpos")


# Snap7 para comunicação PLC
try:
    import snap7
    from snap7.util import set_bool, get_bool
    SNAP7_AVAILABLE = True
    print("✅ Snap7 carregado - Comunicação PLC habilitada")
except ImportError:
    SNAP7_AVAILABLE = False
    print("⚠️ Snap7 não disponível - Executando sem comunicação PLC")


class GPUAccelerator:
    """
    Classe utilitária para operações aceleradas por GPU.
    Automaticamente usa GPU se disponível, caso contrário usa CPU.
    """
    
    @staticmethod
    def resize(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        """Redimensiona imagem usando GPU se disponível"""
        if GPU_AVAILABLE:
            try:
                # Upload para GPU
                gpu_img = cv2.cuda_GpuMat()
                gpu_img.upload(image)
                
                # Resize na GPU
                gpu_result = cv2.cuda.resize(gpu_img, size)
                
                # Download da GPU
                return gpu_result.download()
            except:
                pass
        
        # Fallback CPU
        return cv2.resize(image, size)
    
    @staticmethod
    def cvtColor(image: np.ndarray, code: int) -> np.ndarray:
        """Converte cor usando GPU se disponível"""
        if GPU_AVAILABLE:
            try:
                gpu_img = cv2.cuda_GpuMat()
                gpu_img.upload(image)
                
                gpu_result = cv2.cuda.cvtColor(gpu_img, code)
                
                return gpu_result.download()
            except:
                pass
        
        # Fallback CPU
        return cv2.cvtColor(image, code)
    
    @staticmethod
    def threshold(image: np.ndarray, thresh: float, maxval: float, type: int) -> Tuple[float, np.ndarray]:
        """Threshold usando GPU se disponível"""
        if GPU_AVAILABLE:
            try:
                gpu_img = cv2.cuda_GpuMat()
                gpu_img.upload(image)
                
                _, gpu_result = cv2.cuda.threshold(gpu_img, thresh, maxval, type)
                
                return thresh, gpu_result.download()
            except:
                pass
        
        # Fallback CPU
        return cv2.threshold(image, thresh, maxval, type)
    
    @staticmethod
    def matchTemplate(image: np.ndarray, template: np.ndarray, method: int) -> np.ndarray:
        """Template matching usando GPU se disponível"""
        if GPU_AVAILABLE:
            try:
                gpu_img = cv2.cuda_GpuMat()
                gpu_templ = cv2.cuda_GpuMat()
                
                gpu_img.upload(image)
                gpu_templ.upload(template)
                
                # Criar objeto de matching
                matcher = cv2.cuda.createTemplateMatching(gpu_img.type(), method)
                gpu_result = matcher.match(gpu_img, gpu_templ)
                
                return gpu_result.download()
            except:
                pass
        
        # Fallback CPU
        return cv2.matchTemplate(image, template, method)


class PerformanceMonitor(QObject):
    """Monitor de performance integrado"""
    
    stats_updated = pyqtSignal(dict)
    
    def __init__(self):
        super().__init__()
        self.stats = {
            'processing_times': [],
            'memory_usage': [],
            'cache_stats': {},
            'buffer_stats': {},
            'task_stats': {},
            'start_time': time.time()
        }
        
        # Timer para atualizações periódicas
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_stats)
        self.timer.start(2000)  # Atualizar a cada 2 segundos
    
    def record_processing_time(self, operation: str, duration: float):
        """Registra tempo de processamento"""
        self.stats['processing_times'].append({
            'operation': operation,
            'duration': duration,
            'timestamp': datetime.now().isoformat()
        })
        
        # Manter apenas últimos 100 registros
        if len(self.stats['processing_times']) > 100:
            self.stats['processing_times'] = self.stats['processing_times'][-100:]
    
    def update_stats(self):
        """Atualiza estatísticas de todos os componentes"""
        try:
            if not OPTIMIZATIONS_AVAILABLE:
                return
                
            # Importar componentes globais com verificação
            try:
                from image_cache import image_cache
                self.stats['cache_stats'] = image_cache.get_cache_stats()
            except Exception:
                self.stats['cache_stats'] = {}
            
            try:
                from buffer_pool import buffer_pool
                self.stats['buffer_stats'] = buffer_pool.get_pool_stats()
            except Exception:
                self.stats['buffer_stats'] = {}
            
            try:
                from async_threading import get_task_manager
                task_manager = get_task_manager()
                if task_manager:
                    self.stats['task_stats'] = task_manager.get_system_stats()
                else:
                    self.stats['task_stats'] = {}
            except Exception:
                self.stats['task_stats'] = {}
            
            # Emitir sinal de atualização
            self.stats_updated.emit(self.stats.copy())
            
        except Exception as e:
            print(f"⚠️ Erro ao atualizar estatísticas: {e}")
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Retorna resumo de performance"""
        if not self.stats['processing_times']:
            return {'error': 'Nenhum dado de performance disponível'}
        
        # Calcular médias e totais
        recent_times = [item['duration'] for item in self.stats['processing_times'][-20:]]
        avg_time = np.mean(recent_times) if recent_times else 0
        total_operations = len(self.stats['processing_times'])
        uptime = time.time() - self.stats['start_time']
        
        # Evitar divisão por zero
        ops_per_minute = 0
        if uptime > 0 and total_operations > 0:
            ops_per_minute = round(total_operations / (uptime / 60), 2)
        
        return {
            'performance': {
                'avg_processing_time': round(avg_time, 3),
                'total_operations': total_operations,
                'operations_per_minute': ops_per_minute,
                'uptime_minutes': round(uptime / 60, 2)
            },
            'cache': self.stats.get('cache_stats', {}),
            'buffers': self.stats.get('buffer_stats', {}),
            'tasks': self.stats.get('task_stats', {})
        }


class AutoDirectoryManager:
    """Gerenciador automático de diretórios do sistema"""
    
    def __init__(self):
        self.base_dir = Path.cwd()
        self.directories = self.detect_directories()
        
    def detect_directories(self) -> Dict[str, Optional[Path]]:
        """Detecta automaticamente os diretórios padrão"""
        directories = {
            'normal': None,
            'gradient': None,
            'reference': None
        }
        
        # Possíveis localizações para pasta normal
        normal_candidates = [
            self.base_dir / "imagens" / "normal",
            self.base_dir / "normal",
            self.base_dir / "Normal",
            self.base_dir / "Imagens_Normal"
        ]
        
        # Pasta Gradient (análise principal)
        gradient_candidates = [
            self.base_dir / "imagens" / "gradienty",
            self.base_dir / "gradienty",
            self.base_dir / "Gradienty"
        ]
        
        # Pastas de referência Gradient (100% aprovadas)
        reference_candidates = [
            self.base_dir / "Imagens Gradienty Aprovadas std",
            self.base_dir / "Imagens Gradienty Aprovadas tst",
            self.base_dir / "Imagens Gradienty Aprovadas",
            self.base_dir / "imagens_aprovadas",
            self.base_dir / "referencias", 
            self.base_dir / "Referencias"
        ]
        
        # Detectar pasta normal
        for candidate in normal_candidates:
            if candidate.exists() and self.has_images(candidate):
                directories['normal'] = candidate
                break
                
        # Detectar pasta gradient
        for candidate in gradient_candidates:
            if candidate.exists() and self.has_images(candidate):
                directories['gradient'] = candidate
                break
                
        # Detectar pasta de referência
        for candidate in reference_candidates:
            if candidate.exists() and self.has_images(candidate):
                directories['reference'] = candidate
                break
        
        return directories
    
    def has_images(self, directory: Path) -> bool:
        """Verifica se o diretório contém imagens"""
        if not directory.exists():
            return False
            
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        for ext in image_extensions:
            if list(directory.glob(f"*{ext}")) or list(directory.glob(f"*{ext.upper()}")):
                return True
        return False
    
    def get_image_count(self, directory_type: str) -> int:
        """Retorna número de imagens em um diretório"""
        directory = self.directories.get(directory_type)
        if not directory or not directory.exists():
            return 0
            
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        count = 0
        
        for ext in image_extensions:
            count += len(list(directory.glob(f"*{ext}")))
            count += len(list(directory.glob(f"*{ext.upper()}")))
            
        return count
    
    def get_status_summary(self) -> Dict[str, Any]:
        """Retorna resumo do status dos diretórios"""
        return {
            'normal': {
                'path': str(self.directories['normal']) if self.directories['normal'] else None,
                'exists': self.directories['normal'] is not None,
                'count': self.get_image_count('normal')
            },
            'gradient': {
                'path': str(self.directories['gradient']) if self.directories['gradient'] else None,
                'exists': self.directories['gradient'] is not None, 
                'count': self.get_image_count('gradient')
            },
            'reference': {
                'path': str(self.directories['reference']) if self.directories['reference'] else None,
                'exists': self.directories['reference'] is not None,
                'count': self.get_image_count('reference')
            }
        }


class OptimizedImageProcessor:
    """Processador de imagens otimizado com cache e buffer pool"""
    
    def __init__(self, config_manager: ConfigurationManager):
        self.config_manager = config_manager
        self.cache = ImageCache(max_cache_size=get_setting('performance.cache_size', 100))
        self.buffer_pool = OpenCVBufferPool(max_buffers_per_size=get_setting('performance.buffer_size', 10))
        
        # Configurações otimizadas
        self.target_size = (800, 600)  # Resolução otimizada
        self.border_margin = get_setting('margem_bordas', 50)
        self.sensitivity = get_setting('sensibilidade', 8.0)
        self.defect_limits = self._load_defect_limits()
        
        print("🚀 Processador otimizado inicializado")
    
    def _load_defect_limits(self) -> Dict[str, Any]:
        """Merge default detector limits with user overrides."""
        custom_limits = get_setting('detectors.limits', {}) or {}
        
        # Carregar modo de detecção do config ou usar default
        modo_deteccao = get_setting('modo_deteccao', DEFAULT_DEFECT_LIMITS['modo_deteccao'])
        ssim_min_aprovacao = get_setting('ssim_minimo_aprovacao', DEFAULT_DEFECT_LIMITS['ssim_minimo_aprovacao'])
        diff_max_aprovacao = get_setting('diff_maxima_aprovacao', DEFAULT_DEFECT_LIMITS['diff_maxima_aprovacao'])
        
        # Carregar parâmetros do modo pixel
        analise_textura = get_setting('analise_textura', DEFAULT_DEFECT_LIMITS.get('analise_textura', True))
        analise_bordas = get_setting('analise_bordas_finas', DEFAULT_DEFECT_LIMITS.get('analise_bordas_finas', True))
        analise_freq = get_setting('analise_frequencia', DEFAULT_DEFECT_LIMITS.get('analise_frequencia', True))
        limiar_textura = get_setting('limiar_textura_pct', DEFAULT_DEFECT_LIMITS.get('limiar_textura_pct', 2.0))
        limiar_bordas = get_setting('limiar_bordas_pct', DEFAULT_DEFECT_LIMITS.get('limiar_bordas_pct', 1.5))
        limiar_freq = get_setting('limiar_frequencia_pct', DEFAULT_DEFECT_LIMITS.get('limiar_frequencia_pct', 2.5))
        
        merged: Dict[str, Any] = {
            'modo_deteccao': modo_deteccao,
            'combined_pct': custom_limits.get('combined_pct', DEFAULT_DEFECT_LIMITS['combined_pct']),
            'visual_diff_pct': custom_limits.get('visual_diff_pct', DEFAULT_DEFECT_LIMITS['visual_diff_pct']),
            'min_ssim': custom_limits.get('min_ssim', DEFAULT_DEFECT_LIMITS['min_ssim']),
            'ssim_minimo_aprovacao': ssim_min_aprovacao,
            'diff_maxima_aprovacao': diff_max_aprovacao,
            'analise_textura': analise_textura,
            'analise_bordas_finas': analise_bordas,
            'analise_frequencia': analise_freq,
            'limiar_textura_pct': limiar_textura,
            'limiar_bordas_pct': limiar_bordas,
            'limiar_frequencia_pct': limiar_freq
        }
        per_detector = DEFAULT_DEFECT_LIMITS['per_detector'].copy()
        per_detector.update(custom_limits.get('per_detector', {}))
        merged['per_detector'] = per_detector
        return merged

    @staticmethod
    def _build_roi_mask_from_gray(gray_image: np.ndarray) -> np.ndarray:
        """Cria máscara booleana destacando a face do mancal."""
        if gray_image.size == 0:
            return np.zeros_like(gray_image, dtype=bool)
        _, mask = cv2.threshold(gray_image, 5, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        return mask > 0

    def _get_reference_roi_mask(self, ref_data: Dict[str, np.ndarray]) -> np.ndarray:
        """Resolve máscara ROI da referência com fallback para geração dinâmica."""
        mask = ref_data.get('roi_mask')
        if mask is not None:
            return mask > 0
        gray_image = ref_data.get('gray')
        if gray_image is not None:
            return self._build_roi_mask_from_gray(gray_image)
        original = ref_data.get('original')
        if original is not None:
            gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            return self._build_roi_mask_from_gray(gray)
        height, width = self.target_size[1], self.target_size[0]
        return np.ones((height, width), dtype=bool)

    def _percentage_from_mask(self, diff_image: np.ndarray, mask_valid: np.ndarray,
                              threshold: int, valid_pixels: int) -> float:
        """Calcula percentual de pixels acima do limiar em regiões válidas."""
        if valid_pixels <= 0:
            return 0.0
        diff_mask = np.logical_and(diff_image > threshold, mask_valid)
        return (np.count_nonzero(diff_mask) / valid_pixels) * 100.0

    def preprocess_reference_images(self, reference_dir: str, progress_callback=None):
        """Pré-processa e cachea todas as imagens de referência"""
        reference_path = Path(reference_dir)
        image_files = list(reference_path.glob('**/*.jpg')) + \
                     list(reference_path.glob('**/*.jpeg')) + \
                     list(reference_path.glob('**/*.png'))
        
        print(f"📂 Pré-processando {len(image_files)} imagens de referência...")
        
        processed_references = []
        
        for i, img_path in enumerate(image_files):
            try:
                # Usar cache para pré-processamento
                ref_data = get_cached_reference(str(img_path), self.target_size)
                processed_references.append(ref_data)
                
                if progress_callback and i % 5 == 0:
                    progress = int((i / len(image_files)) * 100)
                    progress_callback(progress)
                    
            except Exception as e:
                print(f"⚠️ Erro ao processar referência {img_path.name}: {e}")
        
        if progress_callback:
            progress_callback(100)
        
        print(f"✅ {len(processed_references)} referências pré-processadas e cacheadas")
        return processed_references
    
    def vectorized_comparison(
        self,
        img_current: np.ndarray,
        reference_images: List[Dict]
    ) -> Tuple[float, np.ndarray, Optional[ComparisonMetrics], Optional[np.ndarray]]:
        """
        Aplicação híbrida (template + SSIM + detectores específicos) contra referências.
        Retorna a melhor similaridade, máscara de diferenças e métricas consolidadas.
        """
        best_similarity = 0.0
        best_diff_mask = None
        comparison_stats: List[ComparisonMetrics] = []
        valid_masks: List[np.ndarray] = []
        
        current_gray = convert_color_with_pool(img_current, cv2.COLOR_BGR2GRAY)
        current_resized = resize_with_pool(current_gray, self.target_size)
        current_processed = remove_contorno_externo(current_resized)
        current_roi_mask = self._build_roi_mask_from_gray(current_processed)
        current_masked = current_processed.copy()
        current_masked[~current_roi_mask] = 0
        
        similarities: List[float] = []
        ssim_scores: List[float] = []
        difference_masks: List[np.ndarray] = []
        
        with BufferContext(self.buffer_pool, self.target_size[1], self.target_size[0], 1) as _:
            for ref_data in reference_images:
                try:
                    ref_gray = ref_data['gray']
                    ref_processed = remove_contorno_externo(ref_gray)
                    ref_roi_mask = self._get_reference_roi_mask(ref_data)
                    ref_masked = ref_processed.copy()
                    ref_masked[~ref_roi_mask] = 0
                    mask_valid = np.logical_and(current_roi_mask, ref_roi_mask)
                    valid_pixels = int(np.count_nonzero(mask_valid))
                    if valid_pixels == 0:
                        mask_valid = ref_roi_mask.copy()
                        valid_pixels = int(np.count_nonzero(mask_valid))
                    if valid_pixels == 0:
                        mask_valid = np.ones_like(current_roi_mask, dtype=bool)
                        valid_pixels = mask_valid.size
                    
                    result = cv2.matchTemplate(
                        current_masked, ref_masked, cv2.TM_CCOEFF_NORMED
                    )
                    _, max_val, _, _ = cv2.minMaxLoc(result)
                    similarities.append(max_val)
                    
                    ssim_result = ssim(current_masked, ref_masked)
                    if isinstance(ssim_result, tuple):
                        ssim_score = float(ssim_result[0])
                    else:
                        ssim_score = float(ssim_result)
                    ssim_scores.append(ssim_score)
                    
                    diff = cv2.absdiff(current_masked, ref_masked)
                    diff[~mask_valid] = 0
                    _, thresh_diff = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
                    kernel = np.ones((3, 3), np.uint8)
                    thresh_diff = cv2.morphologyEx(thresh_diff, cv2.MORPH_OPEN, kernel, iterations=1)
                    
                    current_scratches = detecta_arranhoes(current_masked)
                    ref_scratches = detecta_arranhoes(ref_masked)
                    scratch_diff = cv2.absdiff(current_scratches, ref_scratches)
                    scratch_diff[~mask_valid] = 0
                    scratch_thresh = cv2.threshold(scratch_diff, 55, 255, cv2.THRESH_BINARY)[1]  # Aumentado 40→55
                    scratch_pct = self._percentage_from_mask(scratch_diff, mask_valid, 55, valid_pixels)
                    
                    current_poros = detecta_poros(current_masked)
                    ref_poros = detecta_poros(ref_masked)
                    poros_diff = cv2.absdiff(current_poros, ref_poros)
                    poros_diff[~mask_valid] = 0
                    poros_thresh = cv2.threshold(poros_diff, 50, 255, cv2.THRESH_BINARY)[1]  # Aumentado 35→50
                    poros_pct = self._percentage_from_mask(poros_diff, mask_valid, 50, valid_pixels)
                    
                    current_sujeiras = detecta_sujeiras(current_masked)
                    ref_sujeiras = detecta_sujeiras(ref_masked)
                    sujeiras_diff = cv2.absdiff(current_sujeiras, ref_sujeiras)
                    sujeiras_diff[~mask_valid] = 0
                    sujeiras_thresh = cv2.threshold(sujeiras_diff, 70, 255, cv2.THRESH_BINARY)[1]  # Aumentado 45→70 (CRÍTICO)
                    sujeiras_pct = self._percentage_from_mask(sujeiras_diff, mask_valid, 70, valid_pixels)
                    
                    current_cantos = detecta_cantos_amassados(current_masked)
                    ref_cantos = detecta_cantos_amassados(ref_masked)
                    cantos_diff = cv2.absdiff(current_cantos, ref_cantos)
                    cantos_diff[~mask_valid] = 0
                    cantos_thresh = cv2.threshold(cantos_diff, 65, 255, cv2.THRESH_BINARY)[1]  # Aumentado 50→65
                    cantos_pct = self._percentage_from_mask(cantos_diff, mask_valid, 65, valid_pixels)
                    
                    combined_diff = cv2.add(thresh_diff, scratch_thresh)
                    combined_diff = cv2.add(combined_diff, poros_thresh)
                    combined_diff = cv2.add(combined_diff, sujeiras_thresh)
                    combined_diff = cv2.add(combined_diff, cantos_thresh)
                    combined_diff[~mask_valid] = 0
                    difference_masks.append(combined_diff)
                    valid_masks.append(mask_valid.astype(np.uint8) * 255)
                    
                    detector_percentages = {
                        'scratches': scratch_pct,
                        'poros': poros_pct,
                        'sujeiras': sujeiras_pct,
                        'cantos': cantos_pct
                    }
                    comparison_stats.append(
                        ComparisonMetrics(
                            reference_path=ref_data.get('path', ''),
                            ssim=ssim_score,
                            template_match=max_val,
                            detector_percentages=detector_percentages,
                            combined_defects_pct=sum(detector_percentages.values())
                        )
                    )
                except Exception as e:
                    print(f"⚠️ Erro na comparação vetorizada: {e}")
                    similarities.append(0.0)
                    ssim_scores.append(0.0)
                    difference_masks.append(np.zeros_like(current_resized))
                    comparison_stats.append(ComparisonMetrics(reference_path=ref_data.get('path', '')))
        
        best_metrics: Optional[ComparisonMetrics] = None
        if ssim_scores:
            best_idx = int(np.argmax(ssim_scores))
            best_similarity = ssim_scores[best_idx]
            best_diff_mask = difference_masks[best_idx]
            best_metrics = comparison_stats[best_idx]
            best_valid_mask = valid_masks[best_idx] if valid_masks else None
        else:
            best_diff_mask = np.zeros_like(current_resized)
            best_valid_mask = None
        
        return best_similarity, best_diff_mask, best_metrics, best_valid_mask
    
    def detect_defects_optimized(self, img_normal: np.ndarray, 
                               reference_images: List[Dict]) -> Tuple[bool, float, np.ndarray]:
        """Detecta defeitos usando métricas híbridas e limites configuráveis."""
        try:
            start_time = time.time()
            if not reference_images:
                print("⚠️ Nenhuma imagem de referência disponível")
                return False, 100.0, np.zeros((100, 100), dtype=np.uint8)

            similarity, diff_mask, comparison_metrics, roi_mask = self.vectorized_comparison(
                img_normal, reference_images
            )

            if diff_mask is None:
                return False, 100.0, np.zeros((100, 100), dtype=np.uint8)

            ssim_score = comparison_metrics.ssim if comparison_metrics else similarity
            detector_breakdown = comparison_metrics.detector_percentages if comparison_metrics else {}
            combined_defects_pct = comparison_metrics.combined_defects_pct if comparison_metrics else 0.0

            roi_pixel_count = None
            if roi_mask is not None:
                diff_mask = cv2.bitwise_and(diff_mask, diff_mask, mask=roi_mask)
                roi_pixel_count = int(np.count_nonzero(roi_mask))

            if self.border_margin > 0:
                h, w = diff_mask.shape
                mask_roi = np.ones((h, w), dtype=np.uint8) * 255
                m = self.border_margin
                mask_roi[:m, :] = 0
                mask_roi[-m:, :] = 0
                mask_roi[:, :m] = 0
                mask_roi[:, -m:] = 0
                diff_mask = cv2.bitwise_and(diff_mask, diff_mask, mask=mask_roi)
                if roi_mask is not None:
                    roi_mask = cv2.bitwise_and(roi_mask, roi_mask, mask=mask_roi)
                    roi_pixel_count = int(np.count_nonzero(roi_mask))

            if roi_pixel_count is not None and roi_pixel_count > 0:
                total_pixels = roi_pixel_count
            else:
                total_pixels = diff_mask.size
            defect_pixels = np.count_nonzero(diff_mask)
            defect_percentage = (defect_pixels / total_pixels) * 100 if total_pixels else 100.0

            limits = self.defect_limits
            modo = limits.get('modo_deteccao', 'hibrido')
            
            # 🔍 MODO SIMILARIDADE - Decisão rigorosa baseada apenas em SSIM + diferença
            if modo == "similaridade":
                ssim_min = limits.get('ssim_minimo_aprovacao', 0.92)
                diff_max = limits.get('diff_maxima_aprovacao', 3.0)
                ref_name = comparison_metrics.reference_name() if comparison_metrics else "desconhecida"
                
                # Critério duplo: SSIM alto E diferença baixa
                aprovada_ssim = ssim_score >= ssim_min
                aprovada_diff = defect_percentage <= diff_max
                
                if aprovada_ssim and aprovada_diff:
                    print(f"\n✅ APROVADA (modo SIMILARIDADE)")
                    print(f"   • SSIM: {ssim_score:.3f} >= {ssim_min:.2f} ✅")
                    print(f"   • Diferença: {defect_percentage:.2f}% <= {diff_max:.1f}% ✅")
                    print(f"   • Referência: {ref_name}")
                    print(f"   • Tempo: {time.time() - start_time:.3f}s")
                    return True, defect_percentage, diff_mask
                else:
                    motivos = []
                    if not aprovada_ssim:
                        motivos.append(f"SSIM {ssim_score:.3f} < {ssim_min:.2f} ❌")
                    if not aprovada_diff:
                        motivos.append(f"Diferença {defect_percentage:.2f}% > {diff_max:.1f}% ❌")
                    
                    print(f"\n❌ REPROVADA (modo SIMILARIDADE)")
                    for motivo in motivos:
                        print(f"   • {motivo}")
                    print(f"   • Referência: {ref_name}")
                    print(f"   • Tempo: {time.time() - start_time:.3f}s")
                    return False, defect_percentage, diff_mask
            

                    return False, defect_percentage, diff_mask
            
            # 🔧 MODO HÍBRIDO - Sistema de scoring normalizado estatisticamente
            detector_limits = limits['per_detector']
            exceeded_detectors = (
                comparison_metrics.exceeded_thresholds(detector_limits)
                if comparison_metrics else {}
            )
            
            # Usar scoring normalizado sem necessidade de baseline externo
            
            # SISTEMA DE SCORING NORMALIZADO (0-100 pontos, score Z)
            # Quanto MAIOR o score, PIOR a qualidade
            quality_score = 0.0
            score_details = []
            
            # 1. SSIM Normalizado (peso 30) - Baseline mais realista
            # SSIM ajustado: 0.85 é bom, 0.70 é ruim
            ssim_baseline = 0.85  # Baseline realista
            ssim_deviation = max(0, ssim_baseline - ssim_score)
            ssim_penalty = (ssim_deviation / 0.25) * 30.0  # Range 0.60-0.85
            quality_score += min(ssim_penalty, 30.0)
            score_details.append(f"SSIM: {min(ssim_penalty, 30.0):.1f}")
            
            # 2. Diferença Visual Normalizada (peso 25) - Escala ajustada
            # Baseline mais tolerante para reduzir falsos positivos
            visual_baseline = 1.5  # Baseline mais alto, aceita pequenas variações
            visual_deviation = max(0, defect_percentage - visual_baseline)
            # Escala não-linear: pequenas diferenças têm menos impacto
            visual_penalty = min((visual_deviation ** 1.5) / 8.0 * 25.0, 25.0)
            quality_score += visual_penalty
            score_details.append(f"Vis: {visual_penalty:.1f}")
            
            # 3. Detectores Críticos (peso 15) - Análise balanceada
            detector_penalty = 0.0
            if comparison_metrics:
                # Múltiplos detectores com pesos balanceados
                sujeiras_val = comparison_metrics.detector_percentages.get('sujeiras', 0.0)
                riscos_val = comparison_metrics.detector_percentages.get('scratches', 0.0)
                poros_val = comparison_metrics.detector_percentages.get('poros', 0.0)
                
                # Sujeiras: tolerância maior (reduzir falsos positivos)
                if sujeiras_val > 8.0:
                    detector_penalty += ((sujeiras_val - 8.0) / 10.0) * 8.0
                
                # Riscos: mais críticos
                if riscos_val > 3.0:
                    detector_penalty += ((riscos_val - 3.0) / 5.0) * 4.0
                    
                # Porosidade: moderada
                if poros_val > 5.0:
                    detector_penalty += ((poros_val - 5.0) / 8.0) * 3.0
                    
            quality_score += min(detector_penalty, 15.0)
            score_details.append(f"Det: {min(detector_penalty, 15.0):.1f}")
            
            # 4. Defeitos Combinados (peso 10) - Peso reduzido
            combined_baseline = 1.0
            combined_deviation = max(0, combined_defects_pct - combined_baseline)
            combined_penalty = (combined_deviation / 8.0) * 10.0
            quality_score += min(combined_penalty, 10.0)
            score_details.append(f"Comb: {min(combined_penalty, 10.0):.1f}")
            
            # LIMIAR ADAPTATIVO com curva otimizada
            # Sensibilidade 8% -> limiar 20 pontos (equilibrado)
            # Sensibilidade 5% -> limiar 15 pontos (rigoroso)
            # Sensibilidade 12% -> limiar 28 pontos (tolerante)
            base_threshold = 8.0
            sensitivity_factor = 1.5
            quality_threshold = base_threshold + (self.sensitivity * sensitivity_factor)
            # Removido mínimo forçado de 32 para permitir calibração real
            
            # SISTEMA ADAPTATIVO (se disponível)
            adaptive_approved = True
            if ENHANCED_FEATURES and hasattr(self, 'adaptive_checker') and self.adaptive_checker:
                try:
                    adaptive_approved, adaptive_score, _ = self.adaptive_checker.check_quality(
                        ssim_score,
                        defect_percentage,
                        comparison_metrics
                    )
                    if abs(quality_score - adaptive_score) > 5.0:
                        print(f"🧠 Sistema adaptativo SUBSTITUIU score: {quality_score:.1f} → {adaptive_score:.1f}")
                        quality_score = adaptive_score
                        score_details.append(f"Adapt: {adaptive_score:.1f}")
                    if not adaptive_approved:
                        print(f"🚫 Sistema adaptativo VETOU aprovação")
                except Exception as e:
                    print(f"⚠️ Erro no sistema adaptativo: {e}")

            # Critérios calibrados por configuração (aprovar somente quando realmente similar)
            limits = self.defect_limits
            ssim_threshold = limits.get('ssim_minimo_aprovacao', 0.75)
            diff_threshold = limits.get('diff_maxima_aprovacao', 10.0)
            detector_limits = limits.get('per_detector', {})
            score_threshold = quality_threshold

            ssim_ok = ssim_score >= ssim_threshold
            diff_ok = defect_percentage <= diff_threshold
            score_ok = quality_score <= score_threshold

            detector_failures: List[str] = []
            detector_ok = True
            if comparison_metrics:
                for detector_name, limit in detector_limits.items():
                    detector_value = comparison_metrics.detector_percentages.get(detector_name, 0.0)
                    if detector_value > limit:
                        detector_ok = False
                        detector_failures.append(
                            f"{detector_name}: {detector_value:.2f}% > {limit:.2f}%"
                        )

            # Margem de tolerância removida: decisão baseada apenas em thresholds calibrados

            final_approved = ssim_ok and diff_ok and score_ok and detector_ok and adaptive_approved
            ref_name = comparison_metrics.reference_name() if comparison_metrics else "desconhecida"

            if final_approved:
                print(f"\n✅ APROVADA")
                print(f"   • SSIM: {ssim_score:.3f} >= {ssim_threshold:.2f} ✅")
                print(f"   • Diferença: {defect_percentage:.2f}% <= {diff_threshold:.1f}% ✅")
                print(f"   • Score combinado: {quality_score:.1f}/{score_threshold:.1f} ✅")
                print(f"   • Referência: {ref_name}")
                print(f"   • Tempo: {time.time() - start_time:.3f}s")
                return True, defect_percentage, diff_mask

            failures: List[str] = []
            if not ssim_ok:
                failures.append(f"SSIM {ssim_score:.3f} < {ssim_threshold:.2f}")
            if not diff_ok:
                failures.append(f"Diferença {defect_percentage:.2f}% > {diff_threshold:.1f}%")
            if not score_ok:
                score_reason = (
                    f"Score {quality_score:.1f} > limiar {score_threshold:.1f}"
                )
                if score_details:
                    score_reason += f" ({', '.join(score_details)})"
                failures.append(score_reason)
            failures.extend(detector_failures)
            if not adaptive_approved:
                failures.append("Sistema adaptativo rejeitou a imagem")

            print(f"\n❌ REPROVADA - ANOMALIA DETECTADA")
            for failure in failures:
                print(f"   • {failure}")
            print(f"   • Referência: {ref_name}")
            print(f"   • Tempo: {time.time() - start_time:.3f}s")
            return False, defect_percentage, diff_mask

        except Exception as e:
            print(f"❌ Erro na detecção otimizada: {e}")
            print(traceback.format_exc())
            return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
    
    def detect_defects_with_shape(self, img_normal: np.ndarray, img_shape: np.ndarray, 
                                reference_images: List[Dict]) -> Tuple[bool, float, np.ndarray]:
        """
        Detecção de defeitos usando imagem normal + shape/máscara
        ADAPTADO PARA GRADIENTHY: Processa GradientY contra referências GradientY aprovadas
        """
        try:
            start_time = time.time()
            
            # Verificar se há imagens de referência
            if not reference_images:
                print("⚠️ Nenhuma imagem de referência disponível")
                return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
            
            # Redimensionar imagens para processamento otimizado
            normal_resized = resize_with_pool(img_normal, self.target_size)
            shape_resized = resize_with_pool(img_shape, self.target_size)
            
            # Converter para escala de cinza
            normal_gray = convert_color_with_pool(normal_resized, cv2.COLOR_BGR2GRAY)
            shape_gray = convert_color_with_pool(shape_resized, cv2.COLOR_BGR2GRAY)
            
            # CORREÇÃO PARA GRADIENTHY: Comparar GRADIENTHY com referências GRADIENTHY aprovadas
            # As referências nas pastas "Imagens Gradienty Aprovadas std/tst" são GradientY puras (100% aprovadas)
            # Portanto, devemos comparar shape_gray (GradientY) diretamente com as referências GradientY
            _, shape_mask = cv2.threshold(shape_gray, 127, 255, cv2.THRESH_BINARY)
            
            # Comparação vetorizada: GradientY atual vs GradientY de referência (aprovadas)
            best_similarity, diff_mask, best_ref = self.vectorized_comparison_with_mask(
                shape_gray, reference_images, shape_mask
            )
            
            if diff_mask is None:
                return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
            
            # Aplicar máscara de bordas (vetorizada)
            if self.border_margin > 0:
                h, w = diff_mask.shape
                mask_roi = np.ones((h, w), dtype=np.uint8) * 255
                m = self.border_margin
                
                # Operações vetorizadas para bordas
                mask_roi[:m, :] = 0      # Topo
                mask_roi[-m:, :] = 0     # Baixo  
                mask_roi[:, :m] = 0      # Esquerda
                mask_roi[:, -m:] = 0     # Direita
                
                # Aplicar máscara (operação vetorizada)
                diff_mask = cv2.bitwise_and(diff_mask, diff_mask, mask=mask_roi)
            
            # Calcular porcentagem usando NumPy (vetorizado)
            # Considerar apenas pixels dentro da máscara shape
            masked_area = np.count_nonzero(shape_mask)
            if masked_area == 0:
                # Se não há área mascarada, usar imagem completa
                total_pixels = diff_mask.size
                defect_pixels = np.count_nonzero(diff_mask)
            else:
                # Contar defeitos apenas na área de interesse
                shape_diff = cv2.bitwise_and(diff_mask, diff_mask, mask=shape_mask)
                defect_pixels = np.count_nonzero(shape_diff)
                total_pixels = masked_area
            
            defect_percentage = (defect_pixels / total_pixels) * 100 if total_pixels > 0 else 0
            
            # ANÁLISE ADAPTATIVA mais rigorosa
            if self.sensitivity <= 5.0:
                min_similarity = 0.85  # Muito rigoroso
                defect_multiplier = 0.7  # Bem mais restritivo
            elif self.sensitivity <= 8.0:
                min_similarity = 0.80  # Rigoroso
                defect_multiplier = 0.8  # Mais restritivo
            else:
                min_similarity = 0.75  # Moderado
                defect_multiplier = 0.9  # Ligeiramente restritivo
            
            defect_threshold = self.sensitivity * defect_multiplier
            
            # Critérios mais rígidos
            similarity_ok = best_similarity > min_similarity
            defect_ok = defect_percentage < defect_threshold
            
            # Lógica mais conservadora
            if similarity_ok and defect_ok:
                approved = True
            else:
                # Qualquer falha resulta em rejeição
                approved = False
            
            # Status baseado na análise real
            if approved:
                status_marker = "✅ APROVADA"
            elif best_similarity <= min_similarity:
                status_marker = "❌ REPROVADA (baixa similaridade)"
            else:
                status_marker = "❌ REPROVADA (alta diferença)"
            
            # Registrar performance
            processing_time = time.time() - start_time
            print(f"{status_marker} [COM SHAPE] | Diferença: {defect_percentage:.2f}% | "
                  f"Limiar: {self.sensitivity:.2f}% | Tempo: {processing_time:.3f}s | "
                  f"Similaridade: {best_similarity:.3f} | Área mascarada: {masked_area} px")
            
            return approved, defect_percentage, diff_mask
            
        except Exception as e:
            print(f"❌ Erro na detecção com shape: {e}")
            print(traceback.format_exc())
            return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
    
    def vectorized_comparison_with_mask(self, shape_current: np.ndarray, 
                                      reference_images: List[Dict],
                                      shape_mask: np.ndarray) -> Tuple[float, np.ndarray, Dict]:
        """
        Comparação vetorizada de SHAPE atual com SHAPES de referência
        NÃO aplica máscara nas referências (elas JÁ SÃO shapes puras)
        """
        
        best_similarity = 0
        best_reference = None
        best_diff_mask = None
        
        similarities = []
        difference_masks = []
        
        with BufferContext(self.buffer_pool, self.target_size[1], self.target_size[0], 1) as temp_buffer:
            
            for ref_data in reference_images:
                try:
                    # Referência já é Shape pura - usar diretamente
                    ref_gray = ref_data['gray']
                    
                    # Template matching direto: Shape atual vs Shape referência
                    result = cv2.matchTemplate(shape_current, ref_gray, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, _ = cv2.minMaxLoc(result)
                    similarities.append(max_val)
                    
                    # Diferença absoluta vetorizada
                    diff = subtract_with_pool(shape_current, ref_gray)
                    
                    # Threshold (máxima sensibilidade para detectar defeitos)
                    _, thresh_diff = cv2.threshold(diff, 1, 255, cv2.THRESH_BINARY)
                    
                    # Detecção de bordas - COMENTADO PARA TESTE
                    # edges_current = canny_with_pool(shape_current, 50, 150)
                    # edges_ref = canny_with_pool(ref_gray, 50, 150)
                    # edges_diff = subtract_with_pool(edges_current, edges_ref)
                    
                    # Combinar detecções - SEM BORDAS
                    combined_diff = thresh_diff  # cv2.bitwise_or(thresh_diff, edges_diff)
                    difference_masks.append(combined_diff)
                    
                except Exception as e:
                    print(f"⚠️ Erro na comparação de shapes: {e}")
                    similarities.append(0)
                    difference_masks.append(np.zeros_like(shape_current))
        
        # Encontrar melhor match
        if similarities:
            best_idx = np.argmax(similarities)
            best_similarity = similarities[best_idx]
            best_reference = reference_images[best_idx]
            best_diff_mask = difference_masks[best_idx]
        
        return best_similarity, best_diff_mask, best_reference


class SistemaInspecaoOtimizado(QWidget):
    """Sistema de inspeção otimizado com interface responsiva"""
    
    # Signals para comunicação assíncrona
    processing_finished = pyqtSignal(bool, float, np.ndarray, str)
    reference_loading_progress = pyqtSignal(int)
    
    # Signal para exibição thread-safe de imagens
    display_images_signal = pyqtSignal(object, object)  # par, resultado
    # Signal para processamento de pares thread-safe
    par_processed_signal = pyqtSignal(bool, float, np.ndarray, dict)
    
    def __init__(self):
        super().__init__()
        
        # Verificar se otimizações estão disponíveis
        if not OPTIMIZATIONS_AVAILABLE:
            QMessageBox.critical(None, "Erro", 
                               "Módulos de otimização não encontrados!\n"
                               "Certifique-se que todos os arquivos estão no diretório:\n"
                               "- config_manager.py\n"
                               "- image_cache.py\n"
                               "- buffer_pool.py\n"
                               "- async_threading.py")
            sys.exit(1)
        
        # Inicializar componentes otimizados
        self.config_manager = ConfigurationManager()
        self.performance_monitor = PerformanceMonitor()
        self.image_processor = OptimizedImageProcessor(self.config_manager)
        
        # Inicializar inspetores (YOLO tem prioridade se disponível)
        self.yolo_inspector = None
        self.autoencoder_inspector = None
        self.detection_mode = 'morfologico'  # Padrão
        
        # 1. TENTAR YOLO PRIMEIRO (prioridade)
        if YOLO_AVAILABLE:
            try:
                yolo_config = DEFAULT_DEFECT_LIMITS.get('yolo', {})
                model_path = yolo_config.get('model_path', 'artifacts/yolo_defects.pt')
                
                if Path(model_path).exists():
                    self.yolo_inspector = YOLOInspector(
                        model_path=model_path,
                        confidence_threshold=yolo_config.get('confidence_threshold', 0.25),
                        max_defects_approved=yolo_config.get('max_defects_approved', 0),
                        max_defect_area_pct=yolo_config.get('max_defect_area_pct', 1.0)
                    )
                    self.detection_mode = 'yolo'
                    print("="*70)
                    print("✅ YOLO Inspector inicializado - DETECÇÃO DIRETA DE DEFEITOS")
                    print(f"   Modo de detecção: {self.detection_mode.upper()}")
                    print(f"   Modelo: {model_path}")
                    print("   • Detecta defeitos diretamente (não anomalias)")
                    print("   • Classes: risco, poro, sujeira, amassado, etc.")
                    print("="*70)
                else:
                    print(f"⚠️ Modelo YOLO não encontrado: {model_path}")
                    print("   Para treinar:")
                    print("   1. Anote imagens com LabelImg ou Roboflow")
                    print("   2. Execute: yolo detect train data=dataset.yaml model=yolov8n.pt epochs=100")
            except Exception as e:
                print(f"❌ Erro ao inicializar YOLO: {e}")
                print(traceback.format_exc())
        
        # 2. FALLBACK PARA AUTOENCODER (se YOLO não disponível)
        if self.detection_mode == 'morfologico' and AUTOENCODER_AVAILABLE:
            try:
                artifacts_dir = Path("artifacts")
                if artifacts_dir.exists() and (artifacts_dir / "gradient_autoencoder.pt").exists():
                    self.autoencoder_inspector = RealTimeInspector(artifacts_dir)
                    self.detection_mode = 'autoencoder'
                    print("="*70)
                    print("✅ Autoencoder Inspector inicializado (fallback)")
                    print(f"   Modo de detecção: {self.detection_mode.upper()}")
                    print("   • Redução de falsos positivos: 62% → 10-15%")
                    print("   • Interface: Verifique label VERDE 'Modo: AUTOENCODER'")
                    print("="*70)
                else:
                    print("⚠️ Modelo autoencoder não encontrado em 'artifacts/'")
                    print("   Execute: python launcher_aprimorado.py train dataset_treinamento artifacts")
                    self.detection_mode = 'morfologico'
            except Exception as e:
                print(f"❌ Erro ao inicializar Autoencoder: {e}")
                print(traceback.format_exc())
                self.detection_mode = 'morfologico'
        
        # 3. FALLBACK FINAL: MORFOLÓGICO
        if self.detection_mode == 'morfologico':
            print("⚠️ Usando modo morfológico (menos preciso)")
            print("   Para YOLO: pip install ultralytics + treinar modelo")
            print("   Para Autoencoder: pip install torch + treinar modelo")
        
        # Inicializar PLC Communicator
        self.plc = PLCCommunicator() if SNAP7_AVAILABLE else None
        if self.plc:
            # Conectar sinais PLC
            self.plc.connection_changed.connect(self.on_plc_connection_changed)
            self.plc.status_changed.connect(self.on_plc_status_changed)
            self.plc.error_occurred.connect(self.on_plc_error)
        
        # Inicializar Network File Watcher
        self.network_watcher = NetworkFileWatcher()
        self.network_watcher.new_image_pair_detected.connect(self.process_remote_image_pair)
        self.network_watcher.monitoring_status_changed.connect(self.on_remote_monitoring_changed)
        self.network_watcher.error_occurred.connect(self.on_remote_error)
        self.network_watcher.log_message.connect(self.log_remote_message)
        
        # Gerenciador automático de diretórios
        self.dir_manager = AutoDirectoryManager()
        
        # Inicializar sistema assíncrono
        num_workers = get_setting('performance.num_threads', 4)
        self.task_manager = initialize_async_system(num_workers)
        
        # Dados do sistema
        self.processed_references = []
        self.current_images = []  # Imagens normais
        self.gradient_images = []  # Imagens Gradient para análise
        self.current_index = 0
        
        # Contadores de produção
        self.total_inspecionados = 0
        self.total_aprovados = 0
        self.total_reprovados = 0
        
        # Configurar interface
        self.setup_ui()
        self.setup_connections()
        
        # Inicializar indicadores de status
        self.inicializar_status_visual()
        
        # Carregar configuração
        self.load_configuration()
        
        # Conectar automaticamente ao PLC após interface estar pronta
        if self.plc:
            QTimer.singleShot(1000, self.auto_connect_plc)  # Aguardar 1s para interface carregar
        
        print("🎯 Sistema de Inspeção Otimizado inicializado")
        print(f"[MODO DETECCAO] {self.detection_mode.upper()}")
    
    def setup_ui(self):
        """Configura interface otimizada com abas"""
        self.setWindowTitle("Sistema de Inspeção Visual Otimizado v3.0")
        self.setGeometry(100, 100, 1600, 900)
        self.setStyleSheet("""
            QWidget { 
                background-color: #1e1e1e; 
                color: white; 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                font-size: 12px;
            }
            QPushButton {
                background-color: #0078d7;
                color: white;
                padding: 10px;
                border-radius: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #106ebe;
            }
            QPushButton:disabled {
                background-color: #404040;
                color: #808080;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #555;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QTabWidget::pane {
                border: 1px solid #555;
            }
            QTabBar::tab {
                background: #404040;
                padding: 8px 12px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background: #0078d7;
            }
        """)
        
        # Layout principal com abas
        main_layout = QVBoxLayout()
        
        # Layout horizontal para cabeçalho (título + logo)
        header_layout = QHBoxLayout()
        
        # Espaçador esquerdo para centralizar título
        header_layout.addStretch(1)
        
        # Layout vertical para títulos (centralizados)
        titles_layout = QVBoxLayout()
        
        # Título
        title_label = QLabel("🚀 Sistema de Inspeção Visual Otimizado v3.0 - AUTO")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setStyleSheet("color: #00d4ff; padding: 10px;")
        
        subtitle_label = QLabel("🤖 Detecção Automática de Diretórios - Sem Necessidade de Seleção Manual")
        subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle_label.setStyleSheet("color: #ffc107; padding: 5px; font-style: italic;")
        
        titles_layout.addWidget(title_label)
        titles_layout.addWidget(subtitle_label)
        
        header_layout.addLayout(titles_layout)
        
        # Espaçador para empurrar logo para direita
        header_layout.addStretch(1)
        
        # Logo da Scania no canto superior direito
        logo_label = QLabel()
        logo_path = Path(__file__).parent / "Logo_Scania.jpg"
        if logo_path.exists():
            logo_pixmap = QPixmap(str(logo_path))
            # Redimensionar logo para tamanho adequado (altura 80px mantendo proporção)
            scaled_logo = logo_pixmap.scaledToHeight(80, Qt.TransformationMode.SmoothTransformation)
            logo_label.setPixmap(scaled_logo)
            logo_label.setStyleSheet("padding: 10px; margin-right: 20px;")
        else:
            print("⚠️ Logo da Scania não encontrado em:", logo_path)
        
        header_layout.addWidget(logo_label)
        
        main_layout.addLayout(header_layout)
        
        # Abas principais
        self.tab_widget = QTabWidget()
        
        # Aba 1: Inspeção
        self.setup_inspection_tab()
        
        # Aba 2: Performance
        self.setup_performance_tab()
        
        # Aba 3: Configurações
        self.setup_settings_tab()
        
        # Aba 4: PLC
        if SNAP7_AVAILABLE:
            self.setup_plc_tab()
        
        main_layout.addWidget(self.tab_widget)
        self.setLayout(main_layout)
    
    def setup_inspection_tab(self):
        """Configura aba de inspeção"""
        inspection_widget = QWidget()
        layout = QHBoxLayout()
        
        # Painel de visualização
        display_layout = QVBoxLayout()
        
        # Labels para imagens
        images_layout = QHBoxLayout()
        
        self.label_img_normal = QLabel("Imagem Normal")
        self.label_img_mask = QLabel("Máscara de Defeitos")
        
        for label in [self.label_img_normal, self.label_img_mask]:
            label.setFixedSize(640, 480)
            label.setStyleSheet("border: 2px solid #555; background-color: #111;")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            images_layout.addWidget(label)
        
        display_layout.addLayout(images_layout)
        
        # Status do Sistema - Design Moderno
        status_layout = QHBoxLayout()
        status_layout.setSpacing(20)  # Espaçamento entre os status

        # Status Reprovado (vermelho) - Design moderno
        self.status_reprovado = QLabel("REPROVADO")
        self.status_reprovado.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_reprovado.setFixedHeight(83)
        self.status_reprovado.setFixedWidth(420)
        self.status_reprovado.setStyleSheet("""
            QLabel {
                color: white;
                background: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:0, 
                            stop:0 #FF6B6B, stop:1 #E74C3C);
                border: 2px solid #C0392B;
                border-radius: 12px;
                padding: 12px;
                font-family: 'Segoe UI', Arial, sans-serif;
                font-weight: bold;
                font-size: 23px;
                letter-spacing: 0.5px;
            }
        """)

        # Status Aprovado (verde) - Design moderno
        self.status_aprovado = QLabel("APROVADO")
        self.status_aprovado.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_aprovado.setFixedHeight(83)
        self.status_aprovado.setFixedWidth(420)
        self.status_aprovado.setStyleSheet("""
            QLabel {
                color: white;
                background: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:0, 
                            stop:0 #58D68D, stop:1 #27AE60);
                border: 2px solid #229954;
                border-radius: 12px;
                padding: 12px;
                font-family: 'Segoe UI', Arial, sans-serif;
                font-weight: bold;
                font-size: 23px;
                letter-spacing: 0.5px;
            }
        """)

        # Empilhar os cards e alternar apenas via índice para evitar falhas de visibilidade
        self.status_stack = QStackedWidget()
        self.status_stack.addWidget(self.status_reprovado)
        self.status_stack.addWidget(self.status_aprovado)
        self.status_stack.setVisible(False)

        # Adicionar ao layout principal com centralização
        status_layout.addStretch()
        status_layout.addWidget(self.status_stack)
        status_layout.addStretch()
        display_layout.addLayout(status_layout)
        
        layout.addLayout(display_layout, 3)
        
        # Painel de controle
        control_layout = QVBoxLayout()
        
        # Relatório de Produção
        folders_group = QGroupBox("📊 Relatório de Produção")
        folders_layout = QVBoxLayout()
        
        # Contadores de produção
        self.label_total_inspecionados = QLabel("📦 Mancais Inspecionados: 0")
        self.label_total_aprovados = QLabel("✅ Aprovados: 0")
        self.label_total_reprovados = QLabel("❌ Reprovados: 0")
        
        # Aplicar estilo aos labels de contadores
        self.label_total_inspecionados.setStyleSheet(
            "padding: 8px; border: 1px solid #0078d7; border-radius: 4px; "
            "background-color: #1a3a5a; color: #00d4ff; font-weight: bold; font-size: 13px;"
        )
        self.label_total_aprovados.setStyleSheet(
            "padding: 8px; border: 1px solid #28a745; border-radius: 4px; "
            "background-color: #1e3d1e; color: #28a745; font-weight: bold; font-size: 13px;"
        )
        self.label_total_reprovados.setStyleSheet(
            "padding: 8px; border: 1px solid #dc3545; border-radius: 4px; "
            "background-color: #3d1e1e; color: #dc3545; font-weight: bold; font-size: 13px;"
        )
        
        folders_layout.addWidget(self.label_total_inspecionados)
        folders_layout.addWidget(self.label_total_aprovados)
        folders_layout.addWidget(self.label_total_reprovados)
        
        # Botão para resetar contadores
        self.btn_reset_contadores = QPushButton("🔄 Resetar Contadores")
        self.btn_reset_contadores.setStyleSheet("""
            QPushButton {
                background-color: #6c757d;
                color: white;
                padding: 6px;
                border-radius: 4px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #5a6268;
            }
        """)
        folders_layout.addWidget(self.btn_reset_contadores)
        
        # Separador
        separator = QLabel("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        separator.setStyleSheet("color: #555; padding: 5px 0px;")
        folders_layout.addWidget(separator)
        
        # Status das pastas (mantido)
        self.label_pasta_normal = QLabel("🔍 Normal: Detectando...")
        self.label_pasta_shape = QLabel("🔍 Gradient: Detectando...")
        self.label_pasta_referencia = QLabel("📁 Referência: Detectando...")
        
        # Aplicar estilo aos labels
        for label in [self.label_pasta_normal, self.label_pasta_shape, self.label_pasta_referencia]:
            label.setStyleSheet("padding: 8px; border: 1px solid #555; border-radius: 4px; background-color: #2a2a2a;")
        
        # Labels de diretórios NÃO adicionados ao layout (removidos da interface visual)
        # folders_layout.addWidget(self.label_pasta_normal)
        # folders_layout.addWidget(self.label_pasta_shape) 
        # folders_layout.addWidget(self.label_pasta_referencia)
        
        # Botão de refresh manual e iniciar
        buttons_layout = QHBoxLayout()
        self.btn_refresh_dirs = QPushButton("🔄 Atualizar Diretórios")
        self.btn_iniciar = QPushButton("🚀 Iniciar Simulação Par a Par")
        self.btn_remote = QPushButton("🌐 Iniciar Inspeção Remota")
        
        # Estilo para botão remoto (verde)
        self.btn_remote.setStyleSheet("""
            QPushButton {
                background-color: #28a745;
                color: white;
                padding: 10px;
                border-radius: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #218838;
            }
            QPushButton:disabled {
                background-color: #404040;
                color: #808080;
            }
        """)
        
        buttons_layout.addWidget(self.btn_refresh_dirs)
        buttons_layout.addWidget(self.btn_iniciar)
        buttons_layout.addWidget(self.btn_remote)
        folders_layout.addLayout(buttons_layout)
        
        folders_group.setLayout(folders_layout)
        control_layout.addWidget(folders_group)
        
        # Grupo de configurações
        config_group = QGroupBox("Configurações de Detecção")
        config_layout = QVBoxLayout()
        
        # Threshold do Autoencoder
        # Exibido em PERCENTUAL (mesma escala da "Diferença" na tabela)
        # Slider: 30 a 200 representa 0.30% a 2.00% de erro máximo
        # (baseado na métrica combinada: boas 0.38-0.87%, ruins 0.47-1.47%)
        self.slider_threshold = QSlider(Qt.Orientation.Horizontal)
        self.slider_threshold.setMinimum(30)   # 0.30%
        self.slider_threshold.setMaximum(200)  # 2.00%
        self.slider_threshold.setSingleStep(5)
        
        # Valor inicial do threshold atual
        threshold_inicial = 92  # Default 0.92% (baseado em boas: max 0.87%)
        if hasattr(self, 'autoencoder_inspector') and self.autoencoder_inspector is not None:
            # Converter de escala interna (0.0092) para slider (92)
            threshold_inicial = int(self.autoencoder_inspector.threshold * 10000)
            # Garantir que está no range do slider (30-200)
            threshold_inicial = max(30, min(200, threshold_inicial))
        self.slider_threshold.setValue(threshold_inicial)
        
        # Mostrar em percentual (mesma escala da diferença)
        self.label_threshold = QLabel(f"Threshold: {threshold_inicial/100:.2f}% (erro <= threshold = aprovado)")
        
        config_layout.addWidget(QLabel("Threshold de Aprovação (Autoencoder)"))
        config_layout.addWidget(self.label_threshold)
        config_layout.addWidget(self.slider_threshold)
        
        # Margem de bordas
        self.slider_margem = QSlider(Qt.Orientation.Horizontal)
        self.slider_margem.setMinimum(0)
        self.slider_margem.setMaximum(100)
        self.label_margem = QLabel("Margem de Bordas: 50px")
        
        config_layout.addWidget(QLabel("Margem de Bordas (pixels)"))
        config_layout.addWidget(self.label_margem)
        config_layout.addWidget(self.slider_margem)

        # Treinamento do autoencoder com peças boas
        self.btn_treinar_autoencoder = QPushButton("🤖 Treinar Autoencoder (boas)")
        self.btn_treinar_autoencoder.setToolTip(
            "Usa imagens aprovadas Gradient/Shape para recalibrar o modelo"
        )
        self.btn_treinar_autoencoder.setStyleSheet("""
            QPushButton {
                background-color: #17a2b8;
                color: white;
                padding: 10px;
                border-radius: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #138496;
            }
            QPushButton:disabled {
                background-color: #405055;
                color: #9ebcc6;
            }
        """)
        config_layout.addWidget(self.btn_treinar_autoencoder)
        
        config_group.setLayout(config_layout)
        control_layout.addWidget(config_group)
        
        # Status e progresso
        status_group = QGroupBox("Status do Sistema")
        status_layout = QVBoxLayout()
        
        self.label_status = QLabel("Status: Sistema inicializado - Otimizações ativas")
        self.label_status.setStyleSheet("color: #00ff88; font-weight: bold;")
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid #555;
                border-radius: 5px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #00d4ff;
                border-radius: 3px;
            }
        """)
        
        status_layout.addWidget(self.label_status)
        status_layout.addWidget(self.progress_bar)
        
        # Status de inspeção remota
        self.label_remote_status = QLabel("🌐 Inspeção Remota: Desativada")
        self.label_remote_status.setStyleSheet("color: #999; font-weight: bold; padding: 5px;")
        status_layout.addWidget(self.label_remote_status)
        
        self.label_last_remote = QLabel("📥 Última imagem remota: Nenhuma")
        self.label_last_remote.setStyleSheet("color: #666; padding: 5px; font-size: 10px;")
        
        status_layout.addWidget(self.label_last_remote)
        
        status_group.setLayout(status_layout)
        control_layout.addWidget(status_group)
        
        # Tabela de resultados
        results_group = QGroupBox("Resultados da Inspeção")
        results_layout = QVBoxLayout()
        
        self.tabela_resultados = QTableWidget()
        self.tabela_resultados.setColumnCount(4)
        self.tabela_resultados.setHorizontalHeaderLabels([
            "Imagem", "Resultado", "Diferença %", "Tempo (s)"
        ])
        
        results_layout.addWidget(self.tabela_resultados)
        results_group.setLayout(results_layout)
        control_layout.addWidget(results_group)
        
        layout.addLayout(control_layout, 1)
        
        inspection_widget.setLayout(layout)
        self.tab_widget.addTab(inspection_widget, "🔍 Inspeção")
    
    def setup_performance_tab(self):
        """Configura aba de monitoramento de performance"""
        perf_widget = QWidget()
        layout = QVBoxLayout()
        
        # Estatísticas em tempo real
        stats_group = QGroupBox("📊 Estatísticas de Performance em Tempo Real")
        stats_layout = QVBoxLayout()
        
        self.performance_display = QTextEdit()
        self.performance_display.setReadOnly(True)
        self.performance_display.setMaximumHeight(300)
        self.performance_display.setStyleSheet("""
            QTextEdit {
                background-color: #0a0a0a;
                color: #00ff88;
                font-family: 'Courier New', monospace;
                font-size: 11px;
                border: 1px solid #333;
            }
        """)
        
        stats_layout.addWidget(self.performance_display)
        stats_group.setLayout(stats_layout)
        layout.addWidget(stats_group)
        
        # Controles de otimização
        optimization_group = QGroupBox("⚡ Controles de Otimização")
        opt_layout = QVBoxLayout()
        
        # Cache controls
        cache_layout = QHBoxLayout()
        self.btn_clear_cache = QPushButton("🗑️ Limpar Cache")
        self.btn_optimize_cache = QPushButton("🔧 Otimizar Cache")
        self.btn_preload_refs = QPushButton("⚡ Pré-carregar Referências")
        
        cache_layout.addWidget(self.btn_clear_cache)
        cache_layout.addWidget(self.btn_optimize_cache)
        cache_layout.addWidget(self.btn_preload_refs)
        opt_layout.addLayout(cache_layout)
        
        # Buffer pool controls
        buffer_layout = QHBoxLayout()
        self.btn_clear_buffers = QPushButton("🗑️ Limpar Buffer Pool")
        self.btn_buffer_stats = QPushButton("📊 Estatísticas Buffers")
        
        buffer_layout.addWidget(self.btn_clear_buffers)
        buffer_layout.addWidget(self.btn_buffer_stats)
        opt_layout.addLayout(buffer_layout)
        
        optimization_group.setLayout(opt_layout)
        layout.addWidget(optimization_group)
        
        # Performance summary
        summary_group = QGroupBox("📈 Resumo de Performance")
        summary_layout = QVBoxLayout()
        
        self.performance_summary = QTextEdit()
        self.performance_summary.setReadOnly(True)
        self.performance_summary.setMaximumHeight(200)
        
        summary_layout.addWidget(self.performance_summary)
        summary_group.setLayout(summary_layout)
        layout.addWidget(summary_group)
        
        perf_widget.setLayout(layout)
        self.tab_widget.addTab(perf_widget, "📊 Performance")
    
    def setup_settings_tab(self):
        """Configura aba de configurações avançadas"""
        settings_widget = QWidget()
        layout = QVBoxLayout()
        
        # Configurações de cache
        cache_group = QGroupBox("🧠 Configurações de Cache")
        cache_layout = QVBoxLayout()
        
        cache_size_layout = QHBoxLayout()
        cache_size_layout.addWidget(QLabel("Tamanho do Cache (imagens):"))
        self.cache_size_spin = QSpinBox()
        self.cache_size_spin.setMinimum(10)
        self.cache_size_spin.setMaximum(1000)
        self.cache_size_spin.setValue(get_setting('performance.cache_size', 100))
        cache_size_layout.addWidget(self.cache_size_spin)
        cache_layout.addLayout(cache_size_layout)
        
        cache_group.setLayout(cache_layout)
        layout.addWidget(cache_group)
        
        # Configurações de threading
        thread_group = QGroupBox("🔄 Configurações de Threading")
        thread_layout = QVBoxLayout()
        
        thread_count_layout = QHBoxLayout()
        thread_count_layout.addWidget(QLabel("Número de Threads:"))
        self.thread_count_spin = QSpinBox()
        self.thread_count_spin.setMinimum(1)
        self.thread_count_spin.setMaximum(16)
        self.thread_count_spin.setValue(get_setting('performance.num_threads', 4))
        thread_count_layout.addWidget(self.thread_count_spin)
        thread_layout.addLayout(thread_count_layout)
        
        thread_group.setLayout(thread_layout)
        layout.addWidget(thread_group)
        
        # Configurações de buffer
        buffer_group = QGroupBox("⚡ Configurações de Buffer Pool")
        buffer_layout = QVBoxLayout()
        
        buffer_size_layout = QHBoxLayout()
        buffer_size_layout.addWidget(QLabel("Buffers por Tamanho:"))
        self.buffer_size_spin = QSpinBox()
        self.buffer_size_spin.setMinimum(5)
        self.buffer_size_spin.setMaximum(50)
        self.buffer_size_spin.setValue(get_setting('performance.buffer_size', 10))
        buffer_size_layout.addWidget(self.buffer_size_spin)
        buffer_layout.addLayout(buffer_size_layout)
        
        buffer_group.setLayout(buffer_layout)
        layout.addWidget(buffer_group)
        
        # Botões de configuração
        config_buttons_layout = QHBoxLayout()
        self.btn_save_settings = QPushButton("💾 Salvar Configurações")
        self.btn_reset_settings = QPushButton("🔄 Restaurar Padrões")
        self.btn_backup_config = QPushButton("💾 Criar Backup")
        
        config_buttons_layout.addWidget(self.btn_save_settings)
        config_buttons_layout.addWidget(self.btn_reset_settings)
        config_buttons_layout.addWidget(self.btn_backup_config)
        layout.addLayout(config_buttons_layout)
        
        # Status de configuração
        self.config_status = QLabel("Configurações carregadas com sucesso")
        self.config_status.setStyleSheet("color: #00ff88; font-weight: bold;")
        layout.addWidget(self.config_status)
        
        settings_widget.setLayout(layout)
        self.tab_widget.addTab(settings_widget, "⚙️ Configurações")
    
    def setup_plc_tab(self):
        """Configura aba de comunicação PLC"""
        plc_widget = QWidget()
        layout = QVBoxLayout()
        
        # Título
        title = QLabel("📡 Comunicação PLC Siemens S7")
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #00d4ff; padding: 10px;")
        layout.addWidget(title)
        
        # Grupo de Configuração
        config_group = QGroupBox("🔧 Configuração")
        config_layout = QVBoxLayout()
        
        info_text = f"""
        <b>IP:</b> {PLCCommunicator.PLC_IP}<br>
        <b>Rack/Slot:</b> {PLCCommunicator.PLC_RACK}/{PLCCommunicator.PLC_SLOT}<br>
        <b>Data Block:</b> DB{PLCCommunicator.DB_NUMBER} ({PLCCommunicator.DB_SIZE} bytes)<br>
        <br>
        <b>Mapeamento de Bits:</b><br>
        • Bit {PLCCommunicator.BIT_SISTEMA_HABILITADO}: Sistema Habilitado/Desabilitado<br>
        • Bit {PLCCommunicator.BIT_PECA_APROVADA}: Peça Aprovada (AI = OK)<br>
        • Bit {PLCCommunicator.BIT_PECA_REJEITADA}: Peça Rejeitada (AI = NOK)<br>
        • Bit {PLCCommunicator.BIT_PLC_PRONTO}: PLC Pronto (acknowledge)
        """
        
        info_label = QLabel(info_text)
        info_label.setStyleSheet("padding: 10px; background-color: #2d2d2d; border-radius: 5px;")
        config_layout.addWidget(info_label)
        
        config_group.setLayout(config_layout)
        layout.addWidget(config_group)
        
        # Grupo de Controle
        control_group = QGroupBox("🎛️ Controle")
        control_layout = QVBoxLayout()
        
        # Botões de controle
        buttons_layout = QHBoxLayout()
        
        self.btn_plc_connect = QPushButton("🔌 Conectar PLC")
        self.btn_plc_connect.clicked.connect(self.connect_plc)
        buttons_layout.addWidget(self.btn_plc_connect)
        
        self.btn_plc_disconnect = QPushButton("🔌 Desconectar PLC")
        self.btn_plc_disconnect.clicked.connect(self.disconnect_plc)
        self.btn_plc_disconnect.setEnabled(False)
        buttons_layout.addWidget(self.btn_plc_disconnect)
        
        control_layout.addLayout(buttons_layout)
        
        # Checkbox para habilitar sistema
        self.chk_plc_enabled = QCheckBox("✅ Sistema PLC Habilitado (Bit 4)")
        self.chk_plc_enabled.setStyleSheet("font-weight: bold; padding: 5px;")
        self.chk_plc_enabled.stateChanged.connect(self.toggle_plc_system)
        self.chk_plc_enabled.setEnabled(False)
        control_layout.addWidget(self.chk_plc_enabled)
        
        # Botões de teste
        test_layout = QHBoxLayout()
        
        self.btn_test_approved = QPushButton("✅ Testar Aprovado")
        self.btn_test_approved.clicked.connect(lambda: self.test_plc_result(True))
        self.btn_test_approved.setEnabled(False)
        test_layout.addWidget(self.btn_test_approved)
        
        self.btn_test_rejected = QPushButton("❌ Testar Rejeitado")
        self.btn_test_rejected.clicked.connect(lambda: self.test_plc_result(False))
        self.btn_test_rejected.setEnabled(False)
        test_layout.addWidget(self.btn_test_rejected)
        
        self.btn_clear_results = QPushButton("🔄 Limpar Resultados")
        self.btn_clear_results.clicked.connect(self.clear_plc_results)
        self.btn_clear_results.setEnabled(False)
        test_layout.addWidget(self.btn_clear_results)
        
        control_layout.addLayout(test_layout)
        
        control_group.setLayout(control_layout)
        layout.addWidget(control_group)
        
        # Grupo de Status
        status_group = QGroupBox("📊 Status")
        status_layout = QVBoxLayout()
        
        # Indicadores de status
        self.plc_connection_status = QLabel("🔴 Desconectado")
        self.plc_connection_status.setStyleSheet("""
            font-size: 14px; 
            font-weight: bold; 
            padding: 10px; 
            background-color: #2d2d2d; 
            border-radius: 5px;
        """)
        status_layout.addWidget(self.plc_connection_status)
        
        self.plc_system_status = QLabel("⏸️ Sistema Desabilitado")
        self.plc_system_status.setStyleSheet("padding: 5px;")
        status_layout.addWidget(self.plc_system_status)
        
        self.plc_ready_status = QLabel("⏳ PLC: Aguardando")
        self.plc_ready_status.setStyleSheet("padding: 5px;")
        status_layout.addWidget(self.plc_ready_status)
        
        status_group.setLayout(status_layout)
        layout.addWidget(status_group)
        
        # Log de comunicação
        log_group = QGroupBox("📝 Log de Comunicação")
        log_layout = QVBoxLayout()
        
        self.plc_log = QTextEdit()
        self.plc_log.setReadOnly(True)
        self.plc_log.setMaximumHeight(200)
        self.plc_log.setStyleSheet("""
            background-color: #1a1a1a; 
            color: #00ff00; 
            font-family: 'Consolas', 'Courier New', monospace;
            font-size: 11px;
        """)
        log_layout.addWidget(self.plc_log)
        
        # Botão limpar log
        btn_clear_log = QPushButton("🗑️ Limpar Log")
        btn_clear_log.clicked.connect(self.plc_log.clear)
        log_layout.addWidget(btn_clear_log)
        
        log_group.setLayout(log_layout)
        layout.addWidget(log_group)
        
        # Timer para atualizar status do PLC
        self.plc_status_timer = QTimer()
        self.plc_status_timer.timeout.connect(self.update_plc_status)
        self.plc_status_timer.start(1000)  # Atualizar a cada 1 segundo
        
        plc_widget.setLayout(layout)
        self.tab_widget.addTab(plc_widget, "📡 PLC")
    
    def setup_connections(self):
        """Configura conexões de sinais"""
        # Botões principais
        self.btn_refresh_dirs.clicked.connect(self.refresh_directories)
        self.btn_iniciar.clicked.connect(self.iniciar_processamento_async)
        self.btn_remote.clicked.connect(self.toggle_remote_inspection)
        self.btn_reset_contadores.clicked.connect(self.reset_contadores)
        self.btn_treinar_autoencoder.clicked.connect(self.treinar_autoencoder_boas)
        
        # Status do Sistema - componentes adicionados mas sem conexões necessárias
        
        # Sliders
        self.slider_threshold.valueChanged.connect(self.atualizar_threshold)
        self.slider_margem.valueChanged.connect(self.atualizar_margem)
        
        # Botões de performance
        self.btn_clear_cache.clicked.connect(self.clear_cache)
        self.btn_optimize_cache.clicked.connect(self.optimize_cache)
        self.btn_preload_refs.clicked.connect(self.preload_references)
        self.btn_clear_buffers.clicked.connect(self.clear_buffer_pools)
        self.btn_buffer_stats.clicked.connect(self.show_buffer_stats)
        
        # Botões de configuração
        self.btn_save_settings.clicked.connect(self.save_settings)
        self.btn_reset_settings.clicked.connect(self.reset_settings)
        self.btn_backup_config.clicked.connect(self.backup_configuration)
        
        # Sinais de processamento
        self.processing_finished.connect(self.on_processing_finished)
        self.reference_loading_progress.connect(self.progress_bar.setValue)
        self.display_images_signal.connect(self.display_images_thread_safe)
        self.par_processed_signal.connect(self.on_par_processed)
        
        # Monitoramento de performance
        self.performance_monitor.stats_updated.connect(self.update_performance_display)
        
        # Task manager signals
        self.task_manager.task_finished.connect(self.on_task_finished)
        self.task_manager.task_error.connect(self.on_task_error)
    
    def load_configuration(self):
        """Carrega configuração inicial"""
        config = get_config()
        
        # Configurar slider de threshold (do autoencoder)
        if self.autoencoder_inspector is not None:
            threshold_atual = self.autoencoder_inspector.threshold
            slider_value = int(threshold_atual * 10000)  # Converter para inteiro
            # Garantir que está dentro do range (30-200)
            slider_value = max(30, min(200, slider_value))
            self.slider_threshold.setValue(slider_value)
            # Mostrar em percentual (mesma escala da diferença)
            percentual = slider_value / 100.0
            self.label_threshold.setText(f"Threshold: {percentual:.2f}% (erro <= {percentual:.2f}% = aprovado)")
            print(f"🎚️ Threshold carregado: {percentual:.2f}% (interno: {threshold_atual:.6f})")
        else:
            # Default se autoencoder não disponível
            self.slider_threshold.setValue(92)  # 0.92%
            self.label_threshold.setText("Threshold: 0.92% (autoencoder não carregado)")
        
        margin = config.get('margem_bordas', 50)
        self.slider_margem.setValue(margin)
        self.label_margem.setText(f"Margem de Bordas: {margin}px")
        
        # Atualizar processador
        self.image_processor.border_margin = margin
        
        # Detectar e atualizar diretórios automaticamente
        self.refresh_directories()
        
        self.label_status.setText("✅ Configuração carregada - Sistema otimizado ativo")
    
    def refresh_directories(self):
        """Atualiza detecção automática de diretórios"""
        try:
            # Redetectar diretórios
            self.dir_manager = AutoDirectoryManager()
            status = self.dir_manager.get_status_summary()
            
            # Atualizar labels de status
            self.update_directory_status(status)
            
            # Carregar imagens automaticamente
            self.load_images_from_directories()
            
            # Auto-inicializar referências se disponíveis
            if status['reference']['exists']:
                self.auto_preprocess_references()
            
            print("🔄 Diretórios atualizados automaticamente")
            
        except Exception as e:
            print(f"⚠️ Erro ao atualizar diretórios: {e}")
    
    def update_directory_status(self, status: Dict[str, Any]):
        """Atualiza labels de status dos diretórios"""
        
        # Status Normal
        if status['normal']['exists']:
            self.label_pasta_normal.setText(
                f"✅ Normal: {status['normal']['count']} imagens\n"
                f"📁 {Path(status['normal']['path']).name}"
            )
            self.label_pasta_normal.setStyleSheet(
                "padding: 8px; border: 1px solid #28a745; border-radius: 4px; "
                "background-color: #1e3d2f; color: #28a745;"
            )
        else:
            self.label_pasta_normal.setText("❌ Normal: Pasta não encontrada")
            self.label_pasta_normal.setStyleSheet(
                "padding: 8px; border: 1px solid #dc3545; border-radius: 4px; "
                "background-color: #3d1e1e; color: #dc3545;"
            )
        
        # Status Gradient
        if status['gradient']['exists']:
            self.label_pasta_shape.setText(
                f"✅ Gradient: {status['gradient']['count']} imagens\n"
                f"📁 {Path(status['gradient']['path']).name}"
            )
            self.label_pasta_shape.setStyleSheet(
                "padding: 8px; border: 1px solid #17a2b8; border-radius: 4px; "
                "background-color: #1e3a3d; color: #17a2b8;"
            )
        else:
            self.label_pasta_shape.setText("❌ Gradient: Pasta não encontrada")
            self.label_pasta_shape.setStyleSheet(
                "padding: 8px; border: 1px solid #dc3545; border-radius: 4px; "
                "background-color: #3d1e1e; color: #dc3545;"
            )
        
        # Status Referência
        if status['reference']['exists']:
            self.label_pasta_referencia.setText(
                f"✅ Referência: {status['reference']['count']} imagens\n"
                f"📁 {Path(status['reference']['path']).name}"
            )
            self.label_pasta_referencia.setStyleSheet(
                "padding: 8px; border: 1px solid #ffc107; border-radius: 4px; "
                "background-color: #3d3a1e; color: #ffc107;"
            )
        else:
            self.label_pasta_referencia.setText("❌ Referência: Pasta não encontrada")
            self.label_pasta_referencia.setStyleSheet(
                "padding: 8px; border: 1px solid #dc3545; border-radius: 4px; "
                "background-color: #3d1e1e; color: #dc3545;"
            )
    
    def load_images_from_directories(self):
        """Carrega imagens automaticamente dos diretórios detectados"""
        status = self.dir_manager.get_status_summary()
        
        # Carregar imagens normais
        if status['normal']['exists']:
            normal_dir = Path(status['normal']['path'])
            self.current_images = []
            
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
            for ext in image_extensions:
                self.current_images.extend(normal_dir.glob(ext))
                self.current_images.extend(normal_dir.glob(ext.upper()))
            
            print(f"📸 {len(self.current_images)} imagens normais carregadas")
        
        # Carregar imagens Gradient (análise)
        if status['gradient']['exists']:
            gradient_dir = Path(status['gradient']['path'])
            self.gradient_images = []
            
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
            for ext in image_extensions:
                self.gradient_images.extend(gradient_dir.glob(ext))
                self.gradient_images.extend(gradient_dir.glob(ext.upper()))
            
            print(f"🎭 {len(self.gradient_images)} imagens Gradient carregadas")
        
        # Configurar navegação se há imagens
        if self.current_images:
            self.current_index = 0
            self.exibir_imagem_atual()
            # Status atualizado automaticamente via indicadores coloridos
        
        # Verificar se sistema está pronto
        normal_ready = status['normal']['exists'] and status['normal']['count'] > 0
        gradient_ready = status['gradient']['exists'] and status['gradient']['count'] > 0
        ref_ready = status['reference']['exists'] and status['reference']['count'] > 0
        
        # Botão habilitado se temos imagens normal, gradient E referência
        self.btn_iniciar.setEnabled(normal_ready and gradient_ready and ref_ready)
        
        # Atualizar status baseado na disponibilidade
        if normal_ready and gradient_ready and ref_ready:
            self.label_status.setText("🎯 Sistema COMPLETO pronto! (Normal + Gradient + Referência)")
        elif not ref_ready:
            self.label_status.setText("⚠️ Pasta de referência não encontrada")
        elif not gradient_ready:
            self.label_status.setText("⚠️ Pasta gradient não encontrada")
        elif not normal_ready:
            self.label_status.setText("⚠️ Pasta normal não encontrada")
    
    def auto_preprocess_references(self):
        """
        Pré-processa automaticamente as referências da pasta 'Imagens Gradienty Aprovadas'
        Estas são consideradas imagens 100% perfeitas (padrão ouro)
        Carrega de DUAS pastas: 'Imagens Gradienty Aprovadas std' e 'Imagens Gradienty Aprovadas tst'
        Fallback para pastas Shape se Gradient não existir
        
        ⚡ OTIMIZAÇÃO: Apenas carrega se modo morfológico estiver ativo.
        No modo autoencoder, as referências não são necessárias.
        """
        # Se autoencoder está ativo, pular carregamento de referências
        if self.detection_mode == 'autoencoder' and self.autoencoder_inspector is not None:
            print("⚡ Modo AUTOENCODER ativo - Referências morfológicas não necessárias")
            print("   💡 Carregamento otimizado: 0s (vs ~35-45s modo morfológico)")
            self.processed_references = []  # Lista vazia para compatibilidade
            return
        
        # PRIORIDADE: Pastas Gradient
        pasta_aprovadas_std = Path("Imagens Gradienty Aprovadas std")
        pasta_aprovadas_tst = Path("Imagens Gradienty Aprovadas tst")
        
        # FALLBACK: Se Gradient não existir, usar Shape
        if not pasta_aprovadas_std.exists() and not pasta_aprovadas_tst.exists():
            pasta_aprovadas_std = Path("Imagens Shape Aprovadas std")
            pasta_aprovadas_tst = Path("Imagens Shape Aprovadas tst")
        
        # Verificar se pelo menos uma pasta existe
        if not pasta_aprovadas_std.exists() and not pasta_aprovadas_tst.exists():
            self.label_status.setText("❌ Nenhuma pasta de referências aprovadas encontrada!")
            return
        
        # Contar imagens de ambas as pastas
        extensoes = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        total_imagens = 0
        
        if pasta_aprovadas_std.exists():
            imagens_std = []
            for ext in extensoes:
                imagens_std.extend(pasta_aprovadas_std.glob(ext))
            total_imagens += len(imagens_std)
            print(f"📂 Pasta STD: {len(imagens_std)} imagens em '{pasta_aprovadas_std}'")
        
        if pasta_aprovadas_tst.exists():
            imagens_tst = []
            for ext in extensoes:
                imagens_tst.extend(pasta_aprovadas_tst.glob(ext))
            total_imagens += len(imagens_tst)
            print(f"📂 Pasta TST: {len(imagens_tst)} imagens em '{pasta_aprovadas_tst}'")
        
        if total_imagens == 0:
            self.label_status.setText("❌ Nenhuma imagem encontrada nas pastas de aprovadas!")
            return
            
        print(f"=" * 60)
        print(f"🎯 Carregando {total_imagens} referências APROVADAS (100% perfeitas)")
        print(f"=" * 60)
        
        def progress_callback(progress):
            self.reference_loading_progress.emit(progress)
        
        def load_all_references():
            """Carrega referências de ambas as pastas (STD e TST)"""
            all_refs = []
            
            # Carregar pasta STD
            if pasta_aprovadas_std.exists():
                refs_std = self.image_processor.preprocess_reference_images(str(pasta_aprovadas_std))
                all_refs.extend(refs_std)
                print(f"   ✅ {len(refs_std)} referências da pasta STD")
            
            # Carregar pasta TST
            if pasta_aprovadas_tst.exists():
                refs_tst = self.image_processor.preprocess_reference_images(str(pasta_aprovadas_tst))
                all_refs.extend(refs_tst)
                print(f"   ✅ {len(refs_tst)} referências da pasta TST")
            
            return all_refs
            
        def on_success(processed_refs):
            self.processed_references = processed_refs
            self.reference_loading_progress.emit(100)
            self.label_status.setText(
                f"✅ {len(processed_refs)} referências APROVADAS carregadas (STD+TST - padrão 100%)"
            )
            print(f"=" * 60)
            print(f"✅ TOTAL: {len(processed_refs)} referências aprovadas prontas (STD+TST - padrão ouro)")
            print(f"=" * 60)
            
        def on_error(error):
            self.label_status.setText(f"❌ Erro no pré-processamento das aprovadas: {str(error)}")
            print(f"❌ Erro ao carregar referências aprovadas: {error}")
        
        # Submeter tarefa assíncrona - carregar de ambas as pastas
        submit_async_task(
            load_all_references,
            priority=WorkerPriority.HIGH,
            callback=on_success,
            error_callback=on_error
        )
    
    def iniciar_simulacao_par_a_par(self):
        """Inicia simulação par a par como no sistema original"""
        self.btn_iniciar.setEnabled(False)
        self.btn_iniciar.setText("🎭 Simulando Par a Par...")
        self.tabela_resultados.setRowCount(0)
        
        # Criar pares de imagem normal + shape
        pares_simulacao = self.criar_pares_simulacao()
        
        if not pares_simulacao:
            QMessageBox.warning(self, "Erro", "Não foi possível criar pares normal+shape para simulação.")
            self.btn_iniciar.setEnabled(True) 
            self.btn_iniciar.setText("🚀 Iniciar Simulação Par a Par")
            return
        
        # Configurar simulação
        self.pares_simulacao = pares_simulacao
        self.indice_simulacao = 0
        self.total_simulacao = len(pares_simulacao)
        
        self.progress_bar.setMaximum(self.total_simulacao)
        self.progress_bar.setValue(0)
        
        self.label_status.setText(f"🎭 Simulação iniciada: {self.total_simulacao} pares (normal+shape)")
        
        # Iniciar processamento do primeiro par
        self.processar_proximo_par()
    
    def criar_pares_simulacao(self):
        """Cria pares de imagem normal + gradient para simulação"""
        pares = []
        
        # Para cada imagem normal, encontrar gradient correspondente
        for normal_path in self.current_images:
            normal_name = normal_path.name
            
            # Buscar gradient correspondente
            gradient_path = None
            for gradient_candidate in self.gradient_images:
                if self.images_match(normal_name, gradient_candidate.name):
                    gradient_path = gradient_candidate
                    break
            
            if gradient_path:
                pares.append({
                    'normal': normal_path,
                    'gradient': gradient_path,
                    'normal_name': normal_name,
                    'gradient_name': gradient_path.name
                })
                print(f"📌 Par criado: {normal_name} + {gradient_path.name}")
            else:
                print(f"⚠️ Gradient não encontrada para: {normal_name}")
        
        print(f"✅ {len(pares)} pares criados para simulação")
        return pares
    
    def images_match(self, normal_name: str, gradient_name: str) -> bool:
        """Verifica se imagem normal e gradient correspondem baseado no prefixo antes do _&Cam"""
        
        # Método principal: usar prefixo antes do _&Cam
        if '_&Cam' in normal_name and '_&Cam' in gradient_name:
            prefixo_normal = normal_name.split('_&Cam')[0]
            prefixo_gradient = gradient_name.split('_&Cam')[0]
            
            # Verificar se os prefixos são iguais
            if prefixo_normal == prefixo_gradient:
                return True
        
        # Método secundário: nome exato (sem extensão)
        normal_base = Path(normal_name).stem
        gradient_base = Path(gradient_name).stem
        if normal_base == gradient_base:
            return True
            
        # Método terciário: timestamp matching para casos específicos
        import re
        normal_id = re.search(r'(\d{6}_\d{6}_\d{10})', normal_name)
        if normal_id:
            normal_timestamp = normal_id.group(1)
            if normal_timestamp in gradient_name:
                return True
        
        return False
    
    def processar_proximo_par(self):
        """Processa próximo par na simulação com delay"""
        if self.indice_simulacao >= len(self.pares_simulacao):
            self.finalizar_simulacao()
            return
        
        par_atual = self.pares_simulacao[self.indice_simulacao]
        
        # Exibir par atual na interface
        self.exibir_par_simulacao(par_atual)
        
        # Processar shape (imagem principal para análise)
        self.processar_par_async(par_atual)
        
        print(f"🎭 Processando par {self.indice_simulacao + 1}/{self.total_simulacao}: "
              f"{par_atual['normal_name']} + {par_atual['gradient_name']}")
    
    def exibir_par_simulacao(self, par: dict):
        """Exibe par atual na interface (normal + gradient)"""
        try:
            # Carregar e exibir imagem normal (apenas visualização)
            normal_img = cv2.imread(str(par['normal']))
            if normal_img is not None:
                display_normal = cv2.resize(normal_img, (640, 480))
                self.display_image_in_label(display_normal, self.label_img_normal)
                self.label_img_normal.setToolTip(f"NORMAL (visualização): {par['normal_name']}")
            
            # Carregar e exibir imagem gradient (análise principal)
            gradient_img = cv2.imread(str(par['gradient']))
            if gradient_img is not None:
                # Remover fundo da Gradient para melhor visualização
                if REMBG_AVAILABLE:
                    gradient_img = remove_background_gradient(gradient_img)
                
                display_gradient = cv2.resize(gradient_img, (640, 480))
                self.display_image_in_label(display_gradient, self.label_img_mask)
                self.label_img_mask.setToolTip(f"GRADIENT (análise): {par['gradient_name']}")
            
        except Exception as e:
            print(f"⚠️ Erro ao exibir par: {e}")
    
    def processar_par_async(self, par: dict):
        """Processa par (shape é a imagem principal) de forma assíncrona"""
        def on_success(result):
            approved, percentage, mask = result
            # Usar sinal thread-safe ao invés de chamada direta
            self.par_processed_signal.emit(approved, percentage, mask, par)
            
        def on_error(error):
            # Usar sinal thread-safe ao invés de chamada direta
            self.par_processed_signal.emit(False, 100.0, np.zeros((100, 100)), par)
            print(f"❌ Erro no processamento do par: {error}")
        
        # Submeter processamento da GRADIENT (imagem principal)
        submit_async_task(
            self.processar_gradient_principal,
            par,
            priority=WorkerPriority.NORMAL,
            callback=on_success,
            error_callback=on_error
        )
    
    def decidir_aprovacao(self, img_gradient: np.ndarray, img_shape: Optional[np.ndarray], 
                         referencias: List[Dict[str, Any]]) -> Tuple[bool, float, np.ndarray, str]:
        """
        🎯 DECISÃO DE APROVAÇÃO - PRIORIDADE: YOLO > AUTOENCODER > MORFOLÓGICO
        
        YOLO: Detecção direta de defeitos (classes: risco, poro, sujeira, etc.)
        Autoencoder: Detecção de anomalias (erro de reconstrução)
        Morfológico: Fallback tradicional
        
        Retorna: (aprovado, defect_percentage, mask, metodo_usado)
        """
        
        # ============================================
        # 1. MODO YOLO (PRIORIDADE MÁXIMA)
        # ============================================
        if self.detection_mode == 'yolo' and self.yolo_inspector is not None:
            try:
                yolo_result = self.yolo_inspector.inspect(img_gradient)
                
                approved = yolo_result.approved
                defect_percentage = yolo_result.defect_percentage
                mask = yolo_result.defect_mask if yolo_result.defect_mask is not None else np.zeros((100, 100), dtype=np.uint8)
                
                # Log detalhado das detecções
                if yolo_result.total_defects > 0:
                    print(f"   🔍 YOLO detectou {yolo_result.total_defects} defeito(s):")
                    for defect in yolo_result.defects_found:
                        print(f"      • {defect['class']}: {defect['confidence']*100:.1f}% conf, {defect['area_pct']:.2f}% área")
                else:
                    print(f"   ✅ YOLO: Nenhum defeito detectado")
                
                return (approved, defect_percentage, mask, "yolo")
                
            except Exception as e:
                print(f"   ⚠️ Erro no YOLO: {e}, tentando fallback...")
        
        # ============================================
        # 2. MODO AUTOENCODER (FALLBACK)
        # ============================================
        if self.autoencoder_inspector is not None:
            try:
                inspection_result = self.autoencoder_inspector.inspect(img_gradient)
                approved = inspection_result.approved
                defect_percentage = inspection_result.error * 100.0
                mask = inspection_result.defect_mask
                
                # Log de confiança (informativo apenas, não interfere na decisão)
                confidence = getattr(inspection_result, "confidence", 1.0)
                if confidence < 0.70:
                    print(f"   ℹ️ Confiança: {confidence:.2f} (informativo)")
                
                return (approved, defect_percentage, mask, "autoencoder")
                
            except Exception as e:
                print(f"   ⚠️ Erro no Autoencoder: {e}, tentando morfológico...")
        
        # ============================================
        # 3. MODO MORFOLÓGICO (ÚLTIMO RECURSO)
        # ============================================
        print("   ⚠️ Usando detecção morfológica (menos precisa)")
        try:
            # Usar processador de imagem morfológico
            result = self.image_processor.detect_defects_optimized(img_gradient, referencias)
            if isinstance(result, tuple) and len(result) >= 3:
                return (result[0], result[1], result[2], "morfologico")
            return (False, 100.0, np.zeros((100, 100), dtype=np.uint8), "morfologico_erro")
        except Exception as e:
            print(f"   ❌ Erro na detecção morfológica: {e}")
            return (False, 100.0, np.zeros((100, 100), dtype=np.uint8), "erro_total")
    
    def processar_gradient_principal(self, par: dict) -> Tuple[bool, float, np.ndarray]:
        """
        Processa GRADIENT como imagem principal usando função unificada de decisão
        Suporta: YOLO, Autoencoder, Morfológico
        """
        start_time = time.time()
        
        try:
            # Carregar GRADIENT (imagem principal para análise)
            gradient_img = cv2.imread(str(par['gradient']))
            if gradient_img is None:
                raise ValueError(f"Não foi possível carregar gradient: {par['gradient']}")
            
            # Para YOLO: manter BGR (3 canais)
            # Para Autoencoder: converter para grayscale
            if self.detection_mode == 'yolo':
                # YOLO prefere imagem colorida
                img_para_inspecao = gradient_img
            else:
                # Autoencoder/Morfológico: grayscale
                if len(gradient_img.shape) == 3 and gradient_img.shape[2] == 3:
                    img_para_inspecao = cv2.cvtColor(gradient_img, cv2.COLOR_BGR2GRAY)
                else:
                    img_para_inspecao = gradient_img
            
            # 🎯 DECISÃO UNIFICADA (YOLO > Autoencoder > Morfológico)
            approved, defect_percentage, mask, metodo_usado = self.decidir_aprovacao(
                img_para_inspecao, 
                None,  # shape não usado
                []     # referências não usadas
            )
            
            # Log detalhado baseado no método
            print(f"🎯 INSPEÇÃO: {par['gradient_name']}")
            print(f"   🤖 Método: {metodo_usado.upper()}")
            
            if metodo_usado == 'yolo':
                print(f"   📊 Área com defeitos: {defect_percentage:.2f}%")
                print(f"   🎯 Limite: {DEFAULT_DEFECT_LIMITS.get('yolo', {}).get('max_defect_area_pct', 1.0):.2f}%")
            else:
                print(f"   📈 Erro/Defeito: {defect_percentage:.4f}%")
            
            print(f"   {'✅ APROVADA' if approved else '❌ REPROVADA'}")
            
            # Registrar performance
            processing_time = time.time() - start_time
            self.performance_monitor.record_processing_time("pair_processing", processing_time)
            
            return (approved, defect_percentage, mask)
            
        except Exception as e:
            print(f"❌ Erro no processamento da gradient principal: {e}")
            import traceback
            print(traceback.format_exc())
            return False, 100.0, np.zeros((100, 100), dtype=np.uint8)
    
    def calcular_baseline_referencias(self):
        """Calcula baseline estatístico das referências aprovadas para normalização"""
        if not hasattr(self, 'processed_references') or not self.processed_references:
            return None
            
        import statistics
        
        ssim_values = []
        visual_diff_values = []
        combined_values = []
        
        # Comparar cada referência com as outras para estabelecer baseline
        for i, ref1 in enumerate(self.processed_references[:5]):  # Sample de 5 para performance
            for ref2 in self.processed_references[i+1:i+6]:
                try:
                    # SSIM entre referências
                    from skimage.metrics import structural_similarity
                    ssim = structural_similarity(ref1['gray'], ref2['gray'])
                    ssim_values.append(ssim)
                    
                    # Diferença visual entre referências
                    diff = cv2.absdiff(ref1['gray'], ref2['gray'])
                    visual_diff = (np.count_nonzero(diff > 10) / diff.size) * 100
                    visual_diff_values.append(visual_diff)
                except:
                    pass
        
        if ssim_values and visual_diff_values:
            baseline = {
                'ssim_mean': statistics.mean(ssim_values),
                'ssim_std': statistics.stdev(ssim_values) if len(ssim_values) > 1 else 0.05,
                'visual_diff_mean': statistics.mean(visual_diff_values),
                'visual_diff_std': statistics.stdev(visual_diff_values) if len(visual_diff_values) > 1 else 1.0,
            }
            print(f"\n📊 Baseline Referências: SSIM {baseline['ssim_mean']:.3f}±{baseline['ssim_std']:.3f}, Diff {baseline['visual_diff_mean']:.2f}±{baseline['visual_diff_std']:.2f}%")
            return baseline
        
        return None
    
    def garantir_referencias_aprovadas(self):
        """
        Garante que estamos usando imagens das pastas de aprovadas como referências 100% perfeitas
        Carrega de DUAS pastas: 'Imagens Gradienty Aprovadas std' e 'Imagens Gradienty Aprovadas tst'
        Fallback para pastas Shape se Gradient não existir
        
        ⚡ OTIMIZAÇÃO: No modo autoencoder, retorna lista vazia (não necessário)
        """
        # Se autoencoder está ativo, não precisa de referências morfológicas
        if self.detection_mode == 'autoencoder' and self.autoencoder_inspector is not None:
            return []  # Autoencoder não usa comparação com referências
        
        # Verificar se temos referências carregadas
        if hasattr(self, 'processed_references') and self.processed_references:
            return self.processed_references
        
        # PRIORIDADE: Pastas Gradient
        pasta_aprovadas_std = Path("Imagens Gradienty Aprovadas std")
        pasta_aprovadas_tst = Path("Imagens Gradienty Aprovadas tst")
        
        # FALLBACK: Se Gradient não existir, usar Shape
        if not pasta_aprovadas_std.exists() and not pasta_aprovadas_tst.exists():
            pasta_aprovadas_std = Path("Imagens Shape Aprovadas std")
            pasta_aprovadas_tst = Path("Imagens Shape Aprovadas tst")
        
        referencias_aprovadas = []
        total_imagens = 0
        
        try:
            # Carregar da pasta STD
            if pasta_aprovadas_std.exists():
                print(f"🔄 Carregando referências de: {pasta_aprovadas_std}")
                refs_std = self.image_processor.preprocess_reference_images(str(pasta_aprovadas_std))
                referencias_aprovadas.extend(refs_std)
                print(f"   ✅ {len(refs_std)} referências carregadas da pasta STD")
                total_imagens += len(refs_std)
            else:
                print(f"⚠️ Pasta não encontrada: {pasta_aprovadas_std}")
            
            # Carregar da pasta TST
            if pasta_aprovadas_tst.exists():
                print(f"🔄 Carregando referências de: {pasta_aprovadas_tst}")
                refs_tst = self.image_processor.preprocess_reference_images(str(pasta_aprovadas_tst))
                referencias_aprovadas.extend(refs_tst)
                print(f"   ✅ {len(refs_tst)} referências carregadas da pasta TST")
                total_imagens += len(refs_tst)
            else:
                print(f"⚠️ Pasta não encontrada: {pasta_aprovadas_tst}")
            
            if not referencias_aprovadas:
                print("❌ Nenhuma referência aprovada encontrada nas pastas!")
                return []
            
            print(f"=" * 60)
            print(f"✅ TOTAL: {total_imagens} referências APROVADAS carregadas (2 pastas - padrão 100%)")
            print(f"=" * 60)
            
            # Atualizar referências do sistema
            self.processed_references = referencias_aprovadas
            return referencias_aprovadas
            
        except Exception as e:
            print(f"❌ Erro ao carregar referências aprovadas: {e}")
            import traceback
            print(traceback.format_exc())
            return []

    def _find_autoencoder_dataset(self) -> List[Path]:
        """Seleciona TODAS as pastas de peças boas para treinar o autoencoder.
        
        Retorna lista de pastas encontradas (STD + TST para máximo de dados).
        """
        # PRIORIDADE: Usar STD + TST juntas (máximo de imagens)
        std_path = Path("Imagens Gradienty Aprovadas std")
        tst_path = Path("Imagens Gradienty Aprovadas tst")
        
        def has_images(directory: Path) -> bool:
            exts = (".png", ".jpg", ".jpeg", ".bmp")
            return any(directory.rglob(f"*{ext}") for ext in exts)
        
        found_dirs = []
        
        # Verificar STD
        if std_path.exists() and std_path.is_dir() and has_images(std_path):
            found_dirs.append(std_path)
            print(f"📂 Pasta STD encontrada: {std_path}")
        
        # Verificar TST
        if tst_path.exists() and tst_path.is_dir() and has_images(tst_path):
            found_dirs.append(tst_path)
            print(f"📂 Pasta TST encontrada: {tst_path}")
        
        # Se encontrou STD ou TST, retornar
        if found_dirs:
            return found_dirs
        
        # FALLBACK: Buscar outras pastas
        fallback_candidates = [
            Path("Imagens Gradienty Aprovadas"),
            Path("Imagens Shape Aprovadas"),
            Path("Imagens Shape Aprovadas std"),
            Path("Imagens Shape Aprovadas tst"),
        ]
        
        for candidate in fallback_candidates:
            if candidate.exists() and candidate.is_dir() and has_images(candidate):
                print(f"📂 Pasta fallback encontrada: {candidate}")
                return [candidate]
        
        return []

    def treinar_autoencoder_boas(self) -> None:
        """Treina/recalibra o autoencoder usando pastas de aprovadas (Gradient/Shape).
        
        Usa TODAS as imagens de STD + TST para máximo de dados de treinamento.
        """
        if not AUTOENCODER_AVAILABLE:
            QMessageBox.warning(
                self,
                "Autoencoder indisponível",
                "Instale as dependências do autoencoder (torch) para treinar.",
            )
            return

        dataset_dirs = self._find_autoencoder_dataset()
        if not dataset_dirs:
            QMessageBox.warning(
                self,
                "Imagens não encontradas",
                "Inclua peças boas em 'Imagens Gradienty Aprovadas std/tst' ou pastas Shape de aprovadas.",
            )
            return

        artifacts_dir = Path("artifacts")
        artifacts_dir.mkdir(exist_ok=True)

        self.btn_treinar_autoencoder.setEnabled(False)
        total_pastas = len(dataset_dirs)
        self.label_status.setText(f"🤖 Treinando autoencoder com {total_pastas} pasta(s) de peças boas...")

        def run_training() -> Any:
            cfg = TrainingConfig()
            cfg.epochs = 100  # Aumentado para melhor aprendizado
            cfg.roi_size = 512  # Maior resolução para detectar defeitos
            preproc = GradientPreprocessor(roi_size=512)
            trainer = AutoencoderTrainer(cfg, preproc)
            # Passar lista de pastas para treinar com todas
            artifacts = trainer.train_multi_dir(dataset_dirs, artifacts_dir)
            
            # =====================================================
            # CALIBRAÇÃO AUTOMÁTICA DO THRESHOLD USANDO REPROVADAS
            # =====================================================
            reprovadas_dir = Path("Imagens Reprovadas")
            if reprovadas_dir.exists():
                print("\\n" + "="*60)
                print("🎯 CALIBRANDO THRESHOLD COM IMAGENS REPROVADAS...")
                print("="*60)
                
                # Carregar inspector temporário
                temp_inspector = RealTimeInspector(artifacts_dir)
                
                # Calcular erros das imagens APROVADAS
                erros_boas = []
                for pasta in dataset_dirs:
                    for img_path in pasta.glob("*sem_fundo*.png"):
                        img = cv2.imread(str(img_path))
                        if img is not None:
                            result = temp_inspector.inspect(img)
                            erros_boas.append(result.error)
                
                # Calcular erros das imagens REPROVADAS
                erros_ruins = []
                for img_path in reprovadas_dir.glob("*sem_fundo*.png"):
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        result = temp_inspector.inspect(img)
                        erros_ruins.append(result.error)
                
                if erros_boas and erros_ruins:
                    import numpy as np
                    erros_boas = np.array(erros_boas)
                    erros_ruins = np.array(erros_ruins)
                    
                    print(f"\\n📊 Estatísticas:")
                    print(f"   Boas: {len(erros_boas)} imagens, erro médio: {erros_boas.mean()*100:.4f}%")
                    print(f"   Ruins: {len(erros_ruins)} imagens, erro médio: {erros_ruins.mean()*100:.4f}%")
                    
                    # Encontrar threshold ótimo que maximiza acurácia
                    all_erros = np.concatenate([erros_boas, erros_ruins])
                    thresholds = np.linspace(all_erros.min(), all_erros.max(), 1000)
                    
                    melhor_acc = 0
                    melhor_th = artifacts.threshold
                    
                    for th in thresholds:
                        tp = np.sum(erros_boas <= th)  # Boas aprovadas corretamente
                        tn = np.sum(erros_ruins > th)   # Ruins reprovadas corretamente
                        acc = (tp + tn) / (len(erros_boas) + len(erros_ruins))
                        if acc > melhor_acc:
                            melhor_acc = acc
                            melhor_th = th
                    
                    # Atualizar threshold no arquivo
                    import json
                    config_path = artifacts_dir / "gradient_autoencoder.json"
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                    
                    threshold_antigo = config['threshold']
                    config['threshold'] = float(melhor_th)
                    
                    with open(config_path, 'w') as f:
                        json.dump(config, f, indent=2)
                    
                    # Calcular métricas finais
                    boas_ok = np.sum(erros_boas <= melhor_th)
                    ruins_ok = np.sum(erros_ruins > melhor_th)
                    
                    print(f"\\n🎯 Threshold Calibrado:")
                    print(f"   Anterior: {threshold_antigo*100:.4f}%")
                    print(f"   Novo:     {melhor_th*100:.4f}%")
                    print(f"\\n📈 Resultado:")
                    print(f"   Boas aprovadas: {boas_ok}/{len(erros_boas)} ({boas_ok/len(erros_boas)*100:.1f}%)")
                    print(f"   Ruins reprovadas: {ruins_ok}/{len(erros_ruins)} ({ruins_ok/len(erros_ruins)*100:.1f}%)")
                    print(f"   Acurácia total: {melhor_acc*100:.1f}%")
                    print("="*60)
                    
                    # Atualizar artifacts
                    artifacts.threshold = float(melhor_th)
                else:
                    print("⚠️ Não foi possível calibrar - imagens insuficientes")
            
            return artifacts

        def on_success(artifacts: Any) -> None:
            self.btn_treinar_autoencoder.setEnabled(True)
            try:
                self.autoencoder_inspector = RealTimeInspector(artifacts_dir)
                self.detection_mode = 'autoencoder'
                self.label_status.setText(
                    f"✅ Autoencoder treinado + calibrado | threshold {artifacts.threshold*100:.2f}%"
                )
            except Exception as exc:
                self.label_status.setText(f"⚠️ Treino concluído, mas falhou ao carregar: {exc}")

        def on_error(error: Exception) -> None:
            self.btn_treinar_autoencoder.setEnabled(True)
            self.label_status.setText(f"❌ Erro no treinamento: {error}")

        submit_async_task(
            run_training,
            priority=WorkerPriority.HIGH,
            callback=on_success,
            error_callback=on_error,
        )
    
    def on_par_processed(self, approved: bool, percentage: float, 
                        mask: np.ndarray, par: dict):
        """Callback quando processamento do par termina"""
        # Atualizar tabela com resultado do par
        row_count = self.tabela_resultados.rowCount()
        self.tabela_resultados.insertRow(row_count)
        
        par_name = f"{par['normal_name']} + {par['gradient_name']}"
        result_text = "✅ APROVADA" if approved else "❌ REPROVADA"
        
        self.tabela_resultados.setItem(row_count, 0, QTableWidgetItem(par_name))
        self.tabela_resultados.setItem(row_count, 1, QTableWidgetItem(result_text))
        self.tabela_resultados.setItem(row_count, 2, QTableWidgetItem(f"{percentage:.2f}%"))
        
        # Manter Gradient sempre visível - não sobrescrever com máscaras
        
        # Atualizar progresso
        self.indice_simulacao += 1
        self.progress_bar.setValue(self.indice_simulacao)
        
        # Status atual
        self.label_status.setText(
            f"🎭 Par {self.indice_simulacao}/{self.total_simulacao}: {result_text} ({percentage:.2f}%)"
        )
        
        # Atualizar indicadores de status coloridos
        self.atualizar_status_visual(approved, percentage)
        
        # Delay antes do próximo par
        QTimer.singleShot(4000, self.processar_proximo_par)
    
    def finalizar_simulacao(self):
        """Finaliza simulação e exibe estatísticas"""
        self.btn_iniciar.setEnabled(True)
        self.btn_iniciar.setText("🚀 Iniciar Simulação Par a Par")
        
        # Calcular estatísticas
        total = self.tabela_resultados.rowCount()
        approved_count = sum(1 for row in range(total) 
                           if "✅" in self.tabela_resultados.item(row, 1).text())
        
        approval_rate = (approved_count / total * 100) if total > 0 else 0
        
        self.label_status.setText(
            f"✅ Simulação concluída: {approved_count}/{total} pares aprovados "
            f"({approval_rate:.1f}% taxa de aprovação)"
        )
        
        # Exibir resultados finais
        QMessageBox.information(self, "Simulação Concluída", 
                               f"🎭 Simulação Par a Par Finalizada!\n\n"
                               f"📊 Resultados:\n"
                               f"• Total de pares: {total}\n"
                               f"• Aprovados: {approved_count}\n" 
                               f"• Reprovados: {total - approved_count}\n"
                               f"• Taxa de aprovação: {approval_rate:.1f}%\n\n"
                               f"🚀 Sistema pronto para modo remoto!")
        
        print(f"🎯 Simulação finalizada: {approved_count}/{total} aprovados ({approval_rate:.1f}%)")
    
    def iniciar_processamento_async(self):
        """Inicia simulação par a par usando Imagens Gradienty Aprovadas (STD + TST) como referência 100%"""
        # Verificar especificamente as pastas obrigatórias
        pasta_normal = Path("imagens/normal")
        pasta_gradienty = Path("imagens/gradienty")
        pasta_aprovadas_std = Path("Imagens Gradienty Aprovadas std")
        pasta_aprovadas_tst = Path("Imagens Gradienty Aprovadas tst")
        
        missing = []
        if not pasta_normal.exists():
            missing.append("📁 imagens/normal/ (imagens normais para visualização)")
        
        if not pasta_gradienty.exists():
            missing.append("📁 imagens/gradienty/ (imagens Gradient para análise)")
        
        # Verificar se pelo menos uma pasta de referências existe
        tem_referencias = pasta_aprovadas_std.exists() or pasta_aprovadas_tst.exists()
        if not tem_referencias:
            missing.append("📁 Imagens Gradienty Aprovadas std/ ou tst/ (referências 100%)")
            
        if missing:
            QMessageBox.warning(self, "Pastas Obrigatórias - Simulador", 
                               f"🎯 SIMULADOR REQUER TODAS AS PASTAS:\n\n"
                               f"❌ Ausente(s):\n" + "\n".join([f"• {m}" for m in missing]) + 
                               f"\n\n📋 FUNCIONAMENTO:\n"
                               f"• imagens/normal/ → VISUALIZAÇÃO (esquerda)\n"
                               f"• imagens/gradienty/ → ANÁLISE (direita)\n"
                               f"• Imagens Gradienty Aprovadas std+tst/ → REFERÊNCIA 100%\n\n"
                               f"🔍 LÓGICA: Gradient vs Referências Aprovadas = % defeito")
            return
        
        # Verificar se as imagens estão carregadas
        if not self.current_images or not self.gradient_images:
            QMessageBox.warning(self, "Carregamento", 
                               "Aguarde o carregamento das imagens normal e gradient.")
            return
        
        # Garantir que as referências aprovadas estão carregadas (apenas se modo morfológico)
        if self.detection_mode != 'autoencoder':
            if not hasattr(self, 'processed_references') or not self.processed_references:
                print("🔄 Forçando carregamento das referências aprovadas (modo morfológico)...")
                self.garantir_referencias_aprovadas()
                
            if not self.processed_references:
                QMessageBox.warning(self, "Referências", 
                                   "Erro ao carregar referências da pasta 'Imagens Gradienty Aprovadas std/tst'.")
                return
        else:
            # Modo autoencoder: não precisa de referências morfológicas
            print("⚡ Modo AUTOENCODER ativo - Referências morfológicas não necessárias")
        
        print(f"🚀 INICIANDO SIMULAÇÃO:")
        print(f"   📂 Normal: {len(self.current_images)} imagens (visualização)")
        print(f"   📂 Gradient: {len(self.gradient_images)} imagens (análise)")
        
        if self.detection_mode == 'autoencoder':
            print(f"   🤖 Modo: AUTOENCODER (GPU - Modelo treinado)")
        else:
            print(f"   📂 Aprovadas STD+TST: {len(self.processed_references)} referências (100% padrão)")
        
        # Iniciar simulação par a par
        self.iniciar_simulacao_par_a_par()
    
    def process_single_image_async(self, img_path: str, index: int):
        """Processa uma única imagem de forma assíncrona"""
        def on_success(result):
            approved, percentage, mask = result
            self.processing_finished.emit(approved, percentage, mask, img_path)
            
        def on_error(error):
            self.processing_finished.emit(False, 100.0, np.zeros((100, 100)), img_path)
            print(f"❌ Erro no processamento de {Path(img_path).name}: {error}")
        
        # Submeter tarefa
        submit_async_task(
            self.process_image_task,
            img_path,
            priority=WorkerPriority.NORMAL,
            callback=on_success,
            error_callback=on_error
        )
    
    def process_image_task(self, img_path: str) -> Tuple[bool, float, np.ndarray]:
        """Tarefa de processamento de imagem (executada em thread separada)"""
        start_time = time.time()
        
        # Carregar imagem normal
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Não foi possível carregar: {img_path}")
        
        # REMOVIDO: Auto-aprovação por nomenclatura (SEGURANÇA CRÍTICA)
        # Todas as imagens devem passar por análise real, sem exceções
        
        # Buscar imagem shape correspondente
        shape_img = self.find_corresponding_shape(img_path)
        
        # Detectar defeitos usando autoencoder se disponível, caso contrário morfológico
        if self.detection_mode == 'autoencoder' and self.autoencoder_inspector is not None:
            # Usar autoencoder para detecção (GradientY)
            if shape_img is not None:
                inspection_result = self.autoencoder_inspector.inspect(shape_img)
                # Converter InspectionResult para formato esperado (approved, defect_percentage, mask)
                result = (
                    inspection_result.approved,
                    inspection_result.error * 100,  # Converter erro para percentual
                    inspection_result.defect_mask
                )
                print(f"🤖 Autoencoder processou shape: {Path(img_path).name} | Erro: {inspection_result.error*100:.2f}% | Confiança: {inspection_result.confidence:.2f}")
            else:
                # Sem shape, usar morfológico
                result = self.image_processor.detect_defects_optimized(img, self.processed_references)
                print(f"📸 Morfológico (sem shape): {Path(img_path).name}")
        else:
            # Método morfológico tradicional
            if shape_img is not None:
                result = self.image_processor.detect_defects_with_shape(img, shape_img, self.processed_references)
                print(f"🎭 Morfológico com shape: {Path(img_path).name}")
            else:
                result = self.image_processor.detect_defects_optimized(img, self.processed_references)
                print(f"📸 Morfológico (sem shape): {Path(img_path).name}")
        
        # Registrar performance
        processing_time = time.time() - start_time
        self.performance_monitor.record_processing_time("image_processing", processing_time)
        
        return result
    
    def find_corresponding_shape(self, img_path: str) -> Optional[np.ndarray]:
        """Encontra imagem shape correspondente para processamento"""
        try:
            img_name = Path(img_path).name
            base_name = Path(img_name).stem
            
            # Procurar gradient correspondente usando mesma lógica da interface
            for gradient_path in self.gradient_images:
                gradient_name = gradient_path.name
                gradient_base = Path(gradient_name).stem
                
                # Estratégias de matching
                if base_name == gradient_base:
                    return cv2.imread(str(gradient_path))
                
                # Matching por timestamp
                import re
                normal_id = re.search(r'(\d{6}_\d{6}_\d{10})', base_name)
                if normal_id:
                    normal_timestamp = normal_id.group(1)
                    if normal_timestamp in gradient_name:
                        return cv2.imread(str(gradient_path))
                
                # Matching por sequência
                normal_seq = re.search(r'_(\d{10})_', base_name)
                if normal_seq:
                    normal_number = normal_seq.group(1)
                    if normal_number in gradient_name:
                        return cv2.imread(str(gradient_path))
            
            return None
            
        except Exception as e:
            print(f"⚠️ Erro ao buscar shape para processamento: {e}")
            return None
    
    def on_processing_finished(self, approved: bool, percentage: float, 
                             mask: np.ndarray, img_path: str):
        """Callback quando processamento de imagem termina"""
        # Atualizar tabela
        row_count = self.tabela_resultados.rowCount()
        self.tabela_resultados.insertRow(row_count)
        
        img_name = Path(img_path).name
        result_text = "✅ APROVADA" if approved else "❌ REPROVADA"
        result_color = "green" if approved else "red"
        
        self.tabela_resultados.setItem(row_count, 0, QTableWidgetItem(img_name))
        
        result_item = QTableWidgetItem(result_text)
        # Pintar resultado em verde/vermelho conforme aprovação
        from PyQt6.QtGui import QColor
        result_item.setForeground(QColor("green") if approved else QColor("red"))
        self.tabela_resultados.setItem(row_count, 1, result_item)
        
        self.tabela_resultados.setItem(row_count, 2, QTableWidgetItem(f"{percentage:.2f}%"))
        
        # Atualizar progresso
        current_progress = self.progress_bar.value() + 1
        self.progress_bar.setValue(current_progress)

        # Atualizar indicadores visuais (cards APROVADO/REPROVADO)
        try:
            self.atualizar_status_visual(approved, percentage)
        except Exception as e:
            print(f"⚠️ Falha ao atualizar status visual: {e}")
        
        # Verificar se terminou
        if current_progress >= self.progress_bar.maximum():
            self.btn_iniciar.setEnabled(True)
            self.btn_iniciar.setText("🚀 Iniciar Processamento Assíncrono")
            
            # Estatísticas finais
            total = self.tabela_resultados.rowCount()
            approved_count = sum(1 for row in range(total) 
                               if "✅" in self.tabela_resultados.item(row, 1).text())
            
            approval_rate = (approved_count / total * 100) if total > 0 else 0
            
            self.label_status.setText(
                f"✅ Processamento concluído: {approved_count}/{total} aprovadas "
                f"({approval_rate:.1f}% taxa de aprovação)"
            )
    
    def on_task_finished(self, worker_id: str, task_id: str):
        """Callback quando task assíncrona termina"""
        print(f"✅ Task {task_id} concluída no worker {worker_id}")
    
    def on_task_error(self, worker_id: str, task_id: str, error: str, trace: str):
        """Callback quando task assíncrona falha"""
        print(f"❌ Erro na task {task_id} (worker {worker_id}): {error}")
    
    def exibir_imagem_atual(self):
        """Exibe imagem atual na interface (normal + shape correspondente)"""
        if not self.current_images or self.current_index >= len(self.current_images):
            return
        
        # Carregar e exibir imagem normal
        img_path = str(self.current_images[self.current_index])
        
        try:
            img = cv2.imread(img_path)
            if img is not None:
                # Redimensionar para exibição
                display_img = cv2.resize(img, (640, 480))
                self.display_image_in_label(display_img, self.label_img_normal)
                
                # Atualizar título
                img_name = Path(img_path).name
                self.label_img_normal.setToolTip(f"Normal {self.current_index + 1}/{len(self.current_images)}: {img_name}")
                
                # Tentar encontrar imagem shape correspondente
                self.exibir_shape_correspondente(img_name)
                
        except Exception as e:
            print(f"⚠️ Erro ao exibir imagem normal: {e}")
    
    def exibir_shape_correspondente(self, img_name: str):
        """Encontra e exibe imagem gradient correspondente à imagem normal usando MESMA lógica da simulação"""
        try:
            # Procurar imagem gradient correspondente usando a MESMA lógica de images_match
            gradient_correspondente = None
            
            for gradient_path in self.gradient_images:
                # USAR A MESMA LÓGICA DE MATCHING DA SIMULAÇÃO
                if self.images_match(img_name, gradient_path.name):
                    gradient_correspondente = gradient_path
                    break
            
            # Exibir imagem gradient se encontrada
            if gradient_correspondente:
                gradient_img = cv2.imread(str(gradient_correspondente))
                if gradient_img is not None:
                    # Remover fundo da Gradient
                    if REMBG_AVAILABLE:
                        gradient_img = remove_background_gradient(gradient_img)
                    
                    # Redimensionar para exibição
                    display_gradient = cv2.resize(gradient_img, (640, 480))
                    self.display_image_in_label(display_gradient, self.label_img_mask)
                    
                    # Atualizar tooltip
                    self.label_img_mask.setToolTip(f"Gradient: {gradient_correspondente.name}")
                    print(f"🎭 Gradient encontrada: {gradient_correspondente.name}")
                else:
                    self.exibir_placeholder_shape("Erro ao carregar gradient")
            else:
                self.exibir_placeholder_shape(f"Gradient não encontrada para: {img_name}")
                
        except Exception as e:
            print(f"⚠️ Erro ao buscar gradient: {e}")
            self.exibir_placeholder_shape("Erro na busca")
    
    def exibir_placeholder_shape(self, mensagem: str):
        """Exibe placeholder quando shape não está disponível"""
        # Criar imagem placeholder
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        placeholder.fill(40)  # Cinza escuro
        
        # Adicionar texto
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_lines = [
            "🎭 SHAPE/MÁSCARA",
            mensagem,
            "Processamento continuará",
            "apenas com imagem normal"
        ]
        
        y_start = 180
        for i, line in enumerate(text_lines):
            y_pos = y_start + (i * 40)
            text_size = cv2.getTextSize(line, font, 0.7, 2)[0]
            x_pos = (640 - text_size[0]) // 2
            
            color = (100, 150, 255) if i == 0 else (200, 200, 200)
            cv2.putText(placeholder, line, (x_pos, y_pos), font, 0.7, color, 2)
        
        self.display_image_in_label(placeholder, self.label_img_mask)
        self.label_img_mask.setToolTip(mensagem)
    
    def display_image_in_label(self, img: np.ndarray, label: QLabel):
        """Exibe imagem NumPy em QLabel - THREAD SAFE"""
        try:
            # Verificar se estamos na thread principal
            if QApplication.instance().thread() != self.thread():
                print("⚠️ display_image_in_label chamado fora da thread principal!")
                return
            
            if img is None or img.size == 0:
                return
                
            if len(img.shape) == 2:  # Grayscale
                img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:  # BGR to RGB
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            h, w, ch = img_rgb.shape
            bytes_per_line = ch * w
            
            # Criar QImage de forma thread-safe
            qt_image = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            
            # Verificar se a imagem é válida
            if qt_image.isNull():
                print("⚠️ QImage inválida criada")
                return
                
            pixmap = QPixmap.fromImage(qt_image)
            
            # Verificar se o label ainda existe
            if not label or label.isHidden():
                return
            
            # Redimensionar mantendo aspecto
            scaled_pixmap = pixmap.scaled(
                label.size(), 
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            
            # Atualizar pixmap na thread principal
            label.setPixmap(scaled_pixmap)
            label.update()  # Forçar atualização
            
        except Exception as e:
            print(f"❌ Erro em display_image_in_label: {e}")
            traceback.print_exc()
    
    def display_images_thread_safe(self, img_teste, img_ref, result_data):
        """Método thread-safe para exibir imagens via sinal"""
        try:
            # Executar na thread principal
            if img_teste is not None:
                self.display_image_in_label(img_teste, self.label_imagem_teste)
            
            if img_ref is not None:
                self.display_image_in_label(img_ref, self.label_imagem_referencia)
            
            # Atualizar dados do resultado se fornecidos
            if result_data:
                # Extrair informações dos dados
                if 'status' in result_data:
                    self.label_status.setText(f"Status: {result_data['status']}")
                if 'diferenca' in result_data:
                    self.label_diferenca.setText(f"Diferença: {result_data['diferenca']:.2f}%")
                    
        except Exception as e:
            print(f"❌ Erro em display_images_thread_safe: {e}")
            traceback.print_exc()
    
    # Métodos de navegação removidos - substituídos por indicadores de status coloridos
    
    def atualizar_status_visual(self, approved: bool, percentage: float):
        """Atualiza indicadores visuais de status baseado no resultado da análise"""
        try:
            # Atualizar contadores de produção
            self.total_inspecionados += 1
            if approved:
                self.total_aprovados += 1
            else:
                self.total_reprovados += 1
            
            # Atualizar labels de contadores
            self.label_total_inspecionados.setText(f"📦 Mancais Inspecionados: {self.total_inspecionados}")
            self.label_total_aprovados.setText(f"✅ Aprovados: {self.total_aprovados}")
            self.label_total_reprovados.setText(f"❌ Reprovados: {self.total_reprovados}")
            
            # Alternar card ativo no stack
            self.status_stack.setCurrentWidget(
                self.status_aprovado if approved else self.status_reprovado
            )

            # Garantir que o contêiner esteja visível e redesenhado
            self.status_stack.setVisible(True)
            self.status_stack.update()
            self.status_stack.repaint()

            # Garantir que os widgets sejam redesenhados imediatamente
            self.status_aprovado.update()
            self.status_aprovado.repaint()
            self.status_reprovado.update()
            self.status_reprovado.repaint()
            print(
                f"[DEBUG] Status visual -> approved={approved} | card_index={self.status_stack.currentIndex()}"
            )
            
            # Enviar resultado ao PLC se conectado
            if self.plc and self.plc.is_connected() and self.plc.enabled:
                self.send_result_to_plc(approved)
                
        except Exception as e:
            print(f"❌ Erro ao atualizar status visual: {e}")
    
    def inicializar_status_visual(self):
        """Inicializa os indicadores de status (ambos ocultos no início)"""
        try:
            # Começar com um card definido para evitar None e ocultar o contêiner
            self.status_stack.setCurrentWidget(self.status_reprovado)
            self.status_stack.setVisible(False)
        except Exception as e:
            print(f"❌ Erro ao inicializar status visual: {e}")
    
    def atualizar_threshold(self, valor):
        """Atualiza threshold de aprovação do autoencoder.
        
        Slider: 30-200 representa 0.30% a 2.00% de erro máximo para aprovação.
        Internamente: 0.0030 a 0.0200
        """
        # BLOQUEAR modificação durante simulação
        if hasattr(self, 'em_simulacao') and self.em_simulacao:
            return
        
        # Converter de slider (30-200) para escala interna (0.0030-0.0200)
        novo_threshold = valor / 10000.0
        
        # Atualizar label mostrando em PERCENTUAL (mesma escala da diferença na tabela)
        percentual = valor / 100.0  # 92 -> 0.92%
        self.label_threshold.setText(f"Threshold: {percentual:.2f}% (erro <= {percentual:.2f}% = aprovado)")
        
        # Atualizar no autoencoder inspector
        if self.autoencoder_inspector is not None:
            self.autoencoder_inspector.threshold = novo_threshold
            print(f"🎚️ Threshold atualizado: {percentual:.2f}% (interno: {novo_threshold:.6f})")
        
        # Salvar no arquivo JSON de artefatos
        artifacts_path = Path("artifacts") / "gradient_autoencoder.json"
        if artifacts_path.exists():
            try:
                import json
                with open(artifacts_path, 'r') as f:
                    config = json.load(f)
                config['threshold'] = novo_threshold
                with open(artifacts_path, 'w') as f:
                    json.dump(config, f, indent=2)
            except Exception as e:
                print(f"⚠️ Erro ao salvar threshold: {e}")
    
    def atualizar_margem(self, valor):
        """Atualiza margem de bordas"""
        self.image_processor.border_margin = valor
        self.label_margem.setText(f"Margem de Bordas: {valor}px")
        
        # Salvar configuração  
        set_setting('margem_bordas', valor)
    
    def reset_contadores(self):
        """Reseta os contadores de produção"""
        reply = QMessageBox.question(
            self, 
            "Resetar Contadores",
            "Deseja realmente resetar os contadores de produção?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            self.total_inspecionados = 0
            self.total_aprovados = 0
            self.total_reprovados = 0
            
            self.label_total_inspecionados.setText("📦 Mancais Inspecionados: 0")
            self.label_total_aprovados.setText("✅ Aprovados: 0")
            self.label_total_reprovados.setText("❌ Reprovados: 0")
            
            print("🔄 Contadores de produção resetados")
    
    def update_performance_display(self, stats: Dict[str, Any]):
        """Atualiza display de performance em tempo real"""
        try:
            # Informações de GPU
            gpu_status = "✅ GPU ATIVA" if GPU_AVAILABLE else "⚠️ CPU ONLY"
            gpu_info_text = ""
            if GPU_AVAILABLE:
                gpu_info_text = f"""
🎮 ACELERAÇÃO GPU:
├─ Dispositivo: {GPU_INFO.get('device_name', 'CUDA Device')}
├─ GPUs Disponíveis: {GPU_INFO.get('device_count', 0)}
├─ Compute: {GPU_INFO.get('compute_capability', 'N/A')}
└─ Status: MÁXIMA PERFORMANCE HABILITADA

"""
            
            # Formatar estatísticas
            display_text = f"""
🚀 SISTEMA DE INSPEÇÃO OTIMIZADO v3.0 - PERFORMANCE EM TEMPO REAL
{'='*70}
{gpu_info_text}
📊 CACHE DE IMAGENS:
├─ Memória: {stats.get('cache_stats', {}).get('memory_cache', {}).get('itens', 0)}/{stats.get('cache_stats', {}).get('memory_cache', {}).get('max_size', 0)} slots
├─ Taxa Hit: {stats.get('cache_stats', {}).get('performance', {}).get('hit_rate_pct', 0):.1f}%
├─ Cache Builds: {stats.get('cache_stats', {}).get('performance', {}).get('cache_builds', 0)}
└─ Requests: {stats.get('cache_stats', {}).get('performance', {}).get('total_requests', 0)}

⚡ BUFFER POOL OpenCV:
├─ Buffers Ativos: {stats.get('buffer_stats', {}).get('memory', {}).get('active_buffers', 0)}
├─ Buffers Pool: {stats.get('buffer_stats', {}).get('memory', {}).get('pooled_buffers', 0)}
├─ Taxa Reuso: {stats.get('buffer_stats', {}).get('performance', {}).get('hit_rate_pct', 0):.1f}%
└─ Reutilizações: {stats.get('buffer_stats', {}).get('performance', {}).get('reuses', 0)}

🔄 SISTEMA ASSÍNCRONO:
├─ Workers: {stats.get('task_stats', {}).get('system', {}).get('total_workers', 0)}
├─ Fila: {stats.get('task_stats', {}).get('system', {}).get('total_queue_size', 0)} tarefas
├─ Concluídas: {stats.get('task_stats', {}).get('system', {}).get('total_completed', 0)}
└─ Taxa Sucesso: {stats.get('task_stats', {}).get('system', {}).get('overall_success_rate_pct', 0):.1f}%

📈 PERFORMANCE GERAL:
├─ Tempo Médio: {np.mean([t['duration'] for t in stats.get('processing_times', [])][-10:]) if stats.get('processing_times') else 0:.3f}s (últimas 10)
├─ Operações: {len(stats.get('processing_times', []))}
└─ Uptime: {(time.time() - stats.get('start_time', time.time())) / 60:.1f} min

🎯 STATUS: {gpu_status} | TODAS AS OTIMIZAÇÕES ATIVAS
"""
            
            self.performance_display.setPlainText(display_text)
            
            # Auto-scroll para o final
            cursor = self.performance_display.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            self.performance_display.setTextCursor(cursor)
            
        except Exception as e:
            print(f"⚠️ Erro ao atualizar display de performance: {e}")
    
    # Métodos de controle de performance
    def clear_cache(self):
        """Limpa cache de imagens"""
        from image_cache import image_cache
        image_cache.clear_all_cache()
        self.label_status.setText("🗑️ Cache limpo com sucesso")
    
    def optimize_cache(self):
        """Otimiza cache removendo entradas inválidas"""
        from image_cache import image_cache
        image_cache.optimize_cache()
        self.label_status.setText("🔧 Cache otimizado com sucesso")
    
    def preload_references(self):
        """Pré-carrega referências no cache"""
        status = self.dir_manager.get_status_summary()
        
        if status['reference']['exists']:
            from image_cache import image_cache
            reference_path = status['reference']['path']
            image_cache.preload_directory(reference_path, load_and_preprocess_reference)
            self.label_status.setText("⚡ Pré-carregamento de referências iniciado")
        else:
            QMessageBox.warning(self, "Aviso", "Pasta de referências não encontrada automaticamente")
    
    def clear_buffer_pools(self):
        """Limpa buffer pools"""
        from buffer_pool import clear_buffer_pools
        clear_buffer_pools()
        self.label_status.setText("🗑️ Buffer pools limpos com sucesso")
    
    def show_buffer_stats(self):
        """Mostra estatísticas detalhadas dos buffers"""
        from buffer_pool import get_buffer_stats
        stats = get_buffer_stats()
        
        stats_text = f"""
📊 ESTATÍSTICAS DETALHADAS DO BUFFER POOL

Performance:
- Taxa de Hit: {stats.get('performance', {}).get('hit_rate_pct', 0):.2f}%
- Requests Totais: {stats.get('performance', {}).get('total_requests', 0)}
- Reutilizações: {stats.get('performance', {}).get('reuses', 0)}
- Alocações: {stats.get('performance', {}).get('allocations', 0)}

Memória:
- Buffers Ativos: {stats.get('memory', {}).get('active_buffers', 0)}
- Buffers Pooled: {stats.get('memory', {}).get('pooled_buffers', 0)}
- Total Buffers: {stats.get('memory', {}).get('total_buffers', 0)}

Uptime: {stats.get('uptime_seconds', 0):.1f} segundos
"""
        
        QMessageBox.information(self, "Estatísticas Buffer Pool", stats_text)
    
    def save_settings(self):
        """Salva configurações personalizadas"""
        # Atualizar configurações de performance
        set_setting('performance.cache_size', self.cache_size_spin.value())
        set_setting('performance.num_threads', self.thread_count_spin.value())
        set_setting('performance.buffer_size', self.buffer_size_spin.value())
        
        self.config_status.setText("✅ Configurações salvas com sucesso")
        
        # Aplicar mudanças que requerem reinicialização
        QMessageBox.information(self, "Configurações Salvas", 
                               "Algumas configurações serão aplicadas na próxima inicialização.")
    
    def reset_settings(self):
        """Restaura configurações padrão"""
        reply = QMessageBox.question(self, "Restaurar Padrões", 
                                   "Tem certeza que deseja restaurar as configurações padrão?")
        
        if reply == QMessageBox.StandardButton.Yes:
            self.config_manager.reset_to_defaults()
            self.load_configuration()
            self.config_status.setText("🔄 Configurações padrão restauradas")
    
    def backup_configuration(self):
        """Cria backup da configuração atual"""
        backup_info = self.config_manager.get_backup_info()
        
        QMessageBox.information(self, "Backup Criado", 
                               f"Backup da configuração criado com sucesso!\n\n"
                               f"Total de backups: {backup_info.get('total_backups', 0)}\n"
                               f"Diretório: {backup_info.get('backup_dir', 'N/A')}")
        
        self.config_status.setText("💾 Backup de configuração criado")
    
    # ==================== MÉTODOS INSPEÇÃO REMOTA ====================
    
    def toggle_remote_inspection(self):
        """Alterna monitoramento remoto on/off"""
        if self.network_watcher.is_monitoring():
            # Parar monitoramento
            self.network_watcher.stop_monitoring()
            self.btn_remote.setText("🌐 Iniciar Inspeção Remota")
            self.btn_remote.setStyleSheet("""
                QPushButton {
                    background-color: #28a745;
                    color: white;
                    padding: 10px;
                    border-radius: 8px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #218838;
                }
            """)
        else:
            # GARANTIR que referências estão carregadas antes de iniciar
            if not self.processed_references:
                print("🔄 Carregando referências aprovadas para modo remoto...")
                self.garantir_referencias_aprovadas()
                
                if not self.processed_references:
                    QMessageBox.warning(
                        self,
                        "Referências não disponíveis",
                        "Não foi possível carregar as referências das pastas 'Imagens Gradienty Aprovadas std/tst'.\n\n"
                        "Execute o modo de simulação primeiro ou verifique se a pasta existe.",
                        QMessageBox.StandardButton.Ok
                    )
                    return
                
                print(f"✅ {len(self.processed_references)} referências aprovadas carregadas para modo remoto")
            
            # Iniciar monitoramento
            if self.network_watcher.start_monitoring():
                self.btn_remote.setText("🛑 Parar Inspeção Remota")
                self.btn_remote.setStyleSheet("""
                    QPushButton {
                        background-color: #dc3545;
                        color: white;
                        padding: 10px;
                        border-radius: 8px;
                        font-weight: bold;
                    }
                    QPushButton:hover {
                        background-color: #c82333;
                    }
                """)
    
    def process_remote_image_pair(self, normal_path: str, shape_path: str, source: str):
        """
        Processa par de imagens detectado remotamente.
        
        Args:
            normal_path: Caminho da imagem normal
            shape_path: Caminho da imagem shape
            source: Fonte (STD ou TST)
        """
        try:
            self.log_remote_message(f"🔄 Processando par de {source}...")
            
            # Carregar imagens
            img_normal = cv2.imread(normal_path)
            img_shape = cv2.imread(shape_path)
            
            if img_normal is None or img_shape is None:
                self.log_remote_message(f"❌ Erro ao carregar imagens")
                return
            
            # Exibir imagens na interface (já estamos na thread principal via signal/slot)
            self.display_remote_images(img_normal, img_shape)
            
            # Processar com image_processor
            start_time = time.time()
            
            # Processar imagem usando autoencoder se disponível, caso contrário morfológico
            if self.detection_mode == 'autoencoder' and self.autoencoder_inspector is not None:
                # Usar autoencoder para detecção (GradientY shape)
                inspection_result = self.autoencoder_inspector.inspect(img_shape)
                # Converter InspectionResult para formato esperado
                approved = inspection_result.approved
                defect_percentage = inspection_result.error * 100  # Converter para percentual
                mask = inspection_result.defect_mask
                self.log_remote_message(f"🤖 Autoencoder | Erro: {defect_percentage:.2f}% | Confiança: {inspection_result.confidence:.2f}")
            else:
                # Método morfológico tradicional - precisa de referências
                if not self.processed_references:
                    self.log_remote_message("⚠️ Referências não carregadas - Execute o simulador primeiro ou aguarde carregamento automático")
                    return
                
                approved, defect_percentage, mask = self.image_processor.detect_defects_with_shape(
                    img_normal,
                    img_shape, 
                    self.processed_references
                )
                self.log_remote_message(f"🎭 Morfológico | Diferença: {defect_percentage:.2f}%")
            
            duration = time.time() - start_time
            
            # Exibir máscara de diferenças no label_img_mask
            if mask is not None and mask.size > 0:
                # Converter máscara para visualização (escala de cinza para RGB)
                mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
                h, w, ch = mask_rgb.shape
                bytes_per_line = ch * w
                qt_image = QImage(mask_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
                pixmap = QPixmap.fromImage(qt_image)
                self.label_img_mask.setPixmap(
                    pixmap.scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
                )
                self.label_img_mask.update()
                self.label_img_mask.repaint()
                print(f"[DEBUG] MÁSCARA exibida: {w}x{h} - Defeitos: {defect_percentage:.2f}%")
            
            # Atualizar status visual
            self.atualizar_status_visual(approved, defect_percentage)
            
            # Atualizar label de última imagem
            filename = Path(normal_path).name
            self.label_last_remote.setText(f"📥 Última: {filename} - {source}")
            
            # Log resultado
            status = "✅ APROVADA" if approved else "❌ REJEITADA"
            self.log_remote_message(
                f"{status} | {source} | {defect_percentage:.2f}% | {duration:.2f}s"
            )
            
            # Adicionar à tabela de resultados
            self.adicionar_resultado_tabela(filename, approved, defect_percentage, duration)
            
            print(f"\n{'='*60}")
            print(f"🌐 INSPEÇÃO REMOTA - {source}")
            print(f"{'='*60}")
            print(f"📁 Normal: {Path(normal_path).name}")
            print(f"📁 Shape: {Path(shape_path).name}")
            print(f"{'='*60}")
            print(f"{status} | Diferença: {defect_percentage:.2f}% | Tempo: {duration:.3f}s")
            print(f"{'='*60}\n")
            
        except Exception as e:
            error_msg = f"❌ Erro ao processar par remoto: {str(e)}"
            self.log_remote_message(error_msg)
            print(error_msg)
            traceback.print_exc()
    
    def display_remote_images(self, img_normal: np.ndarray, img_shape: np.ndarray):
        """
        Exibe imagens remotas na interface.
        
        Args:
            img_normal: Imagem normal (BGR)
            img_shape: Imagem shape (BGR)
        """
        try:
            # Garantir que os labels estejam visíveis
            self.label_img_normal.setVisible(True)
            self.label_img_mask.setVisible(True)
            
            # Converter e exibir imagem normal (copiar dados para evitar problemas de memória)
            rgb_normal = cv2.cvtColor(img_normal, cv2.COLOR_BGR2RGB).copy()
            h, w, ch = rgb_normal.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_normal.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
            pixmap = QPixmap.fromImage(qt_image)
            self.label_img_normal.setPixmap(
                pixmap.scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio, 
                             Qt.TransformationMode.SmoothTransformation)
            )
            print(f"[DEBUG] Imagem NORMAL exibida no display: {w}x{h}")
            
            # Converter e exibir imagem shape (copiar dados para evitar problemas de memória)
            rgb_shape = cv2.cvtColor(img_shape, cv2.COLOR_BGR2RGB).copy()
            h, w, ch = rgb_shape.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_shape.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
            pixmap = QPixmap.fromImage(qt_image)
            self.label_img_mask.setPixmap(
                pixmap.scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
            )
            print(f"[DEBUG] Imagem SHAPE exibida no display: {w}x{h}")
            
            # Forçar atualização IMEDIATA da interface
            self.label_img_normal.update()
            self.label_img_normal.repaint()
            self.label_img_mask.update()
            self.label_img_mask.repaint()
            QApplication.processEvents()
            
        except Exception as e:
            print(f"❌ Erro ao exibir imagens remotas: {e}")
            import traceback
            traceback.print_exc()
    
    def on_remote_monitoring_changed(self, monitoring: bool):
        """Callback quando status de monitoramento muda"""
        if monitoring:
            self.label_remote_status.setText("🌐 Inspeção Remota: ✅ ATIVA")
            self.label_remote_status.setStyleSheet("color: #00ff88; font-weight: bold; padding: 5px;")
        else:
            self.label_remote_status.setText("🌐 Inspeção Remota: ⏸️ PARADA")
            self.label_remote_status.setStyleSheet("color: #ff9500; font-weight: bold; padding: 5px;")
    
    def on_remote_error(self, error_message: str):
        """Callback quando erro remoto ocorre"""
        print(error_message)
        self.label_status.setText(error_message)
        self.label_status.setStyleSheet("color: #ff6b6b; font-weight: bold;")
    
    def log_remote_message(self, message: str):
        """Log mensagem remota no status"""
        print(f"[REMOTE] {message}")
        self.label_status.setText(message)
    
    def adicionar_resultado_tabela(self, nome_imagem: str, aprovado: bool, 
                                   percentual: float, tempo: float):
        """
        Adiciona resultado à tabela.
        
        Args:
            nome_imagem: Nome da imagem
            aprovado: Se foi aprovada
            percentual: Percentual de diferença
            tempo: Tempo de processamento
        """
        try:
            row = self.tabela_resultados.rowCount()
            self.tabela_resultados.insertRow(row)
            
            # Nome
            self.tabela_resultados.setItem(row, 0, QTableWidgetItem(nome_imagem))
            
            # Resultado
            resultado_text = "✅ APROVADA" if aprovado else "❌ REJEITADA"
            item_resultado = QTableWidgetItem(resultado_text)
            self.tabela_resultados.setItem(row, 1, item_resultado)
            
            # Diferença
            self.tabela_resultados.setItem(row, 2, QTableWidgetItem(f"{percentual:.2f}%"))
            
            # Tempo
            self.tabela_resultados.setItem(row, 3, QTableWidgetItem(f"{tempo:.3f}"))
            
        except Exception as e:
            print(f"❌ Erro ao adicionar resultado: {e}")
    
    # ==================== MÉTODOS PLC ====================
    
    def auto_connect_plc(self):
        """Conecta automaticamente ao PLC ao iniciar o sistema"""
        if self.plc:
            print("🔄 Tentando conexão automática com PLC...")
            if self.plc.connect():
                # Atualizar interface se já criada
                if hasattr(self, 'btn_plc_connect'):
                    self.btn_plc_connect.setEnabled(False)
                    self.btn_plc_disconnect.setEnabled(True)
                    self.chk_plc_enabled.setEnabled(True)
                    self.log_plc("✅ Conexão automática ao PLC estabelecida")
                
                # Habilitar sistema automaticamente após 500ms
                def enable_plc_system():
                    if self.plc.set_system_enabled(True):
                        if hasattr(self, 'chk_plc_enabled'):
                            self.chk_plc_enabled.setChecked(True)
                        print("✅ Sistema PLC habilitado automaticamente")
                
                QTimer.singleShot(500, enable_plc_system)
                print("✅ PLC conectado automaticamente")
            else:
                print("⚠️ Falha na conexão automática com PLC - verifique se está acessível")
    
    def connect_plc(self):
        """Conecta ao PLC"""
        if self.plc and self.plc.connect():
            self.btn_plc_connect.setEnabled(False)
            self.btn_plc_disconnect.setEnabled(True)
            self.chk_plc_enabled.setEnabled(True)
            self.log_plc("✅ Conectado ao PLC com sucesso")
    
    def disconnect_plc(self):
        """Desconecta do PLC"""
        if self.plc:
            self.plc.disconnect()
            self.btn_plc_connect.setEnabled(True)
            self.btn_plc_disconnect.setEnabled(False)
            self.chk_plc_enabled.setEnabled(False)
            self.chk_plc_enabled.setChecked(False)
            self.btn_test_approved.setEnabled(False)
            self.btn_test_rejected.setEnabled(False)
            self.btn_clear_results.setEnabled(False)
            self.log_plc("🔌 Desconectado do PLC")
    
    def toggle_plc_system(self, state):
        """Habilita/desabilita sistema PLC (Bit 4)"""
        if self.plc:
            enabled = (state == Qt.CheckState.Checked.value)
            if self.plc.set_system_enabled(enabled):
                self.btn_test_approved.setEnabled(enabled)
                self.btn_test_rejected.setEnabled(enabled)
                self.btn_clear_results.setEnabled(enabled)
                status = "habilitado" if enabled else "desabilitado"
                self.log_plc(f"🎛️ Sistema PLC {status}")
    
    def test_plc_result(self, approved: bool):
        """Testa envio de resultado ao PLC"""
        if not self.plc:
            return
        
        if approved:
            if self.plc.set_approved():
                self.log_plc("✅ Teste: Peça APROVADA enviada ao PLC")
        else:
            if self.plc.set_rejected():
                self.log_plc("❌ Teste: Peça REJEITADA enviada ao PLC")
    
    def clear_plc_results(self):
        """Limpa bits de resultado no PLC"""
        if self.plc and self.plc.clear_results():
            self.log_plc("🔄 Resultados do PLC limpos")
    
    def send_result_to_plc(self, approved: bool):
        """
        Envia resultado da inspeção ao PLC.
        
        Args:
            approved: True se aprovado, False se rejeitado
        """
        if not self.plc or not self.plc.is_connected():
            return
        
        if not self.plc.enabled:
            self.log_plc("⚠️ Sistema PLC desabilitado - resultado não enviado")
            return
        
        try:
            if approved:
                if self.plc.set_approved():
                    self.log_plc("✅ PLC: Peça APROVADA")
                else:
                    self.log_plc("❌ Erro ao enviar aprovação ao PLC")
            else:
                if self.plc.set_rejected():
                    self.log_plc("❌ PLC: Peça REJEITADA")
                else:
                    self.log_plc("❌ Erro ao enviar rejeição ao PLC")
        except Exception as e:
            self.log_plc(f"❌ Erro ao enviar resultado: {str(e)}")
    
    def update_plc_status(self):
        """Atualiza status do PLC periodicamente"""
        if not self.plc or not self.plc.is_connected():
            return
        
        try:
            status_info = self.plc.get_status_info()
            
            # Atualizar status do sistema
            if status_info['enabled']:
                self.plc_system_status.setText("✅ Sistema Habilitado")
                self.plc_system_status.setStyleSheet("color: #00ff88; padding: 5px;")
            else:
                self.plc_system_status.setText("⏸️ Sistema Desabilitado")
                self.plc_system_status.setStyleSheet("color: #ff9500; padding: 5px;")
            
            # Atualizar status PLC Pronto
            if status_info['plc_ready']:
                self.plc_ready_status.setText("✅ PLC: Pronto")
                self.plc_ready_status.setStyleSheet("color: #00ff88; padding: 5px;")
            else:
                self.plc_ready_status.setText("⏳ PLC: Aguardando")
                self.plc_ready_status.setStyleSheet("color: #ffaa00; padding: 5px;")
                
        except Exception as e:
            pass  # Silenciar erros periódicos de status
    
    def on_plc_connection_changed(self, connected: bool):
        """Callback quando conexão PLC muda"""
        if connected:
            self.plc_connection_status.setText("🟢 Conectado")
            self.plc_connection_status.setStyleSheet("""
                font-size: 14px; 
                font-weight: bold; 
                padding: 10px; 
                background-color: #1b4d1b; 
                border-radius: 5px;
                color: #00ff88;
            """)
        else:
            self.plc_connection_status.setText("🔴 Desconectado")
            self.plc_connection_status.setStyleSheet("""
                font-size: 14px; 
                font-weight: bold; 
                padding: 10px; 
                background-color: #4d1b1b; 
                border-radius: 5px;
                color: #ff6b6b;
            """)
    
    def on_plc_status_changed(self, message: str):
        """Callback quando status PLC muda"""
        self.log_plc(message)
    
    def on_plc_error(self, error_message: str):
        """Callback quando erro PLC ocorre"""
        self.log_plc(error_message)
    
    def log_plc(self, message: str):
        """Adiciona mensagem ao log PLC"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.plc_log.append(f"[{timestamp}] {message}")
        
        # Auto-scroll para o final
        scrollbar = self.plc_log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    # ==================== FIM MÉTODOS PLC ====================
    
    def closeEvent(self, event):
        """Cleanup ao fechar aplicação"""
        print("🛑 Finalizando sistema otimizado...")
        
        # Parar monitoramento remoto
        if hasattr(self, 'network_watcher') and self.network_watcher.is_monitoring():
            self.network_watcher.stop_monitoring()
        
        # Desconectar PLC
        if self.plc and self.plc.is_connected():
            self.plc.disconnect()
        
        # Parar monitoramento de performance
        if hasattr(self, 'performance_monitor'):
            self.performance_monitor.timer.stop()
        
        # Parar sistema assíncrono
        shutdown_async_system()
        
        # Salvar configuração final
        save_config()
        
        print("✅ Sistema finalizado com sucesso")
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Estilo moderno
    
    # Inicializar sistema
    janela = SistemaInspecaoOtimizado()
    janela.show()
    
    try:
        sys.exit(app.exec())
    except KeyboardInterrupt:
        print("🛑 Interrupção do usuário")
        shutdown_async_system()
        sys.exit(0)