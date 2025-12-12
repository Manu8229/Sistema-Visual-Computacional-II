"""
Sistema de Calibração Automática - Redução de Falsos Positivos/Negativos
========================================================================
Análise estatística em tempo real para otimizar thresholds
"""

import numpy as np
import json
from datetime import datetime, timedelta
from collections import deque
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class QualityCalibrator:
    """Calibrador automático de qualidade"""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.history = deque(maxlen=window_size)
        
        # Métricas históricas
        self.approved_ssim_scores = deque(maxlen=50)
        self.rejected_ssim_scores = deque(maxlen=50)
        self.approved_defect_percentages = deque(maxlen=50)
        self.rejected_defect_percentages = deque(maxlen=50)
        
        # Thresholds adaptativos mais rigorosos
        self.adaptive_thresholds = {
            'ssim_min': 0.82,  # Mais rigoroso
            'defect_max': 6.0,  # Mais restritivo
            'quality_score_max': 15.0  # Limiar menor
        }
        
        # Estatísticas de performance
        self.stats = {
            'total_processed': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'accuracy': 1.0,
            'last_calibration': None
        }
        
    def add_result(self, ssim: float, defect_pct: float, quality_score: float, 
                  approved: bool, manual_override: Optional[bool] = None):
        """
        Adiciona resultado para análise
        
        Args:
            ssim: Score SSIM
            defect_pct: Porcentagem de defeitos
            quality_score: Score de qualidade calculado
            approved: Se foi aprovado pelo sistema
            manual_override: Correção manual (True=deveria aprovar, False=deveria rejeitar)
        """
        result = {
            'timestamp': datetime.now(),
            'ssim': ssim,
            'defect_pct': defect_pct,
            'quality_score': quality_score,
            'approved': approved,
            'manual_override': manual_override
        }
        
        self.history.append(result)
        
        # Atualizar métricas por categoria
        if approved:
            self.approved_ssim_scores.append(ssim)
            self.approved_defect_percentages.append(defect_pct)
        else:
            self.rejected_ssim_scores.append(ssim)
            self.rejected_defect_percentages.append(defect_pct)
        
        # Detectar falsos positivos/negativos
        if manual_override is not None:
            self.stats['total_processed'] += 1
            
            if approved and not manual_override:
                self.stats['false_positives'] += 1
                logger.warning(f"Falso POSITIVO detectado: SSIM={ssim:.3f}, Defeitos={defect_pct:.2f}%")
                
            elif not approved and manual_override:
                self.stats['false_negatives'] += 1
                logger.warning(f"Falso NEGATIVO detectado: SSIM={ssim:.3f}, Defeitos={defect_pct:.2f}%")
        
        # Recalcular accuracy
        if self.stats['total_processed'] > 0:
            errors = self.stats['false_positives'] + self.stats['false_negatives']
            self.stats['accuracy'] = 1.0 - (errors / self.stats['total_processed'])
        
        # Trigger auto-calibração se necessário
        if len(self.history) >= 20 and self.stats['accuracy'] < 0.9:
            self.auto_calibrate()
    
    def auto_calibrate(self) -> Dict[str, float]:
        """
        Auto-calibração baseada em análise estatística
        
        Returns:
            Novos thresholds otimizados
        """
        if len(self.approved_ssim_scores) < 10 or len(self.rejected_ssim_scores) < 10:
            logger.info("Dados insuficientes para calibração")
            return self.adaptive_thresholds.copy()
        
        logger.info("Iniciando auto-calibração...")
        
        # Análise estatística
        approved_ssim_mean = np.mean(self.approved_ssim_scores)
        approved_ssim_std = np.std(self.approved_ssim_scores)
        rejected_ssim_mean = np.mean(self.rejected_ssim_scores)
        rejected_ssim_std = np.std(self.rejected_ssim_scores)
        
        approved_defect_mean = np.mean(self.approved_defect_percentages)
        approved_defect_std = np.std(self.approved_defect_percentages)
        rejected_defect_mean = np.mean(self.rejected_defect_percentages)
        rejected_defect_std = np.std(self.rejected_defect_percentages)
        
        # Calcular thresholds otimizados
        
        # 1. SSIM: Ponto médio entre distribuições, com margem de segurança
        if approved_ssim_mean > rejected_ssim_mean:
            ssim_optimal = (approved_ssim_mean + rejected_ssim_mean) / 2
            # Aplicar margem conservadora (favorece aprovações)
            ssim_threshold = ssim_optimal - (approved_ssim_std * 0.5)
        else:
            ssim_threshold = max(0.70, approved_ssim_mean - approved_ssim_std)
        
        # 2. Defeitos: Similar, mas favorece rejeições
        if rejected_defect_mean > approved_defect_mean:
            defect_optimal = (approved_defect_mean + rejected_defect_mean) / 2
            # Aplicar margem conservadora (favorece rejeições)
            defect_threshold = defect_optimal + (rejected_defect_std * 0.3)
        else:
            defect_threshold = min(15.0, approved_defect_mean + approved_defect_std * 2)
        
        # 3. Quality Score: Baseado na distribuição atual
        recent_scores = [r['quality_score'] for r in list(self.history)[-50:]]
        if recent_scores:
            score_mean = np.mean(recent_scores)
            score_std = np.std(recent_scores)
            score_threshold = score_mean + score_std * 1.2  # 1.2 sigma acima da média
        else:
            score_threshold = self.adaptive_thresholds['quality_score_max']
        
        # Validar e aplicar limites
        new_thresholds = {
            'ssim_min': max(0.65, min(0.90, ssim_threshold)),
            'defect_max': max(3.0, min(20.0, defect_threshold)),
            'quality_score_max': max(10.0, min(40.0, score_threshold))
        }
        
        # Log das mudanças
        changes = []
        for key, new_val in new_thresholds.items():
            old_val = self.adaptive_thresholds[key]
            if abs(new_val - old_val) > 0.01:
                changes.append(f"{key}: {old_val:.3f} → {new_val:.3f}")
        
        if changes:
            logger.info(f"Thresholds atualizados: {', '.join(changes)}")
            logger.info(f"Accuracy atual: {self.stats['accuracy']:.1%}")
            
            self.adaptive_thresholds.update(new_thresholds)
            self.stats['last_calibration'] = datetime.now()
        else:
            logger.info("Thresholds já estão otimizados")
        
        return self.adaptive_thresholds.copy()
    
    def get_recommended_settings(self) -> Dict[str, float]:
        """Retorna configurações recomendadas baseadas no histórico"""
        
        if len(self.history) < 10:
            return {
                'sensitivity': 8.0,
                'ssim_min': 0.75,
                'quality_threshold': 20.0
            }
        
        # Analisar distribuições
        recent_results = list(self.history)[-50:]
        
        approved_defects = [r['defect_pct'] for r in recent_results if r['approved']]
        rejected_defects = [r['defect_pct'] for r in recent_results if not r['approved']]
        
        if approved_defects and rejected_defects:
            # Sensitivity baseada no percentil 90 das aprovações
            sensitivity = min(12.0, np.percentile(approved_defects, 90))
        else:
            sensitivity = 8.0
        
        return {
            'sensitivity': max(3.0, sensitivity),
            'ssim_min': self.adaptive_thresholds['ssim_min'],
            'quality_threshold': self.adaptive_thresholds['quality_score_max']
        }
    
    def analyze_performance(self) -> Dict[str, any]:
        """Análise detalhada da performance"""
        
        if not self.history:
            return {'status': 'Sem dados suficientes'}
        
        recent = list(self.history)[-50:]
        
        # Distribuições
        approved_count = sum(1 for r in recent if r['approved'])
        rejected_count = len(recent) - approved_count
        
        # Estatísticas por categoria
        if self.approved_ssim_scores and self.rejected_ssim_scores:
            ssim_separation = np.mean(self.approved_ssim_scores) - np.mean(self.rejected_ssim_scores)
        else:
            ssim_separation = 0
        
        if self.approved_defect_percentages and self.rejected_defect_percentages:
            defect_separation = np.mean(self.rejected_defect_percentages) - np.mean(self.approved_defect_percentages)
        else:
            defect_separation = 0
        
        return {
            'total_samples': len(recent),
            'approved_count': approved_count,
            'rejected_count': rejected_count,
            'approval_rate': approved_count / len(recent) if recent else 0,
            'accuracy': self.stats['accuracy'],
            'false_positive_rate': self.stats['false_positives'] / max(self.stats['total_processed'], 1),
            'false_negative_rate': self.stats['false_negatives'] / max(self.stats['total_processed'], 1),
            'ssim_separation': ssim_separation,
            'defect_separation': defect_separation,
            'thresholds': self.adaptive_thresholds.copy(),
            'last_calibration': self.stats['last_calibration'].isoformat() if self.stats['last_calibration'] else None
        }
    
    def save_calibration_data(self, filepath: str):
        """Salva dados de calibração"""
        data = {
            'adaptive_thresholds': self.adaptive_thresholds,
            'stats': self.stats.copy(),
            'history_summary': {
                'total_samples': len(self.history),
                'date_range': {
                    'start': min(r['timestamp'] for r in self.history).isoformat() if self.history else None,
                    'end': max(r['timestamp'] for r in self.history).isoformat() if self.history else None
                }
            }
        }
        
        # Converter datetime para string
        if isinstance(data['stats']['last_calibration'], datetime):
            data['stats']['last_calibration'] = data['stats']['last_calibration'].isoformat()
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Dados de calibração salvos: {filepath}")
    
    def load_calibration_data(self, filepath: str):
        """Carrega dados de calibração"""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            self.adaptive_thresholds.update(data.get('adaptive_thresholds', {}))
            
            stats = data.get('stats', {})
            if 'last_calibration' in stats and stats['last_calibration']:
                stats['last_calibration'] = datetime.fromisoformat(stats['last_calibration'])
            
            self.stats.update(stats)
            
            logger.info(f"Dados de calibração carregados: {filepath}")
            logger.info(f"Thresholds: {self.adaptive_thresholds}")
            
        except Exception as e:
            logger.warning(f"Erro ao carregar calibração: {e}")

class AdaptiveQualityChecker:
    """Verificador de qualidade adaptativo integrado"""
    
    def __init__(self, sensitivity: float = 8.0):
        self.calibrator = QualityCalibrator()
        self.base_sensitivity = sensitivity
        
        # Tentar carregar calibração existente
        try:
            self.calibrator.load_calibration_data('calibration_data.json')
        except:
            pass
    
    def check_quality(self, ssim: float, defect_pct: float, 
                     comparison_metrics=None) -> Tuple[bool, float, Dict[str, float]]:
        """
        Verificação de qualidade com thresholds adaptativos
        
        Returns:
            (aprovado, quality_score, detalhes)
        """
        
        # Obter thresholds otimizados
        thresholds = self.calibrator.adaptive_thresholds
        
        # Cálculo de score adaptativo
        quality_score = 0.0
        details = {}
        
        # 1. SSIM Score - Peso aumentado
        ssim_penalty = max(0, (thresholds['ssim_min'] - ssim)) * 50  # Peso maior
        quality_score += ssim_penalty
        details['ssim_penalty'] = ssim_penalty
        
        # 2. Defect Score - Mais rígido
        defect_penalty = max(0, (defect_pct - thresholds['defect_max'])) * 8  # Mais penalidade
        quality_score += defect_penalty
        details['defect_penalty'] = defect_penalty
        
        # 3. Detector Score (se disponível)
        detector_penalty = 0
        if comparison_metrics:
            detector_percentages = comparison_metrics.detector_percentages
            
            # Aplicar thresholds adaptativos por detector
            for detector, value in detector_percentages.items():
                if detector == 'sujeiras' and value > 8.0:
                    detector_penalty += (value - 8.0) * 2
                elif detector == 'scratches' and value > 3.0:
                    detector_penalty += (value - 3.0) * 3
                elif detector == 'poros' and value > 5.0:
                    detector_penalty += (value - 5.0) * 1.5
        
        quality_score += detector_penalty
        details['detector_penalty'] = detector_penalty
        
        # Decisão final com critérios mais rigorosos
        basic_approved = quality_score < thresholds['quality_score_max']
        ssim_approved = ssim >= thresholds['ssim_min']
        defect_approved = defect_pct <= thresholds['defect_max']
        
        # Lógica AND: todos os critérios devem passar
        approved = basic_approved and ssim_approved and defect_approved
        
        # Registrar resultado para aprendizado
        self.calibrator.add_result(ssim, defect_pct, quality_score, approved)
        
        # Salvar calibração periodicamente
        if len(self.calibrator.history) % 50 == 0:
            self.calibrator.save_calibration_data('calibration_data.json')
        
        return approved, quality_score, details
    
    def manual_correction(self, ssim: float, defect_pct: float, 
                         quality_score: float, system_approved: bool, 
                         correct_decision: bool):
        """
        Registra correção manual para aprendizado
        
        Args:
            system_approved: Decisão do sistema
            correct_decision: Decisão correta (True=deveria aprovar)
        """
        self.calibrator.add_result(
            ssim, defect_pct, quality_score, 
            system_approved, correct_decision
        )
        
        # Trigger re-calibração imediata após correção
        self.calibrator.auto_calibrate()
        self.calibrator.save_calibration_data('calibration_data.json')

if __name__ == "__main__":
    # Teste do sistema
    checker = AdaptiveQualityChecker()
    
    # Simular algumas verificações
    test_cases = [
        (0.92, 2.1, None, "Peça boa"),
        (0.78, 8.5, None, "Peça limítrofe"),  
        (0.65, 15.2, None, "Peça ruim"),
        (0.88, 12.0, None, "Alta similaridade, muitos defeitos"),
        (0.70, 3.0, None, "Baixa similaridade, poucos defeitos")
    ]
    
    print("Teste do Sistema Adaptativo:")
    print("=" * 50)
    
    for ssim, defect, metrics, desc in test_cases:
        approved, score, details = checker.check_quality(ssim, defect, metrics)
        status = "✅ APROVADA" if approved else "❌ REJEITADA"
        print(f"{status} | {desc}")
        print(f"  SSIM: {ssim:.3f} | Defeitos: {defect:.1f}% | Score: {score:.1f}")
        print(f"  Detalhes: {details}")
        print()
    
    # Análise de performance
    performance = checker.calibrator.analyze_performance()
    print("Análise de Performance:")
    print("=" * 30)
    for key, value in performance.items():
        if isinstance(value, float):
            print(f"{key}: {value:.3f}")
        else:
            print(f"{key}: {value}")