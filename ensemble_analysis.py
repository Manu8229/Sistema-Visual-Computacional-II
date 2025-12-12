"""
Módulo de Análise Multi-Escala e Ensemble para Redução de Falsos Positivos/Negativos
======================================================================================

Este módulo implementa técnicas avançadas de validação:
1. Análise multi-escala (diferentes resoluções)
2. Análise de textura (LBP, Gabor)
3. Análise de frequência (FFT, wavelets)
4. Ensemble voting com múltiplas métricas
5. Sistema de confiança adaptativo
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class MultiScaleMetrics:
    """Métricas coletadas em múltiplas escalas."""
    
    reconstruction_errors: List[float]
    texture_scores: List[float]
    frequency_scores: List[float]
    edge_similarities: List[float]
    confidence: float
    

class TextureAnalyzer:
    """Analisa padrões de textura para identificar defeitos sutis."""
    
    def __init__(self):
        self.lbp_radius = 3
        self.lbp_neighbors = 24
        
    def compute_lbp(self, image: np.ndarray) -> np.ndarray:
        """Calcula Local Binary Pattern."""
        h, w = image.shape
        lbp = np.zeros_like(image, dtype=np.uint8)
        
        for i in range(self.lbp_radius, h - self.lbp_radius):
            for j in range(self.lbp_radius, w - self.lbp_radius):
                center = image[i, j]
                binary = 0
                for n in range(self.lbp_neighbors):
                    angle = 2 * np.pi * n / self.lbp_neighbors
                    x = int(i + self.lbp_radius * np.cos(angle))
                    y = int(j + self.lbp_radius * np.sin(angle))
                    if image[x, y] >= center:
                        binary |= (1 << n)
                lbp[i, j] = binary % 256
        
        return lbp
    
    def analyze_texture(self, img_test: np.ndarray, img_ref: np.ndarray) -> float:
        """Compara texturas entre teste e referência."""
        lbp_test = self.compute_lbp(img_test)
        lbp_ref = self.compute_lbp(img_ref)
        
        hist_test = cv2.calcHist([lbp_test], [0], None, [256], [0, 256])
        hist_ref = cv2.calcHist([lbp_ref], [0], None, [256], [0, 256])
        
        hist_test = cv2.normalize(hist_test, hist_test).flatten()
        hist_ref = cv2.normalize(hist_ref, hist_ref).flatten()
        
        correlation = cv2.compareHist(hist_test, hist_ref, cv2.HISTCMP_CORREL)
        return float(correlation)


class FrequencyAnalyzer:
    """Analisa domínio de frequência para detectar padrões anormais."""
    
    def analyze_frequency(self, img_test: np.ndarray, img_ref: np.ndarray) -> float:
        """Compara espectros de frequência."""
        dft_test = cv2.dft(np.float32(img_test), flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_ref = cv2.dft(np.float32(img_ref), flags=cv2.DFT_COMPLEX_OUTPUT)
        
        mag_test = cv2.magnitude(dft_test[:,:,0], dft_test[:,:,1])
        mag_ref = cv2.magnitude(dft_ref[:,:,0], dft_ref[:,:,1])
        
        mag_test = cv2.normalize(mag_test, None)
        mag_ref = cv2.normalize(mag_ref, None)
        
        diff = np.abs(mag_test - mag_ref)
        score = 1.0 - (np.mean(diff) / np.max([np.max(mag_test), np.max(mag_ref), 1e-8]))
        
        return float(np.clip(score, 0.0, 1.0))


class MultiScaleAnalyzer:
    """Analisa imagem em múltiplas escalas para robustez."""
    
    def __init__(self, scales: List[float] = [1.0, 0.75, 0.5, 0.25]):
        self.scales = scales
        self.texture_analyzer = TextureAnalyzer()
        self.frequency_analyzer = FrequencyAnalyzer()
        
    def analyze(self, img_test: np.ndarray, img_ref: np.ndarray) -> MultiScaleMetrics:
        """Análise multi-escala completa."""
        reconstruction_errors = []
        texture_scores = []
        frequency_scores = []
        edge_similarities = []
        
        for scale in self.scales:
            if scale != 1.0:
                h, w = img_test.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                test_scaled = cv2.resize(img_test, (new_w, new_h))
                ref_scaled = cv2.resize(img_ref, (new_w, new_h))
            else:
                test_scaled = img_test
                ref_scaled = img_ref
            
            # Erro de reconstrução
            mse = np.mean((test_scaled.astype(float) - ref_scaled.astype(float)) ** 2)
            reconstruction_errors.append(float(mse))
            
            # Textura
            texture_score = self.texture_analyzer.analyze_texture(test_scaled, ref_scaled)
            texture_scores.append(texture_score)
            
            # Frequência
            freq_score = self.frequency_analyzer.analyze_frequency(test_scaled, ref_scaled)
            frequency_scores.append(freq_score)
            
            # Bordas
            edges_test = cv2.Canny(test_scaled, 50, 150)
            edges_ref = cv2.Canny(ref_scaled, 50, 150)
            edge_sim = np.sum(edges_test == edges_ref) / edges_test.size
            edge_similarities.append(float(edge_sim))
        
        # Calcular confiança baseada na consistência entre escalas
        confidence = self._compute_confidence(
            reconstruction_errors, texture_scores, frequency_scores, edge_similarities
        )
        
        return MultiScaleMetrics(
            reconstruction_errors=reconstruction_errors,
            texture_scores=texture_scores,
            frequency_scores=frequency_scores,
            edge_similarities=edge_similarities,
            confidence=confidence
        )
    
    def _compute_confidence(
        self, 
        recon_errors: List[float],
        texture_scores: List[float],
        freq_scores: List[float],
        edge_sims: List[float]
    ) -> float:
        """Calcula confiança baseada na consistência entre escalas."""
        def coefficient_of_variation(values: List[float]) -> float:
            if len(values) < 2:
                return 0.0
            m = np.mean(values)
            if m == 0:
                return 0.0
            return float(np.std(values) / m)
        
        cv_recon = coefficient_of_variation(recon_errors)
        cv_texture = coefficient_of_variation(texture_scores)
        cv_freq = coefficient_of_variation(freq_scores)
        cv_edge = coefficient_of_variation(edge_sims)
        
        # Baixa variação entre escalas = alta confiança
        avg_cv = (cv_recon + cv_texture + cv_freq + cv_edge) / 4.0
        confidence = 1.0 / (1.0 + avg_cv * 5.0)
        
        return float(np.clip(confidence, 0.0, 1.0))


class EnsembleDecisionMaker:
    """Sistema de decisão por ensemble com múltiplas métricas."""
    
    def __init__(
        self,
        recon_weight: float = 0.35,
        texture_weight: float = 0.25,
        frequency_weight: float = 0.20,
        edge_weight: float = 0.20,
        confidence_threshold: float = 0.70
    ):
        self.recon_weight = recon_weight
        self.texture_weight = texture_weight
        self.frequency_weight = frequency_weight
        self.edge_weight = edge_weight
        self.confidence_threshold = confidence_threshold
        
    def make_decision(
        self,
        metrics: MultiScaleMetrics,
        recon_threshold: float,
        texture_threshold: float = 0.75,
        frequency_threshold: float = 0.80,
        edge_threshold: float = 0.85
    ) -> Tuple[bool, float, Dict[str, float]]:
        """
        Decisão ensemble ponderada.
        
        Returns:
            (aprovado, score_final, métricas_detalhadas)
        """
        # Normalizar erro de reconstrução (média das escalas)
        avg_recon_error = np.mean(metrics.reconstruction_errors)
        recon_score = 1.0 if avg_recon_error <= recon_threshold else 0.0
        
        # Scores de textura, frequência e bordas (média das escalas)
        texture_score = np.mean(metrics.texture_scores)
        texture_vote = 1.0 if texture_score >= texture_threshold else 0.0
        
        frequency_score = np.mean(metrics.frequency_scores)
        frequency_vote = 1.0 if frequency_score >= frequency_threshold else 0.0
        
        edge_score = np.mean(metrics.edge_similarities)
        edge_vote = 1.0 if edge_score >= edge_threshold else 0.0
        
        # Score ponderado
        weighted_score = (
            recon_score * self.recon_weight +
            texture_vote * self.texture_weight +
            frequency_vote * self.frequency_weight +
            edge_vote * self.edge_weight
        )
        
        # Ajustar por confiança
        final_score = weighted_score * metrics.confidence
        
        # Decisão: aprovar se score >= limiar E confiança >= limiar
        approved = (
            final_score >= 0.60 and 
            metrics.confidence >= self.confidence_threshold
        )
        
        detailed_metrics = {
            "reconstruction_error": avg_recon_error,
            "texture_score": texture_score,
            "frequency_score": frequency_score,
            "edge_score": edge_score,
            "confidence": metrics.confidence,
            "weighted_score": weighted_score,
            "final_score": final_score
        }
        
        return approved, final_score, detailed_metrics
