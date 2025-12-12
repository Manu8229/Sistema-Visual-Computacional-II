"""GradientY-only inspection pipeline using convolutional autoencoders.

This module implements the complete workflow requested in Nova_Pipeline.txt:
- Deterministic preprocessing that isolates the bearing face ROI.
- Convolutional autoencoder tailored for GradientY inputs.
- Automatic, statistics-driven threshold selection (no manual tweaking).
- Real-time inference with heat-map visualization and structured logging.
- Optional continuous learning hook to expand the good-part repository.

All public classes expose small, well documented APIs so the launcher can
coordinate training, inspection and recalibration modes without touching
internal details.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

try:
    from ensemble_analysis import (
        MultiScaleAnalyzer,
        EnsembleDecisionMaker,
        TextureAnalyzer,
        FrequencyAnalyzer
    )
    _ENSEMBLE_AVAILABLE = True
except ImportError:
    _ENSEMBLE_AVAILABLE = False

try:
    from rembg import remove, new_session

    _REMBG_SESSION = new_session("u2net")
    _REMBG_AVAILABLE = True
except Exception:  # pragma: no cover - rembg is optional
    remove = None
    new_session = None
    _REMBG_SESSION = None
    _REMBG_AVAILABLE = False

try:  # Optional but recommended for UI mode
    from PyQt5 import QtCore, QtGui, QtWidgets

    _PYQT_AVAILABLE = True
except Exception:  # pragma: no cover - headless environments
    QtCore = QtGui = QtWidgets = None
    _PYQT_AVAILABLE = False


@dataclass
class TrainingConfig:
    """Hyperparameters used during offline learning.
    
    Otimizado para detectar APENAS defeitos significativos:
    - Riscos PROFUNDOS (não superficiais)
    - Poros grandes
    - Sujeiras visíveis
    
    Riscos superficiais/visuais são TOLERADOS (existem em peças aprovadas).
    """

    epochs: int = 100
    batch_size: int = 8
    learning_rate: float = 3e-4
    validation_split: float = 0.2
    latent_dim: int = 256
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    threshold_strategy: str = "percentile"
    percentile: float = 99.5  # Mais tolerante para aceitar variações normais
    std_factor: float = 4.0   # Maior tolerância
    roi_size: int = 512  # Aumentado para capturar mais detalhes de defeitos
    use_augmentation: bool = True
    early_stopping_patience: int = 15
    min_delta: float = 1e-5
    use_multi_scale: bool = True
    use_texture_analysis: bool = True
    confidence_threshold: float = 0.75


@dataclass
class ModelArtifacts:
    """Metadata saved to disk together with the trained network."""

    model_path: Path
    config_path: Path
    threshold: float
    roi_size: int
    normalization: str = "minmax"
    strategy: str = "percentile"
    percentile: float = 99.5
    std_factor: float = 3.5
    mean_error: float = 0.0
    std_error: float = 0.0
    latent_dim: int = 128

    def to_dict(self) -> Dict[str, float]:
        """Return a JSON-serializable payload."""

        return {
            "model_path": str(self.model_path),
            "threshold": self.threshold,
            "roi_size": self.roi_size,
            "normalization": self.normalization,
            "strategy": self.strategy,
            "percentile": self.percentile,
            "std_factor": self.std_factor,
            "mean_error": self.mean_error,
            "std_error": self.std_error,
            "latent_dim": self.latent_dim,
        }


class GradientPreprocessor:
    """Generate stable ROI tensors restricted to the bearing face.
    
    O autoencoder aprende o padrão das peças APROVADAS.
    Qualquer anomalia (diferente do padrão aprendido) será detectada.
    """

    def __init__(self, roi_size: int = 256, enhance_defects: bool = False) -> None:
        self.roi_size = roi_size
        self.enhance_defects = enhance_defects  # Desativado por padrão

    @staticmethod
    def ensure_grayscale(image: np.ndarray) -> np.ndarray:
        """Ensure a single-channel GradientY frame."""

        if image is None:
            raise ValueError("Imagem inválida (None)")
        if len(image.shape) == 2:
            return image
        if image.shape[2] == 1:
            return image[:, :, 0]
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def segment_mancal(self, image: np.ndarray) -> np.ndarray:
        """Removes background using rembg when available, else thresholding."""

        gray = self.ensure_grayscale(image)
        if _REMBG_AVAILABLE and remove is not None and _REMBG_SESSION is not None:
            # Garantir que a imagem está em RGB para o rembg
            if len(image.shape) == 2:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            else:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            rgba = remove(
                image_rgb,
                session=_REMBG_SESSION,
                post_process_mask=False,
                alpha_matting=False,
            )
            rgba = np.array(rgba)
            mask = rgba[:, :, 3] > 200
            return (mask.astype(np.uint8) * 255)

        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_OTSU)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        return thresh

    def build_roi_mask(self, mask_mancal: np.ndarray) -> np.ndarray:
        """Retorna a máscara completa do mancal SEM remover furos.
        
        Os furos fazem parte da análise - apenas o fundo é removido.
        """
        mask = mask_mancal.copy()
        kernel = np.ones((9, 9), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        return mask

    def enhance_defects_image(self, gray: np.ndarray) -> np.ndarray:
        """Pré-processamento básico - SEM realce artificial.
        
        O autoencoder aprende o padrão natural das peças aprovadas.
        Qualquer anomalia (risco profundo, poro, sujeira) será detectada
        automaticamente como diferença do padrão aprendido.
        """
        # Apenas normalização de iluminação suave
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return enhanced

    def apply_roi(self, image: np.ndarray, mask_roi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply ROI, crop bounding-box, enhance defects and normalize to [0, 1]."""

        gray = self.ensure_grayscale(image)
        
        # Aplicar realce de defeitos se habilitado
        if self.enhance_defects:
            gray = self.enhance_defects_image(gray)
        
        masked = cv2.bitwise_and(gray, gray, mask=mask_roi)
        ys, xs = np.where(mask_roi > 0)
        if len(xs) == 0 or len(ys) == 0:
            resized = cv2.resize(masked, (self.roi_size, self.roi_size))
            mask_resized = cv2.resize(
                mask_roi, (self.roi_size, self.roi_size), interpolation=cv2.INTER_NEAREST
            )
        else:
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            cropped = masked[y_min:y_max + 1, x_min:x_max + 1]
            cropped_mask = mask_roi[y_min:y_max + 1, x_min:x_max + 1]
            resized = cv2.resize(cropped, (self.roi_size, self.roi_size))
            mask_resized = cv2.resize(
                cropped_mask, (self.roi_size, self.roi_size), interpolation=cv2.INTER_NEAREST
            )

        normalized = resized.astype(np.float32) / 255.0
        mask_norm = (mask_resized > 0).astype(np.float32)
        normalized *= mask_norm
        return normalized, mask_norm

    def process(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """High-level convenience wrapper used by both trainer and inspector."""

        mask_mancal = self.segment_mancal(image)
        roi_mask = self.build_roi_mask(mask_mancal)
        roi, roi_mask_norm = self.apply_roi(image, roi_mask)
        tensor = torch.from_numpy(roi).unsqueeze(0)
        return roi, roi_mask_norm, tensor


class GradientDataset(Dataset):
    """Torch dataset that lazily preprocesses GradientY images."""

    def __init__(self, image_paths: Sequence[Path], preprocessor: GradientPreprocessor):
        self.image_paths = list(image_paths)
        self.preprocessor = preprocessor

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        image = cv2.imread(str(self.image_paths[idx]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Impossível carregar {self.image_paths[idx]}")
        _, _, tensor = self.preprocessor.process(image)
        return tensor.unsqueeze(0)  # (1, 1, H, W)


class GradientYAutoEncoder(nn.Module):
    """Convolutional autoencoder para detectar anomalias em mancais.
    
    PRINCÍPIO:
    - Treina APENAS com peças APROVADAS (boas)
    - Aprende a reconstruir o padrão "normal"
    - Peças com ANOMALIAS terão erro de reconstrução ALTO → REPROVADAS
    
    Anomalias detectáveis:
    - Riscos profundos
    - Poros
    - Sujeiras
    - Qualquer diferença do padrão aprendido
    
    Arquitetura: 512x512 input para capturar mais detalhes de defeitos
    """

    def __init__(self, latent_dim: int = 256) -> None:
        super().__init__()
        # Encoder (512 -> 16)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),   # 512->256
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 256->128
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # 128->64
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), # 64->32
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(256, latent_dim, kernel_size=3, stride=2, padding=1), # 32->16
            nn.BatchNorm2d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )
        
        # Decoder (16 -> 512)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 256, kernel_size=4, stride=2, padding=1), # 16->32
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), # 32->64
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 64->128
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 128->256
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),    # 256->512
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

    @staticmethod
    def _ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """SSIM-inspired term using a Gaussian filter."""

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        mu_x = F.avg_pool2d(pred, 3, 1, 1)
        mu_y = F.avg_pool2d(target, 3, 1, 1)
        sigma_x = F.avg_pool2d(pred * pred, 3, 1, 1) - mu_x ** 2
        sigma_y = F.avg_pool2d(target * target, 3, 1, 1) - mu_y ** 2
        sigma_xy = F.avg_pool2d(pred * target, 3, 1, 1) - mu_x * mu_y
        ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
            (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2) + 1e-8
        )
        return torch.clamp((1 - ssim_map) / 2, 0, 1).mean()

    @staticmethod
    def _gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Perda de gradiente para detectar bordas (riscos profundos)."""
        # Sobel horizontal
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
        # Sobel vertical
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                               dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
        
        # Gradientes da predição
        pred_gx = F.conv2d(pred, sobel_x, padding=1)
        pred_gy = F.conv2d(pred, sobel_y, padding=1)
        
        # Gradientes do target
        target_gx = F.conv2d(target, sobel_x, padding=1)
        target_gy = F.conv2d(target, sobel_y, padding=1)
        
        # L1 loss nos gradientes
        loss_gx = F.l1_loss(pred_gx, target_gx)
        loss_gy = F.l1_loss(pred_gy, target_gy)
        
        return (loss_gx + loss_gy) / 2

    def reconstruction_loss(self, x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        """Loss para aprender o padrão das peças aprovadas.
        
        - MSE: erro de reconstrução geral
        - SSIM: estrutura e padrão visual
        
        O modelo aprende a reconstruir peças BOAS.
        Anomalias (riscos profundos, defeitos) terão erro ALTO.
        """
        mse_loss = F.mse_loss(recon, x)
        ssim_term = self._ssim_loss(recon, x)
        return mse_loss + 0.3 * ssim_term

    def compute_reconstruction_error(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, np.ndarray, float]:
        recon = self.forward(x)
        mse_map = (recon - x) ** 2
        error = float(mse_map.mean().item())
        return recon, mse_map.detach().cpu().numpy(), error


class AutoencoderTrainer:
    """Offline training pipeline (no manual thresholds required)."""

    def __init__(self, config: TrainingConfig, preprocessor: GradientPreprocessor) -> None:
        self.cfg = config
        self.preprocessor = preprocessor
        self.device = torch.device(self.cfg.device)
        self.logger = logging.getLogger("trainer")
        self.augmentation_enabled = self.cfg.use_augmentation

    def _build_dataloaders(self, dataset: GradientDataset) -> Tuple[DataLoader, DataLoader]:
        n_total = len(dataset)
        n_val = max(1, int(n_total * self.cfg.validation_split))
        n_train = n_total - n_val
        train_ds, val_ds = random_split(dataset, [n_train, n_val])
        train_loader = DataLoader(
            train_ds, batch_size=self.cfg.batch_size, shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            val_ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=0
        )
        return train_loader, val_loader

    def _augment_batch(self, batch: torch.Tensor) -> torch.Tensor:
        if not self.augmentation_enabled:
            return batch
        augmented = batch
        if torch.rand(1).item() < 0.5:
            augmented = torch.flip(augmented, dims=[3])
        brightness = 1.0 + (torch.rand(batch.size(0), 1, 1, 1, device=batch.device) - 0.5) * 0.2
        augmented = augmented * brightness
        noise = torch.randn_like(augmented) * 0.01
        augmented = augmented + noise
        return torch.clamp(augmented, 0.0, 1.0)

    def _collect_image_paths(self, directory: Path) -> List[Path]:
        exts = (".png", ".jpg", ".jpeg", ".bmp")
        paths = [p for p in directory.rglob("*") if p.suffix.lower() in exts]
        if not paths:
            raise FileNotFoundError("Nenhuma imagem encontrada para treinamento")
        return paths

    def train_multi_dir(self, dataset_dirs: List[Path], artifacts_dir: Path) -> ModelArtifacts:
        """Treina com múltiplas pastas (STD + TST) para maximizar dados de treinamento."""
        artifacts_dir = Path(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        
        # Coletar imagens de TODAS as pastas
        all_image_paths = []
        for dataset_dir in dataset_dirs:
            dataset_dir = Path(dataset_dir)
            paths = self._collect_image_paths(dataset_dir)
            all_image_paths.extend(paths)
            self.logger.info("📂 Pasta %s: %d imagens", dataset_dir.name, len(paths))
        
        if not all_image_paths:
            raise FileNotFoundError("Nenhuma imagem encontrada em nenhuma pasta")
        
        self.logger.info("✅ TOTAL: %d imagens de %d pasta(s)", len(all_image_paths), len(dataset_dirs))
        
        # Treinar com todas as imagens coletadas
        dataset = GradientDataset(all_image_paths, self.preprocessor)
        train_loader, val_loader = self._build_dataloaders(dataset)
        model = GradientYAutoEncoder(latent_dim=self.cfg.latent_dim).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.cfg.learning_rate)

        self.logger.info("🚀 Iniciando treinamento com %d imagens totais", len(dataset))
        best_state = copy.deepcopy(model.state_dict())
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(1, self.cfg.epochs + 1):
            model.train()
            epoch_loss = 0.0
            for batch in train_loader:
                batch = batch.to(self.device).squeeze(1)
                batch = self._augment_batch(batch)
                optimizer.zero_grad()
                recon = model(batch)
                loss = model.reconstruction_loss(batch, recon)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            epoch_loss /= len(train_loader)
            val_loss = self._evaluate_validation_loss(model, val_loader)
            self.logger.info(
                "Época %d/%d - loss %.6f | val %.6f",
                epoch,
                self.cfg.epochs,
                epoch_loss,
                val_loss,
            )

            if val_loss + self.cfg.min_delta < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.early_stopping_patience:
                    self.logger.info("Early stopping ativado na época %d", epoch)
                    break

        model.load_state_dict(best_state)
        errors = self._collect_validation_errors(model, val_loader)

        threshold = self._compute_threshold(errors)
        artifacts = self._save_artifacts(model, artifacts_dir, threshold, errors)
        self.logger.info("✅ Treinamento concluído. Threshold automático = %.6f", threshold)
        return artifacts

    def train(self, dataset_dir: Path, artifacts_dir: Path) -> ModelArtifacts:
        dataset_dir = Path(dataset_dir)
        artifacts_dir = Path(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        image_paths = self._collect_image_paths(dataset_dir)
        dataset = GradientDataset(image_paths, self.preprocessor)
        train_loader, val_loader = self._build_dataloaders(dataset)
        model = GradientYAutoEncoder(latent_dim=self.cfg.latent_dim).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.cfg.learning_rate)

        self.logger.info("Iniciando treinamento com %d imagens", len(dataset))
        best_state = copy.deepcopy(model.state_dict())
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(1, self.cfg.epochs + 1):
            model.train()
            epoch_loss = 0.0
            for batch in train_loader:
                batch = batch.to(self.device).squeeze(1)
                batch = self._augment_batch(batch)
                optimizer.zero_grad()
                recon = model(batch)
                loss = model.reconstruction_loss(batch, recon)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            epoch_loss /= len(train_loader)
            val_loss = self._evaluate_validation_loss(model, val_loader)
            self.logger.info(
                "Época %d/%d - loss %.6f | val %.6f",
                epoch,
                self.cfg.epochs,
                epoch_loss,
                val_loss,
            )

            if val_loss + self.cfg.min_delta < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.early_stopping_patience:
                    self.logger.info("Early stopping ativado na época %d", epoch)
                    break

        model.load_state_dict(best_state)
        errors = self._collect_validation_errors(model, val_loader)

        threshold = self._compute_threshold(errors)
        artifacts = self._save_artifacts(model, artifacts_dir, threshold, errors)
        self.logger.info("Treinamento concluído. Threshold automático = %.6f", threshold)
        return artifacts

    def _compute_threshold(self, errors: Sequence[float]) -> float:
        if not errors:
            raise ValueError("Lista de erros vazia")
        errors = list(errors)
        if self.cfg.threshold_strategy == "mean_std":
            mu = mean(errors)
            sigma = stdev(errors) if len(errors) > 1 else 0.0
            return mu + self.cfg.std_factor * sigma
        percentile = np.percentile(errors, self.cfg.percentile)
        return float(percentile)

    def _save_artifacts(
        self,
        model: GradientYAutoEncoder,
        artifacts_dir: Path,
        threshold: float,
        errors: Sequence[float],
    ) -> ModelArtifacts:
        model_path = artifacts_dir / "gradient_autoencoder.pt"
        config_path = artifacts_dir / "gradient_autoencoder.json"
        torch.save(model.state_dict(), model_path)
        mu = float(mean(errors))
        sigma = float(stdev(errors) if len(errors) > 1 else 0.0)
        payload = ModelArtifacts(
            model_path=model_path,
            config_path=config_path,
            threshold=threshold,
            roi_size=self.preprocessor.roi_size,
            strategy=self.cfg.threshold_strategy,
            percentile=self.cfg.percentile,
            std_factor=self.cfg.std_factor,
            mean_error=mu,
            std_error=sigma,
            latent_dim=self.cfg.latent_dim,
        )
        with open(config_path, "w", encoding="utf-8") as fp:
            json.dump(payload.to_dict(), fp, indent=2, ensure_ascii=False)
        return payload

    def _evaluate_validation_loss(
        self, model: GradientYAutoEncoder, val_loader: DataLoader
    ) -> float:
        model.eval()
        total = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(self.device).squeeze(1)
                recon = model(batch)
                loss = model.reconstruction_loss(batch, recon)
                total += loss.item()
        return total / max(1, len(val_loader))

    def _collect_validation_errors(
        self, model: GradientYAutoEncoder, val_loader: DataLoader
    ) -> List[float]:
        model.eval()
        errors: List[float] = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(self.device).squeeze(1)
                _, _, err = model.compute_reconstruction_error(batch)
                errors.append(err)
        return errors


@dataclass
class DefectHotspot:
    """Bounding box summarizing a contiguous anomaly cluster."""

    x: int
    y: int
    w: int
    h: int
    mean_score: float


@dataclass
class InspectionResult:
    """Outcome of a single GradientY inspection."""

    approved: bool
    error: float
    threshold: float
    decision: str
    heatmap_bgr: np.ndarray
    overlay_bgr: np.ndarray
    anomaly_ratio: float
    hotspots: List[DefectHotspot]
    defect_mask: np.ndarray
    # Métricas do sistema ensemble
    confidence: float = 0.0
    metrics: Optional[Dict[str, float]] = None
    severity_score: float = 0.0
    texture_score: float = 0.0
    frequency_score: float = 0.0
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = {}


@dataclass
class DefectAnalysis:
    """Quantitative summary for detected anomalies."""

    anomaly_ratio: float
    max_score: float
    adaptive_threshold: float
    mask: np.ndarray
    hotspots: List[DefectHotspot]


class AnomalyAnalyzer:
    """Transforms reconstruction error maps into actionable detections."""

    def __init__(
        self,
        std_factor: float = 1.2,
        base_threshold: float = 0.15,
        min_cluster_area: int = 60,
    ) -> None:
        self.std_factor = std_factor
        self.base_threshold = base_threshold
        self.min_cluster_area = min_cluster_area

    def analyze(self, heatmap: np.ndarray, roi_mask: np.ndarray) -> DefectAnalysis:
        """Return anomaly ratio, mask and hotspot bounding boxes."""

        roi_binary = (roi_mask > 0).astype(np.uint8)
        roi_pixels = int(np.count_nonzero(roi_binary))
        if roi_pixels == 0:
            empty_mask = np.zeros_like(heatmap, dtype=np.uint8)
            return DefectAnalysis(0.0, 0.0, 0.0, empty_mask, [])

        masked = heatmap * roi_binary
        roi_values = masked[roi_binary > 0]
        if roi_values.size:
            max_score = float(roi_values.max())
            mean_score = float(roi_values.mean())
            std_score = float(roi_values.std())
        else:
            max_score = mean_score = std_score = 0.0
        adaptive_threshold = max(
            self.base_threshold,
            mean_score + self.std_factor * std_score,
        )
        adaptive_threshold = min(adaptive_threshold, 0.98)

        anomaly_mask = np.zeros_like(masked, dtype=np.uint8)
        anomaly_mask[masked >= adaptive_threshold] = 255
        # Morfologia removida - usar máscara direta para preservar detalhes

        contours, _ = cv2.findContours(
            anomaly_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        hotspots: List[DefectHotspot] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_cluster_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            patch = masked[y : y + h, x : x + w]
            hotspots.append(
                DefectHotspot(x=x, y=y, w=w, h=h, mean_score=float(patch.mean()))
            )

        anomaly_ratio = (np.count_nonzero(anomaly_mask) / roi_pixels) if roi_pixels else 0.0
        return DefectAnalysis(
            anomaly_ratio=float(anomaly_ratio),
            max_score=max_score,
            adaptive_threshold=float(adaptive_threshold),
            mask=anomaly_mask,
            hotspots=hotspots,
        )


class RealTimeInspector:
    """Loads trained artifacts and processes incoming frames in real time."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.config = self._load_config()
        self.preprocessor = GradientPreprocessor(roi_size=self.config["roi_size"])
        self.logger = logging.getLogger("inspector")
        # Preferir GPU; fallback para CPU se indisponível
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            self.logger.info("Autoencoder usando GPU (%s)", torch.cuda.get_device_name(0))
        else:
            self.logger.warning("CUDA indisponível; usando CPU")
        latent_dim = int(self.config.get("latent_dim", 128))
        self.model = GradientYAutoEncoder(latent_dim=latent_dim).to(self.device)
        model_path = Path(self.config["model_path"])
        if not model_path.is_absolute():
            if model_path.parts[0] == self.artifacts_dir.name:
                model_path = Path(*model_path.parts[1:])
            model_path = self.artifacts_dir / model_path
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.threshold = float(self.config["threshold"])
        self.analyzer = AnomalyAnalyzer()
        
        # DESATIVADO: Sistema ensemble sobrescrevia decisão pura do autoencoder
        # Agora usa apenas erro de reconstrução vs threshold (mais simples e preciso)
        self.use_ensemble = False
        self.logger.info("🎯 Modo PURO: Decisão baseada APENAS em erro <= threshold")

    def _load_config(self) -> Dict[str, float]:
        config_path = self.artifacts_dir / "gradient_autoencoder.json"
        with open(config_path, "r", encoding="utf-8") as fp:
            return json.load(fp)

    def inspect(self, frame: np.ndarray) -> InspectionResult:
        roi, roi_mask, tensor = self.preprocessor.process(frame)
        input_tensor = tensor.unsqueeze(0).to(self.device)
        with torch.no_grad():
            recon = self.model(input_tensor)
            mse_map = (recon - input_tensor) ** 2
            error_mean = float(mse_map.mean().item())
        
        heatmap = mse_map.squeeze().cpu().numpy()
        
        # ========================================
        # MÉTRICA ORIGINAL: Erro médio de reconstrução
        # Simples e efetivo - como o modelo foi treinado
        # ========================================
        error = error_mean
        
        # DEBUG: Ver erro
        print(f"[DEBUG MÉTRICA] erro_medio={error_mean:.6f} ({error*100:.4f}%)")
        
        # ========================================
        
        heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        heatmap_uint8 = (heatmap_norm * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        mask_uint8 = (roi_mask * 255).astype(np.uint8)
        heatmap_masked = cv2.bitwise_and(heatmap_color, heatmap_color, mask=mask_uint8)
        roi_resized = (roi * 255).astype(np.uint8)
        roi_bgr = cv2.cvtColor(roi_resized, cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(roi_bgr, 0.6, heatmap_masked, 0.4, 0)
        analysis = self.analyzer.analyze(heatmap_norm, roi_mask)
        defect_mask_bgr = np.zeros_like(overlay)
        defect_mask_bgr[:, :, 2] = analysis.mask
        overlay = cv2.addWeighted(overlay, 0.85, defect_mask_bgr, 0.35, 0)
        for hotspot in analysis.hotspots:
            cv2.rectangle(
                overlay,
                (hotspot.x, hotspot.y),
                (hotspot.x + hotspot.w, hotspot.y + hotspot.h),
                (0, 255, 0),
                1,
            )
        
        # Sistema Ensemble: validação multi-métrica para reduzir falsos positivos/negativos
        if self.use_ensemble:
            roi_uint8 = (roi * 255).astype(np.uint8)
            # Análise multi-escala com 4 escalas diferentes
            metrics = self.multi_scale_analyzer.analyze(
                roi_uint8, 
                roi_uint8  # Usa própria imagem como referência (autoencoder)
            )
            # Decisão por ensemble (combinação ponderada de todas as métricas)
            approved, final_score, detailed_metrics = self.ensemble_decider.make_decision(
                metrics=metrics,
                recon_threshold=self.threshold
            )
            decision = "APROVADA (ensemble)" if approved else "REPROVADA (ensemble)"
            confidence = detailed_metrics.get("confidence", 0.0)
            texture_score = detailed_metrics.get("texture_score", 0.0)
            frequency_score = detailed_metrics.get("frequency_score", 0.0)
            edge_score = detailed_metrics.get("edge_score", 0.0)
            
            self.logger.info(
                "Frame inspecionado | erro=%.6f threshold=%.6f | "
                "texture=%.3f freq=%.3f edge=%.3f confidence=%.3f | "
                "final_score=%.3f decisão=%s ratio=%.4f hotspots=%d",
                error, self.threshold,
                texture_score, frequency_score, edge_score, confidence,
                final_score, decision, analysis.anomaly_ratio, len(analysis.hotspots)
            )
            
            return InspectionResult(
                approved=approved,
                error=error,
                threshold=self.threshold,
                decision=decision,
                heatmap_bgr=heatmap_masked,
                overlay_bgr=overlay,
                anomaly_ratio=analysis.anomaly_ratio,
                hotspots=analysis.hotspots,
                defect_mask=analysis.mask,
                confidence=confidence,
                metrics=detailed_metrics,
                severity_score=final_score,
                texture_score=texture_score,
                frequency_score=frequency_score
            )
        else:
            # Modo básico: decisão apenas por threshold de reconstrução
            approved = error <= self.threshold
            decision = "APROVADA" if approved else "REPROVADA"
            self.logger.info(
                "Frame inspecionado | erro=%.6f threshold=%.6f decisão=%s ratio=%.4f",
                error,
                self.threshold,
                decision,
                analysis.anomaly_ratio,
            )
            return InspectionResult(
                approved=approved,
                error=error,
                threshold=self.threshold,
                decision=decision,
                heatmap_bgr=heatmap_masked,
                overlay_bgr=overlay,
                anomaly_ratio=analysis.anomaly_ratio,
                hotspots=analysis.hotspots,
                defect_mask=analysis.mask,
            )


class InspectionLogger:
    """Structured logging for traceability."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger("inspection_log")
        handler = logging.FileHandler(self.output_path, encoding="utf-8")
        formatter = logging.Formatter(
            "%(asctime)s | erro=%(error).6f | threshold=%(threshold).6f | "
            "ratio=%(ratio).4f | hotspots=%(hotspots)d | decisão=%(decision)s"
        )
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    def log(self, result: InspectionResult) -> None:
        self.logger.info(
            "Peça processada",
            extra={
                "error": result.error,
                "threshold": result.threshold,
                "decision": result.decision,
                "ratio": result.anomaly_ratio,
                "hotspots": len(result.hotspots),
            },
        )


class RejectedSampleSaver:
    """Persists raw/overlay/mask for reprovadas."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.raw_dir = self.root_dir / "raw"
        self.overlay_dir = self.root_dir / "overlay"
        self.mask_dir = self.root_dir / "mask"
        for directory in (self.root_dir, self.raw_dir, self.overlay_dir, self.mask_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def save(self, frame: np.ndarray, result: InspectionResult) -> None:
        if result.approved:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        raw_path = self.raw_dir / f"reprovada_{timestamp}.png"
        overlay_path = self.overlay_dir / f"reprovada_{timestamp}.png"
        mask_path = self.mask_dir / f"reprovada_{timestamp}.png"
        cv2.imwrite(str(raw_path), frame)
        cv2.imwrite(str(overlay_path), result.overlay_bgr)
        cv2.imwrite(str(mask_path), result.defect_mask)


class ContinuousLearningBuffer:
    """Collects pristine samples for later re-training."""

    def __init__(
        self,
        target_dir: Path,
        threshold_factor: float = 0.5,
        max_anomaly_ratio: float = 0.02,
    ) -> None:
        self.target_dir = Path(target_dir)
        self.target_dir.mkdir(parents=True, exist_ok=True)
        self.threshold_factor = threshold_factor
        self.max_anomaly_ratio = max_anomaly_ratio
        self.counter = 0

    def maybe_store(self, frame: np.ndarray, result: InspectionResult) -> None:
        if (
            result.error < result.threshold * self.threshold_factor
            and result.anomaly_ratio < self.max_anomaly_ratio
        ):
            filename = self.target_dir / f"auto_good_{self.counter:06d}.png"
            cv2.imwrite(str(filename), frame)
            self.counter += 1


class FrameProvider:
    """Unified interface for camera or directory sources."""

    def __init__(self, camera_index: int = 0, directory: Optional[Path] = None) -> None:
        self.directory = Path(directory) if directory else None
        self.camera_index = camera_index
        self.cap = None
        if self.directory is None:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                raise RuntimeError("Não foi possível abrir a câmera")
        else:
            self.images = sorted(self.directory.glob("*.png")) + \
                sorted(self.directory.glob("*.jpg"))
            self.iterator = iter(self.images)

    def read(self) -> Optional[np.ndarray]:
        if self.directory is None and self.cap is not None:
            ok, frame = self.cap.read()
            return frame if ok else None
        try:
            path = next(self.iterator)
        except StopIteration:
            return None
        return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()


if _PYQT_AVAILABLE:
    class InspectionUI(QtWidgets.QWidget):  # type: ignore[misc]
        """Minimal Qt interface showing live inference."""

        def __init__(
            self,
            inspector: RealTimeInspector,
            frame_provider: FrameProvider,
            saver: RejectedSampleSaver,
        ):
            super().__init__()
            self.inspector = inspector
            self.frame_provider = frame_provider
            self.saver = saver
            self.setWindowTitle("GradientY Autoencoder Inspector")
            self.resize(900, 500)
            self.label_original = QtWidgets.QLabel()
            self.label_heatmap = QtWidgets.QLabel()
            self.status_label = QtWidgets.QLabel("Aguardando frame...")
            self.error_label = QtWidgets.QLabel("Erro: 0.000000")
            self.threshold_label = QtWidgets.QLabel(
                f"Threshold: {self.inspector.threshold:.6f}"
            )
            self.anomaly_label = QtWidgets.QLabel("Anomalias: 0.00% (0 hotspots)")
            layout = QtWidgets.QGridLayout(self)
            layout.addWidget(self.label_original, 0, 0)
            layout.addWidget(self.label_heatmap, 0, 1)
            layout.addWidget(self.status_label, 1, 0, 1, 2)
            layout.addWidget(self.error_label, 2, 0, 1, 2)
            layout.addWidget(self.threshold_label, 3, 0, 1, 2)
            layout.addWidget(self.anomaly_label, 4, 0, 1, 2)
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self._update_frame)
            self.timer.start(50)

        def _update_frame(self) -> None:
            frame = self.frame_provider.read()
            if frame is None:
                self.status_label.setText("Sem frames disponíveis")
                return
            result = self.inspector.inspect(frame)
            self.status_label.setText(f"Decisão: {result.decision}")
            self.error_label.setText(f"Erro: {result.error:.6f}")
            self.anomaly_label.setText(
                f"Anomalias: {result.anomaly_ratio * 100:.2f}% "
                f"({len(result.hotspots)} hotspots)"
            )
            self.saver.save(frame, result)
            self._set_pixmap(self.label_original, frame)
            self._set_pixmap(self.label_heatmap, result.overlay_bgr)

        def _set_pixmap(self, label: QtWidgets.QLabel, image: np.ndarray) -> None:
            if len(image.shape) == 2:
                q_image = QtGui.QImage(
                    image.data,
                    image.shape[1],
                    image.shape[0],
                    image.strides[0],
                    QtGui.QImage.Format_Grayscale8,
                )
            else:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                q_image = QtGui.QImage(
                    rgb.data,
                    rgb.shape[1],
                    rgb.shape[0],
                    rgb.strides[0],
                    QtGui.QImage.Format_RGB888,
                )
            label.setPixmap(QtGui.QPixmap.fromImage(q_image).scaled(
                400, 400, QtCore.Qt.KeepAspectRatio
            ))


class GradientInspectionApp:
    """High-level facade used by the launcher to run all modes."""

    def __init__(self) -> None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        )
        self.logger = logging.getLogger("app")

    def run_training(self, dataset_dir: Path, artifacts_dir: Path, cfg: TrainingConfig) -> None:
        preprocessor = GradientPreprocessor(roi_size=cfg.roi_size)
        trainer = AutoencoderTrainer(cfg, preprocessor)
        trainer.train(dataset_dir, artifacts_dir)

    def run_inspection(
        self,
        artifacts_dir: Path,
        camera_index: int = 0,
        image_dir: Optional[Path] = None,
        ui: bool = True,
    ) -> None:
        inspector = RealTimeInspector(artifacts_dir)
        provider = FrameProvider(camera_index=camera_index, directory=image_dir)
        saver = RejectedSampleSaver(Path("Resultados_Inspecao"))
        if ui and _PYQT_AVAILABLE:
            app = QtWidgets.QApplication([])
            window = InspectionUI(inspector, provider, saver)
            window.show()
            app.exec_()
        else:
            logger = InspectionLogger(Path("logs/inspection.log"))
            buffer = ContinuousLearningBuffer(Path("auto_good"))
            try:
                while True:
                    frame = provider.read()
                    if frame is None:
                        break
                    result = inspector.inspect(frame)
                    logger.log(result)
                    buffer.maybe_store(frame, result)
                    saver.save(frame, result)
            finally:
                provider.release()

    def run_recalibration(self, artifacts_dir: Path, new_good_dir: Path) -> None:
        cfg = TrainingConfig()
        cfg.epochs = 15
        artifacts_dir = Path(artifacts_dir)
        self.run_training(new_good_dir, artifacts_dir, cfg)

    def run_scheduled_recalibration(
        self,
        artifacts_dir: Path,
        dataset_dir: Path,
        interval_hours: float,
        window_start: int,
        window_end: int,
    ) -> None:
        artifacts_dir = Path(artifacts_dir)
        dataset_dir = Path(dataset_dir)
        interval_seconds = max(3600, int(interval_hours * 3600))
        next_run = time.time()
        self.logger.info(
            "Scheduler iniciado | intervalo %.1f h | janela %02d-%02d",
            interval_hours,
            window_start,
            window_end,
        )
        try:
            while True:
                now = time.time()
                if now >= next_run and self._within_window(window_start, window_end):
                    self.logger.info("Recalibração automática iniciada")
                    try:
                        self.run_recalibration(artifacts_dir, dataset_dir)
                    except Exception as exc:
                        self.logger.error("Falha na recalibração automática: %s", exc)
                    next_run = time.time() + interval_seconds
                time.sleep(60)
        except KeyboardInterrupt:
            self.logger.info("Scheduler encerrado pelo usuário")

    @staticmethod
    def _within_window(start_hour: int, end_hour: int) -> bool:
        hour = datetime.now().hour
        if start_hour <= end_hour:
            return start_hour <= hour < end_hour
        return hour >= start_hour or hour < end_hour


def build_cli() -> argparse.ArgumentParser:
    """Create CLI for launcher reuse."""

    parser = argparse.ArgumentParser(
        description="Pipeline GradientY Autoencoder"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Treinar autoencoder com peças boas")
    train.add_argument("dataset", type=Path)
    train.add_argument("artifacts", type=Path)
    train.add_argument("--epochs", type=int, default=50)

    inspect = sub.add_parser("inspect", help="Rodar inspeção em tempo real")
    inspect.add_argument("artifacts", type=Path)
    inspect.add_argument("--camera", type=int, default=0)
    inspect.add_argument("--images", type=Path, default=None)
    inspect.add_argument("--no-ui", action="store_true")

    recal = sub.add_parser("recalibrate", help="Recalibrar com novas peças boas")
    recal.add_argument("artifacts", type=Path)
    recal.add_argument("dataset", type=Path)

    sched = sub.add_parser(
        "schedule", help="Executar recalibração automática em intervalos"
    )
    sched.add_argument("artifacts", type=Path)
    sched.add_argument("dataset", type=Path)
    sched.add_argument("--interval-hours", type=float, default=12.0)
    sched.add_argument("--window-start", type=int, default=22)
    sched.add_argument("--window-end", type=int, default=6)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_cli()
    args = parser.parse_args(argv)
    app = GradientInspectionApp()
    if args.command == "train":
        cfg = TrainingConfig(epochs=args.epochs)
        app.run_training(args.dataset, args.artifacts, cfg)
    elif args.command == "inspect":
        app.run_inspection(
            args.artifacts,
            camera_index=args.camera,
            image_dir=args.images,
            ui=not args.no_ui,
        )
    elif args.command == "recalibrate":
        app.run_recalibration(args.artifacts, args.dataset)
    elif args.command == "schedule":
        app.run_scheduled_recalibration(
            artifacts_dir=args.artifacts,
            dataset_dir=args.dataset,
            interval_hours=args.interval_hours,
            window_start=args.window_start,
            window_end=args.window_end,
        )


if __name__ == "__main__":
    main()
