"""
Branch 3: Pseudo-Label Smoothing and Robust Label Propagation (PALS)

Core mechanism:
- Apply label smoothing to KNN-derived pseudo-labels before loss computation
- y_smooth = (1-r) * y_pseudo + r/C * 1 (uniform mixing)
- Smoothed cross-entropy loss that distributes gradient across all classes
- Consistency regularization with weak/strong augmentation pairs
- Designed specifically for crowdsourced high-noise datasets (Treeversity, Benthic, Plankton)

Key insight:
Hard pseudo-labels cause catastrophic confirmation bias on noisy data.
Label smoothing forces the model to maintain exploratory probability mass,
cutting the feedback loop that amplifies annotation errors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import numpy as np

from utils.entropy import shannon_entropy, label_smoothing, knn_search


class PALSFusion(nn.Module):
    """
    Pseudo-labelling meets Label Smoothing (PALS) fusion module.

    Key components:
    1. Distance-weighted KNN for initial pseudo-label generation
    2. Adaptive label smoothing with dataset-aware smoothing factor
    3. Smoothed cross-entropy loss for noise-robust optimization
    4. Consistency regularization between weak and strong augmentations
    """

    def __init__(
        self,
        num_classes: int,
        smoothing_factor: float = 0.3,
        adaptive_smoothing: bool = True,
        min_smoothing: float = 0.05,
        max_smoothing: float = 0.6,
        consistency_weight: float = 1.0,
        mixup_alpha: float = 0.75,
        enable_mixup: bool = True,
        confidence_threshold: float = 0.0
    ):
        """
        Args:
            num_classes: total number of classes C
            smoothing_factor: base label smoothing factor r
            adaptive_smoothing: whether to adapt smoothing per-sample based on KNN agreement
            min_smoothing: minimum smoothing factor
            max_smoothing: maximum smoothing factor
            consistency_weight: weight for consistency regularization term
            mixup_alpha: Beta distribution parameter for MixUp
            enable_mixup: whether to apply MixUp augmentation
            confidence_threshold: minimum pseudo-label confidence to include in loss (0 = include all)
        """
        super().__init__()
        self.num_classes = num_classes
        self.base_smoothing = smoothing_factor
        self.adaptive_smoothing = adaptive_smoothing
        self.min_smoothing = min_smoothing
        self.max_smoothing = max_smoothing
        self.consistency_weight = consistency_weight
        self.mixup_alpha = mixup_alpha
        self.enable_mixup = enable_mixup
        self.confidence_threshold = confidence_threshold

        # Learnable smoothing adjustment network
        if adaptive_smoothing:
            self.smoothing_net = nn.Sequential(
                nn.Linear(num_classes, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )

    def compute_adaptive_smoothing(
        self,
        knn_probs: torch.Tensor,
        model_probs: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute per-sample adaptive smoothing factor based on KNN-model agreement.

        High agreement -> low smoothing (trust the consensus)
        Low agreement -> high smoothing (more uncertainty, spread probability)

        Args:
            knn_probs: (B, C) KNN pseudo-label distributions
            model_probs: (B, C) model prediction distributions

        Returns:
            smoothing: (B,) per-sample smoothing factors
        """
        if not self.adaptive_smoothing:
            return torch.full(
                (knn_probs.size(0),), self.base_smoothing,
                device=knn_probs.device
            )

        # KNN entropy as disagreement indicator
        knn_entropy = shannon_entropy(knn_probs)
        max_entropy = np.log(self.num_classes)
        normalized_ent = knn_entropy / max_entropy  # [0, 1]

        # KNN-model disagreement via KL divergence
        kl_div = F.kl_div(
            (model_probs + 1e-8).log(),
            knn_probs + 1e-8,
            reduction='none'
        ).sum(dim=-1)  # (B,)

        # Combine entropy and disagreement for smoothing factor
        combined = (normalized_ent + kl_div.clamp(max=2.0) / 2.0) / 2.0  # [0, 1]

        # Map to smoothing range
        smoothing = self.min_smoothing + combined * (self.max_smoothing - self.min_smoothing)
        return smoothing.clamp(self.min_smoothing, self.max_smoothing)

    def smoothed_cross_entropy(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        smoothing: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute label-smoothed cross-entropy loss.
        L = -(1-r) * log(p_target) - r/C * sum(log(p_j))

        Args:
            logits: (B, C) model logits
            targets: (B, C) soft target distributions (already smoothed)
            smoothing: (B,) per-sample smoothing factors (for weighting)

        Returns:
            Scalar loss
        """
        log_probs = F.log_softmax(logits, dim=-1)
        loss = -(targets * log_probs).sum(dim=-1)  # (B,)
        return loss.mean()

    def mixup_data(
        self,
        x: torch.Tensor,
        y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """
        Apply MixUp augmentation.

        Args:
            x: (B, ...) input tensor
            y: (B, C) soft label distributions

        Returns:
            mixed_x, mixed_y, lambda
        """
        if not self.enable_mixup or self.mixup_alpha <= 0:
            return x, y, 1.0

        lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        lam = max(lam, 1 - lam)  # Ensure lam >= 0.5

        batch_size = x.size(0)
        index = torch.randperm(batch_size, device=x.device)

        mixed_x = lam * x + (1 - lam) * x[index]
        mixed_y = lam * y + (1 - lam) * y[index]

        return mixed_x, mixed_y, lam

    def forward(
        self,
        model_logits: torch.Tensor,
        knn_probs: torch.Tensor,
        model_probs: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Generate smoothed pseudo-labels for training.

        Args:
            model_logits: (B, C) model logits (for loss computation)
            knn_probs: (B, C) KNN-derived pseudo-label distributions
            model_probs: (B, C) model prediction probabilities

        Returns:
            Dict with smoothed targets and diagnostics
        """
        if model_probs is None:
            model_probs = F.softmax(model_logits, dim=-1)

        # Compute adaptive smoothing factors
        smoothing = self.compute_adaptive_smoothing(knn_probs, model_probs)

        # Apply label smoothing to KNN pseudo-labels
        smoothed_targets = torch.zeros_like(knn_probs)
        for i in range(knn_probs.size(0)):
            r = smoothing[i].item()
            smoothed_targets[i] = (1 - r) * knn_probs[i] + r / self.num_classes

        # Confidence filtering (optional)
        max_conf = knn_probs.max(dim=-1)[0]
        conf_mask = max_conf > self.confidence_threshold  # (B,)

        # Compute smoothed loss
        loss = self.smoothed_cross_entropy(model_logits, smoothed_targets, smoothing)

        # Apply confidence mask
        if self.confidence_threshold > 0:
            if conf_mask.any():
                masked_loss = self.smoothed_cross_entropy(
                    model_logits[conf_mask],
                    smoothed_targets[conf_mask],
                    smoothing[conf_mask]
                )
            else:
                masked_loss = torch.tensor(0.0, device=model_logits.device)
        else:
            masked_loss = loss

        return {
            'smoothed_targets': smoothed_targets,
            'smoothing_factors': smoothing,
            'loss_smoothed': masked_loss,
            'confidence_mask': conf_mask,
            'mask_ratio': conf_mask.float().mean(),
            'avg_smoothing': smoothing.mean(),
            'knn_entropy': shannon_entropy(knn_probs).mean(),
        }


class ConsistencyRegularizer(nn.Module):
    """
    Consistency regularization for noise-robust learning.
    Enforces prediction consistency between weak and strong augmented views.
    """

    def __init__(self, consistency_type: str = 'mse', temperature: float = 0.5):
        super().__init__()
        self.consistency_type = consistency_type
        self.temperature = temperature

    def forward(
        self,
        weak_logits: torch.Tensor,
        strong_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute consistency loss between weak and strong augmentation predictions.
        """
        weak_probs = F.softmax(weak_logits / self.temperature, dim=-1).detach()
        strong_log_probs = F.log_softmax(strong_logits, dim=-1)

        if self.consistency_type == 'kl':
            loss = F.kl_div(strong_log_probs, weak_probs, reduction='batchmean')
        elif self.consistency_type == 'mse':
            strong_probs = F.softmax(strong_logits, dim=-1)
            loss = F.mse_loss(strong_probs, weak_probs)
        elif self.consistency_type == 'ce':
            loss = -(weak_probs * strong_log_probs).sum(dim=-1).mean()
        else:
            raise ValueError(f"Unknown consistency type: {self.consistency_type}")

        return loss


class Branch3Trainer:
    """
    Training pipeline for Branch 3: PALS Smoothing.
    Combines label smoothing, consistency regularization, and optional MixUp.
    """

    def __init__(
        self,
        model: nn.Module,
        pals_module: PALSFusion,
        consistency_reg: ConsistencyRegularizer,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[object] = None,
        feature_bank_size: int = 50000,
        feature_dim: int = 128,
        knn_k: int = 7,
        knn_temperature: float = 0.1,
        num_classes: int = 10,
        lambda_unsup: float = 1.0,
        lambda_consistency: float = 0.5,
        device: str = 'cuda'
    ):
        self.model = model
        self.pals = pals_module
        self.consistency = consistency_reg
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.knn_k = knn_k
        self.knn_temperature = knn_temperature
        self.num_classes = num_classes
        self.lambda_unsup = lambda_unsup
        self.lambda_consistency = lambda_consistency
        self.device = device

        # Feature bank
        self.feature_bank = torch.zeros(feature_bank_size, feature_dim).to(device)
        self.label_bank = torch.zeros(feature_bank_size, dtype=torch.long).to(device)
        self.bank_ptr = 0
        self.bank_filled = False

    @torch.no_grad()
    def update_bank(self, features: torch.Tensor, labels: torch.Tensor):
        bs = features.size(0)
        bank_size = self.feature_bank.size(0)
        end = self.bank_ptr + bs
        if end > bank_size:
            overflow = end - bank_size
            self.feature_bank[self.bank_ptr:] = features[:bs - overflow]
            self.label_bank[self.bank_ptr:] = labels[:bs - overflow]
            self.feature_bank[:overflow] = features[bs - overflow:]
            self.label_bank[:overflow] = labels[bs - overflow:]
            self.bank_filled = True
        else:
            self.feature_bank[self.bank_ptr:end] = features
            self.label_bank[self.bank_ptr:end] = labels
        self.bank_ptr = (self.bank_ptr + bs) % bank_size

    def train_step(
        self,
        labeled_batch: Dict[str, torch.Tensor],
        unlabeled_batch: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, float]:
        self.model.train()

        img_l = labeled_batch['img'].to(self.device)
        labels = labeled_batch['label'].to(self.device)

        logits_l, features_l = self.model.forward_with_features(img_l)

        # Apply label smoothing even to supervised loss for noise robustness
        smooth_labels = label_smoothing(
            F.one_hot(labels, self.num_classes).float(),
            self.num_classes,
            smoothing=0.1  # Light smoothing for labeled data
        )
        loss_sup = -(smooth_labels * F.log_softmax(logits_l, dim=-1)).sum(dim=-1).mean()

        self.update_bank(features_l.detach(), labels)

        loss_unsup = torch.tensor(0.0, device=self.device)
        loss_consist = torch.tensor(0.0, device=self.device)
        diagnostics = {}

        if unlabeled_batch is not None and self.bank_ptr > self.knn_k:
            img_uw = unlabeled_batch['img_weak'].to(self.device)
            img_us = unlabeled_batch['img_strong'].to(self.device)

            with torch.no_grad():
                logits_uw, feats_uw = self.model.forward_with_features(img_uw)
                model_probs_uw = F.softmax(logits_uw, dim=-1)

                bank_f = self.feature_bank[:self.bank_ptr] if not self.bank_filled else self.feature_bank
                bank_l = self.label_bank[:self.bank_ptr] if not self.bank_filled else self.label_bank

                knn_probs, _, _ = knn_search(
                    feats_uw, bank_f, bank_l,
                    k=self.knn_k, temperature=self.knn_temperature,
                    num_classes=self.num_classes
                )

            # PALS: smoothed pseudo-labels
            pals_result = self.pals(logits_uw, knn_probs, model_probs_uw)
            smoothed_targets = pals_result['smoothed_targets'].detach()

            # MixUp (optional)
            if self.pals.enable_mixup:
                img_us_mixed, targets_mixed, _ = self.pals.mixup_data(img_us, smoothed_targets)
            else:
                img_us_mixed, targets_mixed = img_us, smoothed_targets

            logits_us = self.model(img_us_mixed)

            # Smoothed unsupervised loss
            loss_unsup = -(targets_mixed * F.log_softmax(logits_us, dim=-1)).sum(dim=-1).mean()

            # Consistency regularization
            logits_us_clean = self.model(img_us)
            loss_consist = self.consistency(logits_uw.detach(), logits_us_clean)

            diagnostics.update({
                'avg_smoothing': pals_result['avg_smoothing'].item(),
                'knn_entropy': pals_result['knn_entropy'].item(),
                'mask_ratio': pals_result['mask_ratio'].item(),
            })

        total_loss = (
            loss_sup
            + self.lambda_unsup * loss_unsup
            + self.lambda_consistency * loss_consist
        )

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        if self.scheduler:
            self.scheduler.step()

        results = {
            'loss_total': total_loss.item(),
            'loss_supervised': loss_sup.item(),
            'loss_unsupervised': loss_unsup.item(),
            'loss_consistency': loss_consist.item(),
        }
        results.update(diagnostics)
        return results
